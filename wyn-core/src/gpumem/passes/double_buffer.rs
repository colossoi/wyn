//! Move invariant, returned allocations out of sequential loops inside segmented kernels.
use super::{rename, simplify::eval, used_names, visit_kernel_bodies, walk::emit_prim, Fresh};
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Exp, FParam, GpuMem, GpuMemProgram, Lmad, LoopForm, MemInfo, MemOp,
    NoUniqueness, Param, PatElem, PrimExp, Space, Statement, StmAux, Stms, SubExp, SubExpRes, Uniqueness,
    VName,
};
use crate::op::primitive::{BinOp, IntType::I64, IntValue, Overflow::Undefined, PrimType, PrimValue};
use std::collections::HashSet;

#[cfg(test)]
pub(super) fn double_buffer(program: &mut GpuMemProgram) {
    let mut fresh = Fresh::new(program);
    run_pass(program, &mut fresh)
}

pub(super) fn run_pass(program: &mut GpuMemProgram, fresh: &mut Fresh) {
    visit_kernel_bodies(program, |stms, _| {
        let mut rewritten = Vec::with_capacity(stms.len());
        for mut stm in stms.drain(..) {
            buffer_loop(&mut stm, &mut rewritten, fresh);
            rewritten.push(stm);
        }
        *stms = rewritten;
    });
}

struct Buffer {
    space: Space,
    array: usize,
    allocation: usize,
    initial: SubExp,
    element: PrimType,
    shape: Vec<SubExp>,
    layout: Lmad,
    layout_params: Vec<usize>,
}

// The copied seed must accommodate the greatest address reachable through
// the returned LMAD. A dimension with negative stride reaches it at index 0.
fn bytes_for(layout: &Lmad, element: PrimType) -> PrimExp<VName> {
    let n = |x| PrimExp::Value(PrimValue::Int(IntValue::I64(x)));
    let op = |bin, x, y| {
        if let (PrimExp::Value(a), PrimExp::Value(b)) = (&x, &y) {
            if let Some(v) = eval::binary(bin, *a, *b) {
                return PrimExp::Value(v);
            }
        }
        PrimExp::BinOp(bin, Box::new(x), Box::new(y))
    };
    let add = BinOp::Add(I64, Undefined);
    let mul = BinOp::Mul(I64, Undefined);
    let nonnegative = |x| op(BinOp::SMax(I64), n(0), x);
    let mut last = layout.offset.0.clone();
    for dim in &layout.dims {
        let index = nonnegative(op(BinOp::Sub(I64, Undefined), dim.shape.0.clone(), n(1)));
        last = op(add, last, nonnegative(op(mul, index, dim.stride.0.clone())));
    }
    op(mul, n(element.storage_bytes()), op(add, n(1), last))
}

fn candidate(
    slot: usize,
    params: &[(FParam<GpuMem>, SubExp)],
    body: &Body<GpuMem>,
    bound: &HashSet<VName>,
) -> Option<Buffer> {
    let (param, SubExp::Var(_)) = &params[slot] else {
        return None;
    };
    let MemInfo::MemMem(space) = &param.dec else {
        return None;
    };
    let SubExp::Var(output) = body.results[slot].value else {
        return None;
    };
    // Neither block may also escape through another result. On the next
    // iteration the writer is free to overwrite the previous input.
    if matches!(space, Space::Scalar(..))
        || body.results.iter().any(|r| r.value == SubExp::Var(param.name))
        || body.results.iter().filter(|r| r.value == SubExp::Var(output)).count() != 1
    {
        return None;
    }
    let allocation = body.stms.iter().position(|stm| {
        matches!(&stm.pattern[..], [block] if block.name == output)
            && matches!(&stm.exp, Exp::Op(op) if matches!(&**op, MemOp::Alloc { space: s, .. } if s == space))
            && used_names(stm).is_disjoint(bound)
    })?;

    // A single memory parameter must have exactly one array to initialize.
    let mut arrays = params.iter().enumerate().filter_map(|(i, (p, _))| match &p.dec {
        MemInfo::MemArray {
            memory,
            shape,
            element,
            ..
        } if memory.block == param.name => Some((i, memory, shape, *element)),
        _ => None,
    });
    let (array, input, shape, element) = arrays.next()?;
    let initial @ SubExp::Var(_) = params[array].1 else {
        return None;
    };
    let SubExp::Var(result) = body.results[array].value else {
        return None;
    };
    let returned = body.stms.iter().flat_map(|s| &s.pattern).find(|p| p.name == result)?;
    let MemInfo::MemArray { memory, .. } = &returned.dec else {
        return None;
    };
    if arrays.next().is_some() || memory.block != output || !used_names(&memory.lmad).is_disjoint(bound) {
        return None;
    }

    // Existential layout operands must describe the copied seed, even on a zero-trip loop.
    let names = used_names(&input.lmad);
    let mut layout_params = Vec::new();
    for (i, (p, _)) in params.iter().enumerate() {
        if names.contains(&p.name) && body.results[i].value != SubExp::Var(p.name) {
            if !matches!(p.dec, MemInfo::MemPrim(_))
                || matches!(body.results[i].value, SubExp::Var(v) if bound.contains(&v))
            {
                return None;
            }
            layout_params.push(i);
        }
    }
    Some(Buffer {
        space: space.clone(),
        array,
        allocation,
        initial,
        element,
        // The copy is outside the loop, so dimensions refer to their seeds.
        shape: shape
            .iter()
            .map(|&size| params.iter().find(|(p, _)| size == SubExp::Var(p.name)).map_or(size, |p| p.1))
            .collect(),
        layout: memory.lmad.clone(),
        layout_params,
    })
}

fn buffer_loop(stm: &mut Statement<GpuMem>, outer: &mut Stms<GpuMem>, fresh: &mut Fresh) {
    let Exp::Loop { params, form, body } = &mut stm.exp else {
        return;
    };
    let mut bound: HashSet<_> = params.iter().map(|(p, _)| p.name).collect();
    bound.extend(body.stms.iter().flat_map(|s| s.pattern.iter().map(|p| p.name)));
    if let LoopForm::For { index, .. } = form {
        bound.insert(*index);
    }
    // Allocate in merge order. Each spare immediately follows its current block.
    let mut slot = 0;
    while slot < params.len() {
        let Some(buffer) = candidate(slot, params, body, &bound) else {
            slot += 1;
            continue;
        };
        let allocation = body.stms.remove(buffer.allocation);
        let next = allocation.pattern[0].name;
        let current = params[slot].0.name;
        let aux = StmAux {
            dec: (),
            certs: vec![],
            attrs: Default::default(),
            provenance: stm.aux.provenance.clone(),
        };
        let (bytes, _) = emit_prim(&bytes_for(&buffer.layout, buffer.element), outer, fresh, &aux);
        let seed = fresh.name();
        let spare = fresh.name();
        let copy = fresh.like(params[buffer.array].0.name);

        outer.push(Statement {
            pattern: vec![PatElem {
                name: seed,
                dec: MemInfo::MemMem(buffer.space.clone()),
            }],
            aux: aux.clone(),
            exp: Exp::Op(Box::new(MemOp::Alloc {
                bytes,
                space: buffer.space,
            })),
        });
        outer.push(allocation);
        let dec = MemInfo::MemArray {
            element: buffer.element,
            shape: buffer.shape,
            uniqueness: NoUniqueness,
            memory: ArrayIn {
                block: seed,
                lmad: buffer.layout,
            },
        };
        outer.push(Statement {
            pattern: vec![PatElem { name: copy, dec }],
            aux,
            exp: Exp::BasicOp(BasicOp::Replicate(vec![], buffer.initial)),
        });

        for i in buffer.layout_params {
            params[i].1 = body.results[i].value;
        }
        // The previous input can be overwritten next iteration. Mark it unique to
        // prevent hoisting a read of its storage across that write.
        if let MemInfo::MemArray { uniqueness, .. } = &mut params[buffer.array].0.dec {
            *uniqueness = Uniqueness::Unique;
        }
        params[buffer.array].1 = SubExp::Var(copy);
        params[slot].1 = SubExp::Var(seed);

        // The hoisted block is now only an initial argument. The body writes
        // to whichever block its spare parameter received on this iteration.
        rename(body, |v| if v == next { spare } else { v });
        let dec = stm.pattern[slot].dec.clone();
        stm.pattern.insert(
            slot + 1,
            PatElem {
                name: fresh.name(),
                dec,
            },
        );
        let param = Param {
            attrs: Default::default(),
            name: spare,
            dec: params[slot].0.dec.clone(),
        };
        params.insert(slot + 1, (param, SubExp::Var(next)));
        body.results.insert(
            slot + 1,
            SubExpRes {
                certs: vec![],
                value: SubExp::Var(current),
            },
        );
        slot += 2;
    }
}

#[cfg(test)]
#[path = "double_buffer_tests.rs"]
mod tests;
