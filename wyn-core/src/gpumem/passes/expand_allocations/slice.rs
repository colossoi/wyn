//! Slice the size dependencies out of a segmented kernel. Reduce all distinct
//! byte counts together, using a unit outer dimension for device results.
use super::super::analysis::consumed_in;
use super::super::explicit_allocations::thread_space;
use super::super::simplify::simplify_stms;
use super::super::walk::{children, Child, Names, NamesMut};
use super::{
    leaf, n, prim, Allocation, Builder, Expand, ExpansionError, Invalid, Offsets, Unsliceable, I64,
};
use crate::gpumem::allocations::Builder as Allocate;
use crate::gpumem::{
    BasicOp, Body, Commutativity, DimIndex, Exp, GpuMem, HostOp, KernelBody, KernelResult, Lambda, MemInfo,
    MemOp, Param, PatElem, ResultManifest, SegBinOp, SegLevel, SegOp, SegSpace, SegVirt, Space, Statement,
    StmAux, Stms, SubExp, SubExpRes, Type, VName,
};
use crate::op::primitive::{BinOp, IntType, Safety};
use std::collections::{HashMap, HashSet};

impl Expand<'_> {
    pub(super) fn variable_sizes(
        &mut self,
        space: &SegSpace,
        body: &mut Stms<GpuMem>,
        allocations: Vec<Allocation>,
        threads: SubExp,
        aux: &StmAux<()>,
        offsets: &mut Offsets,
        output: &mut Stms<GpuMem>,
    ) -> Result<Stms<GpuMem>, ExpansionError> {
        let mut sizes = vec![];
        let mut slots = HashMap::new();
        for alloc in &allocations {
            let SubExp::Var(v) = alloc.bytes else {
                return Err(Invalid("constant classified as variant"));
            };
            slots.entry(v).or_insert_with(|| {
                sizes.push(v);
                sizes.len() - 1
            });
        }
        let mut slice = dependencies(space, body, &sizes)?;
        validate_slice(&mut slice, false)?;
        let mut builder = Builder::new(self.fresh, aux);
        let mut width = n(1);
        for (_, dim) in &space.dimensions {
            width = builder.product(width, *dim)?;
        }
        let grid = builder.grid();
        let flat = builder.fresh.name();
        let dummy = builder.fresh.name();
        let index = builder.fresh.name();
        let mut mapping = HashMap::from([(space.flat, index)]);
        let mut inner = Builder::new(builder.fresh, aux);
        let mut rem = SubExp::Var(index);
        for (i, &(axis, extent)) in space.dimensions.iter().enumerate().rev() {
            let value = if i == 0 {
                rem
            } else {
                let x = inner.scalar(BasicOp::BinOp(
                    BinOp::UMod(IntType::I64, Safety::Safe),
                    rem,
                    extent,
                ));
                rem = inner.scalar(BasicOp::BinOp(
                    BinOp::UDiv(IntType::I64, Safety::Safe),
                    rem,
                    extent,
                ));
                x
            };
            let SubExp::Var(v) = value else {
                return Err(Invalid("constant segment index"));
            };
            mapping.insert(axis, v);
        }
        let mut kernel_stms = inner.prefix;

        // Slicing must not consume a captured input before the original
        // kernel uses it. Give each consumed capture fresh, dense storage.
        let mut consumed: Vec<_> = consumed_in(&slice).into_iter().collect();
        consumed.sort_by_key(|v| v.0);
        for v in consumed {
            let Some((element, shape, _)) = self.scope.arrays.get(&v) else {
                return Err(Unsliceable(SubExp::Var(v), "consuming expression"));
            };
            let mut copy = Builder::new(builder.fresh, aux);
            let dec = copy.array(*element, shape, thread_space(*element, shape, &HashSet::new()))?;
            let dst = copy.bind(dec, Exp::BasicOp(BasicOp::Replicate(vec![], SubExp::Var(v))));
            kernel_stms.extend(copy.prefix);
            mapping.insert(v, dst);
        }

        // All local names, including nested binders and certificates, must
        // be disjoint from those of the original dispatch.
        slice.names(&mut |&v, binder| {
            if binder {
                mapping.insert(v, builder.fresh.like(v));
            }
        });
        slice.names_mut(&mut |name, _| {
            if let Some(&new) = mapping.get(name) {
                *name = new;
            }
        });
        kernel_stms.extend(slice);
        let mut live_out = Vec::new();
        for v in &sizes {
            let Some(&result) = mapping.get(v) else {
                return Err(Unsliceable(SubExp::Var(*v), "size reduction"));
            };
            live_out.push(result);
        }
        simplify_stms(&mut kernel_stms, &live_out, builder.fresh);
        builder.in_stms(&mut kernel_stms, &HashSet::new())?;
        output.append(&mut builder.prefix);
        // Resolve views and updates against the new bindings before discarding
        // dead allocations and the old code that computed their sizes.
        self.rebase(&mut kernel_stms, &mut Offsets::new())?;
        simplify_stms(&mut kernel_stms, &live_out, &mut self.fresh);
        let mut builder = Builder::new(self.fresh, aux);
        let results = live_out
            .into_iter()
            .map(|v| KernelResult::Returns(ResultManifest::MaySimplify, vec![], SubExp::Var(v)))
            .collect();
        let types = vec![Type::Prim(I64); sizes.len()];
        let lambda = builder.max_lambda(types.clone());
        let combiner = SegBinOp {
            commutativity: Commutativity::Commutative,
            lambda,
            neutral: vec![n(0); sizes.len()],
            shape: vec![],
        };
        let mut seg = SegOp::SegRed(
            SegLevel::Thread(SegVirt::Virtualized, Some(grid)),
            SegSpace {
                flat,
                dimensions: vec![(dummy, n(1)), (index, width)],
            },
            types,
            KernelBody {
                dec: (),
                stms: kernel_stms,
                results,
            },
            vec![combiner],
        );
        let mut pattern = Vec::new();
        for _ in &sizes {
            let dec = builder.array(I64, &[n(1)], Space::Named("device".into()))?;
            pattern.push(PatElem {
                name: builder.fresh.name(),
                dec,
            });
        }
        let max_arrays: Vec<_> = pattern.iter().map(|p| p.name).collect();
        let aux0 = builder.aux();
        output.append(&mut builder.prefix);
        // A size can depend on a different, earlier allocation. Expand
        // these dependencies recursively in the sliced kernel.
        self.kernel(&mut seg, aux, output)?;
        output.push(Statement {
            pattern,
            aux: aux0,
            exp: Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(seg)))),
        });
        let mut builder = Builder::new(self.fresh, aux);
        let mut totals = vec![];
        for v in max_arrays {
            let max = builder.scalar(BasicOp::Index(v, vec![DimIndex::Fix(n(0))]));
            totals.push(builder.product(max, threads)?);
        }
        for a in allocations {
            let SubExp::Var(v) = a.bytes else {
                return Err(Invalid("variant size"));
            };
            let Some(&total) = slots.get(&v).and_then(|&i| totals.get(i)) else {
                return Err(Invalid("missing allocation size"));
            };
            offsets.insert(a.block, (leaf(space.flat), prim(threads)));
            builder.block(a.block, total, a.space);
        }
        output.append(&mut builder.prefix);
        Ok(builder.shared)
    }
}

/// The size kernel must be a stand-alone operation. An allocation in a
/// nested body or a host-only operation cannot be lifted into its scope.
fn validate_slice(stms: &mut Stms<GpuMem>, nested: bool) -> Result<(), ExpansionError> {
    for stm in stms {
        if let Exp::Op(op) = &stm.exp {
            match &**op {
                MemOp::Alloc { bytes, .. } if nested => {
                    return Err(Unsliceable(*bytes, "nested allocation"))
                }
                MemOp::Inner(HostOp::GpuBody(..)) => {
                    return Err(Invalid("host operation in allocation size slice"))
                }
                _ => {}
            }
        }
        let mut check = Ok(());
        children(&mut stm.exp, |child| {
            if check.is_ok() {
                check = validate_slice(
                    match child {
                        Child::Local(body) | Child::GpuBody(body) => &mut body.stms,
                        Child::Lambda(op) | Child::Combiner(op) => &mut op.body.stms,
                        Child::Kernel(kernel) => &mut kernel.stms,
                    },
                    true,
                );
            }
        });
        check?;
    }
    Ok(())
}

/// Retain all inputs to each byte count until its surviving arrays have
/// received fresh bindings. This includes certificates and layout operands.
fn dependencies(
    space: &SegSpace,
    body: &Stms<GpuMem>,
    sizes: &[VName],
) -> Result<Stms<GpuMem>, ExpansionError> {
    let mut live: HashSet<_> = sizes.iter().copied().collect();
    let mut keep = vec![];
    for stm in body.iter().rev() {
        if !stm.pattern.iter().any(|p| live.contains(&p.name)) {
            continue;
        }
        stm.names(&mut |&v, binder| {
            if !binder {
                live.insert(v);
            }
        });
        for p in &stm.pattern {
            live.remove(&p.name);
        }
        keep.push(stm.clone());
    }
    for &v in sizes {
        if live.contains(&v) && v != space.flat && !space.dimensions.iter().any(|(i, _)| *i == v) {
            return Err(Unsliceable(SubExp::Var(v), "nested parallel construct"));
        }
    }
    keep.reverse();
    Ok(keep)
}

impl Builder<'_> {
    fn max_lambda(&mut self, types: Vec<Type>) -> Lambda<GpuMem> {
        let width = types.len();
        let params: Vec<_> = (0..2 * width)
            .map(|_| Param {
                attrs: Default::default(),
                name: self.fresh.name(),
                dec: MemInfo::MemPrim(I64),
            })
            .collect();
        let mut inner = Builder::new(self.fresh, self.aux);
        let results = (0..width)
            .map(|i| {
                let left = SubExp::Var(params[i].name);
                let right = SubExp::Var(params[i + width].name);
                SubExpRes {
                    certs: vec![],
                    value: inner.scalar(BasicOp::BinOp(BinOp::SMax(IntType::I64), left, right)),
                }
            })
            .collect();
        Lambda {
            params,
            return_types: types,
            body: Body {
                dec: (),
                stms: inner.prefix,
                results,
            },
        }
    }
}
