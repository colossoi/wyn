//! Preserve the nesting of selected host control in ordered dispatch records.
use super::{invalid, launch, Host, Result};
use crate::gpumem::{ArrayIn, Attr, Body, Exp, GpuMem, LoopForm, MemInfo, Statement, SubExp, VName};
use crate::host::{
    BufferLen, BufferSource, DispatchBranch, DispatchLoop, DispatchLoopControl, LoopCarry, ScalarExpr,
    ScalarType,
};
use crate::interface::lowering::AUTO_STORAGE_SET;
use crate::interface::publish::{StorageBindingDecl, StorageHost};
use crate::interface::StorageRole;
use crate::op::primitive::PrimValue;
use crate::ssa::layout::storage_value_type;
use crate::types::{self, Type};
use crate::BindingRef;

type Stm = Statement<GpuMem>;

pub(super) fn control(s: &Stm) -> bool {
    match &s.exp {
        Exp::Loop { .. } => s.aux.attrs.contains(&Attr::Name("host_loop".into())),
        Exp::Match { cases, default, .. } => cases
            .iter()
            .map(|c| &c.body)
            .chain([default])
            .any(|body| body.stms.iter().any(|x| launch(x).is_some() || control(x))),
        _ => false,
    }
}
pub(super) fn collect<'a>(body: &'a Body<GpuMem>, out: &mut Vec<&'a Stm>) {
    for s in &body.stms {
        out.push(s);
        if !control(s) {
            continue;
        }
        match &s.exp {
            Exp::Loop { body, .. } => collect(body, out),
            Exp::Match { cases, default, .. } => {
                for c in cases {
                    collect(&c.body, out);
                }
                collect(default, out);
            }
            _ => {}
        }
    }
}

#[derive(Clone)]
pub(super) struct Input {
    pub name: VName,
    pub memory: Option<ArrayIn>,
    pub binding: BindingRef,
    pub ty: Type,
}
#[derive(Clone, Default)]
pub(super) struct Scope<'a> {
    pub prefix: Vec<&'a Stm>,
    pub inputs: Vec<Input>,
}
pub(super) struct Phase<'a> {
    pub scope: Scope<'a>,
    pub dispatch: Option<&'a Stm>,
    pub stores: Vec<(SubExp, BindingRef, Type)>,
}
#[derive(Default)]
pub(super) struct Schedule<'a> {
    pub phases: Vec<Phase<'a>>,
    pub loops: Vec<DispatchLoop>,
    pub branches: Vec<DispatchBranch>,
}

fn key(s: &Stm, index: usize) -> Result<VName> {
    let Some(p) = s.pattern.get(index) else {
        return Err(invalid("control result arity"));
    };
    Ok(match &p.dec {
        MemInfo::MemArray { memory, .. } => memory.block,
        _ => p.name,
    })
}

impl Host<'_> {
    pub(super) fn word(&mut self, next: &mut u32, ty: &Type) -> Result<BindingRef> {
        let binding = BindingRef::new(AUTO_STORAGE_SET, *next);
        let Some(new) = next.checked_add(1) else {
            return Err(invalid("loop scalar binding"));
        };
        *next = new;
        self.scratch.push(StorageBindingDecl {
            binding,
            role: StorageRole::Intermediate,
            elem_ty: storage_value_type(ty),
            host: StorageHost {
                logical_resource: format!("{}_loop_{}", self.f.name, binding.binding),
                length: BufferLen::Fixed { bytes: 4 },
                initial_contents: Default::default(),
            },
        });
        Ok(binding)
    }
    fn condition(&self, x: SubExp) -> Result<ScalarExpr> {
        if let SubExp::Constant(PrimValue::Bool(v)) = x {
            return Ok(ScalarExpr::Bool(v));
        }
        match self.scalar(x)? {
            ScalarExpr::Read { source, offset, .. } => Ok(ScalarExpr::Read {
                source,
                offset,
                ty: ScalarType::Bool,
            }),
            ScalarExpr::Parameter { source, offset, .. } => Ok(ScalarExpr::Parameter {
                source,
                offset,
                ty: ScalarType::Bool,
            }),
            condition => Ok(condition),
        }
    }
}
impl<'a> Schedule<'a> {
    fn phase(&mut self, scope: &Scope<'a>, dispatch: Option<&'a Stm>) -> usize {
        let i = self.phases.len();
        self.phases.push(Phase {
            scope: scope.clone(),
            dispatch,
            stores: vec![],
        });
        i
    }
    pub(super) fn body(
        &mut self,
        host: &mut Host<'a>,
        next: &mut u32,
        body: &'a Body<GpuMem>,
        mut scope: Scope<'a>,
    ) -> Result<()> {
        let start = self.phases.len();
        for s in &body.stms {
            if launch(s).is_some() {
                self.phase(&scope, Some(s));
            }
            if control(s) {
                match &s.exp {
                    Exp::Loop { params, form, body } => {
                        if params.len() != body.results.len() || s.pattern.len() != params.len() {
                            return Err(invalid("loop arity"));
                        }
                        let setup = self.phase(&scope, None);
                        let mut inner = scope.clone();
                        let mut carried = vec![];
                        let mut updates = vec![];
                        for (slot, ((p, init), back)) in params.iter().zip(&body.results).enumerate() {
                            if let MemInfo::MemMem(_) = p.dec {
                                let SubExp::Var(source) = init else {
                                    return Err(invalid("loop block seed"));
                                };
                                let binding = *host
                                    .buffers
                                    .get(source)
                                    .ok_or_else(|| invalid("unbound loop seed"))?;
                                host.buffers.insert(p.name, binding);
                                continue;
                            }
                            let out = key(s, slot)?;
                            let Some(&current) = host.buffers.get(&out) else {
                                return Err(invalid(format!("loop result {out:?}")));
                            };
                            let (memory, ty, initial, step) = match &p.dec {
                                MemInfo::MemArray { memory, .. } => {
                                    let Some(&initial) = host.buffers.get(&memory.block) else {
                                        return Err(invalid("loop array seed"));
                                    };
                                    let (Some(result), _) = host.result(back.value)? else {
                                        return Err(invalid("loop backedge"));
                                    };
                                    let Some(&step) = host.buffers.get(&result) else {
                                        return Err(invalid(format!("loop array backedge {result:?}")));
                                    };
                                    let Some(t) = host.cx.module.types.get(&p.name) else {
                                        return Err(invalid("loop array type"));
                                    };
                                    (
                                        Some(memory.clone()),
                                        types::rectangular_axes(t).1.clone(),
                                        initial,
                                        step,
                                    )
                                }
                                MemInfo::MemPrim(_) => {
                                    let ty = host.cx.ty(p.name, &p.dec)?;
                                    let initial = host.word(next, &ty)?;
                                    let step = host.word(next, &ty)?;
                                    self.phases[setup].stores.push((*init, initial, ty.clone()));
                                    updates.push((back.value, step, ty.clone()));
                                    (None, ty, initial, step)
                                }
                                _ => return Err(invalid("loop storage parameter")),
                            };
                            if let Some(array) = &memory {
                                host.buffers.insert(array.block, current);
                            }
                            host.buffers.insert(p.name, current);
                            inner.inputs.push(Input {
                                name: p.name,
                                binding: current,
                                memory,
                                ty,
                            });
                            carried.push(LoopCarry {
                                binding: current.into(),
                                initial: BufferSource::Binding(initial.into()),
                                next: BufferSource::Binding(step.into()),
                            });
                        }
                        let control = match form {
                            LoopForm::For { index, bound, .. } => {
                                let binding = host.word(next, &types::i32())?;
                                host.buffers.insert(*index, binding);
                                inner.inputs.push(Input {
                                    name: *index,
                                    memory: None,
                                    binding,
                                    ty: types::i32(),
                                });
                                DispatchLoopControl::Counted {
                                    count: host.scalar(*bound)?,
                                    index: binding.into(),
                                }
                            }
                            LoopForm::While(n) => DispatchLoopControl::While {
                                condition: host.condition(SubExp::Var(*n))?,
                                maximum: None,
                                initial_condition: None,
                            },
                        };
                        self.body(host, next, body, inner)?;
                        let Some(last) = self.phases.last_mut() else {
                            return Err(invalid("empty loop"));
                        };
                        last.stores.extend(updates);
                        let completion = self.phase(&scope, None);
                        self.loops.push(DispatchLoop {
                            pipeline: 0,
                            setup,
                            body: (setup + 1..completion).collect(),
                            test: vec![],
                            completion,
                            control,
                            carried,
                            scalar_state: None,
                        });
                    }
                    Exp::Match {
                        scrutinees,
                        cases,
                        default,
                        ..
                    } => {
                        let ([test], [case]) = (scrutinees.as_slice(), cases.as_slice()) else {
                            return Err(invalid("host branch arity"));
                        };
                        let (yes, no) = match case.pattern.as_slice() {
                            [Some(PrimValue::Bool(true))] => (&case.body, default),
                            [Some(PrimValue::Bool(false))] => (default, &case.body),
                            _ => return Err(invalid("host branch pattern")),
                        };
                        let mut incoming = vec![];
                        let mut ranges = vec![];
                        for arm in [yes, no] {
                            let first = self.phases.len();
                            self.body(host, next, arm, scope.clone())?;
                            ranges.push(first..self.phases.len());
                            let mut bindings = vec![];
                            for (slot, r) in arm.results.iter().enumerate() {
                                if matches!(s.pattern.get(slot).map(|p| &p.dec), Some(MemInfo::MemMem(_))) {
                                    continue;
                                }
                                let source = match r.value {
                                    SubExp::Var(_) => host
                                        .result(r.value)?
                                        .0
                                        .and_then(|key| host.buffers.get(&key).copied()),
                                    _ => None,
                                };
                                let binding = if let Some(binding) = source {
                                    binding
                                } else {
                                    let Some(p) = s.pattern.get(slot) else {
                                        return Err(invalid("branch result arity"));
                                    };
                                    let ty = host.cx.ty(p.name, &p.dec)?;
                                    let binding = host.word(next, &ty)?;
                                    let Some(last) = self.phases.last_mut() else {
                                        return Err(invalid("branch phase"));
                                    };
                                    last.stores.push((r.value, binding, ty));
                                    binding
                                };
                                bindings.push(binding);
                            }
                            incoming.push(bindings);
                        }
                        let mut outputs = vec![];
                        for (i, slot) in s
                            .pattern
                            .iter()
                            .enumerate()
                            .filter_map(|(i, p)| (!matches!(p.dec, MemInfo::MemMem(_))).then_some(i))
                            .enumerate()
                        {
                            let Some(&out) = host.buffers.get(&key(s, slot)?) else {
                                return Err(invalid("branch output binding"));
                            };
                            let (Some(&left), Some(&right)) = (incoming[0].get(i), incoming[1].get(i))
                            else {
                                return Err(invalid("branch arm arity"));
                            };
                            if left != out || right != out {
                                outputs.push([out.into(), left.into(), right.into()]);
                            }
                        }
                        self.branches.push(DispatchBranch {
                            pipeline: 0,
                            yes: ranges[0].clone(),
                            no: ranges[1].clone(),
                            condition: host.condition(*test)?,
                            outputs,
                        });
                    }
                    _ => return Err(invalid("expected host control")),
                }
            }
            scope.prefix.push(s);
        }
        // A host expression consuming this dispatch must observe its completed
        // writes, including when the expression supplies an entry result.
        let depends_on_last = self.phases.last().and_then(|p| p.dispatch).is_some_and(|kernel| {
            scope.prefix.iter().rev().take_while(|s| !std::ptr::eq(**s, kernel)).any(|s| {
                let reads = s.free_names();
                kernel.pattern.iter().any(|p| reads.contains(&p.name))
            })
        });
        if start == self.phases.len() || depends_on_last {
            self.phase(&scope, None);
        }
        if let Some(last) = self.phases.last_mut() {
            if last.scope.inputs.len() == scope.inputs.len()
                && last.dispatch.is_none_or(|d| scope.prefix.iter().any(|s| std::ptr::eq(*s, d)))
            {
                last.scope = scope;
            }
        }
        Ok(())
    }
}
