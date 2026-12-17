//! Rebase physical layouts, including the context carried across loops and branches.
use super::super::{layout, walk::emit_prim};
use super::{binary, bodies, leaf, Builder, Expand, ExpansionError, Invalid, Offsets, ADD, I64, MUL};
use crate::gpumem::{
    ArrayIn, BasicOp, Body, Exp, Ext, ExtLmad, ExtSize, GpuMem, HostOp, IndexExp, Lambda, LetDecMem, Lmad,
    LmadDim, MemBound, MemInfo, MemOp, MemReturn, Param, Pat, PatElem, PrimExp, Space, StmAux, Stms,
    SubExp, SubExpRes, VName,
};

impl Expand<'_> {
    pub(super) fn rebase_lambda(
        &mut self,
        lambda: &mut Lambda<GpuMem>,
        offsets: &mut Offsets,
    ) -> Result<(), ExpansionError> {
        for p in &mut lambda.params {
            scale(&mut p.dec, offsets);
            self.scope.remember(p.name, &p.dec);
        }
        self.rebase(&mut lambda.body.stms, offsets)
    }

    pub(super) fn rebase(
        &mut self,
        stms: &mut Stms<GpuMem>,
        offsets: &mut Offsets,
    ) -> Result<(), ExpansionError> {
        let mut output = Vec::with_capacity(stms.len());
        for mut stm in stms.drain(..) {
            for p in &stm.pattern {
                if matches!(p.dec, MemInfo::MemMem(_)) {
                    self.scope.remember(p.name, &p.dec);
                }
            }
            let (pat, aux) = (&mut stm.pattern, &stm.aux);
            match &mut stm.exp {
                Exp::Op(op) => {
                    match &mut **op {
                        MemOp::Alloc { .. } if pat.iter().any(|p| offsets.contains_key(&p.name)) => {
                            continue
                        }
                        MemOp::Inner(HostOp::SegOp(seg)) => {
                            let (_, _, kernel, ops) = bodies(seg);
                            self.rebase(&mut kernel.stms, offsets)?;
                            for op in ops {
                                self.rebase_lambda(op, offsets)?;
                            }
                        }
                        MemOp::Inner(HostOp::GpuBody(_, body)) => self.rebase(&mut body.stms, offsets)?,
                        MemOp::Alloc { .. } | MemOp::Inner(HostOp::SizeOp(_)) => {}
                    }
                    for p in &mut *pat {
                        scale(&mut p.dec, offsets);
                    }
                }
                Exp::Loop { params, body, .. } => {
                    if params.len() != pat.len() {
                        return Err(Invalid("loop pattern arity"));
                    }
                    for (p, init) in &*params {
                        self.scope.remember(p.name, &p.dec);
                        if let SubExp::Var(v) = init {
                            if let Some(base) = offsets.get(v).cloned() {
                                offsets.insert(p.name, base);
                            }
                        }
                    }
                    let mut more = vec![];
                    let mut builder = Builder::new(self.fresh, aux);
                    for (p, init) in &mut *params {
                        let MemInfo::MemArray { memory, .. } = &mut p.dec else {
                            continue;
                        };
                        let space = self.scope.space(memory.block)?;
                        let SubExp::Var(v) = init else {
                            return Err(Invalid("constant loop array"));
                        };
                        let Some((_, _, source)) = self.scope.arrays.get(v) else {
                            return Err(Invalid("loop seed array"));
                        };
                        let args = builder.context(source);
                        let ps = builder.replace_layout(memory, space);
                        if ps.len() != args.len() {
                            return Err(Invalid("loop seed rank"));
                        }
                        more.extend(ps.into_iter().zip(args).map(|(p, arg)| {
                            (
                                Param {
                                    attrs: Default::default(),
                                    name: p.name,
                                    dec: p.dec,
                                },
                                arg,
                            )
                        }));
                    }
                    output.append(&mut builder.prefix);
                    params.extend(more);
                    for (p, _) in &*params {
                        self.scope.remember(p.name, &p.dec);
                    }
                    self.return_context(body, pat, aux, offsets)?;
                    let mut extra = vec![];
                    let mut builder = Builder::new(self.fresh, aux);
                    for p in &mut *pat {
                        if let MemInfo::MemArray { memory, .. } = &mut p.dec {
                            let space = self.scope.space(memory.block)?;
                            extra.extend(builder.replace_layout(memory, space));
                        }
                    }
                    pat.extend(extra);
                }
                Exp::Match {
                    cases, default, dec, ..
                } => {
                    if dec.returns.len() != pat.len() {
                        return Err(Invalid("branch pattern arity"));
                    }
                    for case in cases {
                        self.return_context(&mut case.body, pat, aux, offsets)?;
                    }
                    self.return_context(default, pat, aux, offsets)?;
                    let mut builder = Builder::new(self.fresh, aux);
                    let mut extra = vec![];
                    let mut types = vec![];
                    let arity = pat.len();
                    for (p, ret) in pat.iter_mut().zip(&mut dec.returns) {
                        let MemInfo::MemArray { memory, .. } = &mut p.dec else {
                            continue;
                        };
                        let MemInfo::MemArray {
                            memory: ret_mem,
                            shape,
                            ..
                        } = ret
                        else {
                            return Err(Invalid("branch return type"));
                        };
                        let space = match ret_mem {
                            MemReturn::ReturnsInBlock(block, _) => self.scope.space(*block)?,
                            MemReturn::ReturnsNewBlock(space, ..) => space.clone(),
                        };
                        let start = arity + extra.len();
                        *ret_mem = MemReturn::ReturnsNewBlock(
                            space.clone(),
                            start,
                            existentials(shape, start + 1),
                        );
                        extra.extend(builder.replace_layout(memory, space.clone()));
                        types.push(MemInfo::MemMem(space));
                        types.extend(shape.iter().map(|_| MemInfo::MemPrim(I64)));
                        types.push(MemInfo::MemPrim(I64));
                    }
                    pat.extend(extra);
                    dec.returns.extend(types);
                }
                Exp::WithAcc(inputs, lambda) => {
                    self.rebase_lambda(lambda, offsets)?;
                    let mut arrays = inputs.iter().flat_map(|inp| &inp.arrays);
                    for p in &mut *pat {
                        if let (Some(src), MemInfo::MemArray { memory, .. }) = (arrays.next(), &mut p.dec) {
                            if let Some((_, _, binding)) = self.scope.arrays.get(src) {
                                *memory = binding.clone();
                                continue;
                            }
                        }
                        scale(&mut p.dec, offsets);
                    }
                    for inp in inputs {
                        if let Some((op, _)) = &mut inp.combine {
                            self.rebase_lambda(op, offsets)?;
                        }
                    }
                }
                Exp::BasicOp(op) => {
                    if let ([p], BasicOp::SubExp(SubExp::Var(v))) = (&pat[..], &*op) {
                        if let Some(base) = offsets.get(v).cloned() {
                            offsets.insert(p.name, base);
                        }
                    }
                    for p in &mut *pat {
                        let MemInfo::MemArray { memory, .. } = &mut p.dec else {
                            continue;
                        };
                        if let Some(new) = self.view(op)? {
                            *memory = new;
                        } else {
                            scale(&mut p.dec, offsets);
                        }
                    }
                }
                Exp::Apply { returns, .. } => {
                    let vars: Vec<_> = pat.iter().map(|p| p.name).collect();
                    for (p, (ret, _)) in pat.iter_mut().zip(returns) {
                        if let (
                            MemInfo::MemArray { memory, .. },
                            MemInfo::MemArray { memory: ret_mem, .. },
                        ) = (&mut p.dec, ret)
                        {
                            let (block, lmad) = match ret_mem {
                                MemReturn::ReturnsInBlock(v, layout) => (*v, layout),
                                MemReturn::ReturnsNewBlock(_, i, layout) => {
                                    (*vars.get(*i).ok_or(Invalid("call block result"))?, layout)
                                }
                            };
                            *memory = ArrayIn {
                                block,
                                lmad: instantiate(lmad, &vars)?,
                            };
                        }
                    }
                }
            }
            for p in &*pat {
                self.scope.remember(p.name, &p.dec);
            }
            output.push(stm);
        }
        *stms = output;
        Ok(())
    }

    fn return_context(
        &mut self,
        body: &mut Body<GpuMem>,
        pat: &Pat<LetDecMem>,
        aux: &StmAux<()>,
        offsets: &mut Offsets,
    ) -> Result<(), ExpansionError> {
        self.rebase(&mut body.stms, offsets)?;
        if pat.len() != body.results.len() {
            return Err(Invalid("body result arity"));
        }
        let mut builder = Builder::new(self.fresh, aux);
        let mut extra = vec![];
        for (p, res) in pat.iter().zip(&body.results) {
            let MemInfo::MemArray { shape, .. } = &p.dec else {
                continue;
            };
            let SubExp::Var(v) = res.value else {
                return Err(Invalid("constant array result"));
            };
            let Some((_, _, memory)) = self.scope.arrays.get(&v) else {
                return Err(Invalid("array result binding"));
            };
            if memory.lmad.dims.len() != shape.len() {
                return Err(Invalid("array result rank"));
            }
            extra.extend(builder.context(memory).into_iter().map(|value| SubExpRes {
                certs: res.certs.clone(),
                value,
            }));
        }
        body.stms.append(&mut builder.prefix);
        body.results.extend(extra);
        Ok(())
    }

    /// View-producing operations must derive their descriptor from the new
    /// source layout. A block alone cannot identify a layout after a branch.
    fn view(&self, op: &BasicOp) -> Result<Option<ArrayIn>, ExpansionError> {
        let Some(src) = layout::alias(op) else {
            return Ok(None);
        };
        let Some((_, _, original)) = self.scope.arrays.get(&src) else {
            return Err(Invalid("view source"));
        };
        let lmad = layout::forward(op, &original.lmad).ok_or(Invalid("unrepresentable view"))?;
        Ok(Some(ArrayIn {
            block: original.block,
            lmad,
        }))
    }
}

fn scale<U>(dec: &mut MemBound<U>, offsets: &Offsets) {
    let MemInfo::MemArray { memory, .. } = dec else {
        return;
    };
    let Some((id, users)) = offsets.get(&memory.block) else {
        return;
    };
    let layout = &mut memory.lmad;
    layout.offset.0 = binary(
        ADD,
        id.clone(),
        binary(MUL, users.clone(), layout.offset.0.clone()),
    );
    for d in &mut layout.dims {
        d.stride.0 = binary(MUL, users.clone(), d.stride.0.clone());
    }
}

pub(super) fn existentials(shape: &[ExtSize], offset: usize) -> ExtLmad {
    let ext = |i| IndexExp(PrimExp::Leaf(Ext::Ext(i), I64));
    Lmad {
        offset: ext(offset),
        dims: shape
            .iter()
            .enumerate()
            .map(|(i, s)| LmadDim {
                stride: ext(offset + 1 + i),
                shape: IndexExp(match s {
                    Ext::Free(SubExp::Constant(k)) => PrimExp::Value(*k),
                    Ext::Free(SubExp::Var(v)) => PrimExp::Leaf(Ext::Free(*v), I64),
                    Ext::Ext(i) => PrimExp::Leaf(Ext::Ext(*i), I64),
                }),
            })
            .collect(),
    }
}

fn instantiate(lmad: &ExtLmad, vars: &[VName]) -> Result<Lmad, ExpansionError> {
    layout::try_translate(lmad, |v, ty| {
        let name = match v {
            Ext::Free(name) => name,
            Ext::Ext(i) => {
                let Some(&name) = vars.get(i) else {
                    return Err(Invalid("layout reference"));
                };
                name
            }
        };
        Ok(PrimExp::Leaf(name, ty))
    })
}

impl Builder<'_> {
    fn replace_layout<U>(&mut self, memory: &mut ArrayIn, space: Space) -> Pat<MemBound<U>> {
        memory.block = self.fresh.name();
        let mut context = vec![PatElem {
            name: memory.block,
            dec: MemInfo::MemMem(space),
        }];
        for x in std::iter::once(&mut memory.lmad.offset)
            .chain(memory.lmad.dims.iter_mut().map(|d| &mut d.stride))
        {
            let name = self.fresh.name();
            context.push(PatElem {
                name,
                dec: MemInfo::MemPrim(I64),
            });
            x.0 = leaf(name);
        }
        context
    }

    fn context(&mut self, memory: &ArrayIn) -> Vec<SubExp> {
        let mut args = vec![SubExp::Var(memory.block)];
        for x in std::iter::once(&memory.lmad.offset).chain(memory.lmad.dims.iter().map(|d| &d.stride)) {
            let aux = self.aux();
            args.push(emit_prim(&x.0, &mut self.prefix, self.fresh, &aux).0);
        }
        args
    }
}
