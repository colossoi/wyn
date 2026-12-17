//! Whole-program explicit allocations. GPU names are globally unique, so
//! nested bodies share the name supply and the table of already bound arrays.
use super::{allocations::Builder as _, *};
use crate::gpu::builder::{Builder, NameInfo, VNameSource};
use crate::op::primitive::{IntType, IntValue, PrimType, PrimValue};
use passes::layout;
const SIZE_TYPE: PrimType = PrimType::Int(IntType::I64);
use crate::LookupMap;
type Result<T> = std::result::Result<T, PlanError>;

/// Assign storage to a scheduled GPU module. All residual combinators must
/// already have been lowered to segmented operations or sequential code.
pub fn explicit_allocations(module: crate::gpu::Module<Gpu>) -> Result<Module> {
    let crate::gpu::Module {
        program,
        entries,
        metadata,
        first_scratch_binding,
        mut types,
        intrinsics,
        names,
    } = module;
    let mut a = Allocator::new(names, &mut types);
    let constants = a.statements(program.constants)?;
    let mut functions = vec![];
    for f in program.functions {
        let interface = entries.get(&f.name);
        functions.push(a.function(f, interface)?);
    }
    let names = a.names;
    let allocated = crate::gpu::Module {
        program: Program {
            opaque_types: program.opaque_types,
            constants,
            functions,
        },
        entries,
        metadata,
        first_scratch_binding,
        types,
        intrinsics,
        names,
    };
    allocated.validate()?;
    Ok(allocated)
}

/// Futhark.Pass.ExplicitAllocations.GPU allocAtLevel and its expression hints.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Context {
    Host,
    Block,
    Thread,
}

impl Context {
    fn space(self) -> Space {
        Space::Named(if self == Self::Block { "shared" } else { "device" }.into())
    }
}

struct Allocator<'a> {
    context: Context,
    level: Option<SegLevel>,
    constants: std::collections::HashSet<VName>,
    names: VNameSource,
    types: &'a mut LookupMap<VName, crate::types::Type>,
    builder: Builder<GpuMem>,
    aux: StmAux<()>,
}

impl allocations::Builder for Allocator<'_> {
    fn fresh(&mut self) -> VName {
        self.names.fresh()
    }
    fn statement(&mut self, pattern: Pat<LetDecMem>, exp: Exp<GpuMem>) {
        self.builder.push(Statement {
            pattern,
            exp,
            aux: self.aux.clone(),
        });
    }
}

fn block(name: VName, space: Space) -> PatElem<LetDecMem> {
    PatElem {
        name,
        dec: MemInfo::MemMem(space),
    }
}
fn res(name: VName) -> SubExpRes {
    SubExpRes {
        value: SubExp::Var(name),
        certs: vec![],
    }
}
fn alias(i: usize) -> RetAls {
    RetAls {
        param_aliases: vec![],
        other_aliases: vec![i],
    }
}

impl<'a> Allocator<'a> {
    fn new(names: VNameSource, types: &'a mut LookupMap<VName, crate::types::Type>) -> Self {
        Self {
            names,
            types,
            context: Context::Host,
            level: None,
            constants: Default::default(),
            builder: Builder::default(),
            aux: StmAux {
                dec: (),
                certs: vec![],
                attrs: Default::default(),
                provenance: Provenance {
                    callers: vec![],
                    location: crate::ast::Span::generated(),
                },
            },
        }
    }
    fn binding<U>(&mut self, ty: TypeBase<Shape, U>, location: Option<ArrayIn>) -> Result<MemBound<U>> {
        Ok(match ty {
            TypeBase::Prim(p) => MemInfo::MemPrim(p),
            TypeBase::Acc(token, index_space, elements, uniqueness) => MemInfo::MemAcc {
                token,
                index_space,
                elements,
                uniqueness,
            },
            TypeBase::Mem(_) => return Err(PlanError::Unsupported("explicit block in GPU")),
            TypeBase::Array(element, shape, uniqueness) => {
                let memory = match location {
                    Some(m) => m,
                    None => {
                        let space = if self.context == Context::Thread {
                            allocations::thread_space(element, &shape, &self.constants)
                        } else {
                            self.context.space()
                        };
                        self.allocate(element, &shape, space)?
                    }
                };
                MemInfo::MemArray {
                    element,
                    shape,
                    uniqueness,
                    memory,
                }
            }
        })
    }

    fn array(&self, x: SubExp) -> Result<(PrimType, &Shape, &ArrayIn)> {
        if let SubExp::Var(v) = x {
            match self.builder.scope.get(&v) {
                Some(NameInfo::LetName(MemInfo::MemArray {
                    element,
                    shape,
                    memory,
                    ..
                }))
                | Some(NameInfo::LParamName(MemInfo::MemArray {
                    element,
                    shape,
                    memory,
                    ..
                }))
                | Some(NameInfo::FParamName(MemInfo::MemArray {
                    element,
                    shape,
                    memory,
                    ..
                })) => return Ok((*element, shape, memory)),
                _ => (),
            }
        }
        Err(PlanError::Unsupported("expected bound GPU array"))
    }

    fn space_of(&self, block: VName) -> Result<Space> {
        match self.builder.scope.get(&block) {
            Some(NameInfo::LetName(MemInfo::MemMem(s)))
            | Some(NameInfo::FParamName(MemInfo::MemMem(s)))
            | Some(NameInfo::LParamName(MemInfo::MemMem(s))) => Ok(s.clone()),
            _ => Err(PlanError::Unsupported("unknown GPU memory space")),
        }
    }

    fn dense(&mut self, x: &mut SubExp, copy: bool, required: Option<Space>) -> Result<ArrayIn> {
        let shape = self.array(*x)?.1;
        self.ensure_array(x, copy, required, Some(&Lmad::dense(shape)))
    }

    /// Preserve views whenever the caller accepts the source layout. When
    /// normalisation is necessary allocate a block in the requested space.
    fn ensure_array(
        &mut self,
        x: &mut SubExp,
        copy: bool,
        required: Option<Space>,
        layout: Option<&Lmad>,
    ) -> Result<ArrayIn> {
        let (element, shape, src) = self.array(*x)?;
        let space = self.space_of(src.block)?;
        if !copy && required.as_ref().is_none_or(|s| *s == space) && layout.is_none_or(|l| *l == src.lmad) {
            return Ok(src.clone());
        }
        let shape = shape.clone();
        let space = required.unwrap_or_else(|| self.context.space());
        let extent = match &space {
            Space::Scalar(dims, _) => dims,
            _ => &shape,
        };
        let mut memory = self.allocate(element, extent, space.clone())?;
        if let Some(l) = layout {
            memory.lmad = l.clone();
        }
        let SubExp::Var(old) = *x else { unreachable!() };
        let name = self.fresh();
        if let Some(t) = self.types.get(&old).cloned() {
            self.types.insert(name, t);
        }
        let op = BasicOp::Manifest(old, (0..shape.len()).collect());
        let dec = self.binding(Type::Array(element, shape, NoUniqueness), Some(memory.clone()))?;
        self.statement(vec![PatElem { name, dec }], Exp::BasicOp(op));
        *x = SubExp::Var(name);
        Ok(memory)
    }

    fn emit_index(&mut self, e: &IndexExp<VName>) -> SubExp {
        passes::emit_prim_with(
            &e.0,
            &mut self.builder.stms,
            &mut || self.names.fresh(),
            &self.aux,
        )
        .0
    }

    fn statements(&mut self, stms: Stms<Gpu>) -> Result<Stms<GpuMem>> {
        let outer = std::mem::take(&mut self.builder.stms);
        let saved = self.aux.clone();
        for Statement { pattern, aux, exp } in stms {
            self.aux.provenance = aux.provenance.clone();
            let mut prefix = vec![];
            let mut locations = vec![None; pattern.len()];
            let exp = match exp {
                Exp::BasicOp(mut op) => {
                    if matches!(pattern.first().map(|p| &p.dec), Some(Type::Array(..))) {
                        if let (Context::Host, BasicOp::Manifest(v, perm)) = (self.context, &op) {
                            let (element, shape, _) = self.array(SubExp::Var(*v))?;
                            let shape = shape.clone();
                            locations[0] = Some(self.permuted(element, &shape, perm)?);
                        } else if let Some(src) = passes::alias_source(&op) {
                            let mut view = self.array(SubExp::Var(src))?.2.view(&op);
                            if view.is_none() {
                                let mut x = SubExp::Var(src);
                                let dense = self.dense(&mut x, false, None)?;
                                let (BasicOp::Reshape(v, _), SubExp::Var(n)) = (&mut op, x) else {
                                    return Err(PlanError::Unsupported("GPU view"));
                                };
                                *v = n;
                                view = dense.view(&op);
                            }
                            locations[0] = Some(view.ok_or(PlanError::Unsupported("GPU reshape"))?);
                        }
                    }
                    Exp::BasicOp(op)
                }
                Exp::Apply {
                    function,
                    args,
                    returns,
                    safety,
                } => {
                    let returns = returns
                        .into_iter()
                        .map(|(t, a)| match t {
                            DeclExtType::Prim(p) => Ok((MemInfo::MemPrim(p), a)),
                            _ => Err(PlanError::Unsupported("non-scalar intrinsic result")),
                        })
                        .collect::<Result<_>>()?;
                    Exp::Apply {
                        function,
                        args,
                        returns,
                        safety,
                    }
                }
                Exp::Op(op) => {
                    let inner = match *op {
                        HostOp::OtherOp(_) => {
                            return Err(PlanError::Unsupported(
                                "residual SOAC before explicit allocations",
                            ))
                        }
                        HostOp::SizeOp(s) => {
                            if matches!(s, SizeOp::GetSize(..) | SizeOp::GetSizeMax(..)) {
                                self.constants.extend(pattern.iter().map(|p| p.name));
                            }
                            HostOp::SizeOp(s)
                        }
                        HostOp::GpuBody(ts, b) => {
                            let body = self.body(b)?;
                            for (location, r) in locations.iter_mut().zip(&body.results) {
                                if let Ok((_, _, a)) = self.array(r.value) {
                                    *location = Some(a.clone());
                                }
                            }
                            HostOp::GpuBody(ts, body)
                        }
                        HostOp::SegOp(s) => {
                            if let SegOp::SegHist(_, _, _, _, ops) = &s {
                                for (loc, v) in
                                    locations.iter_mut().zip(ops.iter().flat_map(|o| &o.destinations))
                                {
                                    *loc = Some(self.array(SubExp::Var(*v))?.2.clone());
                                }
                            }
                            let seg = self.segment(s)?;
                            self.result_hints(&seg, &mut locations)?;
                            HostOp::SegOp(seg)
                        }
                    };
                    Exp::Op(Box::new(MemOp::Inner(inner)))
                }

                Exp::Loop { params, form, body } => {
                    self.loop_body(params, form, body, &pattern, &mut prefix, &mut locations)?
                }
                Exp::Match {
                    scrutinees,
                    cases,
                    default,
                    dec,
                } => {
                    let (cases, default, dec) =
                        self.branches(cases, default, dec, &pattern, &mut prefix, &mut locations)?;
                    Exp::Match {
                        scrutinees,
                        cases,
                        default,
                        dec,
                    }
                }
                Exp::WithAcc(inputs, lambda) => {
                    let mut acc = vec![];
                    for input in inputs {
                        let combine = match input.combine {
                            Some((l, n)) => Some((self.lambda(l)?, n)),
                            None => None,
                        };
                        acc.push(WithAccInput {
                            index_space: input.index_space,
                            arrays: input.arrays,
                            combine,
                        });
                    }
                    Exp::WithAcc(acc, self.lambda(lambda)?)
                }
            };
            for (p, loc) in pattern.into_iter().zip(locations) {
                prefix.push(PatElem {
                    name: p.name,
                    dec: self.binding(p.dec, loc)?,
                });
            }
            self.builder.push(Statement {
                pattern: prefix,
                aux,
                exp,
            });
        }
        self.aux = saved;
        Ok(std::mem::replace(&mut self.builder.stms, outer))
    }

    fn loop_body(
        &mut self,
        params: Vec<(FParam<Gpu>, SubExp)>,
        form: LoopForm,
        body: Body<Gpu>,
        pattern: &[PatElem<Type>],
        prefix: &mut Pat<LetDecMem>,
        locations: &mut [Option<ArrayIn>],
    ) -> Result<Exp<GpuMem>> {
        if params.len() != pattern.len() || body.results.len() != params.len() {
            return Err(PlanError::Unsupported("GPU loop arity"));
        }
        let param_names: std::collections::HashSet<_> = params.iter().map(|(p, _)| p.name).collect();
        let mut blocks = vec![];
        let mut context = vec![];
        let mut args = vec![];
        let mut carried = vec![];
        for (i, (p, mut seed)) in params.into_iter().enumerate() {
            let loc = if let DeclType::Array(_, dims, _) = &p.dec {
                let Type::Array(_, out, _) = &pattern[i].dec else {
                    return Err(PlanError::Unsupported("array loop result"));
                };
                let mut source = self.array(seed)?.2.clone();
                let mut space = self.space_of(source.block)?;
                if matches!(space, Space::Scalar(..))
                    && dims.iter().any(|d| matches!(d,SubExp::Var(v) if param_names.contains(v)))
                {
                    space = self.context.space();
                    source = self.dense(&mut seed, false, Some(space.clone()))?;
                }
                // Even a unique array can change its backing block. All
                // memory parameters precede scalar layout parameters.
                let param = self.fresh();
                let output = self.fresh();
                blocks.push((
                    Param {
                        name: param,
                        attrs: Default::default(),
                        dec: MemInfo::MemMem(space.clone()),
                    },
                    SubExp::Var(source.block),
                ));
                prefix.push(block(output, space.clone()));
                let mut input = ArrayIn::dense(param, dims);
                let mut result = ArrayIn::dense(output, out);
                let fixed = if matches!(space, Space::Scalar(..)) {
                    input.lmad = source.lmad.clone();
                    result.lmad = source.lmad.clone();
                    Some(source.lmad)
                } else {
                    if dims.len() != out.len() || dims.len() != source.lmad.dims.len() {
                        return Err(PlanError::Unsupported("loop parameter rank"));
                    }
                    for ((x, y), initial) in
                        input.lmad.context_mut().zip(result.lmad.context_mut()).zip(source.lmad.context())
                    {
                        let name = self.fresh();
                        let dest = self.fresh();
                        context.push((
                            (
                                Param {
                                    name,
                                    attrs: Default::default(),
                                    dec: MemInfo::MemPrim(SIZE_TYPE),
                                },
                                self.emit_index(initial),
                            ),
                            PatElem {
                                name: dest,
                                dec: MemInfo::MemPrim(SIZE_TYPE),
                            },
                        ));
                        *x = layout::index(SubExp::Var(name));
                        *y = layout::index(SubExp::Var(dest));
                    }
                    None
                };
                locations[i] = Some(result);
                carried.push((i, space, fixed));
                Some(input)
            } else {
                None
            };
            args.push((
                Param {
                    name: p.name,
                    attrs: p.attrs,
                    dec: self.binding(p.dec, loc)?,
                },
                seed,
            ));
        }
        for (arg, dest) in context {
            blocks.push(arg);
            prefix.push(dest);
        }
        blocks.extend(args);
        for (p, _) in &blocks {
            self.builder.bind_param(p);
        }
        let mut body = self.body(body)?;
        let mut mems = vec![];
        let mut layouts = vec![];
        std::mem::swap(&mut self.builder.stms, &mut body.stms);
        for (i, space, fixed) in carried {
            let r = &mut body.results[i];
            let a = self.ensure_array(&mut r.value, false, Some(space), fixed.as_ref())?;
            mems.push(res(a.block));
            if fixed.is_none() {
                for x in a.lmad.context() {
                    layouts.push(SubExpRes {
                        value: self.emit_index(x),
                        certs: r.certs.clone(),
                    });
                }
            }
        }
        std::mem::swap(&mut self.builder.stms, &mut body.stms);
        body.results.splice(..0, mems.into_iter().chain(layouts));
        Ok(Exp::Loop {
            params: blocks,
            form,
            body,
        })
    }
    fn branches(
        &mut self,
        cases: Vec<Case<Body<Gpu>>>,
        default: Body<Gpu>,
        dec: MatchDec<ExtType>,
        pattern: &[PatElem<Type>],
        prefix: &mut Pat<LetDecMem>,
        locations: &mut [Option<ArrayIn>],
    ) -> Result<(Vec<Case<Body<GpuMem>>>, Body<GpuMem>, MatchDec<BranchTypeMem>)> {
        if pattern.len() != dec.returns.len()
            || default.results.len() != pattern.len()
            || cases.iter().any(|c| c.body.results.len() != pattern.len())
        {
            return Err(PlanError::Unsupported("GPU match arity"));
        }
        let mut arms = cases
            .into_iter()
            .map(|c| {
                Ok(Case {
                    pattern: c.pattern,
                    body: self.body(c.body)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut default = self.body(default)?;
        let mut bodies: Vec<_> =
            std::iter::once(&mut default).chain(arms.iter_mut().map(|c| &mut c.body)).collect();
        let mut contexts = vec![vec![]; bodies.len()];
        let mut slots = vec![None; pattern.len()];
        for (i, p) in pattern.iter().enumerate() {
            let Type::Array(_, shape, _) = &p.dec else {
                continue;
            };
            let mut target = self.space_of(self.array(bodies[0].results[i].value)?.2.block)?;
            // Prefer the default arm's space (combMemReqs). A private
            // allocation cannot be used for a different logical extent.
            if let Space::Scalar(extents, element) = &target {
                for b in &bodies {
                    let (e, dims, mem) = self.array(b.results[i].value)?;
                    if self.space_of(mem.block)? != target && (dims != extents || e != *element) {
                        target = self.context.space();
                        break;
                    }
                }
            }
            let mut arrays = vec![];
            let mut dense = true;
            for b in &mut bodies {
                std::mem::swap(&mut self.builder.stms, &mut b.stms);
                let x = &mut b.results[i].value;
                let a = self.ensure_array(x, false, Some(target.clone()), None)?;
                std::mem::swap(&mut self.builder.stms, &mut b.stms);
                if a.lmad.dims.len() != shape.len() {
                    return Err(PlanError::Unsupported("branch result rank"));
                }
                dense &= a.lmad == Lmad::dense(self.array(*x)?.1);
                arrays.push(a);
            }
            // Eliminate invariant context at construction. In particular
            // dense strides are already determined by the result shape.
            let mut memory = ArrayIn::dense(arrays[0].block, shape);
            if arrays.iter().any(|a| a.block != memory.block) || bodies.len() == 1 {
                let name = self.fresh();
                slots[i] = Some((prefix.len(), target.clone()));
                prefix.push(block(name, target));
                memory.block = name;
                for (ctx, a) in contexts.iter_mut().zip(&arrays) {
                    ctx.push(res(a.block));
                }
            }
            if !dense {
                let mut components: Vec<_> = arrays.iter().map(|a| a.lmad.context()).collect();
                for x in memory.lmad.context_mut() {
                    let values: Vec<_> = components.iter_mut().map(|it| it.next().unwrap()).collect();
                    if bodies.len() > 1 && values.iter().all(|v| *v == values[0]) {
                        *x = values[0].clone();
                        continue;
                    }
                    let name = self.fresh();
                    prefix.push(PatElem {
                        name,
                        dec: MemInfo::MemPrim(SIZE_TYPE),
                    });
                    *x = layout::index(SubExp::Var(name));
                    for ((b, ctx), v) in bodies.iter_mut().zip(&mut contexts).zip(values) {
                        let value = passes::emit_prim_with(
                            &v.0,
                            &mut b.stms,
                            &mut || self.names.fresh(),
                            &self.aux,
                        )
                        .0;
                        ctx.push(SubExpRes {
                            value,
                            certs: b.results[i].certs.clone(),
                        });
                    }
                }
            }
            locations[i] = Some(memory);
        }
        for (b, ctx) in bodies.into_iter().zip(contexts) {
            b.results.splice(..0, ctx);
        }
        let mut returns: Vec<BranchTypeMem> = prefix
            .iter()
            .map(|p| match &p.dec {
                MemInfo::MemMem(s) => MemInfo::MemMem(s.clone()),
                MemInfo::MemPrim(t) => MemInfo::MemPrim(*t),
                _ => unreachable!(),
            })
            .collect();
        let binders: Vec<_> = prefix.iter().map(|p| p.name).chain(pattern.iter().map(|p| p.name)).collect();
        for (i, t) in dec.returns.into_iter().enumerate() {
            returns.push(match t {
                ExtType::Prim(p) => MemInfo::MemPrim(p),
                ExtType::Array(element, mut shape, uniqueness) => {
                    for d in &mut shape {
                        if let Ext::Ext(j) = d {
                            *j += prefix.len();
                        }
                    }
                    let slot = slots[i].take();
                    let lmad = locations[i].as_ref().unwrap().lmad.existential(&binders);
                    MemInfo::MemArray {
                        element,
                        shape,
                        memory: match slot {
                            Some((slot, space)) => MemReturn::ReturnsNewBlock(space, slot, lmad),
                            None => MemReturn::ReturnsInBlock(locations[i].as_ref().unwrap().block, lmad),
                        },
                        uniqueness,
                    }
                }
                _ => return Err(PlanError::Unsupported("GPU branch type")),
            });
        }
        Ok((
            arms,
            default,
            MatchDec {
                sort: dec.sort,
                returns,
            },
        ))
    }
    fn body<T>(&mut self, b: GBody<Gpu, T>) -> Result<GBody<GpuMem, T>> {
        Ok(GBody {
            dec: (),
            stms: self.statements(b.stms)?,
            results: b.results,
        })
    }

    fn lambda(&mut self, l: Lambda<Gpu>) -> Result<Lambda<GpuMem>> {
        self.lambda_in(l, Vec::new())
    }

    fn lambda_in(&mut self, l: Lambda<Gpu>, locations: Vec<Option<ArrayIn>>) -> Result<Lambda<GpuMem>> {
        let mut params = vec![];
        for (p, loc) in l.params.into_iter().zip(locations.into_iter().chain(std::iter::repeat(None))) {
            let dec = self.binding(p.dec, loc)?;
            params.push(Param {
                name: p.name,
                attrs: p.attrs,
                dec,
            });
        }
        for p in &params {
            self.builder.bind_lambda_param(p);
        }
        Ok(Lambda {
            params,
            return_types: l.return_types,
            body: self.body(l.body)?,
        })
    }

    // As in ExplicitAllocations.SegOp.allocInBinOpParams, both operands
    // occupy rows of a single buffer, indexed by physical thread id.
    fn bin_lambda(&mut self, l: Lambda<Gpu>, space: &SegSpace, threads: SubExp) -> Result<Lambda<GpuMem>> {
        let half = l.params.len() / 2;
        if l.params.len() != 2 * half {
            return Err(PlanError::Unsupported("binary lambda arity"));
        }
        let mut locations = vec![None; l.params.len()];
        for (i, p) in l.params[..half].iter().enumerate() {
            let Type::Array(element, shape, _) = &p.dec else {
                continue;
            };
            if p.dec != l.params[half + i].dec {
                return Err(PlanError::Unsupported("binary array operand types"));
            }
            let twice = self.product(threads, SubExp::Constant(PrimValue::Int(IntValue::I64(2))))?;
            let dims: Shape = std::iter::once(twice).chain(shape.iter().copied()).collect();
            let mut x = self.allocate(*element, &dims, self.context.space())?;
            // The only typed users of this allocation are lambda parameters.
            let leaf = self
                .types
                .get(&p.name)
                .map(|ty| crate::types::rectangular_axes(ty).1.clone())
                .unwrap_or_else(|| to_ssa::primitive::ty(*element));
            self.types.insert(x.block, leaf);
            let row = x.lmad.dims.remove(0).stride;
            let flat = layout::index(SubExp::Var(space.flat));
            x.lmad.offset = layout::mul(&row, flat.clone());
            let mut y = x.clone();
            y.lmad.offset = layout::mul(&row, layout::add(flat, layout::index(threads)));
            locations[i] = Some(x);
            locations[half + i] = Some(y);
        }
        self.in_context(Context::Thread, |a| a.lambda_in(l, locations))
    }

    fn binops(
        &mut self,
        ops: Vec<SegBinOp<Gpu>>,
        space: &SegSpace,
        threads: SubExp,
    ) -> Result<Vec<SegBinOp<GpuMem>>> {
        ops.into_iter()
            .map(|op| {
                Ok(SegBinOp {
                    commutativity: op.commutativity,
                    lambda: self.bin_lambda(op.lambda, space, threads)?,
                    neutral: op.neutral,
                    shape: op.shape,
                })
            })
            .collect()
    }

    // Manifest and coalesced map results have logical axes in the
    // original order, but dense storage in permutation order.
    fn permuted(&mut self, element: PrimType, shape: &Shape, perm: &[usize]) -> Result<ArrayIn> {
        let mut inverse = vec![usize::MAX; shape.len()];
        let mut physical = vec![];
        for (i, &axis) in perm.iter().enumerate() {
            if axis >= shape.len() || inverse[axis] != usize::MAX {
                return Err(PlanError::Unsupported("GPU layout permutation"));
            }
            inverse[axis] = i;
            physical.push(shape[axis]);
        }
        if physical.len() != shape.len() {
            return Err(PlanError::Unsupported("GPU layout rank"));
        }
        let mut a = self.allocate(element, &physical, Context::Host.space())?;
        a.lmad.dims = inverse.into_iter().map(|i| a.lmad.dims[i].clone()).collect();
        Ok(a)
    }

    fn result_hints(&mut self, seg: &SegOp<GpuMem>, locations: &mut [Option<ArrayIn>]) -> Result<()> {
        let (level, space, ts, body, skip) = match seg {
            SegOp::SegMap(l, s, t, b) => (l, s, t, b, 0),
            SegOp::SegRed(l, s, t, b, ops) if self.context == Context::Host => {
                (l, s, t, b, ops.iter().map(|op| op.neutral.len()).sum())
            }
            _ => return Ok(()),
        };
        for ((loc, t), result) in locations.iter_mut().zip(ts).zip(&body.results).skip(skip) {
            let KernelResult::Returns(manifest, ..) = result else {
                continue;
            };
            if self.context == Context::Block && *manifest == ResultManifest::Private {
                *loc = self.private_result(space, t)?;
            } else if self.context == Context::Host && matches!(level, SegLevel::Thread(..)) {
                let Type::Array(element, row, _) = t else { continue };
                // Futhark's mapResultHint leaves rows of at most 8 bytes alone.
                if row.is_empty()
                    || matches!(row.as_slice(),[SubExp::Constant(PrimValue::Int(IntValue::I64(n)))] if element.byte_width().saturating_mul(*n) <= 8)
                {
                    continue;
                }
                let mut shape: Shape = space.dimensions.iter().map(|&(_, d)| d).collect();
                let rank = shape.len();
                shape.extend(row);
                let perm: Vec<_> = (rank..shape.len()).chain(0..rank).collect();
                *loc = Some(self.permuted(*element, &shape, &perm)?);
            }
        }
        Ok(())
    }

    // A private map result holds one lane's slice. The logical segment
    // indices all address offset zero in that lane's private allocation.
    fn private_result(&mut self, space: &SegSpace, t: &Type) -> Result<Option<ArrayIn>> {
        let (element, shape) = match t {
            Type::Array(p, dims, _) => (*p, dims.clone()),
            Type::Prim(p) => (*p, vec![]),
            _ => return Ok(None),
        };
        let private = allocations::thread_space(element, &shape, &self.constants);
        if !matches!(private, Space::Scalar(..)) {
            return Ok(None);
        }
        let mut memory = self.allocate(element, &shape, private)?;
        let dims: Vec<_> = space.dimensions.iter().map(|&(_, d)| d).collect();
        let mut outer = Lmad::dense(&dims);
        for d in &mut outer.dims {
            d.stride = outer.offset.clone();
        }
        outer.dims.append(&mut memory.lmad.dims);
        memory.lmad = outer;
        Ok(Some(memory))
    }

    fn in_context<T>(&mut self, context: Context, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let outer = std::mem::replace(&mut self.context, context);
        let result = f(self);
        self.context = outer;
        result
    }

    fn thread_count(&mut self, level: &SegLevel, space: &SegSpace) -> Result<SubExp> {
        let grid = match self.level.as_ref() {
            Some(SegLevel::Block(_, Some(grid))) => return Ok(grid.block_size.0),
            Some(SegLevel::Thread(_, Some(grid))) => Some(grid),
            _ => match level {
                SegLevel::Thread(_, grid) | SegLevel::Block(_, grid) => grid.as_ref(),
                SegLevel::ThreadInBlock(_) => None,
            },
        };
        if let Some(grid) = grid {
            return Ok(self.product(grid.num_blocks.0, grid.block_size.0)?);
        }
        let mut n = SubExp::Constant(PrimValue::Int(IntValue::I64(1)));
        for &(_, d) in &space.dimensions {
            n = self.product(n, d)?;
        }
        Ok(n)
    }

    fn segment(&mut self, s: SegOp<Gpu>) -> Result<SegOp<GpuMem>> {
        use SegOp::*;
        let (level, space) = match &s {
            SegMap(l, s, ..) | SegScan(l, s, ..) | SegRed(l, s, ..) | SegHist(l, s, ..) => (l, s),
        };
        let threads = self.thread_count(level, space)?;
        let context = if matches!(level, SegLevel::Block(..)) { Context::Block } else { Context::Thread };
        let outer = self.level.replace(level.clone());
        let result = self.in_context(context, |a| {
            Ok(match s {
                SegMap(l, s, t, b) => SegMap(l, s, t, a.body(b)?),
                SegScan(l, s, t, b, ops) => {
                    let b = a.body(b)?;
                    let ops = a.binops(ops, &s, threads)?;
                    SegScan(l, s, t, b, ops)
                }
                SegRed(l, s, t, b, ops) => {
                    let b = a.body(b)?;
                    let ops = a.binops(ops, &s, threads)?;
                    SegRed(l, s, t, b, ops)
                }
                SegHist(l, s, t, b, ops) => {
                    let b = a.body(b)?;
                    let ops = ops
                        .into_iter()
                        .map(|o| {
                            Ok(HistOp {
                                shape: o.shape,
                                race_factor: o.race_factor,
                                destinations: o.destinations,
                                neutral: o.neutral,
                                op_shape: o.op_shape,
                                op: a.bin_lambda(o.op, &s, threads)?,
                            })
                        })
                        .collect::<Result<_>>()?;
                    SegHist(l, s, t, b, ops)
                }
            })
        });
        self.level = outer;
        result
    }

    fn function(&mut self, f: FunDef<Gpu>, entry: Option<&EntryInterface>) -> Result<FunDef<GpuMem>> {
        let mut params = vec![];
        for p in f.params {
            let loc = if let DeclType::Array(_, shape, _) = &p.dec {
                let name = self.fresh();
                params.push(Param {
                    name,
                    attrs: Default::default(),
                    dec: MemInfo::MemMem(self.context.space()),
                });
                Some(ArrayIn::dense(name, shape))
            } else {
                None
            };
            let dec = self.binding(p.dec, loc)?;
            params.push(Param {
                name: p.name,
                attrs: p.attrs,
                dec,
            });
        }
        for p in &params {
            self.builder.bind_param(p);
        }
        let mut body = self.body(f.body)?;
        self.builder.stms = body.stms;
        let mut blocks = vec![];
        let mut outputs = vec![];
        if f.return_types.len() != body.results.len() {
            return Err(PlanError::Unsupported("GPU return arity"));
        }
        for (i, ((t, _), r)) in f.return_types.into_iter().zip(&mut body.results).enumerate() {
            let mut als = alias(i);
            let dec = match t {
                DeclExtType::Prim(p) => MemInfo::MemPrim(p),
                DeclExtType::Array(element, shape, uniqueness) => {
                    let mut memory = self.array(r.value)?.2.clone();
                    let from_input = params.iter().any(|p| p.name == memory.block);
                    if entry.and_then(|e| e.outputs.get(i)).is_some_and(|o| !o.input_backed) {
                        memory = self.dense(&mut r.value, from_input, Some(self.context.space()))?;
                    }
                    let lmad = memory.lmad.as_free();
                    als.param_aliases = params
                        .iter()
                        .enumerate()
                        .filter_map(|(i, p)| {
                            matches!(&p.dec,MemInfo::MemArray{memory:m,..} if m.block==memory.block)
                                .then_some(i)
                        })
                        .collect();
                    let memory = if !als.param_aliases.is_empty() {
                        MemReturn::ReturnsInBlock(memory.block, lmad)
                    } else {
                        let slot = blocks.iter().position(|&b| b == memory.block).unwrap_or_else(|| {
                            blocks.push(memory.block);
                            blocks.len() - 1
                        });
                        MemReturn::ReturnsNewBlock(self.context.space(), slot, lmad)
                    };
                    MemInfo::MemArray {
                        element,
                        shape,
                        uniqueness,
                        memory,
                    }
                }
                _ => return Err(PlanError::Unsupported("GPU function result")),
            };
            outputs.push((dec, als));
        }
        for (_, a) in &mut outputs {
            a.other_aliases[0] += blocks.len();
        }
        let mut return_types: Vec<_> =
            (0..blocks.len()).map(|i| (MemInfo::MemMem(self.context.space()), alias(i))).collect();
        return_types.extend(outputs);
        body.results.splice(..0, blocks.into_iter().map(res));
        body.stms = std::mem::take(&mut self.builder.stms);
        Ok(FunDef {
            entry_point: f.entry_point,
            name: f.name,
            attrs: f.attrs,
            params,
            return_types,
            body,
        })
    }
}

#[cfg(test)]
#[path = "allocations_tests.rs"]
mod tests;
