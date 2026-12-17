//! Lower selected indexed writes using the destination chosen by memory planning.
use super::{
    app, grid_attrs, integer, invalid, mem, result, types, vector, Attr, BasicOp, Builder, Exp, HostOp,
    Kernel, KernelResult, MemOp, NoUniqueness, OptimizeError, Param, Result, SegOp, Statement, SubExp,
    TermId, Traversal, Type, Value,
};

impl Builder<'_, '_> {
    pub(super) fn writes(
        &mut self,
        r: TermId,
        event: &Statement,
        kernel: Option<&Kernel>,
        [domain, xs, steps, dest, action]: [TermId; 5],
        ts: &[Type],
    ) -> Result<Vec<Value>> {
        let dag = self.src.dag;
        let [ty] = ts else {
            return Err(invalid("indexed write result"));
        };
        let width = match app(dag, domain)? {
            ("LinearWidth" | "HostSizedWidth", [n]) => self.width(*n)?,
            _ => return Err(OptimizeError::Unsupported("ranked write domain")),
        };
        let inputs = self.values(vector(dag, xs)?)?;
        let steps = vector(dag, steps)?;
        let mut dst = self.value(dest)?;
        let Some(&length) = dst.shape.first() else {
            return Err(invalid("indexed destination"));
        };
        let (key, item, combine) = match app(dag, action)? {
            ("ReplaceAt", [key, item]) => (*key, *item, None),
            ("AccumulateAt", [key, item, seed, f, captures]) => (*key, *item, Some((*seed, *f, *captures))),
            _ => return Err(OptimizeError::Unsupported("variable number of writes per lane")),
        };
        let t = Traversal {
            r,
            event,
            inputs: vec![dst.clone()],
            steps,
            states: &[],
            outputs: &[],
            width,
        };
        let target = self.destination(&t, 0, ty, &dst.shape, false)?;
        let block = target.block;
        if dst.storage.as_ref() != Some(&target) {
            let copy = BasicOp::Manifest(dst.name()?, (0..dst.shape.len()).collect());
            dst = self.array(
                ty.clone(),
                dst.shape,
                Some(block),
                mem::Space::Default,
                Exp::BasicOp(copy),
            )?;
        }
        let (lanes, groups) = self.grid(kernel)?;
        let axis = self.names.typed(&types::u32());
        let i = SubExp::Var(axis);
        let mut row = self.child();
        let computed = row.lane_steps(&inputs, steps, i)?;
        let key = row.lane(key, &inputs, &computed, i)?;
        let item = row.lane(item, &inputs, &computed, i)?;
        let mut attrs = kernel.map(|k| grid_attrs(k, lanes)).unwrap_or_default();
        if let Some(op) = row.src.plan.atomic_writes.get(&event.site) {
            attrs.insert(Attr::Atomic(*op));
        }
        let op = if let Some((seed, f, captures)) = combine {
            let seed = row.value(seed)?;
            let mut params = vec![];
            let mut args = vec![];
            for value in [&seed, &item] {
                let name = row.names.typed(&value.ty);
                params.push(Param {
                    name,
                    attrs: Default::default(),
                    dec: value.dec(NoUniqueness)?,
                });
                args.push(Value {
                    atom: SubExp::Var(name),
                    ..value.clone()
                });
            }
            args.extend(row.values(vector(dag, captures)?)?);
            let mut child = row.child();
            let v = child.call(f, &args)?;
            let lambda = mem::Lambda {
                params,
                return_types: vec![v.value_type()?],
                body: child.finish(&[v]),
            };
            (vec![seed.atom], lambda)
        } else {
            let mut param = || -> Result<_> {
                Ok(Param {
                    name: row.names.typed(&item.ty),
                    attrs: Default::default(),
                    dec: item.dec(NoUniqueness)?,
                })
            };
            let params = vec![param()?, param()?];
            let body = mem::Body {
                dec: (),
                stms: vec![],
                results: vec![result(SubExp::Var(params[1].name))],
            };
            (
                vec![],
                mem::Lambda {
                    params,
                    return_types: vec![item.value_type()?],
                    body,
                },
            )
        };
        let body = mem::KernelBody {
            dec: (),
            stms: row.stms,
            results: [key.atom, item.atom]
                .into_iter()
                .map(|x| KernelResult::Returns(mem::ResultManifest::MaySimplify, vec![], x))
                .collect(),
        };
        let histogram = mem::HistOp {
            shape: vec![length],
            race_factor: integer(1),
            destinations: vec![dst.name()?],
            neutral: op.0,
            op_shape: vec![],
            op: op.1,
        };
        let level = mem::SegLevel::Thread(
            mem::SegVirt::Virtualized,
            Some(mem::KernelGrid {
                num_blocks: mem::NumBlocks(groups),
                block_size: mem::BlockSize(integer(lanes.into())),
            }),
        );
        let space = mem::SegSpace {
            flat: self.names.fresh(),
            dimensions: vec![(axis, width)],
        };
        let seg = SegOp::SegHist(
            level,
            space,
            vec![key.value_type()?, item.value_type()?],
            body,
            vec![histogram],
        );
        self.bind(
            vec![dst],
            Exp::Op(Box::new(MemOp::Inner(HostOp::SegOp(seg)))),
            attrs,
        )
    }
}
