//! Bind indexed writes as segmented histograms.
use super::{
    app, gpu, grid_attrs, integer, invalid, result, types, vector, Attr, BasicOp, Builder, Event, Exp,
    HostOp, Kernel, KernelResult, NoUniqueness, OptimizeError, Param, Result, SegOp, SubExp, TermId, Type,
    Value,
};

impl Builder<'_, '_> {
    pub(super) fn writes(
        &mut self,
        r: TermId,
        event: &Event<'_>,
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
        if !self.src.plan.in_place.contains(&(r, event.site)) {
            let copy = BasicOp::Manifest(dst.name()?, (0..dst.shape.len()).collect());
            dst = self.array(ty.clone(), dst.shape, Exp::BasicOp(copy))?;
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
            let lambda = gpu::Lambda {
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
            let body = gpu::Body {
                dec: (),
                stms: vec![],
                results: vec![result(SubExp::Var(params[1].name))],
            };
            (
                vec![],
                gpu::Lambda {
                    params,
                    return_types: vec![item.value_type()?],
                    body,
                },
            )
        };
        let body = gpu::KernelBody {
            dec: (),
            stms: row.stms,
            results: [key.atom, item.atom]
                .into_iter()
                .map(|x| KernelResult::Returns(gpu::ResultManifest::MaySimplify, vec![], x))
                .collect(),
        };
        let histogram = gpu::HistOp {
            shape: vec![length],
            race_factor: integer(1),
            destinations: vec![dst.name()?],
            neutral: op.0,
            op_shape: vec![],
            op: op.1,
        };
        let level = gpu::SegLevel::Thread(
            gpu::SegVirt::Virtualized,
            Some(gpu::KernelGrid {
                num_blocks: gpu::NumBlocks(groups),
                block_size: gpu::BlockSize(integer(lanes.into())),
            }),
        );
        let space = gpu::SegSpace {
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
        self.bind(vec![dst], Exp::Op(Box::new(HostOp::SegOp(seg))), attrs)
    }
}
