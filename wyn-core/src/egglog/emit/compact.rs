//! Ordered, bounded publications for a single-invocation traversal.
use super::{
    app, grid_attrs, index, integer, invalid, mem, primitive, result, types, vector, BasicOp, BinOp,
    Builder, DimIndex, Exp, HostOp, IntType, IntValue, Kernel, Lmad, MemOp, OptimizeError, Overflow, Param,
    PrimValue, Result, Safety, SubExp, TermId, Traversal, Type, Uniqueness, Value,
};

fn word(n: i32) -> SubExp {
    SubExp::Constant(PrimValue::Int(IntValue::I32(n)))
}

struct Publication<'a> {
    writes: &'a [TermId],
    compact: bool,
}

impl Builder<'_, '_> {
    /// Evaluate a guarded callback only along the admitted path. Every rejected
    /// path forwards the previous prefix and live count without touching memory.
    fn publish(
        &mut self,
        t: &Traversal<'_>,
        i: SubExp,
        gates: &[(TermId, TermId)],
        publication: &Publication,
        mut steps: Vec<Value>,
        carried: &[Value],
    ) -> Result<Vec<Value>> {
        let d = self.src.dag;
        while let Some(&step) = t.steps.get(steps.len()) {
            let ("InvokeLane", [gate, f, refs]) = app(d, step)? else {
                return Err(invalid("filtered step"));
            };
            if gates.iter().any(|(g, _)| g == gate) {
                break;
            }
            let args = vector(d, *refs)?
                .iter()
                .map(|&x| self.lane(x, &t.inputs, &steps, i))
                .collect::<Result<Vec<_>>>()?;
            steps.push(self.call(*f, &args)?);
        }
        if let Some(((_, predicate), rest)) = gates.split_first() {
            let condition = self.lane(*predicate, &t.inputs, &steps, i)?;
            let mut yes = self.child();
            let updated = yes.publish(t, i, rest, publication, steps, carried)?;
            let yes = yes.finish(&updated);
            let no = mem::Body {
                dec: (),
                stms: vec![],
                results: carried.iter().map(|v| result(v.atom)).collect(),
            };
            return self.select(condition, yes, no, carried.to_vec());
        }
        // Carries are updated before publishing inclusive prefixes. A mapped
        // prefix consumes that updated state, never the original input lane.
        let (states, arrays) = carried.split_at(t.states.len());
        let mut values = Vec::new();
        for (&state, acc) in t.states.iter().zip(states) {
            let ("CarryStep", [_, _, f, captures, item]) = app(d, state)? else {
                return Err(invalid("carry"));
            };
            let mut args = vec![acc.clone(), self.lane(*item, &t.inputs, &steps, i)?];
            args.extend(self.values(vector(d, *captures)?)?);
            values.push(self.call(*f, &args)?);
        }
        let position =
            if publication.compact { arrays.last().ok_or_else(|| invalid("live count"))?.atom } else { i };
        for (&source, array) in publication.writes.iter().zip(arrays) {
            let v = self.series(source, &t.inputs, &steps, i, &values[..states.len()])?;
            let op = BasicOp::Update(
                Safety::Unsafe,
                array.name()?,
                vec![DimIndex::Fix(position)],
                v.atom,
            );
            values.extend(self.bind(vec![array.clone()], Exp::BasicOp(op), Default::default())?);
        }
        if publication.compact {
            values.push(self.scalar(
                types::u32(),
                BasicOp::BinOp(BinOp::Add(IntType::I32, Overflow::Wrap), position, word(1)),
            )?);
        }
        Ok(values)
    }
    pub(super) fn ordered_publication(
        &mut self,
        t: &Traversal<'_>,
        kernel: Option<&Kernel>,
        ts: &[Type],
        gate: TermId,
    ) -> Result<Vec<Value>> {
        let d = self.src.dag;
        let mut gates = vec![];
        let mut next = gate;
        while let ("WhereTrue", [parent, predicate]) = app(d, next)? {
            gates.push((next, *predicate));
            next = *parent;
        }
        gates.reverse();
        let mut sources = vec![];
        let mut initial = vec![];
        let mut slots = vec![];
        for &state in t.states {
            let ("CarryStep", [g, seed, _, _, _]) = app(d, state)? else {
                return Err(invalid("carry"));
            };
            if *g != gate {
                return Err(OptimizeError::Unsupported("different carry gates"));
            }
            initial.push(self.value(*seed)?);
        }
        for (j, &output) in t.outputs.iter().enumerate() {
            if let ("FinalValue", [k]) = app(d, output)? {
                slots.push(index(d, *k)?);
                continue;
            }
            let ("WriteEach", [g, x]) = app(d, output)? else {
                return Err(invalid("publication"));
            };
            slots.push(initial.len());
            if *g != gate {
                return Err(OptimizeError::Unsupported("different publication gates"));
            }
            sources.push(*x);
            let Some(ty) = ts.get(j) else {
                return Err(invalid("compact field type"));
            };
            let mut shape = vec![t.width];
            let rank = types::rectangular_axes(ty).0.len();
            if rank > 1 {
                let Some(&axes) = self.src.plan.allocation_tails.get(&(t.event.site, j, rank)) else {
                    return Err(invalid("compact tail"));
                };
                for &axis in vector(d, axes)? {
                    shape.push(self.width(axis)?);
                }
            }
            let storage = self.destination(t, j, ty, &shape, false)?;
            let scratch = BasicOp::Scratch(primitive(ty)?, shape.clone());
            initial.push(self.array(
                ty.clone(),
                shape,
                Some(storage.block),
                mem::Space::Default,
                Exp::BasicOp(scratch),
            )?);
        }
        let publication = Publication {
            writes: &sources,
            compact: !gates.is_empty() && !sources.is_empty(),
        };
        if publication.compact {
            initial.push(Value::scalar(word(0), types::u32()));
        }
        let mut params = vec![];
        let mut carried = vec![];
        for seed in &initial {
            let name = self.names.typed(&seed.ty);
            params.push((
                Param {
                    name,
                    attrs: Default::default(),
                    dec: seed.dec(Uniqueness::Unique)?,
                },
                seed.atom,
            ));
            carried.push(Value {
                atom: SubExp::Var(name),
                ..seed.clone()
            });
        }
        let index = self.names.typed(&types::u32());
        let mut body = self.child();
        let updated = body.publish(t, SubExp::Var(index), &gates, &publication, vec![], &carried)?;
        let form = mem::LoopForm::For {
            index,
            ty: IntType::I32,
            bound: t.width,
        };
        let mut exp = Exp::Loop {
            params,
            form,
            body: body.finish(&updated),
        };
        let mut attrs = Default::default();
        if let Some(k) = kernel {
            let mut shader = self.child();
            let outputs = shader.bind(initial.clone(), exp, Default::default())?;
            let ts = outputs.iter().map(Value::value_type).collect::<Result<_>>()?;
            exp = Exp::Op(Box::new(MemOp::Inner(HostOp::GpuBody(
                ts,
                shader.finish(&outputs),
            ))));
            attrs = grid_attrs(k, 1);
        }
        let mut values = self.bind(initial, exp, attrs)?;
        if publication.compact {
            let Some(count) = values.pop() else {
                return Err(invalid("live count"));
            };
            for array in &mut values[t.states.len()..] {
                let op = BasicOp::Index(
                    array.name()?,
                    vec![DimIndex::Slice {
                        start: integer(0),
                        length: count.atom,
                        stride: integer(1),
                    }],
                );
                array.shape[0] = count.atom;
                let Some(storage) = &mut array.storage else {
                    return Err(invalid("compact buffer"));
                };
                storage.lmad = Lmad::dense(&array.shape);
                *array = self
                    .bind(vec![array.clone()], Exp::BasicOp(op), Default::default())?
                    .pop()
                    .ok_or_else(|| invalid("slice binding"))?;
            }
        }
        slots
            .into_iter()
            .map(|j| values.get(j).cloned().ok_or_else(|| invalid("publication slot")))
            .collect()
    }
}
