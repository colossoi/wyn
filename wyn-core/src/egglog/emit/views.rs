//! Materialize only when the index function cannot express the requested view.
use super::{
    app, index, integer, invalid, mem, vector, BasicOp, BinOp, Builder, Exp, IntType, Overflow, Result,
    Space, Statement, TermId, Type, Value,
};

impl Builder<'_, '_> {
    pub(super) fn change_layout(
        &mut self,
        event: &Statement,
        layout: TermId,
        ty: &Type,
    ) -> Result<Vec<Value>> {
        let dag = self.src.dag;
        let [source] = event.args.as_slice() else {
            return Err(invalid("layout operand"));
        };
        let mut value = self.value(*source)?;
        let name = value.name()?;
        let op = match app(dag, layout)? {
            ("Permute", [axes]) => {
                let mut order =
                    vector(dag, *axes)?.iter().map(|&x| index(dag, x)).collect::<Result<Vec<_>>>()?;
                order.extend(order.len()..value.shape.len());
                value.shape = order
                    .iter()
                    .map(|&i| value.shape.get(i).copied().ok_or_else(|| invalid("permuted dimension")))
                    .collect::<Result<_>>()?;
                BasicOp::Rearrange(name, order)
            }
            ("Collapse", [count]) => {
                let remove = index(dag, *count)?;
                let Some(prefix) = value.shape.get(..remove) else {
                    return Err(invalid("collapsed dimensions"));
                };
                let mut total = integer(1);
                for &n in prefix {
                    total = self.arithmetic(BinOp::Mul(IntType::I64, Overflow::Wrap), total, n)?;
                }
                value.shape.splice(..remove, [total]);
                BasicOp::Reshape(
                    name,
                    mem::NewShape {
                        splices: vec![mem::DimSplice {
                            start: 0,
                            remove,
                            insert: vec![total],
                        }],
                        shape: value.shape.clone(),
                    },
                )
            }
            _ => return Err(invalid("layout change")),
        };
        let Some(memory) = &value.storage else {
            return Err(invalid("view source"));
        };
        let (op, storage) = if let Some(view) = memory.view(&op) {
            (op, view)
        } else {
            let copy = BasicOp::Manifest(name, (0..memory.lmad.dims.len()).collect());
            let BasicOp::Reshape(_, shape) = op else {
                return Err(invalid("permutation"));
            };
            let source = self.value(*source)?;
            let dense = self.array(source.ty, source.shape, None, Space::Default, Exp::BasicOp(copy))?;
            let op = BasicOp::Reshape(dense.name()?, shape);
            let view = dense.storage.and_then(|m| m.view(&op)).ok_or_else(|| invalid("dense reshape"))?;
            (op, view)
        };
        value.storage = Some(storage);
        value.ty = ty.clone();
        self.bind(vec![value], Exp::BasicOp(op), Default::default())
    }
}
