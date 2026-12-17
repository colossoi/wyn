//! Preserve logical views for the explicit allocation pass.
use super::{
    app, gpu, index, integer, invalid, vector, BasicOp, BinOp, Builder, Event, Exp, IntType, Overflow,
    Result, TermId, Type, Value,
};

impl Builder<'_, '_> {
    pub(super) fn change_layout(
        &mut self,
        event: &Event<'_>,
        layout: TermId,
        ty: &Type,
    ) -> Result<Vec<Value>> {
        let dag = self.src.dag;
        let [source] = event.args else {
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
                    gpu::NewShape {
                        splices: vec![gpu::DimSplice {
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
        value.ty = ty.clone();
        self.bind(vec![value], Exp::BasicOp(op), Default::default())
    }
}
