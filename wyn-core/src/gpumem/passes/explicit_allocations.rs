//! Statement-level explicit allocations for generated GPUMem code.
use super::{
    layout,
    walk::{children, Child},
    ExpansionError, Fresh,
};
use crate::gpumem::{allocations::Builder as Allocate, *};
use crate::op::primitive::{IntType, PrimType};
use std::collections::HashSet;
const I64: PrimType = PrimType::Int(IntType::I64);
pub(super) fn shared(space: &Space) -> bool {
    matches!(space,Space::Named(name) if name == "shared")
}

pub(super) struct Builder<'a> {
    pub(super) fresh: &'a mut Fresh,
    pub(super) aux: &'a StmAux<()>,
    pub(super) prefix: Stms<GpuMem>,
    pub(super) shared: Stms<GpuMem>,
}

impl<'a> Builder<'a> {
    pub(super) fn new(fresh: &'a mut Fresh, aux: &'a StmAux<()>) -> Self {
        Self {
            fresh,
            aux,
            prefix: vec![],
            shared: vec![],
        }
    }

    pub(super) fn aux(&self) -> StmAux<()> {
        StmAux {
            dec: (),
            certs: vec![],
            attrs: Default::default(),
            provenance: self.aux.provenance.clone(),
        }
    }

    pub(super) fn bind(&mut self, dec: LetDecMem, exp: Exp<GpuMem>) -> VName {
        let name = self.fresh.name();
        self.statement(vec![PatElem { name, dec }], exp);
        name
    }

    pub(super) fn scalar(&mut self, op: BasicOp) -> SubExp {
        SubExp::Var(self.bind(MemInfo::MemPrim(I64), Exp::BasicOp(op)))
    }

    pub(super) fn array(
        &mut self,
        element: PrimType,
        shape: &[SubExp],
        space: Space,
    ) -> Result<LetDecMem, ExpansionError> {
        Ok(MemInfo::MemArray {
            element,
            shape: shape.to_vec(),
            uniqueness: NoUniqueness,
            memory: self.allocate(element, shape, space)?,
        })
    }
}

impl Allocate for Builder<'_> {
    fn fresh(&mut self) -> VName {
        self.fresh.name()
    }
    fn statement(&mut self, pattern: Pat<LetDecMem>, exp: Exp<GpuMem>) {
        let stm = Statement {
            pattern,
            exp,
            aux: self.aux(),
        };
        if matches!(&stm.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{space,..} if shared(space))) {
            self.shared.push(stm);
        } else {
            self.prefix.push(stm);
        }
    }
}
/// The size reduction is a thread kernel, irrespective of the original
/// allocation's space. Only compile-time dimensions fit in private storage.
pub(super) fn thread_space(element: PrimType, shape: &Shape, constants: &HashSet<VName>) -> Space {
    if shape
        .iter()
        .all(|s| matches!(s, SubExp::Constant(_)) || matches!(s, SubExp::Var(v) if constants.contains(v)))
    {
        Space::Scalar(shape.clone(), element)
    } else {
        Space::Named("device".into())
    }
}

impl Builder<'_> {
    /// Allocate fresh producers from their element types and shapes.
    /// A block chosen for the original dispatch can be shared, oversized or
    /// interleaved with other storage no longer present in the reduced body.
    pub(super) fn in_stms(
        &mut self,
        stms: &mut Stms<GpuMem>,
        inherited: &HashSet<VName>,
    ) -> Result<(), ExpansionError> {
        let mut constants = inherited.clone();
        let mut rebuilt = Vec::with_capacity(stms.len());
        for mut stmt in stms.drain(..) {
            let mut check = Ok(());
            children(&mut stmt.exp, |child| {
                if check.is_ok() {
                    let inner = match child {
                        Child::Local(body) | Child::GpuBody(body) => &mut body.stms,
                        Child::Lambda(op) | Child::Combiner(op) => &mut op.body.stms,
                        Child::Kernel(kernel) => &mut kernel.stms,
                    };
                    check = self.in_stms(inner, &constants);
                }
            });
            check?;
            let fresh = match &stmt.exp {
                Exp::BasicOp(op) => layout::alias(op).is_none(),
                Exp::Op(op) => match &**op {
                    MemOp::Inner(HostOp::SizeOp(SizeOp::GetSize(..) | SizeOp::GetSizeMax(..))) => {
                        constants.extend(stmt.pattern.iter().map(|p| p.name));
                        false
                    }
                    MemOp::Inner(HostOp::SegOp(
                        SegOp::SegMap(..) | SegOp::SegScan(..) | SegOp::SegRed(..),
                    )) => true,
                    _ => false,
                },
                _ => false,
            };
            if fresh {
                for p in &mut stmt.pattern {
                    let MemInfo::MemArray { element, shape, .. } = &p.dec else {
                        continue;
                    };
                    let space = thread_space(*element, shape, &constants);
                    let mut inner = Builder::new(self.fresh, &stmt.aux);
                    p.dec = inner.array(*element, shape, space)?;
                    rebuilt.extend(inner.prefix);
                }
            }
            rebuilt.push(stmt);
        }
        *stms = rebuilt;
        Ok(())
    }
}
