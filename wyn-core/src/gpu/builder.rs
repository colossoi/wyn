//! Common statement builder. Transforms share a name supply over all nested scopes.
use super::*;
use crate::op::primitive::IntType;
use crate::{LookupMap, SymbolId};

#[derive(Default)]
pub struct VNameSource(u32);

impl VNameSource {
    pub fn fresh(&mut self) -> VName {
        let name = SymbolId(self.0);
        self.0 += 1;
        name
    }
}

#[derive(Clone, Debug)]
pub enum NameInfo<R: Rep> {
    LetName(R::LetDec),
    FParamName(R::FParamInfo),
    LParamName(R::LParamInfo),
    IndexName(IntType),
}

pub type Scope<R> = LookupMap<VName, NameInfo<R>>;

pub struct Builder<R: Rep> {
    pub stms: Stms<R>,
    pub scope: Scope<R>,
}

impl<R: Rep> Default for Builder<R> {
    fn default() -> Self {
        Self {
            stms: vec![],
            scope: Default::default(),
        }
    }
}

impl<R: Rep> Builder<R> {
    pub fn push(&mut self, stm: Statement<R>) {
        for p in &stm.pattern {
            self.scope.insert(p.name, NameInfo::LetName(p.dec.clone()));
        }
        self.stms.push(stm)
    }
    pub fn bind_param(&mut self, p: &FParam<R>) {
        self.scope.insert(p.name, NameInfo::FParamName(p.dec.clone()));
    }
    pub fn bind_lambda_param(&mut self, p: &LParam<R>) {
        self.scope.insert(p.name, NameInfo::LParamName(p.dec.clone()));
    }
}
