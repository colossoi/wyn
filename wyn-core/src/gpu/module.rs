//! Wyn entry ABI carried through GPU and explicit memory passes.
use super::{Gpu, Program, Rep, VName};
use crate::host::{GraphicsInvocation, ScalarExpr};
use crate::interface::{
    publish::{EntryInput, EntryOutput},
    DrawBufferOperand,
};
use crate::op::OpTag;
use crate::types::Type;
use crate::{BindingRef, LookupMap, SymbolId};
pub(crate) struct SourceOutput {
    pub(crate) element: Type,
    pub(crate) aliases: Vec<crate::interface::SourceResult>,
}

#[derive(Default)]
pub(crate) struct EntryMetadata {
    pub(crate) outputs: Vec<SourceOutput>,
    pub(crate) invocations: Vec<GraphicsInvocation<DrawBufferOperand>>,
    pub(crate) producers: LookupMap<SymbolId, String>,
}

/// The entry ABI survives optimization even when a parameter becomes unused.
pub struct Module<R: Rep = Gpu> {
    pub names: super::builder::VNameSource,
    pub program: Program<R>,
    pub(crate) entries: LookupMap<String, EntryInterface>,
    pub(crate) metadata: EntryMetadata,
    pub(crate) first_scratch_binding: u32,
    pub(crate) types: LookupMap<VName, Type>,
    // GPUMem integers have a bit width. Wyn intrinsics additionally
    // distinguish signed and unsigned operands at the shader ABI.
    pub(crate) intrinsics: LookupMap<String, (OpTag<BindingRef, String>, Vec<Type>)>,
}
pub(crate) struct EntryInterface {
    pub owner: String,
    pub params: Vec<(SymbolId, Type)>,
    pub inputs: Vec<EntryInput>,
    pub input_axes: Vec<Vec<ScalarExpr>>,
    pub dimensions: LookupMap<VName, ScalarExpr>,
    pub outputs: Vec<Output>,
    pub stage: Stage,
}
pub(crate) enum Stage {
    Compute,
    Empty,
    Vertex {
        operation: u32,
        draw: usize,
        outputs: Vec<EntryOutput>,
    },
    Fragment {
        operation: u32,
        draw: usize,
        outputs: Vec<EntryOutput>,
    },
}
pub(crate) struct Output {
    pub ty: Type,
    pub binding: BindingRef,
    pub input_backed: bool,
    pub source: usize,
}

impl std::fmt::Display for Module<Gpu> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for stm in &self.program.constants {
            writeln!(f, "{stm:?}")?;
        }
        for fun in &self.program.functions {
            let kind = if fun.entry_point.is_some() { "entry" } else { "function" };
            writeln!(
                f,
                "{kind} {} {:?} -> {:?}",
                fun.name, fun.params, fun.return_types
            )?;
            for stm in &fun.body.stms {
                writeln!(f, "  {:?} = {:?}", stm.pattern, stm.exp)?;
            }
            writeln!(f, "  return {:?}", fun.body.results)?;
        }
        Ok(())
    }
}
