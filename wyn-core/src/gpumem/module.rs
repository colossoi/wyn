//! Wyn's external entry interfaces accompany the typed memory program.
use super::{ExpansionError, GpuMemProgram, VName};
use crate::host::{GraphicsInvocation, ScalarExpr};
use crate::interface::{
    publish::{EntryInput, EntryOutput},
    DrawBufferOperand,
};
use crate::op::OpTag;
use crate::ssa::builder::BuilderError;
use crate::types::Type;
use crate::{BindingRef, LookupMap, SymbolId};
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error("SSA lowering: {0}")]
    Ssa(#[from] BuilderError),
    #[error("unsupported physical program: {0}")]
    Unsupported(&'static str),
    #[error("invalid physical program: {0}")]
    Output(String),
}
impl From<crate::interface::publish::DescriptorError> for PlanError {
    fn from(error: crate::interface::publish::DescriptorError) -> Self {
        Self::Output(error.to_string())
    }
}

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
pub struct Module {
    pub program: GpuMemProgram,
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

impl Module {
    /// Check entry linkage and ABI arities before handing the program to the backend.
    pub fn validate(&self) -> Result<(), PlanError> {
        for (name, interface) in &self.entries {
            let mut functions = self.program.functions.iter().filter(|f| &f.name == name);
            let Some(function) = functions.next() else {
                return Err(PlanError::Output(format!("missing function for entry {name}")));
            };
            if functions.next().is_some() || function.entry_point.is_none() {
                return Err(PlanError::Output(format!("invalid entry function {name}")));
            }
            if interface.inputs.len() != interface.params.len()
                || interface.outputs.iter().any(|output| output.source >= self.metadata.outputs.len())
            {
                return Err(PlanError::Output(format!("invalid entry bindings for {name}")));
            }
        }
        for f in &self.program.functions {
            if f.entry_point.is_some() && !self.entries.contains_key(&f.name) {
                return Err(PlanError::Output(format!("missing interface for {}", f.name)));
            }
            if f.return_types.len() != f.body.results.len() {
                return Err(PlanError::Output(format!("result arity for {}", f.name)));
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use super::{Exp, HostOp, MemInfo, MemOp};
        for function in &self.program.functions {
            let kind = if function.entry_point.is_some() { "entry" } else { "function" };
            writeln!(f, "{kind} {}", function.name)?;
            for statement in &function.body.stms {
                for field in &statement.pattern {
                    write!(f, "  {}", field.name)?;
                    if let MemInfo::MemArray { memory, .. } = &field.dec {
                        let strides = memory.lmad.dims.iter().map(|d| &d.stride).collect::<Vec<_>>();
                        write!(
                            f,
                            " in {} offset {:?} strides {strides:?}",
                            memory.block, memory.lmad.offset
                        )?;
                    }
                }
                let dispatch = matches!(&statement.exp,Exp::Op(op) if matches!(&**op,MemOp::Inner(HostOp::SegOp(_)|HostOp::GpuBody(..))));
                if dispatch {
                    write!(f, " dispatch")?;
                }
                writeln!(f, " = {:?}", statement.exp)?;
            }
            writeln!(f, "  return {:?}", function.body.results)?;
        }
        Ok(())
    }
}
