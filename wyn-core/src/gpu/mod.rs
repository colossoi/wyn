//! Typed, scheduled GPU programs and the syntax shared with GPUMem.
pub mod builder;
mod expressions;
mod module;
mod op;
mod rep;
pub mod soac;
mod syntax;

pub use expressions::*;
pub use module::Module;
pub(crate) use module::{EntryInterface, EntryMetadata, Output, SourceOutput, Stage};
pub use op::*;
pub use rep::{Gpu, Op, Rep};
pub use syntax::*;
