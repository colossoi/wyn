//! Lower explicit GPUMem blocks and launches into shader SSA and a host interface.
mod histogram;
mod host;
mod kernel;
mod memory;
pub(super) mod primitive;
mod statements;

use super::{EntryInterface, FunDef, GpuMem, MemBound, MemInfo, Module, PlanError, Stage, SubExp, VName};
use crate::ast::Span;
use crate::flow::ExecutionModel;
use crate::host::{DrawBufferRef, GraphicsInvocation, ScalarExpr, ScalarSource};
use crate::interface::publish::{
    output_buffer_name, EntryOutput, EntryPoint, ModulePublisher, StorageBindingDecl,
};
use crate::interface::DrawBufferOperand;
use crate::ssa::builder::FuncBuilder;
use crate::ssa::context::BackendGlobal;
use crate::ssa::stage::Elaborated;
use crate::ssa::types::{Function, PlaceId, Terminator, ValueRef};
use crate::types::{self, Type, TypeExt};
use crate::{CodegenTarget, EntryId, FunctionId, LookupMap, ResourceAccess};
use wyn_base::IdSource;

type Result<T> = std::result::Result<T, PlanError>;
fn invalid(reason: impl Into<String>) -> PlanError {
    PlanError::Output(reason.into())
}

struct Context<'a> {
    module: &'a Module,
    ids: LookupMap<String, FunctionId>,
}
impl Context<'_> {
    fn function(&self, name: &str) -> Result<FunctionId> {
        let Some(&id) = self.ids.get(name) else {
            return Err(invalid(format!("unknown function {name}")));
        };
        Ok(id)
    }
    fn ty<U>(&self, name: VName, dec: &MemBound<U>) -> Result<Type> {
        if let Some(t) = self.module.types.get(&name) {
            if matches!(t, Type::Constructed(types::TypeName::Int(64), _)) {
                return Ok(types::u32());
            }
            return Ok(t.clone());
        }
        match dec {
            MemInfo::MemPrim(p) => Ok(primitive::ty(*p)),
            MemInfo::MemArray { element, .. } => Ok(primitive::ty(*element)),
            _ => Err(invalid(format!("expected shader type for {name:?}"))),
        }
    }
}
#[derive(Clone)]
struct Shader<'a> {
    cx: &'a Context<'a>,
    values: LookupMap<VName, ValueRef>,
    arrays: LookupMap<VName, super::ArrayIn>,
    private: LookupMap<ValueRef, PlaceId>,
    allocations: LookupMap<VName, super::Space>,
}
impl<'a> Shader<'a> {
    fn new(cx: &'a Context<'a>) -> Self {
        Self {
            cx,
            values: Default::default(),
            arrays: Default::default(),
            private: Default::default(),
            allocations: Default::default(),
        }
    }
    fn var(&self, n: VName) -> Result<ValueRef> {
        let Some(&v) = self.values.get(&n) else {
            return Err(invalid(format!("unbound shader operand {n:?}")));
        };
        Ok(v)
    }
    fn value(&self, b: &mut FuncBuilder, x: SubExp) -> Result<ValueRef> {
        match x {
            SubExp::Constant(p) => primitive::literal(b, p),
            SubExp::Var(n) => self.var(n),
        }
    }
    fn extent(&self, b: &mut FuncBuilder, x: SubExp) -> Result<ValueRef> {
        let v = self.value(b, x)?;
        Ok(b.integer_cast(v, &types::u32())?)
    }
    fn inputs(&mut self, b: &mut FuncBuilder, f: &FunDef<GpuMem>, abi: &EntryInterface) -> Result<()> {
        if abi.inputs.len() != abi.params.len() {
            return Err(invalid("shader parameter arity"));
        }
        for (i, ((n, logical), input)) in abi.params.iter().zip(&abi.inputs).enumerate() {
            let value = if let Some(binding) = input.storage_binding() {
                let view = b.input_view(binding, &input.ty)?;
                if types::strip_existentials(logical).is_array() {
                    view
                } else {
                    b.read_element(view, ValueRef::u32(0), logical)?
                }
            } else {
                let param = b.get_param(i).into();
                if input.ty.is_array() {
                    param
                } else {
                    b.storage_cast(param, logical)?
                }
            };
            self.values.insert(*n, value);
            if let Some(param) = f.params.iter().find(|p| p.name == *n) {
                if let MemInfo::MemArray { memory, .. } = &param.dec {
                    self.arrays.insert(*n, memory.clone());
                    self.values.insert(memory.block, value);
                }
            }
        }
        for (&n, expr) in &abi.dimensions {
            let expr = match expr {
                ScalarExpr::Apply { op, args, .. } if op == "to-u32" && args.len() == 1 => &args[0],
                _ => expr,
            };
            let v = match expr {
                ScalarExpr::U32(x) => ValueRef::u32(*x),
                ScalarExpr::BufferLength { source, .. } | ScalarExpr::InputDimension { source, .. } => {
                    let ScalarSource::Binding { set, binding } = source else {
                        return Err(invalid("array dimension binding"));
                    };
                    let Some(i) = abi.inputs.iter().position(|input| {
                        input.storage_binding() == Some(crate::BindingRef::new(*set, *binding))
                    }) else {
                        return Err(invalid("array dimension input"));
                    };
                    let view = self.var(abi.params[i].0)?;
                    let mut length = b.array_length(view)?;
                    if let ScalarExpr::BufferLength { stride, .. } = expr {
                        if let Some(step) =
                            abi.inputs[i].ty.elem_type().and_then(crate::ssa::layout::storage_elem_stride)
                        {
                            if *stride > step && step > 0 {
                                length = b.binary(
                                    crate::op::BinaryOperator::Divide,
                                    length,
                                    ValueRef::u32(stride / step),
                                    &types::u32(),
                                )?;
                            }
                        }
                    }
                    if let ScalarExpr::InputDimension { axis, dimensions, .. } = expr {
                        for (j, dim) in dimensions.iter().enumerate() {
                            if *axis != j {
                                let Some(d) = dim else {
                                    return Err(invalid("multiple unknown shader dimensions"));
                                };
                                length = b.binary(
                                    crate::op::BinaryOperator::Divide,
                                    length,
                                    ValueRef::u32((*d).max(1)),
                                    &types::u32(),
                                )?;
                            }
                        }
                    }
                    length
                }
                _ => return Err(invalid(format!("shader dimension {expr:?}"))),
            };
            self.values.insert(n, v);
        }
        Ok(())
    }
}
fn builder(abi: &EntryInterface) -> FuncBuilder {
    let mut b = FuncBuilder::new(abi.inputs.iter().map(|i| i.ty.clone()).collect(), types::unit());
    b.track_buffer_accesses();
    b
}
fn finish(
    mut b: FuncBuilder,
    abi: &EntryInterface,
    id: EntryId,
    name: String,
    execution_model: ExecutionModel,
    outputs: Vec<EntryOutput>,
    mut storage_bindings: Vec<StorageBindingDecl>,
) -> Result<EntryPoint> {
    b.terminate(Terminator::Return(None))?;
    let mut accesses = b.take_buffer_accesses();
    storage_bindings.retain(|s| accesses.contains_key(&s.binding));
    for input in &abi.inputs {
        if input.storage_binding().is_none() {
            if let Some(slot) = input.descriptor_binding() {
                accesses.entry(slot).or_insert(ResourceAccess::Read);
            }
        }
    }
    Ok(EntryPoint {
        id,
        name,
        execution_model,
        body: b.finish()?,
        parameter_inputs: (0..abi.inputs.len()).map(|i| vec![i]).collect(),
        inputs: abi.inputs.clone(),
        outputs,
        storage_bindings,
        stage_descriptor_storage_accesses: accesses,
        pipeline_storage_accesses: Default::default(),
        span: Span::generated(),
    })
}

impl Context<'_> {
    fn helper(&self, f: &FunDef<GpuMem>) -> Result<Function> {
        let mut shader = Shader::new(self);
        let params = f.params.iter().map(|p| self.ty(p.name, &p.dec)).collect::<Result<Vec<_>>>()?;
        let mut results = vec![];
        for (dec, _) in &f.return_types {
            let MemInfo::MemPrim(p) = dec else {
                return Err(invalid("non-scalar helper return"));
            };
            results.push(primitive::ty(*p));
        }
        let result = match results.as_slice() {
            [] => types::unit(),
            [t] => t.clone(),
            _ => types::tuple(results),
        };
        let mut b = FuncBuilder::new(params, result);
        for (i, param) in f.params.iter().enumerate() {
            shader.values.insert(param.name, b.get_param(i).into());
        }
        shader.stms(&mut b, &self.module.program.constants)?;
        let values = shader.body(&mut b, &f.body)?;
        let value = b.pack(values)?;
        b.terminate(Terminator::Return(Some(value)))?;
        Ok(Function {
            id: self.function(&f.name)?,
            name: f.name.clone(),
            body: b.finish()?,
            linkage_name: None,
            span: Span::generated(),
        })
    }
    fn draw(&self, i: usize) -> Result<GraphicsInvocation> {
        let meta = &self.module.metadata;
        let Some(stage) = meta.invocations.get(i) else {
            return Err(invalid("draw invocation"));
        };
        let draw = stage.draw.try_map_buffers(|operand| match operand {
            DrawBufferOperand::Input(input) => Ok(input.clone()),
            DrawBufferOperand::Result { entry, slot } => {
                let Some(owner) = meta.producers.get(entry) else {
                    return Err(invalid("draw producer"));
                };
                let Some(abi) =
                    self.module.entries.get(owner).filter(|e| matches!(e.stage, Stage::Compute))
                else {
                    return Err(invalid("draw entry"));
                };
                let Some(output) = abi.outputs.get(*slot) else {
                    return Err(invalid("draw output slot"));
                };
                let name = output_buffer_name(&format!("{owner}_compute"), *slot, abi.outputs.len() > 1);
                Ok(DrawBufferRef {
                    name: name.clone(),
                    resource: Some(name),
                    set: output.binding.set,
                    binding: output.binding.binding,
                    elements: None,
                })
            }
        })?;
        Ok(GraphicsInvocation {
            topology: stage.topology,
            raster_state: stage.raster_state,
            fragment_state: stage.fragment_state,
            draw,
        })
    }
}
pub(super) fn lower(module: Module, target: CodegenTarget) -> Result<Elaborated> {
    let mut function_ids = IdSource::new();
    let ids = module
        .program
        .functions
        .iter()
        .filter(|f| !module.entries.contains_key(&f.name))
        .map(|f| (f.name.clone(), function_ids.next_id()))
        .collect();
    let cx = Context { module: &module, ids };
    let mut functions = Vec::new();
    let mut publisher = ModulePublisher::default();
    let mut ids = IdSource::new();
    let mut next = module.first_scratch_binding;
    let mut graphics = std::collections::BTreeMap::new();
    for f in &module.program.functions {
        let Some(abi) = module.entries.get(&f.name) else {
            functions.push(cx.helper(f)?);
            continue;
        };
        match &abi.stage {
            Stage::Empty | Stage::Compute => {
                host::compute(&cx, f, abi, &mut publisher, &mut ids, &mut next)?
            }
            Stage::Vertex {
                operation,
                draw,
                outputs,
            }
            | Stage::Fragment {
                operation,
                draw,
                outputs,
            } => {
                let (model, suffix, slot) = if matches!(abi.stage, Stage::Vertex { .. }) {
                    (ExecutionModel::Vertex, "vertex", 0)
                } else {
                    (ExecutionModel::Fragment, "fragment", 1)
                };
                let mut b = builder(abi);
                let mut shader = Shader::new(&cx);
                shader.inputs(&mut b, f, abi)?;
                shader.stms(&mut b, &module.program.constants)?;
                let values = shader.body(&mut b, &f.body)?;
                for (i, o) in outputs.iter().enumerate() {
                    let value = match values.as_slice() {
                        [v] if outputs.len() > 1 => b.project_field(*v, i as u32, &o.ty)?,
                        _ => {
                            let Some(&v) = values.get(i) else {
                                return Err(invalid("graphics result arity"));
                            };
                            v
                        }
                    };
                    b.write_output(i, o.ty.clone(), value)?;
                }
                let entry = finish(
                    b,
                    abi,
                    ids.next_id(),
                    format!("{}_{suffix}", f.name),
                    model,
                    outputs.clone(),
                    vec![],
                )?;
                // Each stage imports its own copy of the invocation descriptor.
                // The owner and operation identify the draw across stages.
                let pair = graphics.entry((&abi.owner, *operation)).or_insert([None, None]);
                if pair[slot].replace((entry, *draw)).is_some() {
                    return Err(invalid("duplicate draw stage"));
                }
            }
        }
    }
    for ((owner, operation), pair) in graphics {
        let [Some((vs, vertex)), Some((fs, fragment))] = pair else {
            return Err(invalid("unpaired draw stages"));
        };
        let invocation = cx.draw(vertex)?;
        if invocation != cx.draw(fragment)? {
            return Err(invalid("inconsistent draw stage invocations"));
        }
        publisher.add_draw(owner.clone(), operation, invocation, vs, fs)?;
    }
    let (entries, pipeline) = publisher.finish()?;
    Ok(Elaborated::from_parts(
        functions,
        entries,
        BackendGlobal { pipeline, target },
    ))
}
