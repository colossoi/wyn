//! Import typed TLC into flat operation, region, and value relationships.
use super::bindings::Bindings;
use super::dataflow::ir::{self, Bounds, Code, Name, OperationId, Parameter, RegionId};
use super::payload::Payload;
use super::representation::native_type;
use super::{fusion, output_error, OptimizeError};
use crate::ast::Span;
use crate::builtins::{by_id, catalog, BuiltinId, Purity};
use crate::destination::Destination;
use crate::egglog::graph::CollectiveInput;
use crate::egglog::graph::DestinationSite;
use crate::egglog::graph::Formula;
use crate::egglog::graph::{ArgumentSite, Graph, ScalarExpressionId, State};
use crate::egglog::graph::{Dimension, IterationDomain};
use crate::egglog::graph::{OutputBinding, ParallelResults};
use crate::op::BinaryOperator;
use crate::tlc::data::{ExplicitCapturesPayload, ExplicitClosurePayload};
use crate::tlc::stage::OwnershipApplied;
use crate::tlc::Producer;
use crate::tlc::{
    self, extract_lambda_params_ref, ArrayExpr, DefMeta, LoopKind, SoacBody, SoacOp, TermKind, VarRef,
};
use crate::types::{self, extract_function_signature, strip_existentials, Diet, Type, TypeExt, TypeName};
use crate::{LookupMap, LookupSet, SymbolId};
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, IntoValues, RawValues, Value, Write};
use smallvec::SmallVec;
use wyn_base::{IdSource, Interner};

#[cfg(test)]
#[path = "from_tlc_tests.rs"]
mod tests;

pub(super) type Term = tlc::Term<ExplicitClosurePayload, ExplicitCapturesPayload>;
type Callback = SoacBody<ExplicitClosurePayload, ExplicitCapturesPayload>;
type SourceArray = ArrayExpr<ExplicitClosurePayload, ExplicitCapturesPayload>;
type Operator = SoacOp<ExplicitClosurePayload, ExplicitCapturesPayload>;
mod bounded_loop;
mod flatmap;
mod layout;
use layout::Layout;

pub(super) fn import(source: &OwnershipApplied) -> Result<(Graph, Interner<i64, SymbolId>), OptimizeError> {
    let mut graph = fusion::new_graph()?;
    graph.set_destinations(source.destinations().clone());
    let mut symbols = Interner::default();
    graph.update(|sink| {
        let mut import = Import {
            sink,
            symbols: &mut symbols,
            source,
            names: IdSource::new(),
            statements: IdSource::new(),
            regions: IdSource::new(),
            domains: IdSource::new(),
            bindings: Bindings::default(),
            layouts: LookupMap::new(),
            transpose_functions: layout::transpose_functions(source),
            span: Span::generated(),
        };
        Ok(import.program())
    })??;
    super::dataflow::edit::intern_scalars(&mut graph)?;
    Ok((graph, symbols))
}
#[derive(Clone)]
struct Leaf {
    name: Value,
    info: Value,
    ty: Type,
}

#[derive(Clone)]
enum Imported<'source> {
    Leaf(Leaf),
    Callable(&'source Term, Vec<Imported<'source>>),
}

struct Scope {
    region: RegionId,
    statements: Vec<OperationId>,
    parameters: Vec<Parameter>,
}

struct Domain {
    key: Value,
    parameters: Vec<Parameter>,
}

enum Clause {
    Collect(Vec<Name>),
    Compact {
        predicate: Value,
        values: Vec<Name>,
    },
    Contribute(Vec<Name>),
    Fold {
        kind: Value,
        scan: bool,
        neutral: Vec<Name>,
        combine: RegionId,
        values: Vec<Name>,
    },
}

struct AccumulatorInput {
    array: Value,
    policy: Value,
    combine: Option<RegionId>,
}

struct Import<'graph, 'db, 'operations, 'ids, 'source> {
    sink: State<'graph, 'db, 'operations>,
    symbols: &'ids mut Interner<i64, SymbolId>,
    source: &'source OwnershipApplied,
    names: IdSource<i64>,
    statements: IdSource<i64>,
    regions: IdSource<i64>,
    domains: IdSource<i64>,
    bindings: Bindings<SymbolId, Imported<'source>>,
    layouts: LookupMap<Value, Layout>,
    transpose_functions: LookupSet<SymbolId>,
    span: Span,
}

impl<'source> Import<'_, '_, '_, '_, 'source> {
    fn scope(&mut self) -> Result<Scope, OptimizeError> {
        let id = self.regions.next_id();
        Ok(Scope {
            region: RegionId(self.node("RegionId", id)?),
            statements: Vec::new(),
            parameters: Vec::new(),
        })
    }

    fn region(&mut self, scope: Scope, yields: &[Name]) -> Result<RegionId, OptimizeError> {
        ir::place_region(&mut self.sink, scope.region, &scope.statements)?;
        ir::parameters(&mut self.sink, scope.region, &scope.parameters)?;
        ir::yields(&mut self.sink, scope.region, yields)?;
        Ok(scope.region)
    }

    fn read_destination(
        &mut self,
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let ty = self.sink.destination_type(destination)?;
        let info = self.value_info(&ty)?;
        let name = self.fresh("ValueId")?;
        self.sink.set_value_destination(name, info, destination.clone())?;
        let operation = self.operation(Code::Read, &[])?;
        self.sink.set_destination(DestinationSite::Operation(operation.0), destination.clone())?;
        self.statement(vec![Name::Value(name)], operation, scope)?;
        Ok(Imported::Leaf(Leaf { name, info, ty }))
    }

    fn product(
        &mut self,
        fields: Vec<Leaf>,
        ty: Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let destination = self.sink.allocate_destination(ty);
        for (index, field) in fields.into_iter().enumerate() {
            let child = self.sink.project_destination(&destination, index)?;
            self.initialize(&child, Imported::Leaf(field), scope)?;
        }
        self.read_destination(&destination, scope)
    }

    fn initialize(
        &mut self,
        destination: &Destination,
        value: Imported<'source>,
        scope: &mut Scope,
    ) -> Result<(), OptimizeError> {
        let value = Self::leaf(value)?;
        if self.sink.value_destination(value.name)?.as_ref() == Some(destination) {
            return Ok(());
        }
        let expected = self.sink.destination_type(destination)?;
        if native_type(&value.ty) != expected {
            return Err(output_error(format!(
                "initializer type {:?} differs from destination {expected:?}",
                value.ty
            )));
        }
        let operation = self.operation(Code::Initialize, &[Name::Value(value.name)])?;
        self.sink.set_destination(DestinationSite::Operation(operation.0), destination.clone())?;
        self.statement(Vec::new(), operation, scope)
    }

    fn visit_into(
        &mut self,
        term: &'source Term,
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<(), OptimizeError> {
        match &term.kind {
            TermKind::Let { name, rhs, body, .. } => {
                let value = self.visit(rhs, scope)?;
                let checkpoint = self.bindings.checkpoint();
                self.bindings.insert(*name, value);
                let result = self.visit_into(body, destination, scope);
                self.bindings.restore(checkpoint);
                result
            }
            TermKind::Coerce { inner, target_ty } if inner.ty == *target_ty => {
                self.visit_into(inner, destination, scope)
            }
            TermKind::Produce {
                operation: Producer::Product(fields),
                ..
            } => {
                for (index, field) in fields.iter().enumerate() {
                    let field_destination = self.sink.project_destination(destination, index)?;
                    self.visit_into(field, &field_destination, scope)?;
                }
                Ok(())
            }
            TermKind::Produce {
                operation: Producer::Array(ArrayExpr::Literal(elements)),
                ..
            } => self.initialize_elements(elements, destination, scope),
            TermKind::Produce {
                operation: Producer::Call { func, args },
                ..
            } => {
                let result = self.apply(func, args, &term.ty, destination, scope)?;
                self.initialize(destination, result, scope)
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            }
            | TermKind::Produce {
                operation:
                    Producer::Branch {
                        cond,
                        then_branch,
                        else_branch,
                    },
                ..
            } => {
                let condition = self.atom(cond, scope)?;
                let operation = self.operation(Code::Branch, &[Name::Value(condition)])?;
                self.sink.set_destination(DestinationSite::Operation(operation.0), destination.clone())?;
                for (edge, arm) in [then_branch, else_branch].into_iter().enumerate() {
                    let mut child = self.scope()?;
                    self.sink
                        .set_destination(DestinationSite::Region(child.region.0), destination.clone())?;
                    self.visit_into(arm, destination, &mut child)?;
                    let child = self.region(child, &[])?;
                    self.sink.set_control(operation.0, edge as i64, child.0);
                }
                self.statement(Vec::new(), operation, scope)
            }
            _ => {
                let result = self.visit(term, scope)?;
                self.initialize(destination, result, scope)
            }
        }
    }

    fn node(&mut self, name: &str, values: impl IntoValues) -> Result<Value, OptimizeError> {
        Ok(self.sink.add(name, values)?)
    }

    fn unit(&mut self, name: &str) -> Result<Value, OptimizeError> {
        self.node(name, RawValues(Vec::new()))
    }

    fn vector(&mut self, values: Vec<Value>) -> Value {
        self.sink.container_to_value(VecContainer {
            data: values,
            do_rebuild: true,
        })
    }

    fn fresh(&mut self, constructor: &str) -> Result<Value, OptimizeError> {
        let id = self.names.next_id();
        self.node(constructor, id)
    }

    fn binding(&self, leaf: &Leaf) -> Name {
        Name::Value(leaf.name)
    }

    fn operation(&mut self, code: Code, inputs: &[Name]) -> Result<OperationId, OptimizeError> {
        let id = self.statements.next_id();
        let operation = ir::operation(&mut self.sink, id, code, inputs)?;
        if !self.span.is_generated() {
            self.sink.set_span(operation.0, self.span)?;
        }
        Ok(operation)
    }

    fn statement(
        &mut self,
        pattern: Vec<Name>,
        expression: OperationId,
        scope: &mut Scope,
    ) -> Result<(), OptimizeError> {
        ir::outputs(&mut self.sink, expression, &pattern)?;
        scope.statements.push(expression);
        Ok(())
    }

    fn function_name(&mut self, symbol: SymbolId) -> Result<Value, OptimizeError> {
        let id = self.symbols.intern(&symbol);
        let Some(name) = self.source.symbols.get(symbol) else {
            return Err(output_error("function has no source name"));
        };
        let linkage = self
            .source
            .defs
            .iter()
            .find(|definition| definition.name == symbol)
            .and_then(
                |definition| match extract_lambda_params_ref(&definition.body).0.kind {
                    TermKind::Extern(ref linkage) => Some(linkage.as_str()),
                    _ => None,
                },
            )
            .unwrap_or(name.as_str());
        self.node("FunctionId", (id, linkage))
    }

    fn resolve(&mut self, symbol: SymbolId) -> Result<Imported<'source>, OptimizeError> {
        if let Some(value) = self.bindings.get(&symbol) {
            return Ok(value.clone());
        }
        let Some(definition) = self.source.defs.iter().find(|definition| definition.name == symbol) else {
            return Err(output_error(format!("unbound source symbol {symbol:?}")));
        };
        Ok(Imported::Callable(&definition.body, Vec::new()))
    }

    fn leaf(value: Imported<'source>) -> Result<Leaf, OptimizeError> {
        let Imported::Leaf(leaf) = value else {
            return Err(output_error("expected one primitive or array value"));
        };
        Ok(leaf)
    }

    fn atom(&mut self, term: &'source Term, scope: &mut Scope) -> Result<Value, OptimizeError> {
        let value = Self::leaf(self.visit(term, scope)?)?;
        Ok(value.name)
    }

    fn primitive_type(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        let name = match strip_existentials(ty) {
            Type::Constructed(TypeName::Int(8), _) => "I8",
            Type::Constructed(TypeName::Int(16), _) => "I16",
            Type::Constructed(TypeName::Int(32), _) => "I32",
            Type::Constructed(TypeName::Int(64), _) => "I64",
            Type::Constructed(TypeName::UInt(8), _) => "U8",
            Type::Constructed(TypeName::UInt(16), _) => "U16",
            Type::Constructed(TypeName::UInt(32), _) => "U32",
            Type::Constructed(TypeName::UInt(64), _) => "U64",
            Type::Constructed(TypeName::Float(16), _) => "F16",
            Type::Constructed(TypeName::Float(32), _) => "F32",
            Type::Constructed(TypeName::Float(64), _) => "F64",
            Type::Constructed(TypeName::Bool, _) => "Bool",
            Type::Constructed(TypeName::Unit, _) => "UnitType",
            _ => {
                return Err(output_error(format!(
                    "memory scalar type is not primitive: {ty:?}"
                )));
            }
        };
        self.unit(name)
    }

    fn element(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = strip_existentials(ty)
        {
            let elements = fields.iter().map(|ty| self.element(ty)).collect::<Result<Vec<_>, _>>()?;
            let elements = self.vector(elements);
            return self.node("ProductElement", elements);
        }
        if ty.is_mat() {
            let (Some(element), Some(rows), Some(columns)) = (ty.elem_type(), ty.mat_rows(), ty.mat_cols())
            else {
                return Err(output_error("matrix dimensions missing"));
            };
            let primitive = self.primitive_type(element)?;
            return self.node("MatrixElement", (primitive, rows as i64, columns as i64));
        }
        if let Some(size) = ty.vec_size() {
            let Some(element) = ty.elem_type() else {
                return Err(output_error("vector element type missing"));
            };
            let primitive = self.primitive_type(element)?;
            self.node("VectorElement", (primitive, size as i64))
        } else {
            let primitive = self.primitive_type(ty)?;
            self.node("ScalarElement", primitive)
        }
    }

    fn resource_type(&mut self, ty: &Type) -> Result<Option<Value>, OptimizeError> {
        Ok(match strip_existentials(ty) {
            Type::Constructed(TypeName::Texture2D, _) => Some(self.unit("TextureType")?),
            Type::Constructed(TypeName::Sampler, _) => Some(self.unit("SamplerType")?),
            Type::Constructed(TypeName::StorageTexture, _) => {
                let Some(binding) = types::storage_image_buffer(ty) else {
                    return Err(output_error("storage image has no resource identity"));
                };
                Some(self.node("ImageType", binding.0 as i64)?)
            }
            _ => None,
        })
    }

    fn literal(
        &mut self,
        ty: &Type,
        bits: i64,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let code = Code::Constant { ty: ty.clone(), bits };
        let info = self.value_info(ty)?;
        let (expression, fresh) = self.sink.intern_scalar(scope.region.0, code.clone(), &[], info);
        let value = self.scalar_leaf(expression, ty, info, fresh)?;
        if fresh {
            let operation = self.operation(code, &[])?;
            self.statement(vec![Name::Value(value.name)], operation, scope)?;
            self.sink.bind_scalar(operation.0, expression)?;
        }
        Ok(Imported::Leaf(value))
    }

    fn primitive(
        &mut self,
        payload: Payload,
        atoms: Vec<Value>,
        ty: &Type,
        pure: bool,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let scalar = ty.as_tensor().map_or(ty, |tensor| tensor.elem);
        let pure = pure
            || (matches!(
                payload,
                Payload::Binary(BinaryOperator::Divide | BinaryOperator::Remainder)
            ) && matches!(scalar, Type::Constructed(TypeName::Float(_), _)));
        let repeatable = match payload {
            Payload::Binary(_) => true,
            Payload::Intrinsic { id, overload } => {
                let builtin = by_id(id);
                let Some(overload) = builtin.overloads().get(overload) else {
                    return Err(output_error("invalid builtin overload"));
                };
                builtin.raw.purity == Purity::Pure && overload.lowering.is_reusable()
            }
            _ => pure,
        };
        let code = Code::Scalar(payload);
        let info = self.value_info(ty)?;
        let inputs: Vec<_> = atoms.into_iter().map(Name::Value).collect();
        let lane_dependent = if let Payload::Intrinsic { id, .. } = payload {
            let known = catalog().known();
            [
                known.thread_id,
                known.thread_id_y,
                known.thread_id_z,
                known.local_id,
                known.workgroup_id,
                known.num_workgroups,
            ]
            .contains(&id)
        } else {
            false
        };
        let (value, expression) = if pure && repeatable && !lane_dependent {
            let values = inputs
                .iter()
                .map(|input| input.fact(&mut self.sink))
                .collect::<Result<SmallVec<[Value; 2]>, _>>()?;
            let (expression, fresh) = self.sink.intern_scalar(scope.region.0, code.clone(), &values, info);
            let value = self.scalar_leaf(expression, ty, info, fresh)?;
            if !fresh {
                return Ok(Imported::Leaf(value));
            }
            (value, Some(expression))
        } else {
            (self.typed_leaf(ty, info)?, None)
        };
        let operation = self.operation(code, &inputs)?;
        if pure {
            self.sink.add("DiscardableOperation", operation.0)?;
        } else {
            self.sink.add("OrderedOperation", operation.0)?;
        }
        if repeatable {
            self.sink.add("RepeatableOperation", operation.0)?;
        }
        if lane_dependent {
            self.sink.add("LaneDependentOperation", operation.0)?;
        }
        self.statement(vec![Name::Value(value.name)], operation, scope)?;
        if let Some(expression) = expression {
            self.sink.bind_scalar(operation.0, expression)?;
        }
        Ok(Imported::Leaf(value))
    }

    fn scalar_leaf(
        &mut self,
        expression: ScalarExpressionId,
        ty: &Type,
        info: Value,
        fresh: bool,
    ) -> Result<Leaf, OptimizeError> {
        let name = self.node("ScalarValue", expression.index())?;
        if fresh {
            self.sink.set_value_type(name, info, strip_existentials(ty).clone())?;
        }
        Ok(Leaf {
            name,
            info,
            ty: strip_existentials(ty).clone(),
        })
    }

    fn index(&mut self, term: &'source Term, scope: &mut Scope) -> Result<Value, OptimizeError> {
        let leaf = Self::leaf(self.visit(term, scope)?)?;
        self.node("IndexValue", leaf.name)
    }

    fn apply(
        &mut self,
        function: &'source Term,
        arguments: &'source [Term],
        ty: &Type,
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let arguments =
            arguments.iter().map(|arg| self.visit(arg, scope)).collect::<Result<Vec<_>, _>>()?;
        if let TermKind::Var(VarRef::Symbol(symbol)) = function.kind {
            if !self.bindings.contains_key(&symbol) {
                return self.call(symbol, arguments, ty, destination, scope);
            }
        }
        let Imported::Callable(function, captures) = self.visit(function, scope)? else {
            return Err(output_error("application target is not callable"));
        };
        self.apply_value(function, arguments, captures, ty, destination, scope)
    }

    fn apply_value(
        &mut self,
        function: &'source Term,
        mut arguments: Vec<Imported<'source>>,
        captures: Vec<Imported<'source>>,
        ty: &Type,
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        arguments.extend(captures);
        if matches!(function.kind, TermKind::Lambda(_)) {
            let (body, params) = extract_lambda_params_ref(function);
            if params.len() != arguments.len() {
                return Err(output_error("call argument count differs from parameter count"));
            }
            let checkpoint = self.bindings.checkpoint();
            for ((name, _), argument) in params.iter().zip(arguments) {
                self.bindings.insert(*name, argument);
            }
            let result = self.visit_into(body, destination, scope);
            self.bindings.restore(checkpoint);
            result?;
            return self.read_destination(destination, scope);
        }
        if matches!(&function.kind,
            TermKind::Var(VarRef::Builtin { id, .. }) if *id == catalog().known().record_with)
        {
            let [base, index, update]: [Imported<'source>; 3] = arguments
                .try_into()
                .map_err(|_| output_error("record update requires base, field, and replacement"))?;
            let base = Self::leaf(base)?;
            let index = Self::leaf(index)?;
            let Some(index) = self.sink.constant(index.name)?.and_then(|n| usize::try_from(n).ok()) else {
                return Err(output_error("record update requires a constant field"));
            };
            let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
                strip_existentials(ty)
            else {
                return Err(output_error("record update requires a product destination"));
            };
            if index >= fields.len() {
                return Err(output_error("record update field is out of bounds"));
            }
            for (field, ty) in fields.iter().enumerate() {
                let value = if field == index {
                    update.clone()
                } else {
                    Imported::Leaf(self.project(&base, field, ty, scope)?)
                };
                let target = self.sink.project_destination(destination, field)?;
                self.initialize(&target, value, scope)?;
            }
            return self.read_destination(destination, scope);
        }
        let (payload, pure) = match &function.kind {
            TermKind::BinOp(operator) => (Payload::Binary(operator.op), operator.op.is_speculatable()),
            TermKind::UnOp(operator) => (Payload::Unary(operator.op), true),
            TermKind::Var(VarRef::Builtin { id, overload_idx }) => {
                if let Some(value) = self.array_builtin(*id, &arguments, ty, scope)? {
                    return Ok(value);
                }
                let builtin = by_id(*id);
                let Some(overload) = builtin.overloads().get(*overload_idx) else {
                    return Err(output_error("invalid builtin overload"));
                };
                (
                    Payload::Intrinsic {
                        id: *id,
                        overload: *overload_idx,
                    },
                    builtin.raw.purity == Purity::Pure && overload.lowering.is_speculatable(),
                )
            }
            TermKind::Var(VarRef::Symbol(symbol)) => {
                return self.call(*symbol, arguments, ty, destination, scope);
            }
            _ => return Err(output_error("non-callable source expression")),
        };
        let mut atoms = Vec::new();
        for argument in arguments {
            let leaf = Self::leaf(argument)?;
            if leaf.ty.is_array() {
                return Err(output_error(
                    "array operation was not normalized to memory statements",
                ));
            }
            atoms.push(leaf.name);
        }
        self.primitive(payload, atoms, ty, pure, scope)
    }

    fn logical_type(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        let ty = strip_existentials(ty);
        if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = ty {
            let fields = fields.iter().map(|ty| self.logical_type(ty)).collect::<Result<Vec<_>, _>>()?;
            let fields = self.vector(fields);
            return self.node("ProductType", fields);
        }
        if ty.is_array() {
            let Some(element) = ty.elem_type() else {
                return Err(output_error("array element type missing"));
            };
            let element = self.logical_type(element)?;
            let ownership = self.unit(if ty.array_variant().is_some_and(types::is_array_variant_view) {
                "StorageArray"
            } else {
                "ValueArray"
            })?;
            let Some(dimensions) = ty.array_dims() else {
                return Err(output_error("array dimensions missing"));
            };
            let mut extents = Vec::new();
            for dimension in dimensions {
                let extent = match dimension {
                    Type::Constructed(TypeName::Size(size), _) => self.node(
                        "FixedExtent",
                        i64::try_from(*size).map_err(|_| output_error("array extent exceeds i64"))?,
                    )?,
                    _ => self.unit("UnspecifiedExtent")?,
                };
                extents.push(extent);
            }
            let extents = self.vector(extents);
            return self.node("ArrayType", (ownership, extents, element));
        }
        if let Some(resource) = self.resource_type(ty)? {
            return self.node("ResourceValue", resource);
        }
        let element = self.element(ty)?;
        self.node("ElementValue", element)
    }

    fn value_info(&mut self, ty: &Type) -> Result<Value, OptimizeError> {
        let ty = strip_existentials(ty);
        if ty.is_array()
            || matches!(
                strip_existentials(ty),
                Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)
            )
        {
            let ty = self.logical_type(ty)?;
            self.node("LogicalValue", ty)
        } else if let Some(resource) = self.resource_type(ty)? {
            self.node("ResourceInfo", resource)
        } else {
            let element = self.element(ty)?;
            self.node("ScalarInfo", element)
        }
    }

    fn scalar(&mut self, ty: &Type) -> Result<Leaf, OptimizeError> {
        let info = self.value_info(ty)?;
        self.typed_leaf(ty, info)
    }

    fn parameter(&mut self, ty: &Type) -> Result<Leaf, OptimizeError> {
        let ty = strip_existentials(ty);
        if !ty.is_array() && !matches!(ty, Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), _)) {
            return self.scalar(ty);
        }
        let info = self.value_info(ty)?;
        let name = self.fresh("ValueId")?;
        let destination = self.sink.allocate_destination(ty.clone());
        self.sink.set_value_destination(name, info, destination)?;
        Ok(Leaf {
            name,
            info,
            ty: native_type(ty),
        })
    }

    fn typed_leaf(&mut self, ty: &Type, info: Value) -> Result<Leaf, OptimizeError> {
        let ty = strip_existentials(ty);
        let name = self.fresh("ValueId")?;
        self.sink.set_value_type(name, info, strip_existentials(ty).clone())?;
        Ok(Leaf {
            name,
            info,
            ty: native_type(ty),
        })
    }

    fn diet(&mut self, diet: &Diet) -> Result<Value, OptimizeError> {
        if diet.is_consuming_at_root() {
            return self.unit("Consume");
        }
        if let Diet::Aggregate { components, .. } = diet {
            let fields = components.iter().map(|diet| self.diet(diet)).collect::<Result<Vec<_>, _>>()?;
            let fields = self.vector(fields);
            return self.node("ProductDiet", fields);
        }
        self.unit("Observe")
    }

    fn emit(
        &mut self,
        expression: OperationId,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let value = self.parameter(ty)?;
        if let Some(destination) = self.sink.value_destination(value.name)? {
            self.sink.set_destination(DestinationSite::Operation(expression.0), destination)?;
        }
        let binding = self.binding(&value);
        self.statement(vec![binding], expression, scope)?;
        Ok(Imported::Leaf(value))
    }

    fn program(&mut self) -> Result<(), OptimizeError> {
        if !self.source.defs.iter().any(|definition| matches!(definition.meta, DefMeta::EntryPoint(_))) {
            self.sink.set("RetainAllFunctions", RawValues(Vec::new()), true)?;
        }
        for definition in &self.source.defs {
            let name = self.function_name(definition.name)?;
            self.sink.set("InvocationEntry", name, false)?;
            let (body, source_params) = extract_lambda_params_ref(&definition.body);
            let checkpoint = self.bindings.checkpoint();
            let mut params = Vec::new();
            let (external_params, result_type) = if matches!(&body.kind, TermKind::Extern(_)) {
                extract_function_signature(&body.ty)
            } else {
                (Vec::new(), body.ty.clone())
            };
            for (i, (symbol, ty)) in source_params.iter().enumerate() {
                let value = self.parameter(ty)?;
                let diet = self.diet(&definition.param_diets.get(i).cloned().unwrap_or_default())?;
                params.push(Parameter {
                    name: self.binding(&value),
                    info: value.info,
                    diet,
                });
                self.bindings.insert(*symbol, Imported::Leaf(value));
            }
            for (i, ty) in external_params.iter().enumerate() {
                let value = self.parameter(ty)?;
                let diet = self.diet(&definition.param_diets.get(i).cloned().unwrap_or_default())?;
                params.push(Parameter {
                    name: self.binding(&value),
                    info: value.info,
                    diet,
                });
            }
            let destination = match &definition.body.kind {
                TermKind::Lambda(lambda) => lambda.destination.clone(),
                _ => self.sink.allocate_destination(result_type),
            };
            if matches!(&body.kind, TermKind::Extern(_)) {
                let mut parameters = Vec::with_capacity(params.len());
                for parameter in params {
                    let Name::Value(name) = parameter.name else {
                        return Err(output_error("external parameter is an accumulator capability"));
                    };
                    parameters.push(super::graph::ExternalParameter {
                        name,
                        info: parameter.info,
                        diet: parameter.diet,
                    });
                }
                self.sink.set_external(name, parameters);
                self.sink.set_destination(DestinationSite::External(name), destination.clone())?;
                let behavior = self.unit("MayTrapCall")?;
                self.sink.set("FunctionBehavior", name, behavior)?;
            } else {
                let mut scope = Scope {
                    parameters: params,
                    ..self.scope()?
                };
                self.sink.set_destination(DestinationSite::Region(scope.region.0), destination.clone())?;
                self.visit_into(body, &destination, &mut scope)?;
                let body = self.region(scope, &[])?;

                self.sink.set_function_root(name, body.0);
            }
            self.bindings.restore(checkpoint);
            if let DefMeta::EntryPoint(entry) = &definition.meta {
                let id = self.symbols.intern(&definition.name);
                self.sink.set_entry(name, id);
                if entry.declaration.entry_kind != crate::interface::EntryKind::Compute {
                    self.sink.set("InvocationEntry", name, true)?;
                }
                let grid = if let Some(grid) = entry.declaration.compute_dispatch {
                    let groups = [grid.x, grid.y, grid.z]
                        .into_iter()
                        .map(|n| self.node("IndexConstant", i64::from(n)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let one = self.node("IndexConstant", 1_i64)?;
                    let width = self.node("IndexConstant", 128_i64)?;
                    let groups = self.vector(groups);
                    let sizes = self.vector(vec![width, one, one]);
                    self.node("Grid3D", (groups, sizes))?
                } else {
                    self.unit("AutomaticGrid")?
                };
                self.sink.set("EntryGrid", name, grid)?;
            }
        }
        Ok(())
    }

    fn call(
        &mut self,
        symbol: SymbolId,
        arguments: Vec<Imported<'source>>,
        ty: &Type,
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let name = self.function_name(symbol)?;
        let Some(definition) = self.source.defs.iter().find(|definition| definition.name == symbol) else {
            return Err(output_error("call target has no definition"));
        };
        let mut inputs = Vec::new();
        let mut diets = Vec::new();
        for (i, argument) in arguments.into_iter().enumerate() {
            let value = Self::leaf(argument)?;
            inputs.push(self.binding(&value));
            diets.push(self.diet(&definition.param_diets.get(i).cloned().unwrap_or_default())?);
        }
        let operation = self.operation(Code::Call, &inputs)?;
        self.sink.set_call_target(operation.0, name);
        for (index, &diet) in diets.iter().enumerate() {
            self.sink.set("InputDiet", (operation.0, index as i64), diet)?;
        }
        if native_type(ty) != self.sink.destination_type(destination)? {
            return Err(output_error("call destination has the wrong type"));
        }
        self.sink.set_destination(DestinationSite::Operation(operation.0), destination.clone())?;
        self.statement(Vec::new(), operation, scope)?;
        self.read_destination(destination, scope)
    }

    fn visit(
        &mut self,
        term: &'source Term,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let previous = std::mem::replace(&mut self.span, term.span);
        let result = self.visit_term(term, scope);
        self.span = previous;
        result
    }

    fn visit_term(
        &mut self,
        term: &'source Term,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let mut term = term;
        while let TermKind::Coerce { inner, target_ty } = &term.kind {
            if inner.ty != *target_ty {
                break;
            }
            term = inner;
        }
        match &term.kind {
            TermKind::Var(VarRef::Symbol(symbol)) => self.resolve(*symbol),
            TermKind::Let { name, rhs, body, .. } => {
                let value = self.visit(rhs, scope)?;
                let checkpoint = self.bindings.checkpoint();
                self.bindings.insert(*name, value);
                let result = self.visit(body, scope);
                self.bindings.restore(checkpoint);
                result
            }
            TermKind::Coerce { .. } => Err(output_error(
                "type-changing coercion must be lowered to an explicit conversion",
            )),
            TermKind::Produce {
                destination,
                operation: Producer::Product(_) | Producer::Branch { .. },
            } => {
                self.visit_into(term, destination, scope)?;
                self.read_destination(destination, scope)
            }
            TermKind::TupleProj { tuple, idx } => {
                let value = Self::leaf(self.visit(tuple, scope)?)?;
                let atom = value.name;
                if value.ty.is_vec() {
                    let index =
                        u32::try_from(*idx).map_err(|_| output_error("vector projection is too large"))?;
                    self.primitive(Payload::Project(index), vec![atom], &term.ty, true, scope)
                } else {
                    self.project(&value, *idx, &term.ty, scope).map(Imported::Leaf)
                }
            }
            TermKind::Lambda(_)
            | TermKind::BinOp(_)
            | TermKind::UnOp(_)
            | TermKind::Var(VarRef::Builtin { .. }) => Ok(Imported::Callable(term, Vec::new())),
            TermKind::Closure(closure) => {
                let Imported::Callable(function, _) = self.resolve(closure.code)? else {
                    return Err(output_error("closure code is not callable"));
                };
                let captures = closure
                    .captures
                    .iter()
                    .map(|capture| self.visit(capture, scope))
                    .collect::<Result<_, _>>()?;
                Ok(Imported::Callable(function, captures))
            }
            TermKind::Produce {
                destination,
                operation: Producer::Call { func, args },
            } => self.apply(func, args, &term.ty, destination, scope),
            TermKind::IntLit(text) => {
                let bits = text
                    .parse::<i64>()
                    .or_else(|_| text.parse::<u64>().map(|n| n as i64))
                    .map_err(|_| output_error("invalid integer literal"))?;
                self.literal(&term.ty, bits, scope)
            }
            TermKind::FloatLit(number) => {
                let bits = if matches!(
                    strip_existentials(&term.ty),
                    Type::Constructed(TypeName::Float(64), _)
                ) {
                    f64::from(*number).to_bits() as i64
                } else {
                    i64::from(number.to_bits())
                };
                self.literal(&term.ty, bits, scope)
            }
            TermKind::BoolLit(value) => self.literal(&term.ty, i64::from(*value), scope),
            TermKind::UnitLit => self.literal(&term.ty, 0, scope),
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let condition = self.atom(cond, scope)?;
                let mut left = self.scope()?;
                let mut right = self.scope()?;
                let yes = self.visit(then_branch, &mut left)?;
                let no = self.visit(else_branch, &mut right)?;
                let yes = self.region(left, &[self.result(&yes)?])?;
                let no = self.region(right, &[self.result(&no)?])?;
                let expression = self.operation(Code::Branch, &[Name::Value(condition)])?;
                self.sink.set_control(expression.0, 0_i64, yes.0);
                self.sink.set_control(expression.0, 1_i64, no.0);
                self.emit(expression, &term.ty, scope)
            }
            TermKind::Produce {
                destination,
                operation: Producer::Array(ArrayExpr::Literal(elements)),
            } => {
                self.initialize_elements(elements, destination, scope)?;
                self.read_destination(destination, scope)
            }
            TermKind::Produce {
                operation: Producer::Array(array),
                ..
            } => self.array(array, scope),
            TermKind::Index { array, index } => {
                let array = Self::leaf(self.visit(array, scope)?)?;
                let index = self.atom(index, scope)?;
                if array.ty.is_vec() {
                    let array = array.name;
                    self.primitive(Payload::Index, vec![array, index], &term.ty, true, scope)
                } else {
                    let operation = self.index_operation(array.name, index)?;
                    self.emit(operation, &term.ty, scope)
                }
            }
            TermKind::VecLit(fields) => {
                let atoms =
                    fields.iter().map(|field| self.atom(field, scope)).collect::<Result<Vec<_>, _>>()?;
                self.primitive(Payload::Vector, atoms, &term.ty, true, scope)
            }
            TermKind::Produce {
                destination: _,
                operation: Producer::Soac(operator),
            } => self.soac(operator, &term.ty, scope),
            TermKind::Loop { .. } => self.loop_expression(term, scope),
            TermKind::Extern(_) => Err(output_error("external declaration in an expression")),
        }
    }

    fn array_names(
        &mut self,
        arrays: &'source [SourceArray],
        scope: &mut Scope,
    ) -> Result<Vec<Name>, OptimizeError> {
        arrays
            .iter()
            .map(|array| {
                let value = Self::leaf(self.array(array, scope)?)?;
                Ok(Name::Value(value.name))
            })
            .collect()
    }

    fn index_operation(&mut self, source: Value, index: Value) -> Result<OperationId, OptimizeError> {
        self.operation(Code::Index, &[Name::Value(source), Name::Value(index)])
    }

    fn traversal_input(&mut self, source: Value, index: Value) -> Result<OperationId, OptimizeError> {
        self.operation(Code::TraversalInput, &[Name::Value(source), Name::Value(index)])
    }

    fn row_type(ty: &Type) -> Result<Type, OptimizeError> {
        if let Type::Constructed(name @ (TypeName::Tuple(_) | TypeName::Record(_)), fields) =
            strip_existentials(ty)
        {
            let fields = fields.iter().map(Self::row_type).collect::<Result<Vec<_>, _>>()?;
            return Ok(Type::Constructed(name.clone(), fields));
        }
        let Type::Constructed(TypeName::Array, mut fields) = strip_existentials(ty).clone() else {
            return Err(output_error(format!("array input type missing: {ty:?}")));
        };
        if ty.array_rank().is_some_and(|rank| rank > 1) {
            fields.remove(2);
            Ok(Type::Constructed(TypeName::Array, fields))
        } else {
            Ok(fields.remove(0))
        }
    }

    fn iteration(&mut self, input: &Leaf, scope: &mut Scope) -> Result<(Domain, Leaf), OptimizeError> {
        let length = self.operation(Code::Length { axis: 0 }, &[Name::Value(input.name)])?;
        let length = Self::leaf(self.emit(length, &types::i32(), scope)?)?;
        let count = self.node("IndexValue", length.name)?;
        let (domain, mut axes) = self.domain(&[count])?;
        let Some(axis) = axes.pop() else {
            return Err(output_error("iteration domain is missing its axis"));
        };
        Ok((domain, axis))
    }

    fn domain(&mut self, extents: &[Value]) -> Result<(Domain, Vec<Leaf>), OptimizeError> {
        let ordinal = self.scalar(&types::i32())?;
        let id = self.domains.next_id();
        let domain = self.node("DomainId", id)?;
        let mut dimensions = Vec::with_capacity(extents.len());
        let mut axes = Vec::with_capacity(extents.len());
        for &extent in extents {
            let index = self.scalar(&types::i32())?;
            dimensions.push(Dimension::new(index.name, extent));
            axes.push(index);
        }
        self.sink.set_domain(
            domain,
            IterationDomain {
                ordinal: Some(ordinal.name),
                dimensions,
            },
        );
        let observe = self.unit("Observe")?;
        let parameters = std::iter::once(&ordinal)
            .chain(&axes)
            .map(|value| Parameter {
                name: Name::Value(value.name),
                info: value.info,
                diet: observe,
            })
            .collect();
        Ok((
            Domain {
                key: domain,
                parameters,
            },
            axes,
        ))
    }

    fn parallel_operation(
        &mut self,
        domain: Domain,
        mut inner: Scope,
        clauses: Vec<Clause>,
    ) -> Result<OperationId, OptimizeError> {
        inner.parameters = domain.parameters;
        let body = self.region(inner, &[])?;
        let operation = self.operation(Code::Parallel, &[])?;
        self.sink.set_operation_domain(operation.0, domain.key);
        self.sink.set_control(operation.0, 0_i64, body.0);
        let execution = self.unit("Unscheduled")?;
        self.sink.set("OperationExecution", operation.0, execution)?;
        let mut results = ParallelResults::default();
        for (index, clause) in clauses.into_iter().enumerate() {
            let index = index as i64;
            let (kind, role, values) = match clause {
                Clause::Collect(values) => (self.unit("Collected")?, self.unit("CollectedOutput")?, values),
                Clause::Compact { predicate, values } => {
                    self.sink.set_collective_inputs(
                        operation.0,
                        index,
                        CollectiveInput::Predicate,
                        vec![predicate],
                    )?;
                    (self.unit("Compacted")?, self.unit("CompactedOutput")?, values)
                }
                Clause::Contribute(values) => {
                    (self.unit("Contributed")?, self.unit("UpdatedOutput")?, values)
                }
                Clause::Fold {
                    kind,
                    scan,
                    neutral,
                    combine,
                    values,
                } => {
                    self.sink.set_reducer(operation.0, index, combine.0);
                    let neutral = neutral
                        .into_iter()
                        .map(|value| value.fact(&mut self.sink))
                        .collect::<Result<Vec<_>, _>>()?;
                    self.sink.set_collective_inputs(
                        operation.0,
                        index,
                        CollectiveInput::Neutral,
                        neutral,
                    )?;
                    (
                        self.node("Folded", kind)?,
                        self.unit(if scan { "PrefixOutput" } else { "TotalOutput" })?,
                        values,
                    )
                }
            };
            results.kinds.push(Some(kind));
            let values = values
                .into_iter()
                .map(|value| value.fact(&mut self.sink))
                .collect::<Result<Vec<_>, _>>()?;
            for field in 0..values.len() {
                results.bindings.push(OutputBinding::new(index, field as i64, role));
            }
            self.sink.set_collective_inputs(operation.0, index, CollectiveInput::Contribution, values)?;
        }
        self.sink.set_parallel_results(operation.0, results);
        Ok(operation)
    }

    fn parallel(
        &mut self,
        domain: Domain,
        inner: Scope,
        clauses: Vec<Clause>,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let operation = self.parallel_operation(domain, inner, clauses)?;
        self.emit(operation, ty, scope)
    }

    fn result(&self, value: &Imported<'source>) -> Result<Name, OptimizeError> {
        let value = Self::leaf(value.clone())?;
        Ok(Name::Value(value.name))
    }

    fn initialize_elements(
        &mut self,
        elements: &'source [Term],
        destination: &Destination,
        scope: &mut Scope,
    ) -> Result<(), OptimizeError> {
        let ty = self.sink.destination_type(destination)?;
        if !matches!(ty.array_size(), Some(Type::Constructed(TypeName::Size(count), _)) if *count == elements.len())
        {
            return Err(output_error(
                "array initializer differs from its destination extent",
            ));
        }
        for (index, element) in elements.iter().enumerate() {
            let target = self.sink.project_destination(destination, index)?;
            self.visit_into(element, &target, scope)?;
        }
        Ok(())
    }

    fn array(
        &mut self,
        array: &'source SourceArray,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        match array {
            ArrayExpr::Var(VarRef::Symbol(symbol), _) => self.resolve(*symbol),
            ArrayExpr::Var(VarRef::Builtin { .. }, _) => Err(output_error("builtin used as an array")),
            ArrayExpr::Literal(elements) => {
                let destination = self.sink.allocate_destination(array.array_type());
                self.initialize_elements(elements, &destination, scope)?;
                self.read_destination(&destination, scope)
            }
            ArrayExpr::Zip(inputs) => {
                let values = inputs
                    .iter()
                    .map(|input| Self::leaf(self.array(input, scope)?))
                    .collect::<Result<Vec<_>, _>>()?;
                let Some(first) = values.first() else {
                    return Err(output_error("zip has no inputs"));
                };
                let (domain, index) = self.iteration(first, scope)?;
                let mut inner = self.scope()?;
                let mut fields = Vec::new();
                let mut types = Vec::new();
                for source in values {
                    let row_type = Self::row_type(&source.ty)?;
                    let expression = self.traversal_input(source.name, index.name)?;
                    let value = Self::leaf(self.emit(expression, &row_type, &mut inner)?)?;
                    fields.push(value);
                    types.push(row_type);
                }
                let value = self.product(fields, types::tuple(types), &mut inner)?;
                let result = self.result(&value)?;
                let clause = Clause::Collect(vec![result]);
                self.parallel(domain, inner, vec![clause], &array.array_type(), scope)
            }
            ArrayExpr::Range { start, len, step } => {
                let start_atom = self.atom(start, scope)?;
                let length = self.index(len, scope)?;
                let step = if let Some(step) = step {
                    self.atom(step, scope)?
                } else {
                    let bits = match strip_existentials(&start.ty) {
                        Type::Constructed(TypeName::Float(64), _) => 1.0f64.to_bits() as i64,
                        Type::Constructed(TypeName::Float(_), _) => i64::from(1.0f32.to_bits()),
                        _ => 1,
                    };
                    Self::leaf(self.literal(&start.ty, bits, scope)?)?.name
                };
                let expression =
                    self.operation(Code::Range, &[Name::Value(start_atom), Name::Value(step)])?;
                self.sink.set_formula(expression.0, Formula::Index, length)?;
                self.emit(expression, &array.array_type(), scope)
            }
        }
    }

    fn array_builtin(
        &mut self,
        id: BuiltinId,
        arguments: &[Imported<'source>],
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Option<Imported<'source>>, OptimizeError> {
        let known = catalog().known();
        if id == known.transpose || id == known.flatten {
            let [source] = arguments else {
                return Err(output_error("array layout transform expects one array"));
            };
            return self
                .array_layout(
                    Self::leaf(source.clone())?,
                    ty,
                    (id == known.transpose).then_some(0),
                    scope,
                )
                .map(Some);
        }
        if ![
            known.length,
            known.storage_index,
            known.slice,
            known.array_with,
            known.array_with_in_place,
            known.scratch_annotation,
            known.scratch_alloc,
        ]
        .contains(&id)
        {
            return Ok(None);
        }
        let values = arguments.iter().cloned().map(Self::leaf).collect::<Result<Vec<_>, _>>()?;
        let Some(source) = values.first() else {
            return Err(output_error("array operand missing"));
        };
        let expression = if id == known.length {
            self.operation(Code::Length { axis: 0 }, &[Name::Value(source.name)])?
        } else if id == known.scratch_annotation {
            self.operation(Code::Scratch, &[Name::Value(source.name)])?
        } else if id == known.scratch_alloc {
            let count = self.node("IndexValue", source.name)?;
            let shape = self.vector(vec![count]);
            let operation = self.operation(Code::Scratch, &[])?;
            self.sink.set_formula(operation.0, Formula::Extents, shape)?;
            operation
        } else {
            let Some(index) = values.get(1) else {
                return Err(output_error("array index missing"));
            };
            if id == known.storage_index {
                self.index_operation(source.name, index.name)?
            } else {
                let index = self.node("IndexValue", index.name)?;
                let Some(value) = values.get(2) else {
                    return Err(output_error("array final operand missing"));
                };
                if id == known.slice {
                    let end = self.node("IndexValue", value.name)?;
                    let count = self.node("IndexSub", (end, index))?;
                    let one = self.node("IndexConstant", 1_i64)?;
                    let slice = self.node("Slice", (index, count, one))?;
                    let slices = self.vector(vec![slice]);
                    let operation = self.operation(Code::View, &[Name::Value(source.name)])?;
                    self.sink.set_formula(operation.0, Formula::Slices, slices)?;
                    operation
                } else {
                    let destination = if id == known.array_with
                        && !source.ty.array_variant().is_some_and(types::is_array_variant_view)
                    {
                        let copy = self.operation(Code::Copy, &[Name::Value(source.name)])?;
                        Self::leaf(self.emit(copy, &source.ty, scope)?)?.name
                    } else {
                        source.name
                    };
                    let slice = self.node("At", index)?;
                    let slices = self.vector(vec![slice]);
                    let operation = self.operation(
                        Code::Update {
                            bounds: Bounds::Ignore,
                        },
                        &[Name::Value(destination), Name::Value(value.name)],
                    )?;
                    self.sink.set_formula(operation.0, Formula::Slices, slices)?;
                    operation
                }
            }
        };
        self.emit(expression, ty, scope).map(Some)
    }

    fn apply_callback(
        &mut self,
        callback: &'source Callback,
        arguments: Vec<Imported<'source>>,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let checkpoint = self.bindings.checkpoint();
        let captures = callback
            .data
            .captures
            .iter()
            .map(|(name, _, term)| self.visit(term, scope).map(|value| (*name, value)))
            .collect::<Result<Vec<_>, _>>()?;
        if callback.lam.params.len() != arguments.len() {
            return Err(output_error("callback parameter count mismatch"));
        }
        for ((name, _), value) in callback.lam.params.iter().zip(&arguments) {
            self.bindings.insert(*name, value.clone());
        }
        for (name, value) in &captures {
            self.bindings.insert(*name, value.clone());
        }
        let body = &callback.lam.body;
        let result = if matches!(body.kind, TermKind::Var(VarRef::Symbol(_))) {
            let Imported::Callable(function, closure) = self.visit(body, scope)? else {
                return Err(output_error("callback envelope does not reference a function"));
            };
            let mut arguments = arguments;
            arguments.extend(captures.into_iter().map(|(_, value)| value));
            let ty = self
                .source
                .destinations()
                .ty(&callback.lam.destination)
                .map_err(|error| output_error(error.to_string()))?;
            self.apply_value(function, arguments, closure, ty, &callback.lam.destination, scope)
        } else {
            self.visit(body, scope)
        };
        self.bindings.restore(checkpoint);
        result
    }

    fn soac(
        &mut self,
        operator: &'source Operator,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        match operator {
            SoacOp::Map { lam, inputs } => {
                let inputs = inputs
                    .iter()
                    .map(|input| Self::leaf(self.array(input, scope)?))
                    .collect::<Result<Vec<_>, _>>()?;
                let Some(first) = inputs.first() else {
                    return Err(output_error("map has no inputs"));
                };
                if inputs.len() == 1 && layout::transposes_input(lam, &self.transpose_functions) {
                    return self.array_layout(first.clone(), ty, Some(1), scope);
                }
                let (domain, index) = self.iteration(first, scope)?;
                let mut inner = self.scope()?;
                let mut arguments = Vec::new();
                for input in inputs {
                    let expression = self.traversal_input(input.name, index.name)?;
                    arguments.push(self.emit(expression, &Self::row_type(&input.ty)?, &mut inner)?);
                }
                let value = self.apply_callback(lam, arguments, &mut inner)?;
                let result = self.result(&value)?;
                let clause = Clause::Collect(vec![result]);
                self.parallel(domain, inner, vec![clause], ty, scope)
            }
            SoacOp::Reduce { op, ne, input } | SoacOp::Scan { op, ne, input } => {
                let input = Self::leaf(self.array(input, scope)?)?;
                let neutral = self.atom(ne, scope)?;
                let combine = self.callback(op, scope)?;
                let (domain, index) = self.iteration(&input, scope)?;
                let mut inner = self.scope()?;
                let expression = self.traversal_input(input.name, index.name)?;
                let value = self.emit(expression, &Self::row_type(&input.ty)?, &mut inner)?;
                let result = self.result(&value)?;
                let kind = self.unit(if matches!(operator, SoacOp::Scan { .. }) {
                    "InclusiveScan"
                } else {
                    "Total"
                })?;
                let clause = Clause::Fold {
                    kind,
                    scan: matches!(operator, SoacOp::Scan { .. }),
                    neutral: vec![Name::Value(neutral)],
                    combine,
                    values: vec![result],
                };
                self.parallel(domain, inner, vec![clause], ty, scope)
            }
            SoacOp::Filter { pred, input } => {
                let input = Self::leaf(self.array(input, scope)?)?;
                let (domain, index) = self.iteration(&input, scope)?;
                let mut inner = self.scope()?;
                let expression = self.traversal_input(input.name, index.name)?;
                let value = self.emit(expression, &Self::row_type(&input.ty)?, &mut inner)?;
                let condition = Self::leaf(self.apply_callback(pred, vec![value.clone()], &mut inner)?)?;
                let condition = condition.name;
                let result = self.result(&value)?;
                let clause = Clause::Compact {
                    predicate: condition,
                    values: vec![result],
                };
                self.parallel(domain, inner, vec![clause], ty, scope)
            }
            SoacOp::Scatter { dest, lam, inputs } => self.scatter(dest, lam, inputs, ty, scope),
            SoacOp::ReduceByIndex {
                dest,
                op,
                ne,
                indices,
                values,
            } => self.indexed_fold(dest, op, ne, indices, values, ty, scope),
            SoacOp::FlatMap { dest, lam, inputs } => self.segmented_flatmap(dest, lam, inputs, ty, scope),
            SoacOp::ScatterRanges {
                dest,
                lam,
                emit,
                inputs,
            } => self.scatter_ranges(dest, lam, emit, inputs, ty, scope),
            SoacOp::BucketScatter {
                dest,
                lam,
                inputs,
                input_dimensions,
                domain_rank,
            } => {
                let destination = Self::leaf(self.visit(dest, scope)?)?;
                let arrays = self.array_names(inputs, scope)?;
                let mut inputs = vec![Name::Value(destination.name)];
                inputs.extend(arrays);
                let callback = self.callback(lam, scope)?;
                let coordinates = input_dimensions
                    .iter()
                    .map(|axes| axes.iter().map(|&axis| i64::from(axis)).collect())
                    .collect();
                let expression = self.operation(
                    Code::BucketScatter {
                        coordinates,
                        depth: *domain_rank as usize,
                    },
                    &inputs,
                )?;
                self.sink.set_control(expression.0, 0_i64, callback.0);
                self.emit(expression, ty, scope)
            }
        }
    }

    fn accumulator(
        &mut self,
        destination: &Leaf,
        policy: Value,
        combine: Option<RegionId>,
        inputs: &mut Vec<AccumulatorInput>,
        parameters: &mut Vec<Parameter>,
    ) -> Result<(Value, Value), OptimizeError> {
        let ty = self.logical_type(&destination.ty)?;
        let info = self.node("LogicalAccumulator", ty)?;
        let token = self.fresh("AccumulatorId")?;
        self.sink.set("AccumulatorType", token, info)?;
        let consume = self.unit("Consume")?;
        parameters.push(Parameter {
            name: Name::Accumulator(token),
            info,
            diet: consume,
        });
        inputs.push(AccumulatorInput {
            array: destination.name,
            policy,
            combine,
        });
        Ok((token, info))
    }

    fn contribute(
        &mut self,
        tokens: Vec<(Value, Value)>,
        domain: Domain,
        lane: Scope,
        inputs: Vec<AccumulatorInput>,
        parameters: Vec<Parameter>,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let names = tokens.iter().map(|&(name, _)| Name::Accumulator(name)).collect();
        let parallel = self.parallel_operation(domain, lane, vec![Clause::Contribute(names)])?;
        let mut pattern = Vec::new();
        for (_, info) in tokens {
            let name = self.fresh("AccumulatorId")?;
            self.sink.set("AccumulatorType", name, info)?;
            pattern.push(Name::Accumulator(name));
        }
        let mut body = Scope {
            parameters,
            ..self.scope()?
        };
        self.statement(pattern.clone(), parallel, &mut body)?;
        let body = self.region(body, &pattern)?;
        let operation = self.operation(Code::WithAcc, &[])?;
        self.sink.set_control(operation.0, 0_i64, body.0);
        let policies = inputs.iter().map(|input| Some(input.policy)).collect();
        self.sink.set_accumulator_policies(operation.0, policies);
        for (group, input) in inputs.into_iter().enumerate() {
            let group = group as i64;
            self.sink.set_collective_inputs(
                operation.0,
                group,
                CollectiveInput::Backing,
                vec![input.array],
            )?;
            if let Some(combine) = input.combine {
                self.sink.set_combiner(operation.0, group, combine.0);
            }
        }
        self.emit(operation, ty, scope)
    }

    fn accumulate(
        &mut self,
        token: Value,
        info: Value,
        index: Value,
        value: Value,
        scope: &mut Scope,
    ) -> Result<(Value, Value), OptimizeError> {
        let index = self.node("IndexValue", index)?;
        let indices = self.vector(vec![index]);
        let operation = self.operation(
            Code::Accumulate {
                bounds: Bounds::Ignore,
            },
            &[Name::Accumulator(token), Name::Value(value)],
        )?;
        self.sink.set_formula(operation.0, Formula::Extents, indices)?;
        let next = self.fresh("AccumulatorId")?;
        self.sink.set("AccumulatorType", next, info)?;
        self.statement(vec![Name::Accumulator(next)], operation, scope)?;
        Ok((next, info))
    }

    fn project(
        &mut self,
        value: &Leaf,
        index: usize,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Leaf, OptimizeError> {
        let Some(destination) = self.sink.value_destination(value.name)? else {
            return Err(output_error(
                "product projection requires a destination reference",
            ));
        };
        let field = self.sink.project_destination(&destination, index)?;
        if self.sink.destination_type(&field)? != native_type(ty) {
            return Err(output_error(
                "product projection type differs from its destination",
            ));
        }
        Self::leaf(self.read_destination(&field, scope)?)
    }

    fn scatter_groups(
        &mut self,
        destination: &Leaf,
        contribution: &Leaf,
        policy: Value,
        inputs: &mut Vec<AccumulatorInput>,
        parameters: &mut Vec<Parameter>,
        tokens: &mut Vec<(Value, Value)>,
        scope: &mut Scope,
        lane: &mut Scope,
    ) -> Result<(), OptimizeError> {
        let Type::Constructed(TypeName::Tuple(_), fields) = strip_existentials(&contribution.ty) else {
            return Err(output_error("scatter callback must return index/value pairs"));
        };
        if let [index_ty, value_ty] = fields.as_slice() {
            if matches!(
                strip_existentials(index_ty),
                Type::Constructed(TypeName::Int(_) | TypeName::UInt(_), _)
            ) {
                let (token, info) = self.accumulator(destination, policy, None, inputs, parameters)?;
                let index = self.project(contribution, 0, index_ty, lane)?;
                let value = self.project(contribution, 1, value_ty, lane)?;
                let value = value.name;
                tokens.push(self.accumulate(token, info, index.name, value, lane)?);
                return Ok(());
            }
        }
        let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), destinations) =
            strip_existentials(&destination.ty)
        else {
            return Err(output_error(
                "scatter destination does not match callback product",
            ));
        };
        if destinations.len() != fields.len() {
            return Err(output_error("scatter product arity mismatch"));
        }
        for (i, (destination_ty, value_ty)) in destinations.iter().zip(fields).enumerate() {
            let destination = self.project(destination, i, destination_ty, scope)?;
            let value = self.project(contribution, i, value_ty, lane)?;
            self.scatter_groups(
                &destination,
                &value,
                policy,
                inputs,
                parameters,
                tokens,
                scope,
                lane,
            )?;
        }
        Ok(())
    }

    fn scatter_destination(&mut self, destination: Leaf, scope: &mut Scope) -> Result<Leaf, OptimizeError> {
        if destination.ty.array_variant().is_some_and(types::is_array_variant_view) {
            return Ok(destination);
        }
        let copy = self.operation(Code::Copy, &[Name::Value(destination.name)])?;
        Self::leaf(self.emit(copy, &destination.ty, scope)?)
    }

    fn scatter_ranges(
        &mut self,
        dest: &'source Term,
        prepare: &'source Callback,
        emit: &'source Callback,
        sources: &'source [SourceArray],
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let [source] = sources else {
            return Err(output_error("range scatter needs one input"));
        };
        let source = Self::leaf(self.array(source, scope)?)?;
        let destination = Self::leaf(self.visit(dest, scope)?)?;
        let destination = self.scatter_destination(destination, scope)?;
        let (domain, axis) = self.iteration(&source, scope)?;
        let mut lane = self.scope()?;
        let input = self.traversal_input(source.name, axis.name)?;
        let item = self.emit(input, &Self::row_type(&source.ty)?, &mut lane)?;
        let prepared = Self::leaf(self.apply_callback(prepare, vec![item], &mut lane)?)?;
        let Type::Constructed(TypeName::Tuple(2), fields) = strip_existentials(&prepared.ty) else {
            return Err(output_error("range scatter callback must return (count, state)"));
        };
        let count = self.project(&prepared, 0, &types::i32(), &mut lane)?;
        let state = self.project(&prepared, 1, &fields[1], &mut lane)?;
        let policy = self.unit("DisjointWrites")?;
        let mut inputs = Vec::new();
        let mut parameters = Vec::new();
        let (initial, info) = self.accumulator(&destination, policy, None, &mut inputs, &mut parameters)?;
        let updated = self.write_range(initial, info, count.name, &mut lane, |this, inner, j| {
            let pair = Self::leaf(this.apply_callback(
                emit,
                vec![Imported::Leaf(state), Imported::Leaf(j)],
                inner,
            )?)?;
            let index = this.project(&pair, 0, &types::i32(), inner)?;
            let value = this.project(&pair, 1, &Self::row_type(ty)?, inner)?;
            Ok((index.name, value.name))
        })?;
        self.contribute(vec![(updated, info)], domain, lane, inputs, parameters, ty, scope)
    }

    fn write_range(
        &mut self,
        initial: Value,
        info: Value,
        count: Value,
        lane: &mut Scope,
        element: impl FnOnce(&mut Self, &mut Scope, Leaf) -> Result<(Value, Value), OptimizeError>,
    ) -> Result<Value, OptimizeError> {
        let mut inner = self.scope()?;
        let carry = self.fresh("AccumulatorId")?;
        self.sink.set("AccumulatorType", carry, info)?;
        let consume = self.unit("Consume")?;
        inner.parameters.push(Parameter {
            name: Name::Accumulator(carry),
            info,
            diet: consume,
        });
        let j = self.scalar(&types::i32())?;
        let observe = self.unit("Observe")?;
        inner.parameters.push(Parameter {
            name: self.binding(&j),
            info: j.info,
            diet: observe,
        });
        let (index, value) = element(self, &mut inner, j)?;
        let (next, _) = self.accumulate(carry, info, index, value, &mut inner)?;
        let inner = self.region(inner, &[Name::Accumulator(next)])?;
        let repeated = self.operation(Code::CountedLoop, &[])?;
        self.sink.set_control(repeated.0, 0_i64, inner.0);
        let argument = Name::Accumulator(initial).fact(&mut self.sink)?;
        self.sink.set_argument(ArgumentSite(repeated.0, 0, 0), argument)?;
        let extent = self.node("IndexValue", count)?;
        let zero = self.node("IndexConstant", 0_i64)?;
        let extent = self.node("IndexMax", (zero, extent))?;
        self.sink.set_formula(repeated.0, Formula::LoopCount, extent)?;
        let updated = self.fresh("AccumulatorId")?;
        self.sink.set("AccumulatorType", updated, info)?;
        self.statement(vec![Name::Accumulator(updated)], repeated, lane)?;
        Ok(updated)
    }

    fn scatter(
        &mut self,
        dest: &'source Term,
        callback: &'source Callback,
        sources: &'source [SourceArray],
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let destination = Self::leaf(self.visit(dest, scope)?)?;
        let destination = self.scatter_destination(destination, scope)?;
        let sources = sources
            .iter()
            .map(|input| Self::leaf(self.array(input, scope)?))
            .collect::<Result<Vec<_>, _>>()?;
        let Some(first) = sources.first() else {
            return Err(output_error("scatter has no input"));
        };
        let (domain, index) = self.iteration(first, scope)?;
        let mut lane = self.scope()?;
        let mut arguments = Vec::new();
        for source in sources {
            let expression = self.traversal_input(source.name, index.name)?;
            arguments.push(self.emit(expression, &Self::row_type(&source.ty)?, &mut lane)?);
        }
        let contribution = Self::leaf(self.apply_callback(callback, arguments, &mut lane)?)?;
        let policy = self.unit("IdenticalWrites")?;
        let mut inputs = Vec::new();
        let mut parameters = Vec::new();
        let mut tokens = Vec::new();
        self.scatter_groups(
            &destination,
            &contribution,
            policy,
            &mut inputs,
            &mut parameters,
            &mut tokens,
            scope,
            &mut lane,
        )?;
        self.contribute(tokens, domain, lane, inputs, parameters, ty, scope)
    }

    fn indexed_fold(
        &mut self,
        dest: &'source Term,
        callback: &'source Callback,
        neutral: &'source Term,
        indices: &'source SourceArray,
        values: &'source SourceArray,
        ty: &Type,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let destination = Self::leaf(self.visit(dest, scope)?)?;
        let destination = if destination.ty.array_variant().is_some_and(types::is_array_variant_view) {
            destination
        } else {
            let copy = self.operation(Code::Copy, &[Name::Value(destination.name)])?;
            Self::leaf(self.emit(copy, &destination.ty, scope)?)?
        };
        self.visit(neutral, scope)?;
        let indices = Self::leaf(self.array(indices, scope)?)?;
        let values = Self::leaf(self.array(values, scope)?)?;
        let combine = self.callback(callback, scope)?;
        let policy = self.unit("CombineWrites")?;
        let mut inputs = Vec::new();
        let mut parameters = Vec::new();
        let (token, info) =
            self.accumulator(&destination, policy, Some(combine), &mut inputs, &mut parameters)?;
        let (domain, index) = self.iteration(&indices, scope)?;
        let position = index.name;
        let mut lane = self.scope()?;
        let expression = self.traversal_input(indices.name, position)?;
        let index = Self::leaf(self.emit(expression, &Self::row_type(&indices.ty)?, &mut lane)?)?;
        let expression = self.traversal_input(values.name, position)?;
        let value = Self::leaf(self.emit(expression, &Self::row_type(&values.ty)?, &mut lane)?)?;
        let value = value.name;
        let token = self.accumulate(token, info, index.name, value, &mut lane)?;
        self.contribute(vec![token], domain, lane, inputs, parameters, ty, scope)
    }

    fn callback(
        &mut self,
        callback: &'source Callback,
        scope: &mut Scope,
    ) -> Result<RegionId, OptimizeError> {
        let checkpoint = self.bindings.checkpoint();
        let mut captures = Vec::new();
        for (name, _, term) in &callback.data.captures {
            let value = self.visit(term, scope)?;
            self.bindings.insert(*name, value.clone());
            captures.push(value);
        }
        let mut parameters = Vec::new();
        let mut arguments = Vec::new();
        for (name, ty) in &callback.lam.params {
            let value = self.parameter(ty)?;
            let binding = self.binding(&value);
            let diet = self.unit("Observe")?;
            parameters.push(Parameter {
                name: binding,
                info: value.info,
                diet,
            });
            self.bindings.insert(*name, Imported::Leaf(value.clone()));
            arguments.push(Imported::Leaf(value));
        }
        let mut inner = Scope {
            parameters,
            ..self.scope()?
        };
        let body = &callback.lam.body;
        let result = if matches!(body.kind, TermKind::Var(VarRef::Symbol(_))) {
            let Imported::Callable(function, closure) = self.visit(body, &mut inner)? else {
                return Err(output_error("callback envelope does not reference a function"));
            };
            arguments.extend(captures);
            let ty = self
                .source
                .destinations()
                .ty(&callback.lam.destination)
                .map_err(|error| output_error(error.to_string()))?;
            self.apply_value(
                function,
                arguments,
                closure,
                ty,
                &callback.lam.destination,
                &mut inner,
            )?
        } else {
            self.visit(body, &mut inner)?
        };
        self.sink.set_destination(
            DestinationSite::Region(inner.region.0),
            callback.lam.destination.clone(),
        )?;
        self.initialize(&callback.lam.destination, result, &mut inner)?;
        let body = self.region(inner, &[])?;
        self.bindings.restore(checkpoint);
        Ok(body)
    }

    fn loop_expression(
        &mut self,
        term: &'source Term,
        scope: &mut Scope,
    ) -> Result<Imported<'source>, OptimizeError> {
        let TermKind::Loop {
            loop_var,
            loop_var_ty,
            init,
            init_bindings,
            kind,
            body,
            ..
        } = &term.kind
        else {
            return Err(output_error("loop importer received another expression"));
        };
        let initial = Self::leaf(self.visit(init, scope)?)?;
        let carried = self.parameter(loop_var_ty)?;
        let checkpoint = self.bindings.checkpoint();
        let mut inner = self.scope()?;
        let mut initial_values = vec![initial.clone()];
        let mut carried_values = vec![carried.clone()];
        let mut induction = None;
        let form = match kind {
            LoopKind::ForRange { var, var_ty, bound } => {
                let bound = self.index(bound, scope)?;
                let index = self.scalar(&types::i32())?;
                let atom = index.name;
                let value = self.primitive(Payload::IndexCast, vec![atom], var_ty, true, &mut inner)?;
                self.bindings.insert(*var, value);
                induction = Some((index, bound));
                Code::CountedLoop
            }
            LoopKind::For { var, var_ty, iter } => {
                let array = Self::leaf(self.visit(iter, scope)?)?;
                let length = self.operation(Code::Length { axis: 0 }, &[Name::Value(array.name)])?;
                let count = Self::leaf(self.emit(length, &types::i32(), scope)?)?;
                let count = self.node("IndexValue", count.name)?;
                let index = self.scalar(&types::i32())?;
                let atom = index.name;
                let item = self.index_operation(array.name, atom)?;
                let value = self.emit(item, var_ty, &mut inner)?;
                self.bindings.insert(*var, value);
                induction = Some((index, count));
                Code::CountedLoop
            }
            LoopKind::While { cond } => {
                self.bindings.insert(*loop_var, Imported::Leaf(initial));
                for (symbol, _, extraction) in init_bindings {
                    let value = self.visit(extraction, scope)?;
                    self.bindings.insert(*symbol, value);
                }
                initial_values.push(Self::leaf(self.visit(cond, scope)?)?);
                let parameter = self.scalar(&types::bool_type())?;
                carried_values.push(parameter.clone());
                Code::WhileLoop
            }
        };
        self.bindings.insert(*loop_var, Imported::Leaf(carried));
        for (symbol, _, extraction) in init_bindings {
            let value = self.visit(extraction, &mut inner)?;
            self.bindings.insert(*symbol, value);
        }
        let next = self.visit(body, &mut inner)?;
        let mut next_values = vec![Self::leaf(next.clone())?];
        if let LoopKind::While { cond } = kind {
            self.bindings.insert(*loop_var, next);
            for (symbol, _, extraction) in init_bindings {
                let value = self.visit(extraction, &mut inner)?;
                self.bindings.insert(*symbol, value);
            }
            next_values.push(Self::leaf(self.visit(cond, &mut inner)?)?);
        }
        self.bindings.restore(checkpoint);
        let observe = self.unit("Observe")?;
        let mut results = Vec::new();
        let mut pattern = Vec::new();
        let output = self.parameter(&term.ty)?;
        for (i, (carried, next)) in carried_values.iter().zip(&next_values).enumerate() {
            inner.parameters.push(Parameter {
                name: self.binding(carried),
                info: carried.info,
                diet: observe,
            });
            results.push(self.binding(next));
            let value = if i == 0 { output.clone() } else { self.scalar(&next.ty)? };
            pattern.push(self.binding(&value));
        }
        if let Some((index, _)) = &induction {
            inner.parameters.push(Parameter {
                name: self.binding(index),
                info: index.info,
                diet: observe,
            });
        }
        let loop_region = self.region(inner, &results)?;
        let operation = self.operation(form, &[])?;
        self.sink.set_control(operation.0, 0_i64, loop_region.0);
        for (index, initial) in initial_values.iter().enumerate() {
            let name = self.binding(initial).fact(&mut self.sink)?;
            self.sink.set_argument(ArgumentSite(operation.0, 0, index), name)?;
        }
        if let Some((_, count)) = induction {
            self.sink.set_formula(operation.0, Formula::LoopCount, count)?;
        } else if let LoopKind::While { cond } = kind {
            if let Some(bound) = bounded_loop::maximum(*loop_var, init_bindings, init, cond, body) {
                let count = self.node("IndexConstant", bound)?;
                self.sink.set_formula(operation.0, Formula::LoopCount, count)?;
            }
        }
        if let Some(destination) = self.sink.value_destination(output.name)? {
            self.sink.set_destination(DestinationSite::Operation(operation.0), destination)?;
        }
        self.statement(pattern, operation, scope)?;
        Ok(Imported::Leaf(output))
    }
}
