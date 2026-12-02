//! Rust owns executable operation metadata. Egglog consumes its derived facts.
use super::dataflow::ir::Code;
use super::executable_field::{ExecutableField, Field};
use super::query::Query;
use super::representation::native_type;
use super::{output_error, OptimizeError};
use crate::ast::Span;
use crate::destination::{Destination, DestinationId, Destinations};
use crate::types::{Type, TypeExt, TypeName};
use crate::{LookupMap, LookupSet, StableMap};
use egglog_engine::prelude::BaseSort;
use egglog_engine::sort::{BoolSort, I64Sort};
use egglog_engine::{EGraph, Error, FullState, Value, Write};
use smallvec::SmallVec;
use std::collections::hash_map::Entry;
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};
use wyn_base::Interner;
use wyn_graph::topo_sort_by_dependencies;

#[derive(Clone)]
struct Occurrence {
    definition: Definition,
    span: Option<Span>,
}

#[derive(Clone)]
enum Definition {
    Statement(Code),
    Expression(ScalarExpressionId, Arc<ScalarExpression>),
}

impl Occurrence {
    fn code(&self) -> &Code {
        match &self.definition {
            Definition::Statement(code) => code,
            Definition::Expression(_, expression) => &expression.code,
        }
    }
}

#[derive(Default)]
pub(super) struct Graph {
    facts: EGraph,
    structure: Arc<SharedStructure>,
    operations: LookupMap<Value, Occurrence>,
    pub region_orders: StableMap<Value, Vec<Value>>,
    pub dirty_orders: LookupSet<Value>,
    pub dirty_owners: LookupSet<Value>,
    pub clean_expression_roots: LookupSet<Value>,
    dirty_scalars: LookupSet<Value>,
    pub(crate) proof_scopes: super::analysis::scopes::Scopes,
    pub(crate) proof_changes: super::analysis::scopes::Changes,
}

#[derive(Clone, Copy)]
pub(super) struct ExternalParameter {
    pub name: Value,
    pub info: Value,
    pub diet: Value,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Position {
    pub region: Option<Value>,
    pub order: Option<i64>,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct ScalarExpressionId(u32);

impl From<u32> for ScalarExpressionId {
    fn from(index: u32) -> Self {
        Self(index)
    }
}

/// A projected name can be rebound by an edit. Scalar keys describe its current immutable definition.
#[derive(Clone, Copy, Eq, Hash, PartialEq)]
enum ScalarOperand {
    Expression(ScalarExpressionId),
    Reference(Value),
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct ScalarExpression {
    region: Value,
    code: Code,
    inputs: SmallVec<[ScalarOperand; 2]>,
    result_type: Value,
}

impl ScalarExpressionId {
    pub fn index(self) -> i64 {
        i64::from(self.0)
    }
}

/// Internal functions share their body's destination; only externals have a separate signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum DestinationSite {
    Region(Value),
    Operation(Value),
    External(Value),
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum ValueStorage {
    Register(Type),
    Destination(Destination),
}

#[derive(Default)]
pub(super) struct ExecutableStructure {
    pub destinations: Destinations,
    result_destinations: LookupMap<DestinationSite, Destination>,
    expressions: Interner<ScalarExpressionId, Arc<ScalarExpression>>,
    scalar_producers: LookupMap<ScalarExpressionId, LookupSet<Value>>,
    value_types: LookupMap<Value, (Value, ValueStorage)>,

    pub operations: LookupMap<Value, Position>,
    pub by_region: LookupMap<Value, LookupSet<Value>>,
    pub roots: StableMap<Value, Value>,
    pub externals: LookupMap<Value, Vec<ExternalParameter>>,
    pub entries: StableMap<Value, i64>,
    pub targets: StableMap<Value, Value>,
    pub controls: LookupMap<(Value, i64), ControlEdge>,
    pub region_uses: LookupMap<Value, LookupSet<RegionSite>>,
    pub reducers: LookupMap<Value, Vec<(i64, Value)>>,
    pub combiners: LookupMap<Value, Vec<(i64, Value)>>,
    pub argument_uses: LookupMap<Value, LookupSet<ArgumentSite>>,
    pub inputs: ValueLists,
    pub outputs: LookupMap<Value, Vec<Value>>,
    definitions: LookupMap<Value, Origin>,
    pub yields: ValueLists,
    pub collective: CollectiveEdges,
    pub certificates: Certificates,
    pub parallels: LookupMap<Value, ParallelResults>,
    pub accumulator_policies: LookupMap<Value, Vec<Option<Value>>>,
    pub formulas: OperationFormulas,
    pub domains: Domains,
    pub parameters: LookupMap<Value, Vec<Value>>,
    arities: LookupSet<usize>,
}

#[derive(Clone, Default)]
pub(super) struct ParallelResults {
    pub kinds: Vec<Option<Value>>,
    pub bindings: Vec<OutputBinding>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct OutputBinding {
    pub clause: Option<i64>,
    pub field: Option<i64>,
    pub role: Option<Value>,
}

impl OutputBinding {
    pub fn new(clause: i64, field: i64, role: Value) -> Self {
        Self {
            clause: Some(clause),
            field: Some(field),
            role: Some(role),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct IterationDomain {
    pub ordinal: Option<Value>,
    pub dimensions: Vec<Dimension>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct Dimension {
    pub coordinate: Option<Value>,
    pub extent: Option<Value>,
}

impl Dimension {
    pub fn new(coordinate: Value, extent: Value) -> Self {
        Self {
            coordinate: Some(coordinate),
            extent: Some(extent),
        }
    }
}

#[derive(Default)]
pub(super) struct Domains {
    pub operations: LookupMap<Value, Value>,
    pub values: LookupMap<Value, IterationDomain>,
    pub extent_uses: LookupMap<Value, LookupSet<(Value, usize)>>,
}

impl Domains {
    fn insert(&mut self, id: Value, domain: IterationDomain) {
        if let Some(old) = self.values.remove(&id) {
            for (slot, dimension) in old.dimensions.into_iter().enumerate() {
                if let Some(extent) = dimension.extent {
                    remove_use(&mut self.extent_uses, (id, slot), extent);
                }
            }
        }
        for (slot, dimension) in domain.dimensions.iter().enumerate() {
            if let Some(extent) = dimension.extent {
                self.extent_uses.entry(extent).or_default().insert((id, slot));
            }
        }
        self.values.insert(id, domain);
    }

    fn set_extent(&mut self, id: Value, slot: usize, index: Value) -> Result<(), Error> {
        let Some(dimension) = self.values.get_mut(&id).and_then(|domain| domain.dimensions.get_mut(slot))
        else {
            return Err(Error::BackendError(format!("missing axis {slot} on {id:?}")));
        };
        if let Some(old) = dimension.extent.replace(index) {
            remove_use(&mut self.extent_uses, (id, slot), old);
        }
        self.extent_uses.entry(index).or_default().insert((id, slot));
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Origin {
    Result(Value, usize),
    Parameter(Value, usize),
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) enum RegionSite {
    Control(Value, i64),
    Reducer(Value, i64),
    Combiner(Value, i64),
}

impl RegionSite {
    pub fn operation(self) -> Value {
        match self {
            Self::Control(operation, _) | Self::Reducer(operation, _) | Self::Combiner(operation, _) => {
                operation
            }
        }
    }
}

impl ExecutableStructure {
    fn scalar_users<'a>(
        &'a self,
        operations: &'a LookupMap<Value, Occurrence>,
        result: &Value,
    ) -> impl Iterator<Item = Value> + 'a {
        self.inputs.uses.get(result).into_iter().flatten().filter_map(|&(user, _)| {
            let occurrence = operations.get(&user)?;
            matches!(occurrence.definition, Definition::Expression(..)).then_some(user)
        })
    }

    fn scalar_operands(
        &self,
        operations: &LookupMap<Value, Occurrence>,
        inputs: &[Value],
    ) -> SmallVec<[ScalarOperand; 2]> {
        inputs
            .iter()
            .map(|&input| {
                if let Some(Origin::Result(producer, 0)) = self.definitions.get(&input) {
                    if let Some(Occurrence {
                        definition: Definition::Expression(id, _),
                        ..
                    }) = operations.get(producer)
                    {
                        return ScalarOperand::Expression(*id);
                    }
                }
                ScalarOperand::Reference(input)
            })
            .collect()
    }

    fn intern_scalar(&mut self, expression: ScalarExpression) -> ScalarExpressionId {
        self.expressions.get(&expression).unwrap_or_else(|| self.expressions.intern(&Arc::new(expression)))
    }

    fn forget_scalar(&mut self, operation: Value, definition: &Definition) {
        if let Definition::Expression(id, _) = definition {
            if let Entry::Occupied(mut group) = self.scalar_producers.entry(*id) {
                group.get_mut().remove(&operation);
                if group.get().is_empty() {
                    group.remove();
                }
            }
        }
    }

    fn replace_outputs(&mut self, operation: Value, names: Vec<Value>) {
        if let Some(removed) = self.outputs.remove(&operation) {
            for (slot, name) in removed.into_iter().enumerate() {
                if self.definitions.get(&name).copied() == Some(Origin::Result(operation, slot)) {
                    self.definitions.remove(&name);
                }
            }
        }
        if !names.is_empty() {
            for (slot, &name) in names.iter().enumerate() {
                self.definitions.insert(name, Origin::Result(operation, slot));
            }
            self.outputs.insert(operation, names);
        }
    }
}

pub(super) struct ControlEdge {
    pub region: Value,
    pub arguments: Vec<Value>,
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
pub(super) struct ArgumentSite(pub Value, pub i64, pub usize);

#[derive(Default)]
pub(super) struct SharedStructure(RwLock<ExecutableStructure>);

impl SharedStructure {
    pub fn read(&self) -> RwLockReadGuard<'_, ExecutableStructure> {
        self.0.read().unwrap_or_else(PoisonError::into_inner)
    }

    fn write(&self) -> RwLockWriteGuard<'_, ExecutableStructure> {
        self.0.write().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Graph {
    /// Known element sources require a unique initialization for every element and no overlapping writer.
    pub fn initialized_elements(
        &self,
        destination: &Destination,
    ) -> Result<Option<Vec<Value>>, OptimizeError> {
        let ty = self.destination_type(destination)?;
        let Some(Type::Constructed(TypeName::Size(count), _)) = ty.array_size() else {
            return Ok(None);
        };
        if ty.array_rank() != Some(1) {
            return Ok(None);
        }
        let mut elements = vec![None; *count];
        let structure = self.structure.read();
        for (&operation, occurrence) in &self.operations {
            if matches!(
                occurrence.code(),
                Code::Initialize
                    | Code::Read
                    | Code::Constant { .. }
                    | Code::Scalar(_)
                    | Code::Length { .. }
                    | Code::Index
                    | Code::TraversalInput
            ) {
                continue;
            }
            if structure.inputs.values.get(&operation).into_iter().flatten().any(|input| {
                matches!(structure.value_types.get(input), Some((_, ValueStorage::Destination(source))) if source.root() == destination.root())
            }) {
                return Ok(None);
            }
        }
        for (&site, target) in &structure.result_destinations {
            let DestinationSite::Operation(operation) = site else {
                continue;
            };
            if target.root() != destination.root() {
                continue;
            }
            let path = target.fields();
            let base = destination.fields();
            if !path.starts_with(base) && !base.starts_with(path) {
                continue;
            }
            match self.code(operation)? {
                Code::Read | Code::Branch => continue,
                Code::Initialize if path.len() == base.len() + 1 => {
                    let slot = path[base.len()] as usize;
                    let Some(element) = elements.get_mut(slot) else {
                        return Ok(None);
                    };
                    let Some(input) =
                        structure.inputs.values.get(&operation).and_then(|inputs| inputs.first()).copied()
                    else {
                        return Err(output_error("destination initializer has no source"));
                    };
                    if element.is_some_and(|old| old != input) {
                        return Ok(None);
                    }
                    *element = Some(input);
                }
                _ => return Ok(None),
            }
        }
        Ok(elements.into_iter().collect())
    }

    pub fn referenced_destination(&self, reference: Value) -> Option<Destination> {
        match self.structure.read().value_types.get(&reference) {
            Some((_, ValueStorage::Destination(destination))) => Some(destination.clone()),
            _ => None,
        }
    }

    pub fn value_binding(&self, reference: Value) -> Result<Option<(Value, Type)>, OptimizeError> {
        let Some(fields) = Query(self).enode("ValueNameRef", reference)? else {
            return Ok(None);
        };
        Ok(Some((fields[0], self.value_type(reference)?)))
    }

    pub fn named_value_type(&self, name: Value) -> Result<Type, OptimizeError> {
        let Some(reference) = Query(self).constructor("ValueNameRef", name)? else {
            return Err(output_error("value has no declared reference"));
        };
        self.value_type(reference)
    }

    pub fn value_type(&self, reference: Value) -> Result<Type, OptimizeError> {
        let structure = self.structure.read();
        let Some((_, ty)) = structure.value_types.get(&reference) else {
            return Err(output_error("value has no declared native type"));
        };
        match ty {
            ValueStorage::Register(ty) => Ok(ty.clone()),
            ValueStorage::Destination(destination) => structure
                .destinations
                .ty(destination)
                .cloned()
                .map_err(|error| output_error(error.to_string())),
        }
    }

    pub fn from_facts(facts: EGraph) -> Self {
        Self {
            facts,
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub fn proof_snapshot(&self) -> Self {
        Self {
            facts: self.facts.clone(),
            structure: self.structure.clone(),
            operations: self.operations.clone(),
            region_orders: self.region_orders.clone(),
            dirty_orders: self.dirty_orders.clone(),
            dirty_owners: self.dirty_owners.clone(),
            clean_expression_roots: self.clean_expression_roots.clone(),
            dirty_scalars: self.dirty_scalars.clone(),
            proof_scopes: self.proof_scopes.clone(),
            proof_changes: self.proof_changes.clone(),
        }
    }

    #[cfg(test)]
    pub fn scalar_expression(&self, operation: Value) -> Option<ScalarExpressionId> {
        let Definition::Expression(id, _) = &self.operations.get(&operation)?.definition else {
            return None;
        };
        (!self.dirty_scalars.contains(&operation)).then_some(*id)
    }

    /// Stable scalar definitions already carry their output type and repeatability.
    pub fn interned_scalar_type(&self, operation: Value) -> Option<Value> {
        let Definition::Expression(_, expression) = &self.operations.get(&operation)?.definition else {
            return None;
        };
        (!self.dirty_scalars.contains(&operation)).then_some(expression.result_type)
    }

    fn scalar_edit_order(&self, mut affected: LookupSet<Value>) -> Result<Vec<Value>, OptimizeError> {
        let structure = self.structure.read();
        let mut pending: Vec<_> = affected.iter().copied().collect();
        while let Some(operation) = pending.pop() {
            for result in structure.outputs.get(&operation).into_iter().flatten() {
                for user in structure.scalar_users(&self.operations, result) {
                    if affected.insert(user) {
                        pending.push(user);
                    }
                }
            }
        }
        topo_sort_by_dependencies(affected, |operation, dependencies| {
            for input in structure.inputs.values.get(&operation).into_iter().flatten() {
                if let Some(Origin::Result(producer, _)) = structure.definitions.get(input) {
                    dependencies.push(*producer);
                }
            }
        })
        .map_err(|_| output_error("cycle in edited scalar expression dependencies"))
    }

    /// Intern changed scalar definitions and return duplicate operations in their lexical regions.
    pub fn changed_scalar_duplicates(&mut self) -> Result<Vec<(Value, Value, Value)>, OptimizeError> {
        let dirty = std::mem::take(&mut self.dirty_scalars);
        if dirty.is_empty() {
            return Ok(Vec::new());
        }

        let mut changed = LookupSet::new();
        for operation in self.scalar_edit_order(dirty)? {
            let Some(occurrence) = self.operations.get(&operation) else {
                continue;
            };
            let code = occurrence.code().clone();
            let query = Query(self);
            let eligible = match code {
                Code::Constant { .. } => true,
                Code::Scalar(_) => {
                    query.contains("DiscardableOperation", operation)?
                        && query.contains("RepeatableOperation", operation)?
                        && !query.contains("OrderedOperation", operation)?
                        && !query.contains("LaneDependentOperation", operation)?
                }
                _ => false,
            };
            let mut structure = self.structure.write();
            structure.forget_scalar(operation, &occurrence.definition);
            let expression = eligible
                .then(|| {
                    let position = structure.operations.get(&operation)?;
                    let region = position.region?;
                    position.order?;
                    let [output] = structure.outputs.get(&operation)?.as_slice() else {
                        return None;
                    };
                    let result_type = structure.value_types.get(output)?.0;
                    let inputs = structure.scalar_operands(
                        &self.operations,
                        structure.inputs.values.get(&operation).map_or(&[], Vec::as_slice),
                    );
                    Some(ScalarExpression {
                        region,
                        code: code.clone(),
                        inputs,
                        result_type,
                    })
                })
                .flatten();
            let definition = if let Some(expression) = expression {
                let id = structure.intern_scalar(expression);
                structure.scalar_producers.entry(id).or_default().insert(operation);
                changed.insert(id);
                Definition::Expression(id, structure.expressions.resolve(id).clone())
            } else {
                Definition::Statement(code)
            };
            if let Some(occurrence) = self.operations.get_mut(&operation) {
                occurrence.definition = definition;
            }
        }
        let structure = self.structure.read();
        let mut duplicates = Vec::new();
        for id in changed {
            let producers = &structure.scalar_producers[&id];
            if producers.len() < 2 {
                continue;
            }
            let Some(&first) = producers.iter().min_by_key(|op| structure.operations[op].order) else {
                continue;
            };
            let keep = structure.outputs[&first][0];
            duplicates.extend(
                producers
                    .iter()
                    .filter(|&&op| op != first)
                    .map(|&op| (op, structure.outputs[&op][0], keep)),
            );
        }
        Ok(duplicates)
    }

    pub fn register_fields(&mut self) -> Result<(), OptimizeError> {
        let sort = |name| {
            self.facts
                .get_sort_by_name(name)
                .cloned()
                .ok_or_else(|| output_error(format!("missing executable key sort {name}")))
        };
        let operation = sort("OperationKey")?;
        let region = sort("RegionKey")?;
        let function = sort("FunctionName")?;
        let name = sort("Name")?;
        let value_name = sort("ValueName")?;
        let domain = sort("Domain")?;
        let index_expression = sort("IndexExp")?;
        let result_kind = sort("ResultKind")?;
        let result_role = sort("ResultRole")?;
        let acc_policy = sort("AccPolicy")?;
        let index = I64Sort.to_arcsort();
        for (kind, output) in [
            (Formula::Index, sort("IndexExp")?),
            (Formula::Extents, sort("Shape")?),
            (Formula::Slices, sort("Slices")?),
            (Formula::Layout, sort("ArrayLayout")?),
            (Formula::LoopCount, sort("IndexExp")?),
        ] {
            self.facts.add_pure_primitive(
                ExecutableField {
                    structure: self.structure.clone(),
                    field: Field::Formula(kind),
                    inputs: vec![operation.clone()],
                    output,
                },
                None,
            );
        }
        for (field, inputs, output) in [
            (Field::Region, vec![operation.clone()], region.clone()),
            (Field::Order, vec![operation.clone()], I64Sort.to_arcsort()),
            (Field::FunctionRoot, vec![function.clone()], region.clone()),
            (Field::External, vec![function.clone()], BoolSort.to_arcsort()),
            (Field::Entry, vec![function.clone()], BoolSort.to_arcsort()),
            (Field::IterationDomain, vec![operation.clone()], domain.clone()),
            (Field::DomainRank, vec![domain.clone()], index.clone()),
            (
                Field::DomainAxis,
                vec![domain.clone(), index.clone()],
                value_name.clone(),
            ),
            (Field::DomainOrdinal, vec![domain.clone()], value_name.clone()),
            (
                Field::DomainExtent,
                vec![domain.clone(), index.clone()],
                index_expression.clone(),
            ),
            (
                Field::ResultKind,
                vec![operation.clone(), index.clone()],
                result_kind.clone(),
            ),
            (Field::ResultCount, vec![operation.clone()], index.clone()),
            (
                Field::OutputClause,
                vec![operation.clone(), index.clone()],
                index.clone(),
            ),
            (
                Field::OutputField,
                vec![operation.clone(), index.clone()],
                index.clone(),
            ),
            (
                Field::OutputRole,
                vec![operation.clone(), index.clone()],
                result_role.clone(),
            ),
            (
                Field::AccumulatorPolicy,
                vec![operation.clone(), index.clone()],
                acc_policy.clone(),
            ),
            (
                Field::AccumulatorGroupCount,
                vec![operation.clone()],
                index.clone(),
            ),
            (
                Field::Collective(CollectiveInput::Contribution),
                vec![operation.clone(), index.clone(), index.clone()],
                name.clone(),
            ),
            (
                Field::CollectiveCount(CollectiveInput::Contribution),
                vec![operation.clone(), index.clone()],
                index.clone(),
            ),
            (
                Field::Collective(CollectiveInput::Neutral),
                vec![operation.clone(), index.clone(), index.clone()],
                name.clone(),
            ),
            (
                Field::CollectiveCount(CollectiveInput::Neutral),
                vec![operation.clone(), index.clone()],
                index.clone(),
            ),
            (
                Field::Collective(CollectiveInput::Predicate),
                vec![operation.clone(), index.clone()],
                value_name.clone(),
            ),
            (
                Field::Collective(CollectiveInput::Backing),
                vec![operation.clone(), index.clone(), index.clone()],
                value_name.clone(),
            ),
            (
                Field::CollectiveCount(CollectiveInput::Backing),
                vec![operation.clone(), index.clone()],
                index.clone(),
            ),
            (
                Field::Reducer,
                vec![operation.clone(), index.clone()],
                region.clone(),
            ),
            (
                Field::Combiner,
                vec![operation.clone(), index.clone()],
                region.clone(),
            ),
            (Field::CallTarget, vec![operation.clone()], function),
            (
                Field::ControlRegion,
                vec![operation.clone(), index.clone()],
                region.clone(),
            ),
            (
                Field::EdgeArgument,
                vec![operation.clone(), index.clone(), index.clone()],
                name.clone(),
            ),
            (Field::Input, vec![operation.clone(), index.clone()], name.clone()),
            (Field::InputCount, vec![operation.clone()], index.clone()),
            (
                Field::Output,
                vec![operation.clone(), index.clone()],
                name.clone(),
            ),
            (Field::OutputCount, vec![operation.clone()], index.clone()),
            (Field::Yield, vec![region.clone(), index.clone()], name.clone()),
            (Field::YieldCount, vec![region.clone()], index.clone()),
            (
                Field::Parameter,
                vec![region.clone(), index.clone()],
                name.clone(),
            ),
            (Field::ParameterCount, vec![region.clone()], index.clone()),
            (
                Field::ControlYield,
                vec![operation, index.clone(), index],
                name.clone(),
            ),
            (Field::Yielded, vec![name.clone()], BoolSort.to_arcsort()),
            (Field::RegionYields, vec![region, name], BoolSort.to_arcsort()),
        ] {
            self.facts.add_pure_primitive(
                ExecutableField {
                    structure: self.structure.clone(),
                    field,
                    inputs,
                    output,
                },
                None,
            );
        }
        Ok(())
    }

    pub fn set_destinations(&mut self, mut destinations: Destinations) {
        destinations.rewrite_types(&mut native_type);
        self.structure.write().destinations = destinations;
    }

    pub fn structure(&self) -> &SharedStructure {
        &self.structure
    }

    #[cfg(test)]
    pub fn function_roots(&self) -> impl Iterator<Item = (Value, Value)> {
        self.structure
            .read()
            .roots
            .iter()
            .map(|(&function, &region)| (function, region))
            .collect::<Vec<_>>()
            .into_iter()
    }

    pub fn entries(&self) -> Vec<(Value, i64)> {
        self.structure.read().entries.iter().map(|(&function, &order)| (function, order)).collect()
    }

    pub fn entry_order(&self, function: Value) -> Option<i64> {
        self.structure.read().entries.get(&function).copied()
    }

    pub fn external_parameters(&self, function: Value) -> Result<Vec<ExternalParameter>, OptimizeError> {
        self.structure
            .read()
            .externals
            .get(&function)
            .cloned()
            .ok_or_else(|| output_error("missing external function signature"))
    }

    pub fn is_external(&self, function: Value) -> bool {
        self.structure.read().externals.contains_key(&function)
    }

    pub fn root_of(&self, function: Value) -> Option<Value> {
        self.structure.read().roots.get(&function).copied()
    }

    pub fn function_root(&self, function: Value) -> Result<Value, OptimizeError> {
        self.root_of(function).ok_or_else(|| output_error(format!("function {function:?} has no body")))
    }

    pub fn destination_at(&self, site: DestinationSite) -> Option<Destination> {
        self.structure.read().result_destinations.get(&site).cloned()
    }

    pub fn destination(&self, site: DestinationSite) -> Result<Destination, OptimizeError> {
        let Some(destination) = self.destination_at(site) else {
            return Err(output_error(format!("missing destination for {site:?}")));
        };
        Ok(destination)
    }

    pub fn destination_type(&self, destination: &Destination) -> Result<Type, OptimizeError> {
        self.structure
            .read()
            .destinations
            .ty(destination)
            .cloned()
            .map_err(|error| output_error(error.to_string()))
    }

    pub fn function_destination(&self, function: Value) -> Result<Destination, OptimizeError> {
        let site = if self.is_external(function) {
            DestinationSite::External(function)
        } else {
            DestinationSite::Region(self.function_root(function)?)
        };
        self.destination(site)
    }

    pub fn call_target(&self, operation: Value) -> Result<Value, OptimizeError> {
        self.structure
            .read()
            .targets
            .get(&operation)
            .copied()
            .ok_or_else(|| output_error(format!("call {operation:?} has no target")))
    }

    pub fn control_at(&self, operation: Value, slot: i64) -> Option<Value> {
        self.structure.read().controls.get(&(operation, slot)).map(|edge| edge.region)
    }

    pub fn control_region(&self, operation: Value, slot: i64) -> Result<Value, OptimizeError> {
        self.control_at(operation, slot)
            .ok_or_else(|| output_error(format!("operation {operation:?} has no control region at {slot}")))
    }

    pub fn controls(&self, operation: Value) -> impl Iterator<Item = (i64, Value)> + use<> {
        let graph = self.structure.read();
        [0, 1]
            .map(|slot| graph.controls.get(&(operation, slot)).map(|edge| (slot, edge.region)))
            .into_iter()
            .flatten()
    }

    pub fn argument(&self, operation: Value, edge: i64, slot: i64) -> Result<Value, OptimizeError> {
        let slot = usize::try_from(slot).map_err(|_| output_error("negative argument slot"))?;
        self.structure
            .read()
            .controls
            .get(&(operation, edge))
            .and_then(|edge| edge.arguments.get(slot))
            .copied()
            .ok_or_else(|| {
                output_error(format!(
                    "operation {operation:?} has no argument {slot} on edge {edge}"
                ))
            })
    }

    pub fn arguments(&self, operation: Value, edge: i64) -> Vec<Value> {
        self.structure
            .read()
            .controls
            .get(&(operation, edge))
            .map(|edge| edge.arguments.clone())
            .unwrap_or_default()
    }

    pub fn origin(&self, name: Value) -> Option<Origin> {
        self.structure.read().definitions.get(&name).copied()
    }

    pub fn outputs(&self, operation: Value) -> Vec<Value> {
        self.structure.read().outputs.get(&operation).cloned().unwrap_or_default()
    }

    pub fn formulas(&self, operation: Value) -> Vec<(Formula, Value)> {
        let structure = self.structure.read();
        Formula::ALL
            .into_iter()
            .filter_map(|kind| structure.formulas.get(operation, kind).map(|value| (kind, value)))
            .collect()
    }

    pub fn has_formulas(&self, kind: Formula) -> bool {
        self.structure.read().formulas.by_kind.get(&kind).is_some_and(|sites| !sites.is_empty())
    }

    pub fn formula_at(&self, operation: Value, kind: Formula) -> Option<Value> {
        self.structure.read().formulas.get(operation, kind)
    }

    pub fn formula(&self, operation: Value, kind: Formula) -> Result<Value, OptimizeError> {
        self.formula_at(operation, kind)
            .ok_or_else(|| output_error(format!("missing {kind:?} on {operation:?}")))
    }

    pub fn parallel_results_at(&self, operation: Value) -> Option<ParallelResults> {
        self.structure.read().parallels.get(&operation).cloned()
    }

    pub fn parallel_results(&self, operation: Value) -> Result<ParallelResults, OptimizeError> {
        self.parallel_results_at(operation)
            .ok_or_else(|| output_error(format!("missing collective result clauses on {operation:?}")))
    }

    pub fn result_count(&self, operation: Value) -> i64 {
        self.structure.read().parallels.get(&operation).map_or(0, |results| results.kinds.len() as i64)
    }

    pub fn result_kind(&self, operation: Value, clause: i64) -> Result<Value, OptimizeError> {
        let graph = self.structure.read();
        let kind = usize::try_from(clause)
            .ok()
            .and_then(|clause| graph.parallels.get(&operation)?.kinds.get(clause).copied().flatten());
        kind.ok_or_else(|| output_error(format!("missing result kind on {operation:?}, clause {clause}")))
    }

    pub fn output_binding(&self, operation: Value, slot: i64) -> Result<OutputBinding, OptimizeError> {
        let graph = self.structure.read();
        let binding = usize::try_from(slot)
            .ok()
            .and_then(|slot| graph.parallels.get(&operation)?.bindings.get(slot).copied());
        binding.ok_or_else(|| {
            output_error(format!(
                "missing collective output binding on {operation:?}, slot {slot}"
            ))
        })
    }

    pub fn output_role(&self, operation: Value, slot: i64) -> Result<Value, OptimizeError> {
        self.output_binding(operation, slot)?.role.ok_or_else(|| {
            output_error(format!(
                "missing collective output role on {operation:?}, slot {slot}"
            ))
        })
    }

    pub fn output_clause(&self, operation: Value, slot: i64) -> Result<i64, OptimizeError> {
        self.output_binding(operation, slot)?.clause.ok_or_else(|| {
            output_error(format!(
                "missing collective output clause on {operation:?}, slot {slot}"
            ))
        })
    }

    pub fn output_field(&self, operation: Value, slot: i64) -> Result<i64, OptimizeError> {
        self.output_binding(operation, slot)?.field.ok_or_else(|| {
            output_error(format!(
                "missing collective output field on {operation:?}, slot {slot}"
            ))
        })
    }

    pub fn accumulator_policies(&self, operation: Value) -> Vec<Option<Value>> {
        self.structure.read().accumulator_policies.get(&operation).cloned().unwrap_or_default()
    }

    pub fn accumulator_group_count(&self, operation: Value) -> i64 {
        self.structure
            .read()
            .accumulator_policies
            .get(&operation)
            .map_or(0, |policies| policies.len() as i64)
    }

    pub fn accumulator_policy(&self, operation: Value, group: i64) -> Result<Value, OptimizeError> {
        let graph = self.structure.read();
        let policy = usize::try_from(group)
            .ok()
            .and_then(|group| graph.accumulator_policies.get(&operation)?.get(group).copied().flatten());
        policy.ok_or_else(|| {
            output_error(format!(
                "missing accumulator policy on {operation:?}, group {group}"
            ))
        })
    }

    pub fn operation_domain_at(&self, operation: Value) -> Option<Value> {
        self.structure.read().domains.operations.get(&operation).copied()
    }

    pub fn operation_domain(&self, operation: Value) -> Result<Value, OptimizeError> {
        self.operation_domain_at(operation)
            .ok_or_else(|| output_error(format!("missing iteration domain on {operation:?}")))
    }

    pub fn iteration_domain(&self, id: Value) -> Result<IterationDomain, OptimizeError> {
        self.structure
            .read()
            .domains
            .values
            .get(&id)
            .cloned()
            .ok_or_else(|| output_error(format!("missing iteration domain {id:?}")))
    }

    pub fn domain_rank(&self, id: Value) -> Result<i64, OptimizeError> {
        self.structure
            .read()
            .domains
            .values
            .get(&id)
            .map(|domain| domain.dimensions.len() as i64)
            .ok_or_else(|| output_error(format!("missing iteration domain {id:?}")))
    }

    pub fn domain_ordinal_at(&self, id: Value) -> Option<Value> {
        self.structure.read().domains.values.get(&id).and_then(|domain| domain.ordinal)
    }

    pub fn domain_axes(&self, id: Value) -> Result<Vec<Value>, OptimizeError> {
        let graph = self.structure.read();
        let Some(domain) = graph.domains.values.get(&id) else {
            return Err(output_error(format!("missing iteration domain {id:?}")));
        };
        domain
            .dimensions
            .iter()
            .map(|dimension| {
                dimension
                    .coordinate
                    .ok_or_else(|| output_error("iteration domain has an unbound coordinate"))
            })
            .collect()
    }

    pub fn domain_extents(&self, id: Value) -> Result<Vec<Value>, OptimizeError> {
        let graph = self.structure.read();
        let Some(domain) = graph.domains.values.get(&id) else {
            return Err(output_error(format!("missing iteration domain {id:?}")));
        };
        domain
            .dimensions
            .iter()
            .map(|dimension| {
                dimension.extent.ok_or_else(|| output_error("iteration domain has an unbound extent"))
            })
            .collect()
    }

    pub fn domain_ordinal(&self, id: Value) -> Result<Value, OptimizeError> {
        self.structure
            .read()
            .domains
            .values
            .get(&id)
            .and_then(|domain| domain.ordinal)
            .ok_or_else(|| output_error(format!("missing ordinal on {id:?}")))
    }

    pub fn domain_axis(&self, id: Value, slot: i64) -> Result<Value, OptimizeError> {
        let graph = self.structure.read();
        usize::try_from(slot)
            .ok()
            .and_then(|slot| graph.domains.values.get(&id)?.dimensions.get(slot)?.coordinate)
            .ok_or_else(|| output_error(format!("missing coordinate {slot} on {id:?}")))
    }

    pub fn domain_extent(&self, id: Value, slot: i64) -> Result<Value, OptimizeError> {
        let graph = self.structure.read();
        usize::try_from(slot)
            .ok()
            .and_then(|slot| graph.domains.values.get(&id)?.dimensions.get(slot)?.extent)
            .ok_or_else(|| output_error(format!("missing extent {slot} on {id:?}")))
    }

    pub fn operation_certificates(&self, operation: Value) -> Vec<Value> {
        self.structure
            .read()
            .certificates
            .operations
            .get(&operation)
            .into_iter()
            .flatten()
            .copied()
            .collect()
    }

    pub fn has_certificate(&self, operation: Value, certificate: Value) -> bool {
        self.structure
            .read()
            .certificates
            .operations
            .get(&operation)
            .is_some_and(|proofs| proofs.contains(&certificate))
    }

    pub fn yield_certificates(&self, region: Value) -> Vec<(i64, Value)> {
        self.structure.read().certificates.yields.get(&region).into_iter().flatten().copied().collect()
    }

    pub fn collective_groups(&self, owner: Value) -> StableMap<(i64, CollectiveInput), Vec<Value>> {
        self.structure.read().collective.groups.get(&owner).cloned().unwrap_or_default()
    }

    pub fn has_collective_inputs(&self, owner: Value, kind: CollectiveInput) -> bool {
        self.structure
            .read()
            .collective
            .groups
            .get(&owner)
            .is_some_and(|groups| groups.keys().any(|&(_, field)| field == kind))
    }

    pub fn collective_inputs(&self, owner: Value, group: i64, kind: CollectiveInput) -> Vec<Value> {
        self.structure.read().collective.get(owner, group, kind).to_vec()
    }

    pub fn collective_input_count(&self, owner: Value, group: i64, kind: CollectiveInput) -> i64 {
        self.structure.read().collective.get(owner, group, kind).len() as i64
    }

    pub fn collective_input_at(
        &self,
        owner: Value,
        group: i64,
        kind: CollectiveInput,
        field: i64,
    ) -> Option<Value> {
        self.structure.read().collective.get(owner, group, kind).get(usize::try_from(field).ok()?).copied()
    }

    pub fn collective_input(
        &self,
        owner: Value,
        group: i64,
        kind: CollectiveInput,
        field: i64,
    ) -> Result<Value, OptimizeError> {
        self.collective_input_at(owner, group, kind, field).ok_or_else(|| {
            output_error(format!(
                "missing {kind:?} on {owner:?}, group {group}, field {field}"
            ))
        })
    }

    pub fn output_count(&self, operation: Value) -> i64 {
        self.structure.read().outputs.get(&operation).map_or(0, |outputs| outputs.len() as i64)
    }

    pub fn output_at(&self, operation: Value, slot: i64) -> Option<Value> {
        self.structure.read().outputs.get(&operation)?.get(usize::try_from(slot).ok()?).copied()
    }

    pub fn output(&self, operation: Value, slot: i64) -> Result<Value, OptimizeError> {
        let Some(name) = self.output_at(operation, slot) else {
            return Err(output_error(format!("missing output {slot} on {operation:?}")));
        };
        Ok(name)
    }

    pub fn inputs(&self, operation: Value) -> Vec<Value> {
        self.structure.read().inputs.values.get(&operation).cloned().unwrap_or_default()
    }

    pub fn expression_inputs(&self, operation: Value) -> SmallVec<[Value; 2]> {
        let structure = self.structure.read();
        let inputs = structure.inputs.values.get(&operation).map_or(&[][..], Vec::as_slice);
        SmallVec::from_slice(inputs)
    }

    pub fn input_count(&self, operation: Value) -> i64 {
        self.structure.read().inputs.values.get(&operation).map_or(0, |values| values.len() as i64)
    }

    pub fn input_at(&self, operation: Value, slot: i64) -> Option<Value> {
        let slot = usize::try_from(slot).ok()?;
        self.structure.read().inputs.values.get(&operation)?.get(slot).copied()
    }

    pub fn input(&self, operation: Value, slot: i64) -> Result<Value, OptimizeError> {
        self.input_at(operation, slot)
            .ok_or_else(|| output_error(format!("operation {operation:?} has no input {slot}")))
    }

    pub fn parameters(&self, region: Value) -> Vec<Value> {
        self.structure.read().parameters.get(&region).cloned().unwrap_or_default()
    }

    pub fn parameter_count(&self, region: Value) -> i64 {
        self.structure.read().parameters.get(&region).map_or(0, |parameters| parameters.len() as i64)
    }

    pub fn parameter_at(&self, region: Value, slot: i64) -> Option<Value> {
        self.structure.read().parameters.get(&region)?.get(usize::try_from(slot).ok()?).copied()
    }

    pub fn parameter(&self, region: Value, slot: i64) -> Result<Value, OptimizeError> {
        let Some(name) = self.parameter_at(region, slot) else {
            return Err(output_error(format!("missing parameter {slot} in {region:?}")));
        };
        Ok(name)
    }

    pub fn yield_values(&self, region: Value) -> Vec<Value> {
        self.structure.read().yields.values.get(&region).cloned().unwrap_or_default()
    }

    pub fn yield_count(&self, region: Value) -> i64 {
        self.structure.read().yields.values.get(&region).map_or(0, |values| values.len() as i64)
    }

    pub fn yield_at(&self, region: Value, slot: i64) -> Option<Value> {
        self.structure.read().yields.values.get(&region)?.get(usize::try_from(slot).ok()?).copied()
    }

    pub fn yield_value(&self, region: Value, slot: i64) -> Result<Value, OptimizeError> {
        let Some(value) = self.yield_at(region, slot) else {
            return Err(output_error(format!("region {region:?} has no yield {slot}")));
        };
        Ok(value)
    }

    pub fn reducers(&self, operation: Value) -> Vec<(i64, Value)> {
        self.structure.read().reducers.get(&operation).cloned().unwrap_or_default()
    }

    pub fn combiners(&self, operation: Value) -> Vec<(i64, Value)> {
        self.structure.read().combiners.get(&operation).cloned().unwrap_or_default()
    }

    pub fn reducer_at(&self, operation: Value, slot: i64) -> Option<Value> {
        callback_at(&self.structure.read().reducers, operation, slot)
    }

    pub fn combiner_at(&self, operation: Value, slot: i64) -> Option<Value> {
        callback_at(&self.structure.read().combiners, operation, slot)
    }

    pub fn reducer(&self, operation: Value, slot: i64) -> Result<Value, OptimizeError> {
        let Some(region) = self.reducer_at(operation, slot) else {
            return Err(output_error(format!("missing reducer {slot} on {operation:?}")));
        };
        Ok(region)
    }

    pub fn region_owner(&self, region: Value) -> Option<Value> {
        let graph = self.structure.read();
        let owners = graph.region_uses.get(&region)?;
        let owner = owners.iter().next()?.operation();
        owners.iter().all(|site| site.operation() == owner).then_some(owner)
    }

    pub fn attached_regions(&self, operation: Value) -> Vec<Value> {
        let structure = self.structure.read();
        let mut regions: Vec<_> = [0, 1]
            .into_iter()
            .filter_map(|slot| structure.controls.get(&(operation, slot)).map(|edge| edge.region))
            .collect();
        for callbacks in [&structure.reducers, &structure.combiners] {
            regions.extend(callbacks.get(&operation).into_iter().flatten().map(|&(_, child)| child));
        }
        regions
    }

    pub fn region_of(&self, operation: Value) -> Option<Value> {
        self.structure.read().operations.get(&operation).and_then(|entry| entry.region)
    }

    pub fn operation_region(&self, operation: Value) -> Result<Value, OptimizeError> {
        let Some(region) = self.region_of(operation) else {
            return Err(output_error(format!("missing region of {operation:?}")));
        };
        Ok(region)
    }

    pub fn operation_order(&self, operation: Value) -> Result<i64, OptimizeError> {
        let Some(order) = self.structure.read().operations.get(&operation).and_then(|entry| entry.order)
        else {
            return Err(output_error(format!("missing position of {operation:?}")));
        };
        Ok(order)
    }

    pub fn code(&self, operation: Value) -> Result<Code, OptimizeError> {
        let Some(occurrence) = self.operations.get(&operation) else {
            return Err(output_error(format!(
                "missing executable operation {operation:?}"
            )));
        };
        Ok(occurrence.code().clone())
    }

    pub fn has_operation(&self, operation: Value) -> bool {
        self.operations.contains_key(&operation)
    }

    pub fn span(&self, operation: Value) -> Option<Span> {
        self.operations.get(&operation).and_then(|occurrence| occurrence.span)
    }

    pub fn region_order(&self, region: Value) -> Result<&[Value], OptimizeError> {
        let Some(operations) = self.region_orders.get(&region) else {
            return Err(output_error(format!("missing ordered region {region:?}")));
        };
        Ok(operations)
    }

    pub fn codes(&self) -> impl Iterator<Item = (Value, &Code)> {
        self.operations.iter().map(|(&key, occurrence)| (key, occurrence.code()))
    }

    pub fn update<R>(&mut self, f: impl FnOnce(State<'_, '_, '_>) -> Result<R, Error>) -> Result<R, Error> {
        let operations = &mut self.operations;
        let structure = &self.structure;
        let dirty_orders = &mut self.dirty_orders;
        let dirty_owners = &mut self.dirty_owners;
        let dirty_scalars = &mut self.dirty_scalars;
        let proof_changes = &mut self.proof_changes;
        self.facts.update(|facts| {
            f(State {
                facts,
                operations,
                dirty_orders,
                dirty_owners,
                dirty_scalars,
                proof_changes,
                structure,
            })
        })
    }
}

impl Deref for Graph {
    type Target = EGraph;

    fn deref(&self) -> &Self::Target {
        &self.facts
    }
}

impl DerefMut for Graph {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.facts
    }
}

pub(super) struct State<'a, 'db, 'operations> {
    facts: FullState<'a, 'db>,
    operations: &'operations mut LookupMap<Value, Occurrence>,
    dirty_orders: &'operations mut LookupSet<Value>,
    dirty_owners: &'operations mut LookupSet<Value>,
    dirty_scalars: &'operations mut LookupSet<Value>,
    proof_changes: &'operations mut super::analysis::scopes::Changes,
    structure: &'operations SharedStructure,
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum OperandProof {
    Binary(Value, Value),
    Index(Value, Value),
    Length {
        axis: i64,
        array: Value,
        result: Value,
    },
}

impl State<'_, '_, '_> {
    pub fn set_destination(
        &mut self,
        site: DestinationSite,
        destination: Destination,
    ) -> Result<(), Error> {
        let mut structure = self.structure.write();
        structure.destinations.ty(&destination).map_err(|error| Error::BackendError(error.to_string()))?;
        structure.result_destinations.insert(site, destination);
        match site {
            DestinationSite::Region(region) => {
                self.proof_changes.regions.insert(region);
            }
            DestinationSite::Operation(operation) => {
                self.proof_changes.operations.insert(operation);
            }
            DestinationSite::External(function) => {
                self.proof_changes.operations.extend(
                    structure
                        .targets
                        .iter()
                        .filter_map(|(&operation, &target)| (target == function).then_some(operation)),
                );
            }
        }
        Ok(())
    }

    pub fn clone_destination(
        &mut self,
        source: DestinationSite,
        target: DestinationSite,
        roots: &mut LookupMap<DestinationId, Destination>,
    ) -> Result<(), Error> {
        let mut structure = self.structure.write();
        let Some(destination) = structure.result_destinations.get(&source).cloned() else {
            return Ok(());
        };
        let destination = structure
            .destinations
            .freshen(&destination, roots)
            .map_err(|error| Error::BackendError(error.to_string()))?;
        drop(structure);
        self.set_destination(target, destination)
    }

    pub fn declared_info(&mut self, name: Value) -> Result<Value, Error> {
        let reference = self.facts.add("ValueNameRef", name)?;
        let structure = self.structure.read();
        let Some((info, _)) = structure.value_types.get(&reference) else {
            return Err(Error::BackendError("value has no declaration".into()));
        };
        Ok(*info)
    }

    pub fn declared_type(&mut self, name: Value) -> Result<Type, Error> {
        let reference = self.facts.add("ValueNameRef", name)?;
        let structure = self.structure.read();
        let Some((_, ty)) = structure.value_types.get(&reference) else {
            return Err(Error::BackendError("value has no declared native type".into()));
        };
        match ty {
            ValueStorage::Register(ty) => Ok(ty.clone()),
            ValueStorage::Destination(destination) => structure
                .destinations
                .ty(destination)
                .cloned()
                .map_err(|error| Error::BackendError(error.to_string())),
        }
    }

    pub fn value_destination(&mut self, name: Value) -> Result<Option<Destination>, Error> {
        let reference = self.facts.add("ValueNameRef", name)?;
        let structure = self.structure.read();
        let Some((_, storage)) = structure.value_types.get(&reference) else {
            return Err(Error::BackendError("value has no declaration".into()));
        };
        Ok(match storage {
            ValueStorage::Register(_) => None,
            ValueStorage::Destination(destination) => Some(destination.clone()),
        })
    }

    pub fn allocate_destination(&mut self, ty: Type) -> Destination {
        self.structure.write().destinations.alloc(native_type(&ty))
    }

    pub fn project_destination(
        &self,
        destination: &Destination,
        field: usize,
    ) -> Result<Destination, Error> {
        let field = u32::try_from(field)
            .map_err(|_| Error::BackendError("destination field exceeds u32".into()))?;
        self.structure
            .read()
            .destinations
            .project(destination, field)
            .map_err(|error| Error::BackendError(error.to_string()))
    }

    pub fn destination_type(&self, destination: &Destination) -> Result<Type, Error> {
        self.structure
            .read()
            .destinations
            .ty(destination)
            .cloned()
            .map_err(|error| Error::BackendError(error.to_string()))
    }

    pub fn clone_value_declaration(
        &mut self,
        source: Value,
        target: Value,
        roots: &mut LookupMap<DestinationId, Destination>,
    ) -> Result<(), Error> {
        let reference = self.facts.add("ValueNameRef", source)?;
        let mut structure = self.structure.write();
        let Some((info, storage)) = structure.value_types.get(&reference).cloned() else {
            return Err(Error::BackendError("cloned value has no declaration".into()));
        };
        let storage = match storage {
            ValueStorage::Register(ty) => ValueStorage::Register(ty),
            ValueStorage::Destination(destination) => ValueStorage::Destination(
                structure
                    .destinations
                    .freshen(&destination, roots)
                    .map_err(|error| Error::BackendError(error.to_string()))?,
            ),
        };
        drop(structure);
        self.declare_value(target, info, storage)
    }

    pub fn set_value_destination(
        &mut self,
        name: Value,
        info: Value,
        destination: Destination,
    ) -> Result<(), Error> {
        self.destination_type(&destination)?;
        self.declare_value(name, info, ValueStorage::Destination(destination))
    }

    pub fn set_value_type(&mut self, name: Value, ty: Value, native: Type) -> Result<(), Error> {
        self.declare_value(name, ty, ValueStorage::Register(native_type(&native)))
    }

    fn declare_value(&mut self, name: Value, ty: Value, storage: ValueStorage) -> Result<(), Error> {
        let reference = self.facts.add("ValueNameRef", name)?;
        self.facts.set("ValueType", name, ty)?;
        let mut structure = self.structure.write();
        let declaration = (ty, storage);
        if structure.value_types.get(&reference) != Some(&declaration) {
            structure.value_types.insert(reference, declaration);
            if let Some(Origin::Result(operation, _)) = structure.definitions.get(&reference).copied() {
                drop(structure);
                self.mark_scalar(operation);
            }
        }
        Ok(())
    }

    pub fn constant(&mut self, name: Value) -> Result<Option<i64>, Error> {
        let reference = self.facts.add("ValueNameRef", name)?;
        let structure = self.structure.read();
        let Some(Origin::Result(operation, 0)) = structure.definitions.get(&reference) else {
            return Ok(None);
        };
        Ok(match self.operations.get(operation).map(Occurrence::code) {
            Some(Code::Constant { bits, .. }) => Some(*bits),
            _ => None,
        })
    }

    pub fn intern_scalar(
        &mut self,
        region: Value,
        code: Code,
        inputs: &[Value],
        result_type: Value,
    ) -> (ScalarExpressionId, bool) {
        let mut structure = self.structure.write();
        let expression = ScalarExpression {
            region,
            code,
            inputs: structure.scalar_operands(self.operations, inputs),
            result_type,
        };
        match structure.expressions.get(&expression) {
            Some(id) => (id, false),
            None => (structure.expressions.intern(&Arc::new(expression)), true),
        }
    }

    pub fn bind_scalar(&mut self, operation: Value, id: ScalarExpressionId) -> Result<(), OptimizeError> {
        let Some(occurrence) = self.operations.get_mut(&operation) else {
            return Err(output_error("missing scalar evaluation"));
        };
        let mut structure = self.structure.write();
        occurrence.definition = Definition::Expression(id, structure.expressions.resolve(id).clone());
        structure.scalar_producers.entry(id).or_default().insert(operation);
        self.dirty_scalars.remove(&operation);
        Ok(())
    }

    fn mark_scalar(&mut self, operation: Value) {
        if self
            .operations
            .get(&operation)
            .is_some_and(|op| matches!(op.code(), Code::Scalar(_) | Code::Constant { .. }))
        {
            self.dirty_scalars.insert(operation);
        }
    }

    pub fn copy_occurrence(&mut self, original: Value, copy: Value) -> Result<(), Error> {
        let Some(occurrence) = self.operations.get(&original) else {
            return Err(Error::BackendError(format!(
                "missing executable operation {original:?}"
            )));
        };
        self.operations.insert(
            copy,
            Occurrence {
                definition: Definition::Statement(occurrence.code().clone()),
                span: occurrence.span,
            },
        );
        self.mark_scalar(copy);
        Ok(())
    }

    pub fn set_function_root(&mut self, function: Value, region: Value) {
        self.structure.write().roots.insert(function, region);
    }

    pub fn set_call_target(&mut self, operation: Value, target: Value) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().targets.insert(operation, target);
    }

    pub fn remove_call_target(&mut self, operation: Value) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().targets.shift_remove(&operation);
    }

    pub fn set_outputs(&mut self, operation: Value, names: Vec<Value>) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        register_arity(&mut self.facts, self.structure, names.len())?;
        let before = self.operand_proof(operation);
        let mut structure = self.structure.write();
        let previous = structure.outputs.get(&operation).map_or(&[][..], Vec::as_slice);
        if previous != names {
            self.dirty_scalars.extend(
                previous
                    .iter()
                    .chain(&names)
                    .flat_map(|name| structure.scalar_users(self.operations, name)),
            );
        }
        structure.replace_outputs(operation, names);
        drop(structure);
        self.mark_scalar(operation);
        self.refresh_operand_proof(operation, before)
    }

    pub fn set_output(&mut self, operation: Value, slot: i64, name: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let Ok(index) = usize::try_from(slot) else {
            return Err(Error::BackendError(format!(
                "negative result {slot} on {operation:?}"
            )));
        };
        let before = self.operand_proof(operation);
        let mut graph = self.structure.write();
        let Some(target) = graph.outputs.get_mut(&operation).and_then(|names| names.get_mut(index)) else {
            return Err(Error::BackendError(format!(
                "missing result {slot} on {operation:?}"
            )));
        };
        let old = std::mem::replace(target, name);
        let site = Origin::Result(operation, index);
        if graph.definitions.get(&old).copied() == Some(site) {
            graph.definitions.remove(&old);
        }
        graph.definitions.insert(name, site);
        if old != name {
            self.dirty_scalars
                .extend([old, name].iter().flat_map(|name| graph.scalar_users(self.operations, name)));
        }
        drop(graph);
        self.mark_scalar(operation);
        self.refresh_operand_proof(operation, before)
    }

    fn operand_proof(&self, operation: Value) -> Option<OperandProof> {
        let code = self.operations.get(&operation)?.code();
        if !matches!(
            code,
            Code::Scalar(_) | Code::Index | Code::TraversalInput | Code::Length { .. }
        ) {
            return None;
        }
        let graph = self.structure.read();
        let inputs = graph.inputs.values.get(&operation)?;
        match (code, inputs.as_slice()) {
            (Code::Scalar(_), [left, right]) => Some(OperandProof::Binary(*left, *right)),
            (Code::Index | Code::TraversalInput, [array, index]) => {
                Some(OperandProof::Index(*array, *index))
            }
            (Code::Length { axis }, [array, ..]) => Some(OperandProof::Length {
                axis: *axis as i64,
                array: *array,
                result: *graph.outputs.get(&operation)?.first()?,
            }),
            _ => None,
        }
    }

    fn refresh_operand_proof(
        &mut self,
        operation: Value,
        before: Option<OperandProof>,
    ) -> Result<(), Error> {
        let after = self.operand_proof(operation);
        if before == after {
            return Ok(());
        }
        match before {
            Some(OperandProof::Binary(left, right)) => {
                self.remove("BinaryOperands", (operation, left, right))?
            }
            Some(OperandProof::Index(array, index)) => {
                self.remove("IndexOperands", (operation, array, index))?
            }
            Some(OperandProof::Length { axis, array, result }) => {
                self.remove("LengthMeasure", (operation, axis, array, result))?
            }
            None => {}
        }
        match after {
            Some(OperandProof::Binary(left, right)) => {
                self.add("BinaryOperands", (operation, left, right))?;
            }
            Some(OperandProof::Index(array, index)) => {
                self.add("IndexOperands", (operation, array, index))?;
            }
            Some(OperandProof::Length { axis, array, result }) => {
                self.add("LengthMeasure", (operation, axis, array, result))?;
            }
            None => {}
        }
        Ok(())
    }

    fn scalar_inputs_changed(&self, graph: &ExecutableStructure, operation: Value) -> bool {
        match self.operations.get(&operation).map(|op| &op.definition) {
            Some(Definition::Expression(_, expression)) => {
                let inputs = graph.inputs.values.get(&operation).map_or(&[][..], Vec::as_slice);
                expression.inputs != graph.scalar_operands(self.operations, inputs)
            }
            Some(Definition::Statement(Code::Scalar(_) | Code::Constant { .. })) => true,
            _ => false,
        }
    }

    pub fn set_inputs(&mut self, operation: Value, inputs: Vec<Value>) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        register_arity(&mut self.facts, self.structure, inputs.len())?;
        let before = self.operand_proof(operation);
        let mut graph = self.structure.write();
        graph.inputs.replace(operation, inputs);
        if self.scalar_inputs_changed(&graph, operation) {
            self.dirty_scalars.insert(operation);
        }
        drop(graph);
        self.refresh_operand_proof(operation, before)
    }

    pub fn set_input(&mut self, operation: Value, slot: i64, input: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let before = self.operand_proof(operation);
        let mut graph = self.structure.write();
        graph.inputs.redirect(operation, slot, input)?;
        if self.scalar_inputs_changed(&graph, operation) {
            self.dirty_scalars.insert(operation);
        }
        drop(graph);
        self.refresh_operand_proof(operation, before)
    }

    pub fn set_parameters(&mut self, region: Value, names: Vec<Value>) -> Result<(), Error> {
        self.proof_changes.regions.insert(region);
        register_arity(&mut self.facts, self.structure, names.len())?;
        let mut graph = self.structure.write();
        if let Some(removed) = graph.parameters.remove(&region) {
            for (slot, name) in removed.into_iter().enumerate() {
                if graph.definitions.get(&name).copied() == Some(Origin::Parameter(region, slot)) {
                    graph.definitions.remove(&name);
                }
            }
        }
        if !names.is_empty() {
            for (slot, &name) in names.iter().enumerate() {
                graph.definitions.insert(name, Origin::Parameter(region, slot));
            }
            graph.parameters.insert(region, names);
        }
        Ok(())
    }

    pub fn set_yields(&mut self, region: Value, values: Vec<Value>) -> Result<(), Error> {
        self.proof_changes.regions.insert(region);
        register_arity(&mut self.facts, self.structure, values.len())?;
        self.structure.write().yields.replace(region, values);
        Ok(())
    }

    pub fn set_yield(&mut self, region: Value, slot: i64, value: Value) -> Result<(), Error> {
        self.proof_changes.regions.insert(region);
        self.structure.write().yields.redirect(region, slot, value)
    }

    pub fn set_reducer(&mut self, operation: Value, slot: i64, region: Value) {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        let site = RegionSite::Reducer(operation, slot);
        if let Some(previous) = set_callback(&mut graph.reducers, operation, slot, region) {
            remove_use(&mut graph.region_uses, site, previous);
            self.dirty_owners.insert(previous);
        }
        graph.region_uses.entry(region).or_default().insert(site);
        self.dirty_owners.insert(region);
    }

    pub fn set_combiner(&mut self, operation: Value, slot: i64, region: Value) {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        let site = RegionSite::Combiner(operation, slot);
        if let Some(previous) = set_callback(&mut graph.combiners, operation, slot, region) {
            remove_use(&mut graph.region_uses, site, previous);
            self.dirty_owners.insert(previous);
        }
        graph.region_uses.entry(region).or_default().insert(site);
        self.dirty_owners.insert(region);
    }

    pub fn set_reducers(&mut self, operation: Value, reducers: Vec<(i64, Value)>) {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        if let Some(previous) = graph.reducers.remove(&operation) {
            for (slot, region) in previous {
                remove_use(
                    &mut graph.region_uses,
                    RegionSite::Reducer(operation, slot),
                    region,
                );
                self.dirty_owners.insert(region);
            }
        }
        if !reducers.is_empty() {
            for &(slot, region) in &reducers {
                graph.region_uses.entry(region).or_default().insert(RegionSite::Reducer(operation, slot));
                self.dirty_owners.insert(region);
            }
            graph.reducers.insert(operation, reducers);
        }
    }

    pub fn set_combiners(&mut self, operation: Value, combiners: Vec<(i64, Value)>) {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        if let Some(previous) = graph.combiners.remove(&operation) {
            for (slot, region) in previous {
                remove_use(
                    &mut graph.region_uses,
                    RegionSite::Combiner(operation, slot),
                    region,
                );
                self.dirty_owners.insert(region);
            }
        }
        if !combiners.is_empty() {
            for &(slot, region) in &combiners {
                graph.region_uses.entry(region).or_default().insert(RegionSite::Combiner(operation, slot));
                self.dirty_owners.insert(region);
            }
            graph.combiners.insert(operation, combiners);
        }
    }

    pub fn set_control(&mut self, operation: Value, slot: i64, child: Value) {
        self.proof_changes.operations.insert(operation);
        assert!(
            (0..2).contains(&slot),
            "invalid control region slot {slot} on {operation:?}"
        );
        let mut graph = self.structure.write();
        let site = RegionSite::Control(operation, slot);
        let previous = match graph.controls.entry((operation, slot)) {
            Entry::Occupied(mut edge) => Some(std::mem::replace(&mut edge.get_mut().region, child)),
            Entry::Vacant(edge) => {
                edge.insert(ControlEdge {
                    region: child,
                    arguments: Vec::new(),
                });
                None
            }
        };
        if let Some(previous) = previous {
            remove_use(&mut graph.region_uses, site, previous);
            self.dirty_owners.insert(previous);
        }
        graph.region_uses.entry(child).or_default().insert(site);
        self.dirty_owners.insert(child);
    }

    pub fn set_argument(
        &mut self,
        ArgumentSite(operation, edge, slot): ArgumentSite,
        value: Value,
    ) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        let Some(control) = graph.controls.get_mut(&(operation, edge)) else {
            return Err(Error::BackendError(format!(
                "missing control edge {edge} on {operation:?}"
            )));
        };
        let args = &mut control.arguments;
        let site = ArgumentSite(operation, edge, slot);
        if slot == args.len() {
            args.push(value);
        } else if let Some(argument) = args.get_mut(slot) {
            let old = std::mem::replace(argument, value);
            if old == value {
                return Ok(());
            }
            remove_use(&mut graph.argument_uses, site, old);
        } else {
            return Err(Error::BackendError(format!(
                "missing control argument {slot} on {operation:?}"
            )));
        }
        graph.argument_uses.entry(value).or_default().insert(site);
        Ok(())
    }

    pub fn set_formula(&mut self, operation: Value, kind: Formula, value: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let demand = match kind {
            Formula::Extents => Some("ShapeDemand"),
            Formula::Slices => Some("SliceDemand"),
            _ => None,
        };
        if let Some(demand) = demand {
            self.facts.add(demand, value)?;
        }
        self.structure.write().formulas.set(operation, kind, value);
        Ok(())
    }

    pub fn remove_formula(&mut self, operation: Value, kind: Formula) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().formulas.remove(operation, kind);
    }

    pub fn clear_formulas(&mut self, operation: Value, retain_index: bool) {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        for kind in Formula::ALL {
            if kind != Formula::Index || !retain_index {
                graph.formulas.remove(operation, kind);
            }
        }
    }

    pub fn set_parallel_results(&mut self, operation: Value, results: ParallelResults) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().parallels.insert(operation, results);
    }

    pub fn set_result_kind(&mut self, operation: Value, clause: i64, kind: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        let Some(kind_slot) = usize::try_from(clause)
            .ok()
            .and_then(|clause| graph.parallels.get_mut(&operation)?.kinds.get_mut(clause))
        else {
            return Err(Error::BackendError(format!(
                "missing collective clause {clause} on {operation:?}"
            )));
        };
        *kind_slot = Some(kind);
        Ok(())
    }

    pub fn set_output_role(&mut self, operation: Value, slot: i64, role: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let mut graph = self.structure.write();
        let Some(binding) = usize::try_from(slot)
            .ok()
            .and_then(|slot| graph.parallels.get_mut(&operation)?.bindings.get_mut(slot))
        else {
            return Err(Error::BackendError(format!(
                "missing collective output {slot} on {operation:?}"
            )));
        };
        binding.role = Some(role);
        Ok(())
    }

    pub fn set_accumulator_policies(&mut self, operation: Value, policies: Vec<Option<Value>>) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().accumulator_policies.insert(operation, policies);
    }

    pub fn clear_collective_layouts(&mut self, operation: Value) {
        let mut structure = self.structure.write();
        structure.parallels.remove(&operation);
        structure.accumulator_policies.remove(&operation);
    }

    pub fn set_domain(&mut self, id: Value, domain: IterationDomain) {
        self.proof_changes.domains.insert(id);
        self.structure.write().domains.insert(id, domain);
    }

    pub fn set_domain_extent(&mut self, id: Value, slot: usize, extent: Value) -> Result<(), Error> {
        self.proof_changes.domains.insert(id);
        self.structure.write().domains.set_extent(id, slot, extent)
    }

    pub fn set_operation_domain(&mut self, operation: Value, domain: Value) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().domains.operations.insert(operation, domain);
    }

    pub fn clear_operation_domain(&mut self, operation: Value) {
        self.proof_changes.operations.insert(operation);
        self.structure.write().domains.operations.remove(&operation);
    }

    pub fn set_entry(&mut self, function: Value, order: i64) {
        self.structure.write().entries.insert(function, order);
    }

    #[cfg(test)]
    pub fn remove_entry(&mut self, function: Value) {
        self.structure.write().entries.shift_remove(&function);
    }

    pub fn set_external(&mut self, function: Value, parameters: Vec<ExternalParameter>) {
        self.structure.write().externals.insert(function, parameters);
    }

    pub fn add_certificate(&mut self, site: CertificateSite, certificate: Value) {
        match site {
            CertificateSite::Operation(op) => {
                self.proof_changes.operations.insert(op);
            }
            CertificateSite::Yield(region, _) => {
                self.proof_changes.regions.insert(region);
            }
        }
        self.structure.write().certificates.add(site, certificate);
    }

    pub fn redirect_certificate(&mut self, site: CertificateSite, old: Value, replacement: Value) {
        match site {
            CertificateSite::Operation(op) => {
                self.proof_changes.operations.insert(op);
            }
            CertificateSite::Yield(region, _) => {
                self.proof_changes.regions.insert(region);
            }
        }
        self.structure.write().certificates.redirect(site, old, replacement);
    }

    pub fn set_collective_inputs(
        &mut self,
        owner: Value,
        group: i64,
        kind: CollectiveInput,
        values: Vec<Value>,
    ) -> Result<(), Error> {
        self.proof_changes.operations.insert(owner);
        register_arity(&mut self.facts, self.structure, values.len())?;
        self.structure.write().collective.replace(CollectiveSite { owner, group, kind }, values);
        Ok(())
    }

    pub fn redirect_collective_input(
        &mut self,
        site: CollectiveSite,
        field: i64,
        value: Value,
    ) -> Result<(), Error> {
        self.proof_changes.operations.insert(site.owner);
        self.structure.write().collective.redirect(site, field, value)
    }

    pub fn clear_collective_inputs(&mut self, owner: Value) {
        self.proof_changes.operations.insert(owner);
        self.structure.write().collective.remove(owner);
    }

    pub fn clear_bodies(&mut self, operation: Value) {
        self.proof_changes.operations.insert(operation);
        self.set_reducers(operation, Vec::new());
        self.set_combiners(operation, Vec::new());
        let mut structure = self.structure.write();
        for slot in 0..2 {
            if let Some(edge) = structure.controls.remove(&(operation, slot)) {
                remove_use(
                    &mut structure.region_uses,
                    RegionSite::Control(operation, slot),
                    edge.region,
                );
                self.dirty_owners.insert(edge.region);
                for (index, value) in edge.arguments.into_iter().enumerate() {
                    remove_use(
                        &mut structure.argument_uses,
                        ArgumentSite(operation, slot, index),
                        value,
                    );
                }
            }
        }
    }

    pub fn set_region(&mut self, operation: Value, region: Value) {
        let mut structure = self.structure.write();
        if let Some(previous) = structure.operations.entry(operation).or_default().region.replace(region) {
            if previous == region {
                return;
            }
            if let Some(operations) = structure.by_region.get_mut(&previous) {
                operations.remove(&operation);
            }
            self.dirty_orders.insert(previous);
            self.proof_changes.regions.insert(previous);
        }
        structure.by_region.entry(region).or_default().insert(operation);
        self.dirty_orders.insert(region);
        self.proof_changes.regions.insert(region);
        drop(structure);
        if !self.operations.get(&operation).is_some_and(|occurrence| {
            matches!(&occurrence.definition, Definition::Expression(_, expression) if expression.region == region)
        }) {
            self.mark_scalar(operation);
        }
    }

    pub fn set_order(&mut self, operation: Value, order: i64) {
        let mut structure = self.structure.write();
        let position = structure.operations.entry(operation).or_default();
        if position.order.replace(order) != Some(order) {
            if let Some(region) = position.region {
                self.dirty_orders.insert(region);
                self.proof_changes.regions.insert(region);
            }
        }
    }

    pub fn set_code(&mut self, operation: Value, code: Code) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let before = self.operand_proof(operation);
        match self.operations.entry(operation) {
            Entry::Occupied(mut entry) => {
                let occurrence = entry.get_mut();
                if matches!(occurrence.definition, Definition::Expression(..)) {
                    self.dirty_scalars.insert(operation);
                    self.structure.write().forget_scalar(operation, &occurrence.definition);
                }
                occurrence.definition = Definition::Statement(code);
            }
            Entry::Vacant(entry) => {
                entry.insert(Occurrence {
                    definition: Definition::Statement(code),
                    span: None,
                });
                if let Some(region) =
                    self.structure.read().operations.get(&operation).and_then(|position| position.region)
                {
                    self.dirty_orders.insert(region);
                }
            }
        }
        self.mark_scalar(operation);
        self.refresh_operand_proof(operation, before)
    }

    pub fn set_span(&mut self, operation: Value, span: Span) -> Result<(), OptimizeError> {
        let Some(occurrence) = self.operations.get_mut(&operation) else {
            return Err(output_error(format!(
                "missing executable operation {operation:?}"
            )));
        };
        occurrence.span = Some(span);
        Ok(())
    }

    pub fn remove_operation(&mut self, operation: Value) -> Result<(), Error> {
        self.proof_changes.operations.insert(operation);
        let before = self.operand_proof(operation);
        self.dirty_scalars.remove(&operation);
        let occurrence = self.operations.remove(&operation);
        self.clear_bodies(operation);
        self.clear_formulas(operation, false);
        self.clear_operation_domain(operation);
        self.clear_collective_layouts(operation);
        let mut structure = self.structure.write();
        structure.targets.shift_remove(&operation);
        structure.result_destinations.remove(&DestinationSite::Operation(operation));
        if let Some(occurrence) = occurrence {
            structure.forget_scalar(operation, &occurrence.definition);
        }
        structure.inputs.replace(operation, Vec::new());
        structure.replace_outputs(operation, Vec::new());
        structure.collective.remove(operation);
        structure.certificates.remove_operation(operation);
        if let Some(region) = structure.operations.remove(&operation).and_then(|position| position.region) {
            if let Some(operations) = structure.by_region.get_mut(&region) {
                operations.remove(&operation);
            }
            self.dirty_orders.insert(region);
            self.proof_changes.regions.insert(region);
        }
        drop(structure);
        self.refresh_operand_proof(operation, before)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum Formula {
    Index,
    Extents,
    Slices,
    Layout,
    LoopCount,
}

impl Formula {
    pub const ALL: [Self; 5] = [
        Self::Index,
        Self::Extents,
        Self::Slices,
        Self::Layout,
        Self::LoopCount,
    ];

    pub fn access(self) -> &'static str {
        match self {
            Self::Index => "wyn-index-expression",
            Self::Extents => "wyn-operation-extents",
            Self::Slices => "wyn-operation-slices",
            Self::Layout => "wyn-array-layout",
            Self::LoopCount => "wyn-loop-count",
        }
    }
}

#[derive(Default)]
pub(super) struct OperationFormulas {
    pub by_kind: LookupMap<Formula, LookupMap<Value, Value>>,
    pub sites: LookupMap<(Formula, Value), LookupSet<Value>>,
}

impl OperationFormulas {
    pub fn get(&self, op: Value, kind: Formula) -> Option<Value> {
        self.by_kind.get(&kind)?.get(&op).copied()
    }

    fn set(&mut self, op: Value, kind: Formula, formula: Value) {
        if let Some(previous) = self.by_kind.entry(kind).or_default().insert(op, formula) {
            if previous == formula {
                return;
            }
            remove_use(&mut self.sites, op, (kind, previous));
        }
        self.sites.entry((kind, formula)).or_default().insert(op);
    }

    fn remove(&mut self, op: Value, kind: Formula) {
        if let Some(previous) = self.by_kind.get_mut(&kind).and_then(|values| values.remove(&op)) {
            remove_use(&mut self.sites, op, (kind, previous));
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum CertificateSite {
    Operation(Value),
    Yield(Value, i64),
}

#[derive(Default)]
pub(super) struct Certificates {
    pub operations: LookupMap<Value, LookupSet<Value>>,
    pub yields: LookupMap<Value, LookupSet<(i64, Value)>>,
    pub uses: LookupMap<Value, LookupSet<CertificateSite>>,
}

impl Certificates {
    fn add(&mut self, site: CertificateSite, value: Value) {
        match site {
            CertificateSite::Operation(owner) => {
                self.operations.entry(owner).or_default().insert(value);
            }
            CertificateSite::Yield(region, slot) => {
                self.yields.entry(region).or_default().insert((slot, value));
            }
        }
        self.uses.entry(value).or_default().insert(site);
    }

    fn redirect(&mut self, site: CertificateSite, old: Value, replacement: Value) {
        match site {
            CertificateSite::Operation(op) => remove_use(&mut self.operations, old, op),
            CertificateSite::Yield(region, slot) => remove_use(&mut self.yields, (slot, old), region),
        }
        remove_use(&mut self.uses, site, old);
        self.add(site, replacement);
    }

    fn remove_operation(&mut self, operation: Value) {
        if let Some(values) = self.operations.remove(&operation) {
            for value in values {
                remove_use(&mut self.uses, CertificateSite::Operation(operation), value);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) enum CollectiveInput {
    Contribution,
    Neutral,
    Predicate,
    Backing,
}

impl CollectiveInput {
    pub fn uses_raw_name(self) -> bool {
        matches!(self, Self::Predicate | Self::Backing)
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(super) struct CollectiveSite {
    pub owner: Value,
    pub group: i64,
    pub kind: CollectiveInput,
}

#[derive(Default)]
pub(super) struct CollectiveEdges {
    pub groups: LookupMap<Value, StableMap<(i64, CollectiveInput), Vec<Value>>>,
    pub uses: LookupMap<Value, LookupSet<(CollectiveSite, i64)>>,
}

impl CollectiveEdges {
    pub fn get(&self, owner: Value, group: i64, kind: CollectiveInput) -> &[Value] {
        self.groups.get(&owner).and_then(|groups| groups.get(&(group, kind))).map_or(&[], Vec::as_slice)
    }

    fn remove(&mut self, owner: Value) {
        let Some(previous) = self.groups.remove(&owner) else {
            return;
        };
        for (&(group, kind), names) in &previous {
            let site = CollectiveSite { owner, group, kind };
            for (field, &name) in names.iter().enumerate() {
                remove_use(&mut self.uses, (site, field as i64), name);
            }
        }
    }

    fn replace(&mut self, site: CollectiveSite, values: Vec<Value>) {
        let groups = self.groups.entry(site.owner).or_default();
        if let Some(old) = groups.shift_remove(&(site.group, site.kind)) {
            for (field, value) in old.into_iter().enumerate() {
                remove_use(&mut self.uses, (site, field as i64), value);
            }
        }
        for (field, &value) in values.iter().enumerate() {
            self.uses.entry(value).or_default().insert((site, field as i64));
        }
        if !values.is_empty() {
            groups.insert((site.group, site.kind), values);
        }
        if groups.is_empty() {
            self.groups.remove(&site.owner);
        }
    }

    fn redirect(&mut self, site: CollectiveSite, field: i64, value: Value) -> Result<(), Error> {
        let old = self
            .groups
            .get_mut(&site.owner)
            .and_then(|groups| groups.get_mut(&(site.group, site.kind)))
            .and_then(|values| usize::try_from(field).ok().and_then(|field| values.get_mut(field)));
        let Some(old) = old else {
            return Err(Error::BackendError(format!(
                "missing collective operand {site:?} field {field}"
            )));
        };
        let previous = std::mem::replace(old, value);
        remove_use(&mut self.uses, (site, field), previous);
        self.uses.entry(value).or_default().insert((site, field));
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct ValueLists {
    pub values: LookupMap<Value, Vec<Value>>,
    pub uses: LookupMap<Value, LookupSet<(Value, i64)>>,
}

impl ValueLists {
    fn replace(&mut self, owner: Value, values: Vec<Value>) {
        if let Some(old) = self.values.remove(&owner) {
            for (slot, value) in old.into_iter().enumerate() {
                remove_use(&mut self.uses, (owner, slot as i64), value);
            }
        }
        for (slot, &value) in values.iter().enumerate() {
            self.uses.entry(value).or_default().insert((owner, slot as i64));
        }
        if !values.is_empty() {
            self.values.insert(owner, values);
        }
    }

    fn redirect(&mut self, owner: Value, slot: i64, value: Value) -> Result<(), Error> {
        let Ok(index) = usize::try_from(slot) else {
            return Err(Error::BackendError(format!(
                "negative value-list index {slot} on {owner:?}"
            )));
        };
        let Some(current) = self.values.get_mut(&owner).and_then(|values| values.get_mut(index)) else {
            return Err(Error::BackendError(format!(
                "missing value at index {slot} on {owner:?}"
            )));
        };
        if *current != value {
            let old = std::mem::replace(current, value);
            remove_use(&mut self.uses, (owner, slot), old);
            self.uses.entry(value).or_default().insert((owner, slot));
        }
        Ok(())
    }
}

pub(super) fn callback_at(
    callbacks: &LookupMap<Value, Vec<(i64, Value)>>,
    operation: Value,
    slot: i64,
) -> Option<Value> {
    callbacks.get(&operation)?.iter().find_map(|&(index, region)| (index == slot).then_some(region))
}

fn set_callback(
    callbacks: &mut LookupMap<Value, Vec<(i64, Value)>>,
    operation: Value,
    slot: i64,
    region: Value,
) -> Option<Value> {
    let attached = callbacks.entry(operation).or_default();
    if let Some((_, previous)) = attached.iter_mut().find(|(index, _)| *index == slot) {
        Some(std::mem::replace(previous, region))
    } else {
        attached.push((slot, region));
        None
    }
}

fn register_arity(
    facts: &mut FullState<'_, '_>,
    structure: &SharedStructure,
    count: usize,
) -> Result<(), Error> {
    let mut structure = structure.write();
    if !structure.arities.contains(&count) {
        for slot in 0..count {
            facts.add("AritySlot", (count as i64, slot as i64))?;
        }
        structure.arities.insert(count);
    }
    Ok(())
}

fn remove_use<Key: Eq + std::hash::Hash, Site: Eq + std::hash::Hash>(
    uses: &mut LookupMap<Key, LookupSet<Site>>,
    site: Site,
    value: Key,
) {
    if let Entry::Occupied(mut uses) = uses.entry(value) {
        uses.get_mut().remove(&site);
        if uses.get().is_empty() {
            uses.remove();
        }
    }
}

impl<'a, 'db, 'operations> Deref for State<'a, 'db, 'operations> {
    type Target = FullState<'a, 'db>;

    fn deref(&self) -> &Self::Target {
        &self.facts
    }
}

impl DerefMut for State<'_, '_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.facts
    }
}
