//! Match repeatable expressions against the definitions visible at each occurrence.
//! The scalar interner shares definitions in a single region. Reuse also sees
//! dominating definitions in enclosing regions and pending fusion edits.
use super::{body::BodyGraph, ir::Code};
use crate::egglog::analysis::{self, typed};
use crate::egglog::graph::{Formula, Graph};
use crate::egglog::{query::Query, timing, OptimizeError};
use crate::memory_ir::{Definition, OperationId, RegionId, ValueRef};
use crate::{LookupMap, LookupSet};
use egglog_engine::Value;
use smallvec::SmallVec;
use std::borrow::Cow;
use std::hash::Hash;

#[derive(Clone, Eq, Hash, PartialEq)]
struct Expression<K> {
    code: Code,
    operands: SmallVec<[K; 2]>,
    index: Option<Value>,
    ty: Value,
}

pub(in crate::egglog) struct Reuse<K = ValueRef> {
    visible: LookupMap<Expression<K>, K>,
    pub replacements: LookupMap<K, K>,
}

impl<K> Default for Reuse<K> {
    fn default() -> Self {
        Self {
            visible: LookupMap::new(),
            replacements: LookupMap::new(),
        }
    }
}

impl<K: Copy + Eq + Hash> Reuse<K> {
    fn observe(
        &mut self,
        mut expression: Expression<K>,
        output: K,
        replace: bool,
    ) -> Option<Expression<K>> {
        for operand in &mut expression.operands {
            if let Some(&existing) = self.replacements.get(operand) {
                *operand = existing;
            }
        }
        if let Some(&existing) = self.visible.get(&expression) {
            if replace {
                self.replacements.insert(output, existing);
            }
            None
        } else {
            self.visible.insert(expression.clone(), output);
            Some(expression)
        }
    }
}

impl Reuse<ValueRef> {
    fn visit(
        &mut self,
        query: Query<'_>,
        body: &BodyGraph,
        operation: OperationId,
        replace: bool,
        read_only: bool,
    ) -> Result<Option<Expression<ValueRef>>, OptimizeError> {
        let op = &body.ir.operations[operation];
        let [ty] = op.result_types.as_slice() else {
            return Ok(None);
        };
        let key = body.operations[operation];
        let output = ValueRef::Result(operation, 0);
        let Definition::Other(code) = &op.definition else {
            return Ok(None);
        };
        let stable_read = read_only && matches!(code, Code::Index | Code::TraversalInput);
        let repeatable = stable_read
            || (code.has_expression_identity() && query.contains("RepeatableOperation", key)?);
        if !repeatable || query.value_name(body.names[&output])?.is_none() {
            return Ok(None);
        }
        Ok(self.observe(
            Expression {
                code: code.clone(),
                operands: SmallVec::from_slice(&op.inputs),
                index: query.0.formula_at(key, Formula::Index),
                ty: *ty,
            },
            output,
            replace,
        ))
    }

    /// Prove that a second traversal cannot introduce a new trap. The caller
    /// must establish unchanged memory and corresponding traversal parameters.
    pub fn repeats_traps(
        query: Query<'_>,
        body: &BodyGraph,
        first: RegionId,
        second: RegionId,
    ) -> Result<bool, OptimizeError> {
        let mut reuse = Self::default();
        if body.ir.regions[first].parameters.len() != body.ir.regions[second].parameters.len() {
            return Ok(false);
        }
        for i in 0..body.ir.regions[first].parameters.len() {
            reuse.replacements.insert(ValueRef::Parameter(second, i), ValueRef::Parameter(first, i));
        }
        for &op in &body.ir.regions[first].operations {
            reuse.visit(query, body, op, true, true)?;
        }
        for &op in &body.ir.regions[second].operations {
            reuse.visit(query, body, op, true, true)?;
            if query.contains("OperationTrap", body.operations[op])?
                && !reuse.replacements.contains_key(&ValueRef::Result(op, 0))
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn scope(
        &mut self,
        query: Query<'_>,
        body: &BodyGraph,
        region: RegionId,
        prefixes: &[(RegionId, usize)],
    ) -> Result<(), OptimizeError> {
        for &(ancestor, end) in prefixes {
            for &op in &body.ir.regions[ancestor].operations[..end] {
                self.visit(query, body, op, false, false)?;
            }
        }
        self.region(query, body, region)?;
        self.visible.clear();
        Ok(())
    }

    fn region(
        &mut self,
        query: Query<'_>,
        body: &BodyGraph,
        region: RegionId,
    ) -> Result<(), OptimizeError> {
        let mut definitions = Vec::new();
        for &op in &body.ir.regions[region].operations {
            for edge in &body.ir.operations[op].bodies {
                self.region(query, body, edge.region)?;
            }
            definitions.extend(self.visit(query, body, op, true, false)?);
        }
        for expression in definitions {
            self.visible.remove(&expression);
        }
        Ok(())
    }
}

#[derive(Default)]
struct MemoryEffects {
    writes: LookupMap<Value, LookupSet<Value>>,
    reads: LookupMap<Value, LookupSet<Value>>,
}

impl Reuse<Value> {
    fn execution_region(
        &mut self,
        query: Query<'_>,
        region: Value,
        effects: Option<&MemoryEffects>,
    ) -> Result<(), OptimizeError> {
        let mut definitions = Vec::new();
        let graph = query.0;
        let operations = match graph.region_orders.get(&region) {
            Some(ordered) if !graph.dirty_orders.contains(&region) => Cow::Borrowed(ordered.as_slice()),
            _ => Cow::Owned(query.operations(region)?),
        };
        for &operation in operations.iter() {
            for child in query.0.attached_regions(operation) {
                self.execution_region(query, child, effects)?;
            }
            let code = graph.code(operation)?;
            let stable_read = matches!(code, Code::Index | Code::TraversalInput)
                && effects.is_some_and(|effects| {
                    effects.reads.get(&operation).is_some_and(|reads| {
                        effects.writes.get(&region).is_none_or(|writes| reads.is_disjoint(writes))
                    })
                });
            if !code.has_expression_identity() && !stable_read {
                continue;
            }
            let (output, ty) = if let Some(ty) = graph.interned_scalar_type(operation) {
                (graph.output(operation, 0)?, ty)
            } else {
                if (!query.contains("RepeatableOperation", operation)? && !stable_read)
                    || graph.output_count(operation) != 1
                {
                    continue;
                }
                let output = graph.output(operation, 0)?;
                if query.value_name(output)?.is_none() {
                    continue;
                }
                (output, typed(query, output)?)
            };
            let operands = graph.expression_inputs(operation);
            let expression = Expression {
                code,
                operands,
                index: graph.formula_at(operation, Formula::Index),
                ty,
            };
            if let Some(expression) = self.observe(expression, output, true) {
                definitions.push(expression);
            }
        }
        for expression in definitions {
            self.visible.remove(&expression);
        }
        Ok(())
    }
}

/// Forget completed searches in the lexical roots touched by the edit journal.
pub(in crate::egglog) fn invalidate(graph: &mut Graph) {
    if graph.clean_expression_roots.is_empty() {
        return;
    }
    let changes = &graph.proof_changes;
    let mut regions = changes.regions.clone();
    regions.extend(&graph.dirty_orders);
    {
        let structure = graph.structure().read();
        regions.extend(changes.operations.iter().filter_map(|op| structure.operations.get(op)?.region));
    }
    let mut visited = LookupSet::new();
    for mut region in regions {
        while visited.insert(region) {
            graph.clean_expression_roots.remove(&region);
            let Some(parent) = graph.region_owner(region).and_then(|op| graph.region_of(op)) else {
                break;
            };
            region = parent;
        }
    }
}

pub(in crate::egglog) fn find(
    graph: &mut Graph,
    roots: Vec<Value>,
) -> Result<LookupMap<Value, Value>, OptimizeError> {
    let _timing = timing::span("Rust expression reuse");
    invalidate(graph);
    let mut reuse = Reuse::<Value>::default();
    let effects_current = analysis::current(graph)?;
    let mut effects = MemoryEffects::default();
    if effects_current {
        Query(graph).for_each("RegionWrite", |row| {
            effects.writes.entry(row[0]).or_default().insert(row[1]);
            Ok(())
        })?;
    }
    if effects_current {
        Query(graph).for_each("OperationRead", |row| {
            effects.reads.entry(row[0]).or_default().insert(row[1]);
            Ok(())
        })?;
    }
    let effects = effects_current.then_some(&effects);
    for region in roots {
        if graph.clean_expression_roots.contains(&region) {
            continue;
        }
        let previous = reuse.replacements.len();
        reuse.execution_region(Query(graph), region, effects)?;
        // A structural-only search must leave the effect-aware search eligible.
        if effects_current && reuse.replacements.len() == previous {
            graph.clean_expression_roots.insert(region);
        }
    }
    Ok(reuse.replacements)
}
