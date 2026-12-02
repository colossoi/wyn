//! Plan backend function emission when storage access differs by entry.
//!
//! Storage bindings are statically embedded in view types, so a helper that
//! touches one cannot select a different module global at runtime. Most
//! helpers either touch no storage or are reached under one access signature;
//! only helpers reached under conflicting signatures receive variants. The
//! plan contains indices and emitted names only and never owns or rewrites IR.

use crate::types;
use crate::EntryId;
use crate::FunctionId;
use std::collections::{BTreeMap, HashSet, VecDeque};
use wyn_host::ResourceId;

use crate::ssa::types::{FuncBody, InstKind, Program};
use crate::{BindingRef, LookupMap, ResourceAccess};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]

pub(crate) struct FunctionEmissionId(pub(crate) usize);

#[derive(Clone, Debug)]
pub(crate) struct FunctionEmission {
    /// Structural identity for this concrete storage-specialized emission.
    pub(crate) id: FunctionEmissionId,
    pub(crate) function: FunctionId,
    pub(crate) name: String,
    pub(crate) entry_context: EntryId,
}

pub(crate) struct StorageFunctionVariants {
    emissions: Vec<FunctionEmission>,
    entry_emissions: LookupMap<EntryId, LookupMap<FunctionId, FunctionEmissionId>>,
    entry_names: LookupMap<EntryId, LookupMap<FunctionId, String>>,
    entry_accesses: LookupMap<EntryId, LookupMap<BindingRef, ResourceAccess>>,
}

impl StorageFunctionVariants {
    pub(crate) fn new<Tag, GlobalContext>(program: &Program<Tag, GlobalContext>) -> Self {
        Self::new_with_accesses(program, |entry| entry.shader_storage_accesses())
    }

    pub(crate) fn for_spirv<Tag, GlobalContext>(program: &Program<Tag, GlobalContext>) -> Self {
        Self::new_with_accesses(program, |entry| entry.spirv_storage_accesses())
    }

    fn new_with_accesses<Tag, GlobalContext>(
        program: &Program<Tag, GlobalContext>,
        accesses_for_entry: impl Fn(&crate::ssa::types::EntryPoint) -> LookupMap<BindingRef, ResourceAccess>,
    ) -> Self {
        let mut name_counts = LookupMap::new();
        for function in &program.functions {
            *name_counts.entry(&function.name).or_insert(0) += 1;
        }
        let function_indices = program
            .functions
            .iter()
            .enumerate()
            .map(|(index, function)| (function.id, index))
            .collect::<LookupMap<_, _>>();
        let calls = program
            .functions
            .iter()
            .map(|function| body_calls(&function.body, &function_indices))
            .collect::<Vec<_>>();
        let mut dependencies = program
            .functions
            .iter()
            .map(|function| direct_storage_bindings(&function.body))
            .collect::<Vec<_>>();
        loop {
            let previous = dependencies.clone();
            let mut changed = false;
            for (function, callees) in calls.iter().enumerate() {
                for &callee in callees {
                    let old_len = dependencies[function].len();
                    dependencies[function].extend(previous[callee].iter().copied());
                    changed |= dependencies[function].len() != old_len;
                }
            }
            if !changed {
                break;
            }
        }

        let entry_accesses = program
            .entry_points
            .iter()
            .map(|entry| (entry.id, accesses_for_entry(entry)))
            .collect::<LookupMap<_, _>>();
        let reachable = program
            .entry_points
            .iter()
            .map(|entry| {
                (
                    entry.id,
                    reachable_functions(&entry.body, &calls, &function_indices),
                )
            })
            .collect::<Vec<_>>();
        let mut emissions = Vec::new();
        let mut entry_names = program
            .entry_points
            .iter()
            .map(|entry| (entry.id, LookupMap::new()))
            .collect::<LookupMap<_, _>>();
        let mut entry_emissions = program
            .entry_points
            .iter()
            .map(|entry| (entry.id, LookupMap::new()))
            .collect::<LookupMap<_, _>>();
        for (function_index, function) in program.functions.iter().enumerate() {
            // Display names need not be unique across array-layout specializations.
            let name = if name_counts[&function.name] > 1 {
                format!("_w_function_{}_{}", function.id, function.name)
            } else {
                function.name.clone()
            };
            let mut contexts = BTreeMap::<Vec<(ResourceId, bool)>, Vec<EntryId>>::new();
            for (entry_id, functions) in &reachable {
                if functions.contains(&function_index) {
                    let mut signature = dependencies[function_index]
                        .iter()
                        .map(|&binding| {
                            let entry = &program.entry_points.iter().find(|entry| entry.id == *entry_id);
                            let Some(entry) = entry else {
                                unreachable!("reachable entry must exist");
                            };
                            let descriptor = entry.resource_bindings.get(&binding);
                            let writable = descriptor
                                .and_then(|descriptor| entry_accesses[entry_id].get(descriptor))
                                .is_none_or(|access| access.writes());
                            (binding, writable)
                        })
                        .collect::<Vec<_>>();
                    signature.sort_unstable();
                    contexts.entry(signature).or_default().push(*entry_id);
                }
            }

            let needs_variants = contexts.len() > 1;
            for (variant_index, entries) in contexts.values().enumerate() {
                let name = if needs_variants {
                    format!("_w_storage_{}_{}_{}", function.id, variant_index, name)
                } else {
                    name.clone()
                };
                for &entry in entries {
                    entry_emissions
                        .get_mut(&entry)
                        .expect("entry emission map must exist for every entry")
                        .insert(function.id, FunctionEmissionId(emissions.len()));
                    entry_names
                        .get_mut(&entry)
                        .expect("entry name map must exist for every entry")
                        .insert(function.id, name.clone());
                }
                emissions.push(FunctionEmission {
                    id: FunctionEmissionId(emissions.len()),
                    function: function.id,
                    name,
                    entry_context: entries[0],
                });
            }
        }

        Self {
            emissions,
            entry_emissions,
            entry_names,
            entry_accesses,
        }
    }

    pub(crate) fn emissions(&self) -> &[FunctionEmission] {
        &self.emissions
    }

    pub(crate) fn names_for_entry(&self, entry: EntryId) -> &LookupMap<FunctionId, String> {
        &self.entry_names[&entry]
    }

    pub(crate) fn emissions_for_entry(&self, entry: EntryId) -> &LookupMap<FunctionId, FunctionEmissionId> {
        &self.entry_emissions[&entry]
    }

    pub(crate) fn accesses_for(&self, entry: EntryId) -> &LookupMap<BindingRef, ResourceAccess> {
        &self.entry_accesses[&entry]
    }
}

fn body_calls(body: &FuncBody, indices: &LookupMap<FunctionId, usize>) -> Vec<usize> {
    body.inner
        .insts
        .iter()
        .filter_map(|(_, instruction)| match &instruction.data {
            InstKind::Call { function: callee, .. } => indices.get(callee).copied(),
            _ => None,
        })
        .collect()
}

fn direct_storage_bindings(body: &FuncBody) -> HashSet<ResourceId> {
    body.inner.values.iter().filter_map(|(_, value)| types::array_view_buffer(&value.ty)).collect()
}

fn reachable_functions(
    body: &FuncBody,
    calls: &[Vec<usize>],
    indices: &LookupMap<FunctionId, usize>,
) -> HashSet<usize> {
    let mut reachable = HashSet::new();
    let mut pending = VecDeque::from(body_calls(body, indices));
    while let Some(function) = pending.pop_front() {
        if reachable.insert(function) {
            pending.extend(calls[function].iter().copied());
        }
    }
    reachable
}
