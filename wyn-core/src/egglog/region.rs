//! Schedule the members of one extracted region. Captures are dependencies of its owning operation.
use super::extract::{invalid, Decode};
use super::OptimizeError;
use crate::{LookupMap, LookupSet};
use egglog_engine::{Term, TermId};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub(super) struct Event {
    pub id: TermId,
    pub op: TermId,
    pub args: TermId,
    pub types: TermId,
}

pub(super) struct Schedule {
    pub events: Vec<Event>,
    pub result: TermId,
    pub captures: BTreeSet<(TermId, usize)>,
}

impl Decode<'_> {
    pub(super) fn set(&self, id: TermId) -> Result<&[TermId], OptimizeError> {
        match self.app(id)? {
            ("set-of", members) | ("set-empty", members @ []) => Ok(members),
            _ => Err(invalid("set")),
        }
    }

    pub(super) fn region_parts(
        &self,
        region: TermId,
    ) -> Result<(&[TermId], &[TermId], TermId), OptimizeError> {
        let ("RegionDef", [events, orders, result]) = self.app(region)? else {
            return Err(invalid("region"));
        };
        Ok((self.set(*events)?, self.set(*orders)?, *result))
    }

    pub(super) fn pure_result(&self, region: TermId) -> Result<TermId, OptimizeError> {
        match self.region_parts(region)? {
            ([], [], result) => Ok(result),
            _ => Err(OptimizeError::Unsupported("events in a value-only entry")),
        }
    }

    fn result_uses(&self, roots: &[TermId]) -> Result<BTreeSet<(TermId, usize)>, OptimizeError> {
        let mut work = roots.to_vec();
        let mut seen = LookupSet::default();
        let mut uses = BTreeSet::new();
        while let Some(term) = work.pop() {
            if !seen.insert(term) {
                continue;
            }
            if let Term::App(head, args) = self.dag.get(term) {
                match (head.as_str(), args.as_slice()) {
                    ("Result", [id, i]) => {
                        uses.insert((*id, self.usize(*i)?));
                    }
                    ("RegionDef", _) => uses.extend(self.schedule(term)?.captures),
                    _ => work.extend(args),
                }
            }
        }
        Ok(uses)
    }

    pub(super) fn schedule(&self, region: TermId) -> Result<Schedule, OptimizeError> {
        let (members, orders, result) = self.region_parts(region)?;
        let mut events = Vec::with_capacity(members.len());
        let mut indices = LookupMap::default();
        let mut arities = Vec::with_capacity(members.len());
        for &member in members {
            let ("Eval", [id, op, args, types]) = self.app(member)? else {
                return Err(invalid("event"));
            };
            if indices.insert(*id, events.len()).is_some() {
                return Err(invalid("unique event site"));
            }
            arities.push(self.vector(*types)?.len());
            events.push(Event {
                id: *id,
                op: *op,
                args: *args,
                types: *types,
            });
        }
        let mut inputs = vec![BTreeSet::new(); events.len()];
        for &edge in orders {
            let ("MustPrecede", [before, after]) = self.app(edge)? else {
                return Err(invalid("ordering edge"));
            };
            let (Some(&a), Some(&b)) = (indices.get(before), indices.get(after)) else {
                return Err(invalid("region-local ordering edge"));
            };
            inputs[b].insert(a);
        }
        let mut captures = BTreeSet::new();
        // Include the return value for slot validation and outer captures, but it is never an event.
        for (consumer, uses) in events
            .iter()
            .map(|ev| self.result_uses(&[ev.op, ev.args]))
            .chain(std::iter::once_with(|| self.result_uses(&[result])))
            .enumerate()
        {
            for (id, slot) in uses? {
                if let Some(&producer) = indices.get(&id) {
                    if slot >= arities[producer] {
                        return Err(invalid("event result slot"));
                    }
                    if consumer < events.len() {
                        inputs[consumer].insert(producer);
                    }
                } else {
                    captures.insert((id, slot));
                }
            }
        }
        let mut ready = BTreeSet::new();
        let mut consumers = vec![Vec::new(); events.len()];
        for (i, deps) in inputs.iter().enumerate() {
            if deps.is_empty() {
                ready.insert(i);
            }
            for &producer in deps {
                consumers[producer].push(i);
            }
        }
        let mut ordered = Vec::with_capacity(events.len());
        while let Some(i) = ready.pop_first() {
            ordered.push(events[i]);
            for &j in &consumers[i] {
                inputs[j].remove(&i);
                if inputs[j].is_empty() {
                    ready.insert(j);
                }
            }
        }
        if ordered.len() != events.len() {
            return Err(invalid("acyclic event dependencies"));
        }
        Ok(Schedule {
            events: ordered,
            result,
            captures,
        })
    }
}
