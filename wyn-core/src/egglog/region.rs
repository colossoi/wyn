//! Order and captures of the selected regions consumed by shader and host emission.
use super::extract::{app, event_number, invalid, number, vector, Decode};
use super::OptimizeError;
use crate::{LookupMap, LookupSet};
use egglog_engine::sort::SetContainer;
use egglog_engine::{Core, EGraph, FullState, Term, TermDag, TermId, Write};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub(super) struct Event {
    pub id: TermId,
    pub op: TermId,
    pub args: TermId,
    pub types: TermId,
}

pub(super) struct Schedule {
    pub host: super::extract::Body,
    pub events: Vec<Event>,
    pub result: TermId,
    pub returned_writer: Option<TermId>,
    pub captures: BTreeSet<(TermId, usize)>,
}

fn set(dag: &TermDag, id: TermId) -> Result<&[TermId], OptimizeError> {
    match app(dag, id)? {
        ("set-of", members) | ("set-empty", members @ []) => Ok(members),
        _ => Err(invalid("set")),
    }
}

fn region_parts(dag: &TermDag, id: TermId) -> Result<(&[TermId], &[TermId], TermId), OptimizeError> {
    let ("RegionDef", [events, orders, result, _]) = app(dag, id)? else {
        return Err(invalid("region"));
    };
    Ok((set(dag, *events)?, set(dag, *orders)?, *result))
}

/// Verify the selected alternative, even when no motion was requested.
/// A replacement body must inherit the original activation or discharge its proofs.
pub(super) fn validate_scope(
    dag: &TermDag,
    region: TermId,
    site: Option<TermId>,
) -> Result<(), OptimizeError> {
    let ("RegionDef", &[events, _, _, proofs]) = app(dag, region)? else {
        return Err(invalid("region"));
    };
    for &proof in set(dag, proofs)? {
        let ("Requires", &[_, cert]) = app(dag, proof)? else {
            return Err(invalid("certified result"));
        };
        if !matches!(app(dag, cert)?, ("RangeSize", &[scope]) if Some(scope) == site) {
            return Err(invalid("result certificate from the selected region"));
        }
    }
    for &event in set(dag, events)? {
        let ("Eval", &[_, _, _, _, certs]) = app(dag, event)? else {
            return Err(invalid("region member"));
        };
        for &cert in set(dag, certs)? {
            if !matches!(app(dag, cert)?, ("OnPath", &[scope]) if Some(scope) == site) {
                return Err(invalid("event certificate from the selected region"));
            }
        }
    }
    Ok(())
}

impl<'a> Decode<'a> {
    pub(super) fn set(&self, id: TermId) -> Result<&[TermId], OptimizeError> {
        set(self.dag, id)
    }
    pub(super) fn region_parts(&self, id: TermId) -> Result<(&[TermId], &[TermId], TermId), OptimizeError> {
        region_parts(self.dag, id)
    }

    pub(super) fn pure_result(&self, region: TermId) -> Result<TermId, OptimizeError> {
        match self.region_parts(region)? {
            ([], [], result) => Ok(result),
            _ => Err(OptimizeError::Unsupported("events in a value-only entry")),
        }
    }

    pub(super) fn schedule(&self, id: TermId) -> Result<&'a Schedule, OptimizeError> {
        let Some(schedule) = self.physical.schedules.get(&id) else {
            return Err(invalid("selected region schedule"));
        };
        Ok(schedule)
    }
}

// Stop at lexical boundaries. Egglog determines which of a child's reads are free.
fn record_reads(
    db: &mut FullState<'_, '_>,
    dag: &TermDag,
    owner: TermId,
    roots: &[TermId],
    regions: &mut Vec<TermId>,
) -> Result<(), OptimizeError> {
    let mut work = roots.to_vec();
    let mut seen = LookupSet::default();
    while let Some(term) = work.pop() {
        if !seen.insert(term) {
            continue;
        }
        let Term::App(head, args) = dag.get(term) else {
            continue;
        };
        match (head.as_str(), args.as_slice()) {
            ("Result", [site, index]) => {
                let slot = number(dag, *index)?;
                if slot < 0 {
                    return Err(invalid("nonnegative event result slot"));
                }
                db.add("WitnessRead", (owner as i64, *site as i64, slot))?;
            }
            ("RegionDef", _) => {
                db.add("WitnessChild", (owner as i64, term as i64))?;
                regions.push(term);
            }
            _ => work.extend(args),
        }
    }
    Ok(())
}

fn record_regions(
    db: &mut FullState<'_, '_>,
    dag: &TermDag,
    mut work: Vec<TermId>,
) -> Result<LookupMap<TermId, Schedule>, OptimizeError> {
    let mut schedules = LookupMap::default();
    let mut seen = LookupSet::default();
    let mut recorded_members = LookupSet::default();
    while let Some(region) = work.pop() {
        if !seen.insert(region) {
            continue;
        }
        let Term::App(head, args) = dag.get(region) else {
            continue;
        };
        if let ("KernelBody", [_, _, _, body]) = (head.as_str(), args.as_slice()) {
            let mut root = *body;
            while let ("Lambda", [_, _, inner]) = app(dag, region_parts(dag, root)?.2)? {
                root = *inner;
            }
            db.add("WitnessStageRoot", root as i64)?;
        } else if head == "EmptyBody" {
            db.add("WitnessStageRoot", region as i64)?;
        }
        if head != "RegionDef" {
            work.extend(args);
            continue;
        }
        let (members, edges, result) = region_parts(dag, region)?;
        let mut sites = BTreeSet::new();
        let mut events = Vec::with_capacity(members.len());
        for &member in members {
            let ("Eval", &[id, op, args, types, certs]) = app(dag, member)? else {
                return Err(invalid("region member"));
            };
            if !sites.insert(db.base_to_value(id as i64)) {
                return Err(invalid("unique event site"));
            }
            db.add(
                "WitnessMember",
                (
                    region as i64,
                    member as i64,
                    id as i64,
                    vector(dag, types)?.len() as i64,
                    event_number(dag, id)?,
                ),
            )?;
            if recorded_members.insert(member) {
                db.add("WitnessSelectedOp", (member as i64, op as i64))?;
                record_reads(db, dag, member, &[op, args, certs], &mut work)?;
            }
            events.push(Event { id, op, args, types });
        }
        for &edge in edges {
            let ("MustPrecede", &[before, after]) = app(dag, edge)? else {
                return Err(invalid("ordering edge"));
            };
            if !sites.contains(&db.base_to_value(before as i64))
                || !sites.contains(&db.base_to_value(after as i64))
            {
                return Err(invalid("region-local ordering edge"));
            }
            db.add("WitnessEdge", (region as i64, before as i64, after as i64))?;
        }
        let sites = db.container_to_value(SetContainer {
            data: sites,
            do_rebuild: false,
        });
        db.set("WitnessSites", region as i64, sites)?;
        db.add("WitnessRegionResult", (region as i64, result as i64))?;
        if let ("Result", [id, slot]) = app(dag, result)? {
            db.add(
                "WitnessReturnedSlot",
                (region as i64, *id as i64, number(dag, *slot)?),
            )?;
        }
        record_reads(db, dag, region, &[result, args[3]], &mut work)?;
        schedules.insert(
            region,
            Schedule {
                host: Default::default(),
                events,
                result,
                returned_writer: None,
                captures: BTreeSet::new(),
            },
        );
    }
    Ok(schedules)
}

pub(super) fn plan_schedules(
    graph: &mut EGraph,
    dag: &TermDag,
    roots: impl IntoIterator<Item = TermId>,
) -> Result<LookupMap<TermId, Schedule>, OptimizeError> {
    // Standalone readouts may use a new DAG on the same graph.
    if graph.get_function("WitnessSites").is_some() {
        for name in graph.get_function_names().into_iter().filter(|n| n.starts_with("Witness")) {
            graph.clear_function(&name)?;
        }
    } else {
        graph.parse_and_run_program(None, include_str!("selected_regions.egg"))?;
    }
    let mut schedules =
        graph.update(|mut db| Ok(record_regions(&mut db, dag, roots.into_iter().collect())))??;
    graph.parse_and_run_program(None, super::phases::ORDER_EVENTS)?;
    if graph.get_size("WitnessBadSlot") != 0 {
        return Err(invalid("event result slot"));
    }
    let n = |value| graph.value_to_base::<i64>(value);
    let mut order = LookupMap::default();
    graph.function_entries("WitnessRank", |row| {
        let [region, site, number] = row.inputs else {
            unreachable!("WitnessRank schema")
        };
        order.insert(
            (n(*region) as usize, n(*site) as usize),
            (n(row.output), n(*number)),
        );
    })?;
    for (&region, schedule) in &mut schedules {
        for event in &schedule.events {
            let Some(&(rank, _)) = order.get(&(region, event.id)) else {
                return Err(invalid("rank for selected event"));
            };
            if rank >= schedule.events.len() as i64 {
                return Err(invalid("acyclic event dependencies"));
            }
        }
        schedule.events.sort_unstable_by_key(|e| order[&(region, e.id)]);
    }
    graph.constructor_enodes("WitnessCapture", |row| {
        let [region, site, slot] = row.children else {
            unreachable!("WitnessCapture schema")
        };
        let region = n(*region) as usize;
        let Some(schedule) = schedules.get_mut(&region) else {
            unreachable!("capture for selected region {region}")
        };
        schedule.captures.insert((n(*site) as usize, n(*slot) as usize));
    })?;
    Ok(schedules)
}
