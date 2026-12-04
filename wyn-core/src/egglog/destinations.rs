//! Assign logical destinations after value optimization, before SSA extraction.
use super::extract::{invalid, Decode};
use super::OptimizeError;
use crate::{BindingRef, LookupSet};
use egglog_engine::sort::VecContainer;
use egglog_engine::{Core, EGraph, RawValues, Read, ReadState, TermId, Value, Write};

pub(super) fn assign(graph: &mut EGraph) -> Result<(), OptimizeError> {
    graph.parse_and_run_program(None, "(run-schedule (saturate destination-boundaries))")?;
    // Only roots get fresh destinations. Children inherit the parent's ID, so :no-merge
    // never has to reconcile a speculative default with a later forwarding decision.
    let roots = graph.read(|db| -> Result<_, OptimizeError> {
        let mut assigned = LookupSet::default();
        db.constructor_enodes("ForwardDest", |row| {
            assigned.insert((row.children[2], row.children[3]));
        })?;
        let mut events = Vec::new();
        db.constructor_enodes("Eval", |row| events.push((row.children[0], row.children[3])))?;
        let mut roots = Vec::new();
        for (id, types) in events {
            let Some(types) = db.value_to_container::<VecContainer>(types) else {
                return Err(invalid("event result types"));
            };
            for slot in 0..types.data.len() as i64 {
                // Equivalent region implementations can share a logical output slot.
                if assigned.insert((id, db.base_to_value(slot))) {
                    roots.push((id, slot));
                }
            }
        }
        Ok(roots)
    })?;
    graph.update(|mut db| {
        let register = db.add("Virtual", RawValues(vec![]))?;
        let formal = db.add("OutputParameter", 0_i64)?;
        for (n, (event, slot)) in roots.into_iter().enumerate() {
            let rep = if db.contains("FormalOutput", (event, slot))? { formal } else { register };
            let dest = db.add("Dest", n as i64)?;
            db.set("OutputDest", (event, slot), dest)?;
            db.set("DestRep", dest, rep)?;
        }
        Ok(())
    })?;
    graph.parse_and_run_program(None, "(run-schedule (saturate destination-forwarding))")?;
    Ok(())
}

// A decoded table value lives only while emitting its consumer.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Representation {
    Virtual,
    OutputParameter(i64),
    Buffer {
        binding: BindingRef,
        length: u32,
    },
    Discard,
}

fn decode(db: &ReadState<'_, '_>, value: Value) -> Result<Representation, OptimizeError> {
    if db.eclass_of("Virtual", RawValues(vec![]))? == Some(value) {
        return Ok(Representation::Virtual);
    }
    if db.eclass_of("Discard", RawValues(vec![]))? == Some(value) {
        return Ok(Representation::Discard);
    }
    let mut param = None;
    db.enodes_for_eclass("OutputParameter", value, |node| {
        param = Some(db.value_to_base(node.children[0]));
    })?;
    if let Some(slot) = param {
        return Ok(Representation::OutputParameter(slot));
    }
    let mut view = None;
    db.enodes_for_eclass("BufferView", value, |node| {
        let c = node.children;
        view = Some((c[0], db.value_to_base::<i64>(c[1]), c[2], c[3]));
    })?;
    let Some((resource, offset, shape, strides)) = view else {
        return Err(invalid("destination representation"));
    };
    let one = [db.base_to_value(1_i64)];
    let (Some(shape), Some(strides)) = (
        db.value_to_container::<VecContainer>(shape),
        db.value_to_container::<VecContainer>(strides),
    ) else {
        return Err(invalid("buffer view dimensions"));
    };
    let [length] = shape.data.as_slice() else {
        return Err(invalid("rank-one output view"));
    };
    if offset != 0 || strides.data != one {
        return Err(OptimizeError::Unsupported("non-contiguous output view"));
    }
    let length = u32::try_from(db.value_to_base::<i64>(*length)).map_err(|_| invalid("buffer length"))?;
    let mut descriptor = None;
    db.enodes_for_eclass("Resource", resource, |node| {
        descriptor = Some((
            db.value_to_base::<i64>(node.children[0]),
            db.value_to_base::<i64>(node.children[1]),
        ));
    })?;
    let Some((set, slot)) = descriptor else {
        return Err(invalid("output resource"));
    };
    let binding = BindingRef::new(
        u32::try_from(set).map_err(|_| invalid("descriptor set"))?,
        u32::try_from(slot).map_err(|_| invalid("descriptor binding"))?,
    );
    Ok(Representation::Buffer { binding, length })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Traversal {
    InvocationX,
    SerialRange,
}

pub(super) struct Launch {
    pub groups: u32,
    pub width: u32,
    pub traversal: Traversal,
}

impl Decode<'_> {
    pub(super) fn launch(&self, name: &str) -> Result<Launch, OptimizeError> {
        self.graph.read(|db| {
            let Some(plan) = db.lookup("EntryLaunch", name)? else {
                return Err(invalid("entry launch plan"));
            };
            let mut parts = None;
            db.enodes_for_eclass("Launch1D", plan, |node| {
                parts = Some((
                    db.value_to_base::<i64>(node.children[0]),
                    db.value_to_base::<i64>(node.children[1]),
                    node.children[2],
                ));
            })?;
            let Some((groups, width, mode)) = parts else {
                return Err(invalid("1D launch"));
            };
            let traversal = if db.eclass_of("InvocationX", RawValues(vec![]))? == Some(mode) {
                Traversal::InvocationX
            } else if db.eclass_of("SerialRange", RawValues(vec![]))? == Some(mode) {
                Traversal::SerialRange
            } else {
                return Err(invalid("map traversal policy"));
            };
            Ok(Launch {
                groups: u32::try_from(groups).map_err(|_| invalid("launch group count"))?,
                width: u32::try_from(width).map_err(|_| invalid("launch width"))?,
                traversal,
            })
        })
    }

    pub(super) fn entry_output(&self, name: &str) -> Result<Representation, OptimizeError> {
        self.entry_output_at(name, 0)
    }

    pub(super) fn entry_output_at(&self, name: &str, slot: i64) -> Result<Representation, OptimizeError> {
        self.graph.read(|db| {
            let Some(rep) = db.lookup("EntryOutput", (name, slot))? else {
                return Err(invalid("entry output destination"));
            };
            decode(&db, rep)
        })
    }

    pub(super) fn output_dest(&self, event: TermId, slot: i64) -> Result<Representation, OptimizeError> {
        let ("Ev", [n]) = self.app(event)? else {
            return Err(invalid("event ID"));
        };
        let id = self.number(*n)?;
        self.graph.read(|db| {
            let Some(event) = db.eclass_of("Ev", id)? else {
                return Err(invalid("event site"));
            };
            let Some(dest) = db.lookup("OutputDest", (event, slot))? else {
                return Err(invalid("event output destination"));
            };
            let Some(rep) = db.lookup("DestRep", dest)? else {
                return Err(invalid("physical destination"));
            };
            decode(&db, rep)
        })
    }
}
