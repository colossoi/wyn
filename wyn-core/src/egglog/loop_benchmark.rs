use super::OptimizeError;
use egglog_engine::sort::{SetContainer, VecContainer};
use egglog_engine::{Core, EGraph, Read, Value};
use std::collections::HashSet;
use std::io;
use std::mem::size_of;

pub(super) fn snapshot(graph: &EGraph, label: &str) -> Result<(), OptimizeError> {
    graph.read(|db| -> Result<(), OptimizeError> {
        let mut classes = HashSet::new();
        let mut core_rows = 0;
        for (name, function) in graph.functions_iter() {
            let signature = function.func_type();
            let rows = db.table_size(name).unwrap_or_default();
            // Egglog desugars relations into constructors of synthetic sorts.
            let relation = include_str!("schema.egg")
                .lines()
                .filter_map(|line| line.strip_prefix("(relation "))
                .any(|decl| decl.split_whitespace().next() == Some(name.as_str()));
            let core = !name.starts_with("Loop")
                && !relation
                && signature.output.is_eq_sort()
                && db.constructor_schema(name).is_ok();
            if core {
                core_rows += rows;
                db.constructor_enodes(name, |node| {
                    classes.insert((signature.output.name(), node.eclass));
                })?;
            }
            eprintln!(
                "loop-table {label} {name} {rows} {}",
                if core { "core" } else { "fact" }
            );
        }
        let mut containers = 0;
        let mut bytes = 0;
        db.container_values().for_each::<VecContainer>(|vec, _| {
            containers += 1;
            bytes += size_of::<VecContainer>() + vec.data.capacity() * size_of::<Value>();
        });
        db.container_values().for_each::<SetContainer>(|set, _| {
            containers += 1;
            bytes += size_of::<SetContainer>() + set.data.len() * size_of::<Value>();
        });
        eprintln!(
            "loop-size {label} {core_rows} {} {containers} {bytes}",
            classes.len()
        );
        Ok(())
    })?;
    // The parent reads the live process's working set and private bytes at this boundary.
    eprintln!("loop-checkpoint {label}");
    let mut ack = String::new();
    io::stdin().read_line(&mut ack).map_err(|err| OptimizeError::Output(err.to_string()))?;
    Ok(())
}
