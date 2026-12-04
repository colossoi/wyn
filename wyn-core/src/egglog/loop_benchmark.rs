//! Opt-in measurements over the whole imported graph. Detailed snapshots run outside pass timers.
use super::extract::Decode;
use super::to_ssa::{Destination, lower_region};
use super::{HostPrepared, OptimizeError, Program};
use crate::ssa::builder::FuncBuilder;
use crate::ssa::types::Terminator;
use crate::types;
use egglog_engine::sort::{SetContainer, VecContainer};
use egglog_engine::{Core, EGraph, Read, Term, Value};
use std::collections::BTreeMap;
use std::collections::HashSet;
use std::io;
use std::mem::size_of;
use std::time::Instant;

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

pub(super) fn measure_extraction(program: &Program<HostPrepared>) -> Result<(), OptimizeError> {
    let graph = &program.graph;
    let start = Instant::now();
    let (keys, regions, dag) = graph.function_to_dag("DefinitionBody", usize::MAX, true)?;
    let elapsed = start.elapsed();
    let Some(regions) = regions else {
        return Err(OptimizeError::Output(
            "missing extracted definition bodies".into(),
        ));
    };
    if keys.len() != graph.get_size("DefinitionBody")
        || regions.len() != keys.len()
        || (0..dag.size()).any(|id| matches!(dag.get(id), Term::Var(name) if name == "Unextractable"))
    {
        return Err(OptimizeError::Output(
            "incomplete whole-definition extraction".into(),
        ));
    }
    eprintln!("loop-roots {} {}", regions.len(), dag.size());
    eprintln!(
        "loop / extract definitions: {:.6} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    let src = Decode {
        dag: &dag,
        spans: &Default::default(),
        types: &program.types,
        graph,
        definitions: &Default::default(),
        callables: &Default::default(),
        reused_partials: &Default::default(),
        physical: &Default::default(),
    };
    let start = Instant::now();
    for region in regions {
        std::hint::black_box(src.schedule(region)?);
    }
    eprintln!(
        "loop / schedule extracted definitions: {:.6} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
    Ok(())
}

// Run the real SSA emitter with a virtual return destination for each imported definition.
// Failed attempts contribute no instructions or bodies to the completion count.
pub(super) fn measure_ssa(src: &Decode<'_>) {
    let start = Instant::now();
    let mut complete = 0;
    let mut instructions = 0;
    let mut failures = BTreeMap::new();
    for &root in src.definitions.values() {
        let attempt = (|| -> Result<usize, OptimizeError> {
            let (params, body) = src.function_body(root)?;
            let mut builder =
                FuncBuilder::new(params.iter().map(|(_, ty)| ty.clone()).collect(), types::unit());
            let locals = params
                .iter()
                .enumerate()
                .map(|(i, (sym, _))| (*sym, builder.get_param(i).into()))
                .collect();
            let value = lower_region(src, body, &mut builder, locals, Destination::Virtual, None)?;
            let ty = value.map(|v| builder.func().value_ref_type(v)).unwrap_or_else(types::unit);
            builder.terminate(Terminator::Return(value))?;
            let mut function = builder.finish()?;
            function.return_ty = ty;
            Ok(std::hint::black_box(function).num_insts())
        })();
        match attempt {
            Ok(count) => {
                complete += 1;
                instructions += count;
            }
            Err(error) => *failures.entry(error.to_string()).or_insert(0_usize) += 1,
        }
    }
    let elapsed = start.elapsed();
    eprintln!("loop-ssa {complete} {} {instructions}", src.definitions.len());
    for (reason, count) in failures {
        eprintln!("loop-ssa-rejected {count} {reason}");
    }
    eprintln!(
        "loop / lower definitions to SSA: {:.6} ms",
        elapsed.as_secs_f64() * 1000.0
    );
}
