use super::{Fused, OptimizeError, Program, loop_benchmark};
use crate::types::{Type, TypeName};
use egglog_engine::{EGraph, Write};
use std::env;
use std::time::{Duration, Instant};
use wyn_base::timing;

const RULES: &str = concat!(
    include_str!("loop_local.egg"),
    include_str!("loop_equivalence.egg"),
    include_str!("loop_dependencies.egg"),
    include_str!("loop_liveness.egg"),
    include_str!("loop_candidates.egg"),
    include_str!("loop_fusion.egg"),
    include_str!("loop_guarded.egg"),
    "(unstable-combined-ruleset loop-revisit value-types scalar-folding loop-local loop-equivalence loop-dependencies loop-liveness loop-candidates loop-fusion)"
);

pub(super) fn run(program: &mut Program<Fused>) -> Result<(), OptimizeError> {
    let graph = &mut program.graph;
    timing::time("egglog / register loop rules", || -> Result<(), OptimizeError> {
        graph.parse_and_run_program(None, RULES)?;
        // Vector types are opaque handles. Only the immutable arena knows their lane type.
        graph.update(|mut db| {
            for (id, ty) in program.types.iter() {
                if let Type::Constructed(TypeName::Vec, args) = ty {
                    if matches!(
                        args.first(),
                        Some(Type::Constructed(TypeName::Int(_) | TypeName::UInt(_), _))
                    ) {
                        let vector = db.add("TypeRef", i64::from(*id))?;
                        db.add("LoopInteger", vector)?;
                    }
                }
            }
            Ok(())
        })?;
        Ok(())
    })?;
    for rules in [
        "loop-local",
        "loop-equivalence",
        "loop-dependencies",
        "loop-liveness",
        "loop-candidates",
        "loop-fusion",
        "loop-revisit",
        "guarded-loop-demand",
        "guarded-loop-check",
        "guarded-loop-select",
    ] {
        timing::time(rules, || saturate(graph, rules))?;
    }
    if env::var_os("WYN_EGGLOG_PROFILE").is_some() {
        loop_benchmark::snapshot(graph, "stable")?;
        for label in ["revisit1", "revisit2", "revisit3"] {
            saturate(graph, "loop-revisit")?;
            loop_benchmark::snapshot(graph, label)?;
        }
        loop_benchmark::snapshot(graph, "optimized")?;
    }
    Ok(())
}

pub(super) fn saturate(graph: &mut EGraph, rules: &str) -> Result<(), OptimizeError> {
    let start = Instant::now();
    let profile = env::var_os("WYN_EGGLOG_PROFILE").is_some();
    let mut matches = 0;
    let mut search_apply = Duration::ZERO;
    let mut merge = Duration::ZERO;
    let mut rebuild = Duration::ZERO;
    loop {
        let report = graph.step_rules(rules)?;
        if profile && rules == "loop-equivalence" {
            for (rule, hits) in &report.num_matches_per_rule {
                eprintln!("loop-hits {hits} {rule:?}");
            }
        }
        matches += report.num_matches_per_rule.values().sum::<usize>();
        search_apply += report.search_and_apply_time_per_ruleset.values().sum::<Duration>();
        merge += report.merge_time_per_ruleset.values().sum::<Duration>();
        rebuild += report.rebuild_time_per_ruleset.values().sum::<Duration>();
        if report.can_stop {
            break;
        }
    }
    if profile {
        eprintln!(
            "loop-rule {rules} {matches} {} {} {}",
            search_apply.as_nanos(),
            merge.as_nanos(),
            rebuild.as_nanos()
        );
    }
    let elapsed = start.elapsed();
    if profile {
        eprintln!("loop / {rules}: {:.6} ms", elapsed.as_secs_f64() * 1000.0);
    }
    Ok(())
}
