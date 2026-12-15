//! Check scalar sharing across the public source-to-SSA pipeline.
#[path = "support/pipeline.rs"]
mod pipeline;

use std::collections::HashSet;
use wyn_core::flow::ControlHeader;
use wyn_core::host::Pipeline;
use wyn_core::op::{BinaryOperator, OpTag};
use wyn_core::ssa::types::{BlockId, FuncBody, InstKind};
use wyn_core::ssa::{self, eliminate_dead_pure_instructions};
use wyn_core::{BindingRef, CodegenTarget, FunctionId, PipelineTopologyPolicy};

fn elaborate(source: &str) -> ssa::stage::Elaborated {
    pipeline::lower_with_options(
        &pipeline::source(source),
        CodegenTarget::Portable,
        wyn_core::egglog::ScalarOptimization::Full,
        PipelineTopologyPolicy::AllowGenerated,
    )
}

fn inside_loop(body: &FuncBody, target: BlockId) -> bool {
    body.inner.blocks.iter().any(|(header, block)| {
        let Some(ControlHeader::Loop { merge, .. }) = block.control_header else {
            return false;
        };
        let mut seen = HashSet::from([merge]);
        let mut pending = vec![header];
        while let Some(block) = pending.pop() {
            if seen.insert(block) {
                if block == target {
                    return true;
                }
                pending.extend(body.inner.blocks[block].term.successors());
            }
        }
        false
    })
}

#[test]
fn division_and_remainder_used_by_a_condition_are_reused_in_both_arms() {
    assert_case_operations(&[
        "entry main(input:[]i32) i32=let i=input[0] let width=input[1] in let q=i/width let r=i%width in if q<r then q-r else q+r",
        "entry main(xs:[]i32,divisors:[]i32) []i32=let width=divisors[0] in map(|i|loop total=0 for j<3 do let q=(i+j)/width let r=(i+j)%width in total+(if q<r then q-r else q+r),xs)",
    ], &[OpTag::BinOp(BinaryOperator::Divide), OpTag::BinOp(BinaryOperator::Remainder)], 1);
}

#[test]
fn division_and_remainder_are_reused_from_enclosing_loop_scopes() {
    let placed = live_instructions(elaborate(
        r#"
entry case_0(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|
    let pixel = @[i % width, i / width] in
    loop total = pixel.x + pixel.y for k < 2 do total + pixel.x + pixel.y,xs)
entry case_1(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|
    let pixel = @[i % width, i / width] in
    loop total = pixel.x + pixel.y for j < 2 do
      loop inner = total for k < 2 do inner + pixel.x + pixel.y,xs)
entry case_2(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|
    loop total = 0 for j < 2 do
      let pixel = @[(i + j) % width, (i + j) / width] in
      loop inner = total + pixel.x + pixel.y for k < 2 do
        inner + pixel.x + pixel.y,xs)
"#,
    ));
    for index in 0..3 {
        let bodies = reachable_bodies(&placed, &format!("case_{index}"));
        for op in [BinaryOperator::Divide, BinaryOperator::Remainder] {
            let sites = bodies.iter().flat_map(|body| body.inner.insts.values()).filter(|node| matches!(&node.data, InstKind::Op { tag: OpTag::BinOp(actual), .. } if *actual == op)).count();
            assert_eq!(sites, 1, "case {index}: {op:?}");
        }
    }
}

#[test]
fn division_reuse_respects_loop_dominance_and_carried_values() {
    let placed = live_instructions(elaborate(
        r#"
entry header(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|
  let total = loop total=0 while total<i/width+i%width do total+1 in total+i/width+i%width,xs)
entry body(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|loop total=0 for k<i do total+i/width+i%width,xs)
entry carried(xs:[]i32,divisors:[]i32) []i32 = let width=divisors[0] in map(|i|loop total=i/width+i%width for k<2 do total/width+total%width,xs)
"#,
    ));
    for (name, expected) in [("header", 1), ("body", 1), ("carried", 2)] {
        let bodies = reachable_bodies(&placed, name);
        for operator in [BinaryOperator::Divide, BinaryOperator::Remainder] {
            let count = bodies
                .iter()
                .flat_map(|b| b.inner.insts.values())
                .filter(|n| matches!(n.data, InstKind::Op { tag: OpTag::BinOp(op), .. } if op == operator))
                .count();
            assert_eq!(count, expected, "{name}: {operator:?}");
        }
        if name == "body" {
            for body in bodies {
                for node in body.inner.insts.values() {
                    if matches!(
                        node.data,
                        InstKind::Op {
                            tag: OpTag::BinOp(BinaryOperator::Divide | BinaryOperator::Remainder),
                            ..
                        }
                    ) {
                        assert!(inside_loop(body, node.placement.block().unwrap()));
                    }
                }
            }
        }
    }
}

fn intrinsic(name: &str) -> OpTag<BindingRef, FunctionId> {
    OpTag::Intrinsic {
        id: wyn_core::builtins::catalog().lookup_by_any_name(name).unwrap().id,
        overload_idx: 0,
    }
}

fn assert_partial_intrinsic_sites(source: &str, name: &str, expected: usize) -> ssa::stage::Placed {
    let placed = live_instructions(elaborate(source));
    let tag = intrinsic(name);
    let sites = placed
        .functions
        .iter()
        .map(|f| &f.body)
        .chain(placed.entry_points.iter().map(|e| &e.body))
        .flat_map(|body| body.inner.insts.values())
        .filter(|node| matches!(&node.data, InstKind::Op { tag: actual, .. } if *actual == tag))
        .count();
    assert_eq!(
        sites,
        expected,
        "unexpected {name} count before backend lowering\n{source}\n{}",
        ssa::print::format_program(&placed)
    );
    placed
}

fn live_instructions(ssa: ssa::stage::Elaborated) -> ssa::stage::Placed {
    let mut placed = ssa::place_floating(ssa::optimize(ssa)).unwrap();
    // Backend preparation drops unused pure instructions. Count live producers
    // without introducing any sharing pass outside the production pipeline.
    for body in placed
        .functions
        .iter_mut()
        .map(|f| &mut f.body)
        .chain(placed.entry_points.iter_mut().map(|e| &mut e.body))
    {
        eliminate_dead_pure_instructions(body);
    }
    placed
}

#[test]
fn branch_clamp_reuses_normalization_and_dependent_projection() {
    let source = r#"
def clampi(v: i32, lo: i32, hi: i32) i32 =
  if v < lo then lo else if v > hi then hi else v
def pixel(p: vec3f32) vec2i32 =
  let n = normalize(p)
  let projected = n.xy / n.z in
  @[clampi(i32(projected.x), 0, 63), clampi(i32(projected.y), 0, 63)]
entry repro(points: []vec3f32) []vec2i32 = map(pixel, points)
"#;
    let placed = assert_partial_intrinsic_sites(source, "normalize", 1);
    assert_eq!(
        placed
            .functions
            .iter()
            .map(|f| &f.body)
            .chain(placed.entry_points.iter().map(|e| &e.body))
            .flat_map(|body| body.inner.insts.values())
            .filter(|node| {
                matches!(
                    node.data,
                    InstKind::Op {
                        tag: OpTag::BinOp(BinaryOperator::Divide),
                        ..
                    }
                )
            })
            .count(),
        1,
        "the projection must share the retained normalization"
    );
}

#[test]
fn partial_intrinsic_reuse_respects_dominance_and_loop_carried_operands() {
    let placed = live_instructions(elaborate(
        r#"
entry case_0(xs:[]f32) f32 = let x=xs[0] in
          let root = f32.sqrt(x) in
          loop total = root for j < 2 do
            loop inner = total for k < 2 do inner + f32.sqrt(x)
entry case_1(xs:[]f32) f32 = let x=xs[0] in
          let total = loop total = 0.0 while total < f32.sqrt(x) do total + 1.0 in
          total + f32.sqrt(x)
entry case_2(xs:[]f32) f32 = let x=xs[0] in
          loop total = f32.sqrt(x) for k < 2 do f32.sqrt(total)
entry case_3(xs:[]f32) f32 = let x=xs[0] let count=length(xs) in loop total = 0.0 for k < count do total + f32.sqrt(x)
"#,
    ));
    let sqrt = intrinsic("f32.sqrt");
    for (index, expected) in [1, 1, 2, 1].into_iter().enumerate() {
        let bodies = reachable_bodies(&placed, &format!("case_{index}"));
        let sites = bodies
            .iter()
            .flat_map(|body| body.inner.insts.values())
            .filter(|node| matches!(&node.data, InstKind::Op { tag, .. } if *tag == sqrt))
            .count();
        assert_eq!(sites, expected, "case {index}");
        if index == 3 {
            for body in bodies {
                for node in body.inner.insts.values() {
                    if matches!(&node.data, InstKind::Op { tag, .. } if *tag == sqrt) {
                        assert!(
                            inside_loop(body, node.placement.block().unwrap()),
                            "possibly empty loop must guard sqrt"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn partial_math_is_not_reused_between_independent_guards() {
    assert_partial_cases(
        "let a=if first then OP(x) else 0.0 in let b=if second then OP(x) else 0.0 in a+b",
        2,
    );
}

#[test]
fn partial_intrinsics_reuse_guarded_producers_in_nested_branches() {
    assert_partial_cases(
        "if first then let value=OP(x) in value+(if second then OP(x)+1.0 else OP(x)-1.0) else x",
        1,
    );
}

// Inspect each case independently even when its producer is retained in a helper.
fn reachable_bodies<'a>(program: &'a ssa::stage::Placed, entry: &str) -> Vec<&'a ssa::types::FuncBody> {
    let interface = &program.global_context.pipeline;
    let mut bodies = Vec::new();
    let mut seen_entries = HashSet::new();
    for result in interface.source_results.iter().filter(|result| result.entry == entry) {
        let Pipeline::Compute(pipeline) = &interface.pipelines[result.pipeline_index] else {
            panic!("expected a compute pipeline for {entry}");
        };
        for stage in &pipeline.stages {
            if seen_entries.insert(&stage.entry_point) {
                let shader = program
                    .entry_points
                    .iter()
                    .find(|e| e.name == stage.entry_point)
                    .unwrap_or_else(|| panic!("missing published shader {}", stage.entry_point));
                bodies.push(&shader.body);
            }
        }
    }
    assert!(!bodies.is_empty(), "missing entry {entry}");
    let mut seen = wyn_core::LookupSet::default();
    let mut index = 0;
    while index < bodies.len() {
        let mut callees = Vec::new();
        for node in bodies[index].inner.insts.values() {
            if let InstKind::Op {
                tag: OpTag::Call(id), ..
            } = &node.data
            {
                callees.push(*id);
            }
        }
        for id in callees {
            if seen.insert(id) {
                bodies.push(&program.functions.iter().find(|f| f.id == id).unwrap().body);
            }
        }
        index += 1;
    }
    bodies
}

fn assert_case_operations(sources: &[&str], tags: &[OpTag<BindingRef, FunctionId>], expected: usize) {
    let source = sources
        .iter()
        .enumerate()
        .map(|(i, source)| source.replacen("entry main(", &format!("entry case_{i}("), 1))
        .collect::<Vec<_>>()
        .join("\n");
    let placed = live_instructions(elaborate(&source));
    for index in 0..sources.len() {
        let bodies = reachable_bodies(&placed, &format!("case_{index}"));
        assert!(!bodies.is_empty());
        for tag in tags {
            let count = bodies
                .iter()
                .flat_map(|body| body.inner.insts.values())
                .filter(|node| matches!(&node.data, InstKind::Op { tag: actual, .. } if actual == tag))
                .count();
            assert_eq!(count, expected, "case {index}: {tag:?}");
        }
    }
}

fn assert_partial_cases(expression: &str, expected: usize) {
    let names = ["f32.sqrt", "f32.log"];
    let source = names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            format!(
                "entry case_{index}(xs:[]f32) f32=let x=xs[0] let first=xs[1]>0.0 let second=xs[2]>0.0 in {}",
                expression.replace("OP", name)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let placed = live_instructions(elaborate(&source));
    for (index, name) in names.into_iter().enumerate() {
        let tag = intrinsic(name);
        let count = reachable_bodies(&placed, &format!("case_{index}"))
            .iter()
            .flat_map(|body| body.inner.insts.values())
            .filter(|node| matches!(&node.data, InstKind::Op { tag: actual, .. } if *actual == tag))
            .count();
        assert_eq!(count, expected, "{name}");
    }
}

#[test]
fn batched_scalar_extraction_keeps_entry_contexts_distinct() {
    let program = live_instructions(elaborate(
        "entry first(xs:[]u32) u32=xs[0]+11u32
         entry second(xs:[]u32) u32=xs[0]+29u32",
    ));
    use wyn_core::ssa::types::{ConstantValue, ValueRef};
    for (name, expected, other) in [("first", 11, 29), ("second", 29, 11)] {
        let constants: Vec<_> = reachable_bodies(&program, name)
            .into_iter()
            .flat_map(|body| body.inner.insts.values())
            .filter_map(|inst| match &inst.data {
                InstKind::Op {
                    tag: OpTag::BinOp(BinaryOperator::Add),
                    operands,
                } => Some(operands),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(
            constants.contains(&&ValueRef::Const(ConstantValue::U32(expected))),
            "{name}"
        );
        assert!(
            !constants.contains(&&ValueRef::Const(ConstantValue::U32(other))),
            "{name}"
        );
    }
}

#[test]
fn dominating_total_expressions_share_one_evaluation() {
    assert_case_operations(
        &[
            "entry main(xs:[]i32) i32=let x=xs[0] in (x+1)*(x+1)",
            "entry main(xs:[]i32) (i32,i32)=let x=xs[0] in (x+1,(x+1)*x)",
        ],
        &[OpTag::BinOp(BinaryOperator::Add)],
        1,
    );
}

#[test]
fn scalar_bindings_follow_lexical_scope() {
    let sine = intrinsic("f32.sin");
    assert_case_operations(
        &[
            "entry main(xs:[]f32) f32 =
               let q=f32.sin(xs[0]) in if q>0.0 then q+xs[1] else q-xs[2]",
            "entry main(xs:[]f32) ([]f32,f32) =
               let q=f32.sin(xs[0]) in (map(|x|x+q,xs),q)",
            "entry main(xs:[]f32) (f32,f32) =
               let q=f32.sin(xs[0]) in (reduce((+),q,[q,q]),q)",
        ],
        std::slice::from_ref(&sine),
        1,
    );
    assert_case_operations(
        &[
            "entry main(xs:[]f32) f32 =
               let x=xs[0] in if x>0.0 then f32.sqrt(f32.abs(f32.sin(x))) else f32.sin(x)+xs[1]",
            "entry main(xs:[]f32) f32 =
               let x=xs[0] let s=loop a=f32.sin(x) for i<3 do f32.sin(a) in s+f32.sin(x)",
            "entry main(xs:[]f32) []f32 = map(f32.sin,map(f32.sin,xs))",
        ],
        &[sine],
        2,
    );
}
