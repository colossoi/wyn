//! End-to-end contracts for the authoritative memory program.
#[path = "support/pipeline.rs"]
mod pipeline;
use std::collections::HashSet;
use wyn_core::gpumem::{Exp, HostOp, MemInfo, MemOp};
use wyn_core::host::{ResultKind, ResultLayout, ResultShape};
use wyn_core::{egglog, CodegenTarget, PipelineTopologyPolicy};

#[test]
fn gpu_mem_retains_producer_edges_and_nested_dispatches_before_lowering() {
    let plan = {
        let source = pipeline::source(
            "entry repeated(xs:[]i32,ys:[]i32) []i32 =
               let n = reduce((+),0,xs) + reduce((+),0,ys)
               in loop a=xs for i<n do map(|x|x+i,a)
             entry mapped(xs:[]i32) []i32 = map(|x|x+1,xs)",
        );
        let p = egglog::from_tlc(&source).unwrap();
        let p = egglog::fuse(p).unwrap();
        let p = egglog::optimize_with_policy(p, egglog::ScalarOptimization::Full).unwrap();
        let p = egglog::place(p, PipelineTopologyPolicy::AllowGenerated).unwrap();
        let p: wyn_core::gpu::Module = egglog::schedule(p).unwrap();
        let mapped = p.program.functions.iter().find(|f| f.name == "mapped").unwrap();
        assert!(mapped.body.stms.iter().any(
            |stm| matches!(&stm.exp,Exp::Op(op) if matches!(&**op,HostOp::SegOp(_)))
                && stm
                    .pattern
                    .iter()
                    .any(|p| matches!(&p.dec,wyn_core::gpu::Type::Array(_,shape,_) if shape.len()==1))
        ));
        wyn_core::gpumem::explicit_allocations(p).unwrap()
    };
    plan.validate().unwrap();
    assert!(plan
        .program
        .functions
        .iter()
        .flat_map(|f| &f.body.stms)
        .any(|s| matches!(&s.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{..}))));
    let entries: Vec<_> = plan.program.functions.iter().filter(|f| f.entry_point.is_some()).collect();
    assert_eq!(entries.len(), 2);
    let repeated = entries.iter().find(|f| f.name == "repeated").unwrap();
    let mut produced = HashSet::new();
    let mut blocks = HashSet::new();
    let mut combined = false;
    let mut nested = false;
    let mapped = entries.iter().find(|f| f.name == "mapped").unwrap();
    let rank_one = mapped.body.stms.iter().any(|stmt| {
        matches!(&stmt.exp, Exp::Op(op) if matches!(&**op, MemOp::Inner(HostOp::SegOp(_))))
            && stmt
                .pattern
                .iter()
                .any(|p| matches!(&p.dec, MemInfo::MemArray {memory,..} if memory.lmad.dims.len() == 1))
    });
    for stmt in &repeated.body.stms {
        let inputs = stmt.free_names();
        let from_producers = inputs.intersection(&produced).count();
        combined |= from_producers >= 2;
        if let Exp::Loop { params, body, .. } = &stmt.exp {
            assert_eq!(params.len(), body.results.len());
            let (array_slot, input) = params
                .iter()
                .enumerate()
                .find_map(|(i, (p, _))| match &p.dec {
                    MemInfo::MemArray { memory, .. } => Some((i, memory)),
                    _ => None,
                })
                .expect("array parameter");
            let block_slot = params
                .iter()
                .position(|(p, _)| p.name == input.block && matches!(p.dec, MemInfo::MemMem(_)))
                .expect("explicit block parameter");
            let MemInfo::MemArray { memory: output, .. } = &stmt.pattern[array_slot].dec else {
                panic!()
            };
            assert_eq!(output.block, stmt.pattern[block_slot].name);
            let next = body
                .stms
                .iter()
                .flat_map(|s| &s.pattern)
                .find(|p| wyn_core::gpumem::SubExp::Var(p.name) == body.results[array_slot].value)
                .unwrap();
            let MemInfo::MemArray { memory, .. } = &next.dec else {
                panic!()
            };
            assert_eq!(
                body.results[block_slot].value,
                wyn_core::gpumem::SubExp::Var(memory.block)
            );
            nested=body.stms.iter().any(|inner|{
                let inputs=inner.free_names();
                matches!(&inner.exp,Exp::Op(op) if matches!(&**op,MemOp::Inner(HostOp::SegOp(_)|HostOp::GpuBody(..)))) &&
                params.iter().any(|(p,_)|inputs.contains(&p.name))
            });
        }
        if matches!(&stmt.exp,Exp::Op(op) if matches!(&**op,MemOp::Alloc{..})) {
            blocks.extend(stmt.pattern.iter().map(|p| p.name));
        }
        let kernel = matches!(&stmt.exp,Exp::Op(op) if matches!(&**op,MemOp::Inner(HostOp::SegOp(_)|HostOp::GpuBody(..))));
        for field in &stmt.pattern {
            assert!(!inputs.contains(&field.name));
            if kernel {
                if let MemInfo::MemArray { memory, .. } = &field.dec {
                    assert!(blocks.contains(&memory.block));
                }
            }
            if kernel || from_producers > 0 {
                produced.insert(field.name);
            }
        }
    }
    assert!(combined && nested && rank_one, "{plan}");
    let text = plan.to_string();
    assert!(text.contains("entry mapped") && text.contains("dispatch") && text.contains("strides"));
    let module = wyn_core::gpumem::to_ssa(plan, CodegenTarget::Portable).unwrap();
    assert!(!module.entry_points.is_empty());
}

#[test]
fn scalar_entry_survives_direct_memory_emission() {
    let source = pipeline::source("entry scalar(x:i32) i32=x+1");
    let module = pipeline::lower(&source, CodegenTarget::Portable);
    assert_eq!(module.entry_points.len(), 1);
    assert_eq!(module.entry_points[0].inputs[0].name, "x");
    assert_eq!(module.entry_points[0].outputs.len(), 1);
    let spirv = wyn_core::lower_ssa_to_spirv(module.clone()).unwrap();
    assert!(!spirv.spirv.is_empty());
    let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap())
    .unwrap();
}

#[test]
fn packed_product_arrays_pass_through_common_allocation() {
    for source in [
        "entry packed(xs:[](i32,f32)) [](i32,f32)=map(|(i,f)|(i+1,f+2.0),xs)",
        "entry packed(xs:[]((i32,f32),i32)) []((i32,f32),i32)=xs",
    ] {
        let source = pipeline::source(source);
        let program = egglog::from_tlc(&source).unwrap();
        let program = egglog::fuse(program).unwrap();
        let program = egglog::optimize(program).unwrap();
        let program = egglog::place(program, PipelineTopologyPolicy::AllowGenerated).unwrap();
        let program = egglog::schedule(program).unwrap();
        wyn_core::gpumem::explicit_allocations(program).unwrap();
    }
}

#[test]
fn invocation_local_arrays_use_their_explicit_memory_layouts() {
    let source = pipeline::source("entry mapped(xs:[4]i32) [4]i32=map(|x|x+1,xs)");
    let module = pipeline::lower_with_options(
        &source,
        CodegenTarget::Portable,
        egglog::ScalarOptimization::Basic,
        PipelineTopologyPolicy::AuthoredOnly,
    );
    let spirv = wyn_core::lower_ssa_to_spirv(module.clone()).unwrap();
    assert!(!spirv.spirv.is_empty());
    let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap())
    .unwrap();
}

#[test]
fn local_control_and_folds_preserve_memory_results() {
    for source in [
        "entry choose(b:bool) i32 = let xs=if b then [1,2] else [3,4] in xs[1]",
        "entry count(n:i32) i32=loop acc=0 for i<n do acc+i",
        "entry total(xs:[4]i32) i32=reduce((+),0,xs)",
        "entry prefix(xs:[4]i32) [4]i32=scan((+),0,xs)",
        "entry pairs(xs:[4]i32) [4](i32,i32)=map(|x|(x,x+1),xs)",
    ] {
        eprintln!("checking {source}");
        let owned = pipeline::source(source);
        let module = pipeline::lower_with_options(
            &owned,
            CodegenTarget::Portable,
            egglog::ScalarOptimization::Basic,
            PipelineTopologyPolicy::AuthoredOnly,
        );
        wyn_core::lower_ssa_to_spirv(module.clone())
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module)
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap())
        .unwrap();
    }
}

#[test]
fn generated_dispatches_use_common_memory_bindings() {
    for source in [
        "entry mapped(xs:[]i32) []i32=map(|x|x+1,xs)",
        "entry total(xs:[]i32) i32=reduce((+),0,xs)",
        "entry prefix(xs:[]i32) []i32=scan((+),0,xs)",
        "entry matrix(xs:[]i32,n:i32) [][](i32,i32)=map(|x|map(|i|(x,i),iota(n)),xs)",
        "entry packed(xs:[](i32,f32)) [](i32,f32)=map(|(i,f)|(i+1,f+2.0),xs)",
        "entry twice(xs:[]i32) []i32=let n=reduce((+),0,xs) in map(|x|x+n,xs)",
    ] {
        eprintln!("checking {source}");
        let owned = pipeline::source(source);
        let module = pipeline::lower(&owned, CodegenTarget::Portable);
        wyn_core::lower_ssa_to_spirv(module.clone())
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module)
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        let parsed = naga::front::wgsl::parse_str(&wgsl.wgsl)
            .unwrap_or_else(|failure| panic!("{source}: {}", failure.emit_to_string(&wgsl.wgsl)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .unwrap_or_else(|failure| panic!("{source}: {failure:?}"));
    }
}

#[test]
fn conditional_dispatches_join_memory_witnesses() {
    for source in [
        "entry choose(b:bool,xs:[]i32) []i32=if b then map(|x|x+1,xs) else map(|x|x*2,xs)",
        "entry choose(b:bool,xs:[]i32) i32=if b then reduce((+),0,xs) else reduce((+),10,xs)",
    ] {
        eprintln!("checking {source}");
        let owned = pipeline::source(source);
        let module = pipeline::lower(&owned, CodegenTarget::Portable);
        wyn_core::lower_ssa_to_spirv(module.clone())
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module)
            .unwrap_or_else(|failure| panic!("{source}: {failure}"));
        let parsed = naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .unwrap();
        let host = wgsl.program.to_whl("choose", wyn_core::host::ShaderFormat::Wgsl).unwrap();
        wyn_host_interp::Program::parse(&host).unwrap();
    }
}

#[test]
fn dispatch_loops_carry_memory_and_scalar_witnesses() {
    check_dispatch_loop("entry repeated(xs:[]i32,n:i32) []i32=loop ys=xs for i<n do map(|x|x+i,ys)");
}

#[test]
fn growing_dispatch_loops_carry_resized_storage() {
    check_dispatch_loop("entry repeated(xs:[]i32,n:i32) []i32=loop ys=map(|x|x,xs) for i<n do map(|j|if j<length(ys) then ys[j]+1 else i,iota(length(ys)+1))");
}

#[test]
fn while_dispatch_loops_carry_memory_and_predicates() {
    check_dispatch_loop("entry repeated(xs:[]i32,n:i32) ([]i32,i32)=loop (ys,i)=(map(|x|x,xs),0) while i<n do (map(|x|x+1,ys),i+1)");
}

fn check_dispatch_loop(source: &str) {
    eprintln!("checking {source}");
    let owned = pipeline::source(source);
    let module = pipeline::lower(&owned, CodegenTarget::Portable);
    wyn_core::lower_ssa_to_spirv(module.clone()).unwrap_or_else(|failure| panic!("{source}: {failure}"));
    let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module)
        .unwrap_or_else(|failure| panic!("{source}: {failure}"));
    let parsed = naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&parsed)
    .unwrap();
    assert_eq!(wgsl.program.interface.dispatch_loops.len(), 1);
    let host = wgsl.program.to_whl("repeated", wyn_core::host::ShaderFormat::Wgsl).unwrap();
    wyn_host_interp::Program::parse(&host).unwrap();
    wgsl.program.to_rust_wgpu("repeated", wyn_core::host::ShaderFormat::Wgsl).unwrap();
}

#[test]
fn typed_views_preserve_rectangular_and_product_storage() {
    for source in [
        "entry rows(xs:[][3]i32) []i32=map(|row|reduce((+),0,row),xs)",
        "entry rows(xs:[][3]i32) [][3]i32=xs",
        "entry nested(xs:[]((i32,f32),i32)) []((i32,f32),i32)=xs",
        "entry matrix(xs:[]i32,n:i32) [][]i32=map(|x|map(|i|x+i,iota(n)),xs)",
    ] {
        eprintln!("checking {source}");
        let owned = pipeline::source(source);
        let module = pipeline::lower(&owned, CodegenTarget::Portable);
        wyn_core::lower_ssa_to_spirv(module.clone()).unwrap();
        let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module).unwrap();
        let parsed = naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&parsed)
        .unwrap();
        assert_eq!(wgsl.program.interface.source_results.len(), 1);
    }
}

#[test]
fn source_array_products_preserve_result_grouping() {
    for (depth, source) in [
        "entry pairs(xs:[]i32) [](i32,i32)=map(|x|(x,x+1),xs)",
        "entry pairs(xs:[]i32,n:i32) [][](i32,i32)=map(|x|map(|i|(x,i),iota(n)),xs)",
    ]
    .into_iter()
    .enumerate()
    {
        eprintln!("checking {source}");
        let owned = pipeline::source(source);
        let module = pipeline::lower(&owned, CodegenTarget::Portable);
        wyn_core::lower_ssa_to_spirv(module.clone()).unwrap();
        let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap())
        .unwrap();
        let [result] = wgsl.program.interface.source_results.as_slice() else {
            panic!("one authored array result: {source}");
        };
        assert_eq!(result.result, 0);
        assert_eq!(result.kind, ResultKind::Value);
        let rank = match &result.shape {
            ResultShape::Rectangular(dimensions) => dimensions.len(),
            ResultShape::Segmented { offsets, .. } => offsets.len() + 1,
        };
        assert_eq!(rank, depth + 1);
        let ResultLayout::Array { element, stride, .. } = &result.layout else {
            panic!("array result: {:?}", result.layout);
        };
        assert_eq!(*stride, 8);
        assert!(
            matches!(element.as_ref(), ResultLayout::Tuple { .. }),
            "{element:?}"
        );
    }

    let owned = pipeline::source("entry pair(xs:[]i32) ([]i32,[]i32)=(xs,map(|x|x+1,xs))");
    let module = pipeline::lower(&owned, CodegenTarget::Portable);
    let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(module).unwrap();
    assert_eq!(wgsl.program.interface.source_results.len(), 2);
    assert!(wgsl
        .program
        .interface
        .source_results
        .iter()
        .all(|result| result.kind == ResultKind::TupleField));
}

#[test]
fn indexed_entry_keeps_the_consumed_input_block() {
    let source = pipeline::source(
        "entry indexed(dest:*[3]i32,xs:[5]i32) [3]i32=reduce_by_index(dest,(+),0i32,map(|x|x%3,xs),xs)",
    );
    let p = egglog::optimize(egglog::fuse(egglog::from_tlc(&source).unwrap()).unwrap()).unwrap();
    let p = egglog::place(p, PipelineTopologyPolicy::AllowGenerated).unwrap();
    let module = wyn_core::gpumem::explicit_allocations(egglog::schedule(p).unwrap()).unwrap();
    let f = module.program.functions.iter().find(|f| f.name == "indexed").unwrap();
    let (
        MemInfo::MemArray {
            memory: wyn_core::gpumem::MemReturn::ReturnsInBlock(block, _),
            ..
        },
        aliases,
    ) = f.return_types.last().unwrap()
    else {
        panic!("expected in-place result")
    };
    assert!(aliases
        .param_aliases
        .iter()
        .any(|&i| matches!(&f.params[i].dec,MemInfo::MemArray{memory,..} if memory.block==*block)));
}
