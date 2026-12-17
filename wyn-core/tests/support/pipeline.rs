//! Public-library integration setup for contracts not exposed by the CLI.
use wyn_core::{
    ast_type_holes, egglog, tlc, CodegenTarget, CompilerOptions, ParsedModules, PipelineTopologyPolicy,
};
use wyn_module_graph::{ModulePath, PackageIdentity, PackagePlan};

pub fn source(source: &str) -> tlc::stage::OwnershipApplied {
    try_source(source).unwrap_or_else(|error| panic!("{source}: {error}"))
}

pub fn try_source(source: &str) -> Result<tlc::stage::OwnershipApplied, Box<dyn std::error::Error>> {
    let plan = PackagePlan::single_source(
        PackageIdentity::new("test/integration", "v0.0.0")?,
        ModulePath::new("main.wyn")?,
        source,
    );
    let checked = ParsedModules::load(plan, CompilerOptions { graphics: true })?.type_check()?;
    let program = ast_type_holes::reject_type_holes(checked)?;
    let program = tlc::lower_from_ast(program)?;
    let program = tlc::validate_ownership(program)?;
    let program = tlc::partial_eval(program);
    let program = tlc::specialize_types(program)?;
    let program = tlc::inline_unified_helpers(program);
    let program = tlc::extract_stages(program)?;
    let program = tlc::pin_entry_buffers(program)?;
    let program = tlc::monomorphize(program)?;
    let program = tlc::normalize_soacs(program);
    let program = tlc::defunctionalize(program);
    let program = tlc::fold_generated_lambdas(program);
    Ok(tlc::apply_ownership(program))
}

pub fn lower(
    source: &tlc::stage::OwnershipApplied,
    target: CodegenTarget,
) -> wyn_core::ssa::stage::Elaborated {
    lower_with_options(
        source,
        target,
        egglog::ScalarOptimization::Basic,
        PipelineTopologyPolicy::AllowGenerated,
    )
}

pub fn lower_with_options(
    source: &tlc::stage::OwnershipApplied,
    target: CodegenTarget,
    policy: egglog::ScalarOptimization,
    topology: PipelineTopologyPolicy,
) -> wyn_core::ssa::stage::Elaborated {
    try_lower_with_options(source, target, policy, topology).unwrap()
}

pub fn try_lower_with_options(
    source: &tlc::stage::OwnershipApplied,
    target: CodegenTarget,
    policy: egglog::ScalarOptimization,
    topology: PipelineTopologyPolicy,
) -> Result<wyn_core::ssa::stage::Elaborated, egglog::OptimizeError> {
    let program = egglog::from_tlc(source)?;
    let program = egglog::fuse(program)?;
    let program = egglog::optimize_with_policy(program, policy)?;
    let program = egglog::place(program, topology)?;
    let program = egglog::schedule(program)?;
    let program = egglog::prepare_interfaces(program)?;
    let program = egglog::prepare_host(program)?;
    Ok(wyn_core::gpumem::to_ssa(program, target)?)
}
