use clap::{Parser, Subcommand, ValueEnum};
use log::info;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use thiserror::Error;
use wyn_core::egglog::{
    from_tlc, fuse, optimize_with_policy, place_with_cost_model, prepare_host, prepare_interfaces,
    schedule_with_cost_model, with_timings, ScalarOptimization,
};
use wyn_core::gpumem::to_ssa;
use wyn_core::host::{HostError, Program, ShaderFormat};
use wyn_core::ssa::stage::Elaborated;
use wyn_core::tlc::stage::OwnershipApplied;
use wyn_core::PipelineTopologyPolicy;
use wyn_core::{CodegenTarget, CompilationFailure, CompilerOptions, LoadModulesError, ParsedModules};
use wyn_diagnostics::{render_error, render_error_message, render_warning, render_warning_message};
use wyn_module_graph::{
    BuildError, BuildFailure, LocalSourceError, ModuleKey, PackageGraph, PackagePlan, SourceGraph, Span,
};
use wyn_package_manager::{
    find_build_input, prepare_package, prepare_standalone, BuildInput, PreparationError,
};

const DEFAULT_WARNING_LIMIT: usize = 100;

/// Target output format
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
enum Target {
    /// SPIR-V binary (default)
    #[default]
    Spirv,
    /// WGSL source code (WebGPU shading language)
    Wgsl,
}

impl Target {
    const fn extension(self) -> &'static str {
        match self {
            Self::Spirv => "spv",
            Self::Wgsl => "wgsl",
        }
    }
}

/// Host-language and execution-API pair.
#[derive(Debug, Clone, Copy, Default, ValueEnum)]
enum TargetDouble {
    #[default]
    WhlUnknown,
    RustWgpu,
}

struct CompileOptions {
    target: Target,
    algebra: bool,
    direct: bool,
    wgsl_emulate_u64: bool,
    subgroups: bool,
    gpu_costs: wyn_core::egglog::cost::CostModel,
    fill_holes: bool,
    output_tlc: Option<PathBuf>,
    output_mir: Option<PathBuf>,
    warning_limit: usize,
    verbose: bool,
}

struct Compilation {
    code: CompiledCode,
    program: Program,
    auxiliary: Vec<TextArtifact>,
}

struct TlcCompilation {
    program: OwnershipApplied,
    source_graph: SourceGraph,
    auxiliary: Vec<TextArtifact>,
}

enum CompiledCode {
    Spirv(Vec<u32>),
    Wgsl(String),
}

struct TextArtifact {
    path: PathBuf,
    contents: String,
}

/// Times the execution of a closure and prints the elapsed time if verbose.
fn time<T, F: FnOnce() -> T>(name: &str, verbose: bool, f: F) -> T {
    let start = Instant::now();
    let result = f();
    if verbose {
        let elapsed = start.elapsed().as_millis();
        eprintln!("{}: {}ms", name, elapsed);
    }
    result
}

#[derive(Parser)]
#[command(name = "wyn")]
#[command(about = "A minimal Futhark-like language compiler targeting SPIR-V", long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Build a source program or local package as SPIR-V or WGSL
    Build {
        /// Input source file or package directory
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Output file, or an existing directory in which to write it
        #[arg(short, long, value_name = "FILE|DIR")]
        output: Option<PathBuf>,

        /// Target output format
        #[arg(short, long)]
        target: Option<Target>,

        /// Host-language and execution-API pair
        #[arg(long, default_value = "whl-unknown")]
        target_double: TargetDouble,

        /// Output typed lambda calculus representation
        #[arg(long, value_name = "FILE")]
        output_tlc: Option<PathBuf>,

        /// Output MIR (SSA before backend lowering)
        #[arg(long, value_name = "FILE")]
        output_mir: Option<PathBuf>,

        /// Compatibility flag; egglog is the compiler pipeline.
        #[arg(long)]
        egglog: bool,

        /// Enable scalar helper expansion and extraction search (cheap cleanup is always enabled).
        #[arg(short = 'O')]
        algebra: bool,

        /// Enable the unified graphics pipeline vocabulary.
        #[arg(long)]
        graphics: bool,

        /// Emit the authored pipeline directly, without compiler-created
        /// prepasses, entry points, or host-visible resources.
        #[arg(long)]
        direct: bool,

        /// Enable software emulation of unsigned 64-bit integers in WGSL.
        /// This option is invalid for the SPIR-V target.
        #[arg(long)]
        wgsl_emulate_u64: bool,

        /// Enable native subgroup arithmetic (requires GPU subgroup support)
        #[arg(long)]
        subgroups: bool,

        /// TOML hardware rates used to rank legal GPU schedules.
        #[arg(long)]
        gpu_cost_profile: Option<PathBuf>,

        /// Treat any `???` type hole as a default value of its inferred
        /// type and continue compilation. Default: holes are a hard
        /// error (exit code 2). Default fills: numeric 0, bool false,
        /// tuples/vectors/arrays filled componentwise, unit `()`.
        /// Types that can't be default-filled (unresolved type variables,
        /// function types, view/virtual arrays, records) still produce
        /// an error.
        #[arg(long)]
        fill_holes: bool,

        /// Maximum number of warnings to print. Use 0 to suppress warnings.
        #[arg(long, default_value_t = DEFAULT_WARNING_LIMIT, value_name = "N")]
        max_warnings: usize,

        /// Print verbose output
        #[arg(short, long)]
        verbose: bool,
    },

    /// Validate a source file or local package without generating output
    Check {
        /// Input source file or package directory
        #[arg(value_name = "INPUT")]
        input: PathBuf,

        /// Enable the unified graphics pipeline vocabulary.
        #[arg(long)]
        graphics: bool,

        /// Maximum number of warnings to print. Use 0 to suppress warnings.
        #[arg(long, default_value_t = DEFAULT_WARNING_LIMIT, value_name = "N")]
        max_warnings: usize,

        /// Print verbose output
        #[arg(short, long)]
        verbose: bool,
    },
}

#[derive(Debug, Error)]
enum DriverError {
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),

    #[error("Compilation error: {0}")]
    CompilationError(#[from] wyn_core::error::CompilerError),

    #[error(transparent)]
    LoadModules(#[from] LoadModulesError),

    #[error("{0}")]
    Compilation(#[from] CompilationFailure),

    #[error("{0}")]
    PackagePreparation(#[from] PreparationError),

    #[error(transparent)]
    Host(#[from] HostError),

    #[error(transparent)]
    EgglogOptimizationError(#[from] wyn_core::egglog::OptimizeError),
    #[error(transparent)]
    PhysicalPlan(#[from] wyn_core::gpumem::PlanError),

    #[error("invalid command-line option: {0}")]
    InvalidOption(String),
}

fn retain_source<T>(
    result: wyn_core::error::Result<T>,
    source_graph: &SourceGraph,
) -> Result<T, DriverError> {
    result.map_err(|error| CompilationFailure::new(error, source_graph.clone()).into())
}

fn source_name(packages: &PackageGraph, key: &ModuleKey) -> String {
    if key.package() == packages.root().package() {
        return key.path().to_string();
    }
    match packages.package(key.package()) {
        Some(package) => format!(
            "{}@{}:{}",
            package.identity().canonical_name(),
            package.identity().version(),
            key.path()
        ),
        None => key.path().to_string(),
    }
}

fn render_at(message: &str, graph: &SourceGraph, span: Span, warning: bool) -> Option<String> {
    let module = span.module()?;
    let key = graph.module(module)?.key();
    let source = graph.source(module)?;
    let range = span.range();
    let range = usize::try_from(range.start()).ok()?..usize::try_from(range.end()).ok()?;
    let name = source_name(graph.package_graph(), key);
    if warning {
        render_warning(message, &name, source, range).ok()
    } else {
        render_error(message, &name, source, range).ok()
    }
}

fn render_compilation_failure(failure: &CompilationFailure) -> String {
    match failure.error() {
        wyn_core::error::CompilerError::TypeHole(errors) => errors
            .iter()
            .map(|error| {
                error
                    .span
                    .and_then(|span| render_at(&error.message, failure.source_graph(), span, false))
                    .unwrap_or_else(|| render_error_message(&error.message))
            })
            .collect::<Vec<_>>()
            .join("\n\n"),
        error => error
            .span()
            .and_then(|span| render_at(&error.to_string(), failure.source_graph(), span, false))
            .unwrap_or_else(|| render_error_message(&error.to_string())),
    }
}

fn build_failure_span(
    error: &BuildError<wyn_core::error::CompilerError, LocalSourceError>,
) -> Option<Span> {
    match error {
        BuildError::Parse { source, .. } => source.span(),
        BuildError::UnknownDependency { span, .. }
        | BuildError::InvalidPath { span, .. }
        | BuildError::InvalidImportSpan { span, .. }
        | BuildError::DuplicateImportSite { span, .. } => Some(*span),
        BuildError::Cycle { edges } => edges.first().map(|edge| edge.span),
        BuildError::Load { .. } | BuildError::SourceText { .. } => None,
    }
}

fn build_failure_trace(
    error: &BuildError<wyn_core::error::CompilerError, LocalSourceError>,
) -> &[wyn_module_graph::ImportTraceFrame] {
    match error {
        BuildError::Load { trace, .. }
        | BuildError::SourceText { trace, .. }
        | BuildError::Parse { trace, .. }
        | BuildError::UnknownDependency { trace, .. }
        | BuildError::InvalidPath { trace, .. }
        | BuildError::InvalidImportSpan { trace, .. }
        | BuildError::DuplicateImportSite { trace, .. } => trace,
        BuildError::Cycle { edges } => edges,
    }
}

fn retained_location(
    failure: &BuildFailure<wyn_core::error::CompilerError, LocalSourceError>,
    span: Span,
) -> Option<String> {
    let module = span.module()?;
    let key = failure.module_key(module)?;
    let location = failure.location(span).ok()?;
    Some(format!(
        "{}:{}:{}",
        source_name(failure.package_graph(), key),
        location.line,
        location.column
    ))
}

fn render_build_failure(
    failure: &BuildFailure<wyn_core::error::CompilerError, LocalSourceError>,
) -> String {
    let message = failure.error().to_string();
    let Some(span) = build_failure_span(failure.error()) else {
        return render_error_message(&failure.to_string());
    };
    let Some(module) = span.module() else {
        return render_error_message(&failure.to_string());
    };
    let Some(key) = failure.module_key(module) else {
        return render_error_message(&failure.to_string());
    };
    let Some(source) = failure.source_text(module) else {
        return render_error_message(&failure.to_string());
    };
    let range = span.range();
    let Ok(start) = usize::try_from(range.start()) else {
        return render_error_message(&failure.to_string());
    };
    let Ok(end) = usize::try_from(range.end()) else {
        return render_error_message(&failure.to_string());
    };
    let name = source_name(failure.package_graph(), key);
    let mut rendered = render_error(&message, &name, source, start..end)
        .unwrap_or_else(|_| render_error_message(&failure.to_string()));
    for frame in build_failure_trace(failure.error()) {
        if let Some(location) = retained_location(failure, frame.span) {
            match failure.error() {
                BuildError::Cycle { .. } => {
                    rendered.push_str(&format!("\n  {location} imports {}", frame.requested.path()));
                }
                _ => rendered.push_str(&format!("\n  imported from {location}")),
            }
        }
    }
    rendered
}

fn render_load_modules_error(error: &LoadModulesError) -> String {
    match error {
        LoadModulesError::Prelude(error) => render_error_message(&error.to_string()),
        LoadModulesError::Modules(failure) => render_build_failure(failure),
    }
}

fn normalize_input(input: &Path) -> Result<PathBuf, DriverError> {
    let input = input.canonicalize()?;
    if input.is_dir() || input.extension().and_then(|extension| extension.to_str()) == Some("wyn") {
        return Ok(input);
    }
    Err(DriverError::InvalidOption(format!(
        "input `{}` must be a package directory or `.wyn` source file",
        input.display()
    )))
}

fn output_path(input: &Path, output: Option<PathBuf>, target: Target) -> Result<PathBuf, DriverError> {
    match output {
        Some(directory) if directory.is_dir() => {
            let Some(stem) = input.file_stem().and_then(|stem| stem.to_str()) else {
                return Err(DriverError::InvalidOption(format!(
                    "input `{}` has no UTF-8 file stem",
                    input.display()
                )));
            };
            Ok(directory.join(format!("{stem}.{}", target.extension())))
        }
        Some(path) => Ok(path),
        None => {
            let mut path = input.to_path_buf();
            path.set_extension(target.extension());
            Ok(path)
        }
    }
}

fn type_check_input(
    input: &Path,
    reject_holes: bool,
    graphics: bool,
    warning_limit: usize,
    verbose: bool,
    diagnostics: &mut dyn Write,
) -> Result<wyn_core::ast_type_holes::HolesResolved, DriverError> {
    let input = normalize_input(input)?;
    let package_plan = match find_build_input(&input)? {
        BuildInput::Package { root, root_module } => prepare_package(root, root_module)?,
        BuildInput::Standalone(source) => prepare_standalone(source)?,
    };
    type_check_package_plan(
        package_plan,
        reject_holes,
        graphics,
        warning_limit,
        verbose,
        diagnostics,
    )
}

fn type_check_package_plan(
    plan: PackagePlan,
    reject_holes: bool,
    graphics: bool,
    warning_limit: usize,
    verbose: bool,
    diagnostics: &mut dyn Write,
) -> Result<wyn_core::ast_type_holes::HolesResolved, DriverError> {
    let modules = time("load_modules", verbose, || {
        ParsedModules::load(plan, CompilerOptions { graphics })
    })?;
    finish_type_check(modules, reject_holes, warning_limit, verbose, diagnostics)
}

fn finish_type_check(
    modules: ParsedModules,
    reject_holes: bool,
    warning_limit: usize,
    verbose: bool,
    diagnostics: &mut dyn Write,
) -> Result<wyn_core::ast_type_holes::HolesResolved, DriverError> {
    let program = time("type_check", verbose, || modules.type_check())?;

    emit_warnings(&program, warning_limit, diagnostics);
    let source_graph = program.source_graph().clone();
    let program = if reject_holes {
        retain_source(
            wyn_core::ast_type_holes::reject_type_holes(program),
            &source_graph,
        )?
    } else {
        retain_source(wyn_core::ast_type_holes::fill_type_holes(program), &source_graph)?
    };

    Ok(program)
}

fn emit_warnings(program: &wyn_core::types::run::TypeChecked, limit: usize, diagnostics: &mut dyn Write) {
    if limit == 0 {
        return;
    }

    let mut warnings: Vec<_> = program.global_context.warnings.iter().collect();
    warnings.sort_by_key(|warning| {
        let span = *warning.span();
        (
            span.module(),
            span.range().start(),
            span.range().end(),
            warning.message(&wyn_core::types::format_type),
        )
    });
    for warning in warnings.iter().take(limit) {
        let message = warning.message(&wyn_core::types::format_type);
        let rendered = render_at(&message, program.source_graph(), *warning.span(), true)
            .unwrap_or_else(|| render_warning_message(&message));
        let _ = writeln!(diagnostics, "{rendered}");
    }
    if warnings.len() > limit {
        let _ = writeln!(
            diagnostics,
            "note: {} additional warnings omitted (limit {}; use --max-warnings to show more)",
            warnings.len() - limit,
            limit
        );
    }
}

/// Run the production command-line entry point.
pub fn cli_main() -> ExitCode {
    env_logger::init();
    let cli = Cli::parse();

    // Deeply recursive type and SSA passes need more than the platform default.
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || ExitCode::from(execute(cli, &mut io::stderr())))
        .expect("Failed to spawn compiler thread")
        .join()
        .expect("Compiler thread panicked")
}

/// Run a compiler invocation on the calling thread. Relative paths resolve
/// against the supplied directory without changing the process working directory.
/// Callers should provide a thread with the same stack budget as the CLI.
pub fn run_in_process<'a>(
    args: impl IntoIterator<Item = &'a OsStr>,
    directory: &Path,
    diagnostics: &mut dyn Write,
) -> u8 {
    let mut cli = match Cli::try_parse_from(std::iter::once(OsStr::new("wyn")).chain(args)) {
        Ok(cli) => cli,
        Err(error) => {
            let _ = write!(diagnostics, "{error}");
            return error.exit_code() as u8;
        }
    };
    let resolve = |path: &mut PathBuf| *path = directory.join(&*path);
    match &mut cli.command {
        Commands::Check { input, .. } => resolve(input),
        Commands::Build {
            input,
            output,
            output_tlc,
            output_mir,
            gpu_cost_profile,
            ..
        } => {
            resolve(input);
            for path in [output, output_tlc, output_mir, gpu_cost_profile].into_iter().flatten() {
                resolve(path);
            }
        }
    }
    execute(cli, diagnostics)
}

fn execute(cli: Cli, diagnostics: &mut dyn Write) -> u8 {
    match run(cli, diagnostics) {
        Ok(()) => 0,
        Err(DriverError::CompilationError(wyn_core::error::CompilerError::TypeHole(errors))) => {
            for error in errors.iter() {
                let _ = writeln!(diagnostics, "{}", render_error_message(&error.message));
            }
            2
        }
        Err(DriverError::Compilation(failure)) => {
            let code =
                if matches!(failure.error(), wyn_core::error::CompilerError::TypeHole(_)) { 2 } else { 1 };
            let _ = writeln!(diagnostics, "{}", render_compilation_failure(&failure));
            code
        }
        Err(DriverError::LoadModules(error)) => {
            let _ = writeln!(diagnostics, "{}", render_load_modules_error(&error));
            1
        }
        Err(DriverError::CompilationError(error)) => {
            let _ = writeln!(diagnostics, "{}", render_error_message(&error.to_string()));
            1
        }
        Err(error) => {
            let _ = writeln!(diagnostics, "{}", render_error_message(&error.to_string()));
            1
        }
    }
}

fn run(cli: Cli, diagnostics: &mut dyn Write) -> Result<(), DriverError> {
    match cli.command {
        Commands::Build {
            input,
            output,
            target,
            target_double,
            output_tlc,
            output_mir,
            egglog: _,
            algebra,
            graphics,
            direct,
            wgsl_emulate_u64,
            subgroups,
            gpu_cost_profile,
            fill_holes,
            max_warnings,
            verbose,
        } => build(
            input,
            output,
            target,
            target_double,
            output_tlc,
            output_mir,
            algebra,
            graphics,
            direct,
            wgsl_emulate_u64,
            subgroups,
            gpu_cost_profile,
            fill_holes,
            max_warnings,
            verbose,
            diagnostics,
        ),
        Commands::Check {
            input,
            graphics,
            max_warnings,
            verbose,
        } => check(input, graphics, max_warnings, verbose, diagnostics),
    }
}

fn build(
    input: PathBuf,
    output: Option<PathBuf>,
    target: Option<Target>,
    target_double: TargetDouble,
    output_tlc: Option<PathBuf>,
    output_mir: Option<PathBuf>,
    algebra: bool,
    graphics: bool,
    direct: bool,
    wgsl_emulate_u64: bool,
    subgroups: bool,
    gpu_cost_profile: Option<PathBuf>,
    fill_holes: bool,
    warning_limit: usize,
    verbose: bool,
    diagnostics: &mut dyn Write,
) -> Result<(), DriverError> {
    let target = target.unwrap_or(match target_double {
        TargetDouble::WhlUnknown => Target::Spirv,
        TargetDouble::RustWgpu => Target::Wgsl,
    });
    if wgsl_emulate_u64 && !matches!(target, Target::Wgsl) {
        return Err(DriverError::InvalidOption(
            "--wgsl-emulate-u64 requires --target wgsl".to_string(),
        ));
    }

    if verbose {
        info!("Building {}...", input.display());
    }

    // Wall-clock start for the always-printed timing summary below.
    let build_start = Instant::now();

    let normalized_input = normalize_input(&input)?;
    let package_plan = match find_build_input(&normalized_input)? {
        BuildInput::Package { root, root_module } => prepare_package(root, root_module)?,
        BuildInput::Standalone(source) => prepare_standalone(source)?,
    };
    let parsed_modules = time("load_modules", verbose, || {
        ParsedModules::load(package_plan, CompilerOptions { graphics })
    })?;
    let options = CompileOptions {
        target,
        algebra,
        direct,
        wgsl_emulate_u64,
        subgroups,
        gpu_costs: read_gpu_costs(gpu_cost_profile.as_deref())?,
        fill_holes,
        output_tlc,
        output_mir,
        warning_limit,
        verbose,
    };
    let output_path = output_path(&normalized_input, output, target)?;
    let compilation =
        wyn_core::timing::with_enabled(verbose, || compile(parsed_modules, options, diagnostics))?;
    wyn_core::timing::with_enabled(verbose, || {
        time("write_artifacts", verbose, || {
            write_artifacts(&output_path, compilation, target_double, verbose)
        })
    })?;

    // Always-on wall-clock summary (per-pass breakdown is available via
    // `-v`). Printed to stderr so it doesn't pollute any piped output.
    let _ = writeln!(
        diagnostics,
        "Built {} → {} in {:.2}s",
        input.display(),
        output_path.display(),
        build_start.elapsed().as_secs_f64()
    );

    Ok(())
}

fn compile_tlc(
    modules: ParsedModules,
    options: &CompileOptions,
    diagnostics: &mut dyn Write,
) -> Result<TlcCompilation, DriverError> {
    let verbose = options.verbose;
    let program = finish_type_check(
        modules,
        !options.fill_holes,
        options.warning_limit,
        verbose,
        diagnostics,
    )?;
    let source_graph = program.source_graph().clone();

    let program = retain_source(
        time("to_tlc", verbose, || wyn_core::tlc::lower_from_ast(program)),
        &source_graph,
    )?;
    let mut auxiliary = Vec::new();
    let program = retain_source(
        time("validate_ownership", verbose, || {
            wyn_core::tlc::validate_ownership(program)
        }),
        &source_graph,
    )?;
    let program = time("tlc_partial_eval", verbose, || {
        wyn_core::tlc::partial_eval(program)
    });
    let program = retain_source(
        time("specialize_types", verbose, || {
            wyn_core::tlc::specialize_types(program)
        }),
        &source_graph,
    )?;
    let program = time("inline_unified_helpers", verbose, || {
        wyn_core::tlc::inline_unified_helpers(program)
    });
    let program = retain_source(
        time("extract_stages", verbose, || {
            wyn_core::tlc::extract_stages(program)
        }),
        &source_graph,
    )?;
    let program = retain_source(
        time("pin_entry_buffers", verbose, || {
            wyn_core::tlc::pin_entry_buffers(program)
        }),
        &source_graph,
    )?;
    if let Some(path) = &options.output_tlc {
        auxiliary.push(TextArtifact {
            path: path.clone(),
            contents: format!("{program}"),
        });
    }
    let program = retain_source(
        time("tlc_monomorphize", verbose, || {
            wyn_core::tlc::monomorphize(program)
        }),
        &source_graph,
    )?;
    let program = time("normalize_soacs", verbose, || {
        wyn_core::tlc::normalize_soacs(program)
    });
    let program = time("defunctionalize", verbose, || {
        wyn_core::tlc::defunctionalize(program)
    });
    let program = time("inline", verbose, || {
        wyn_core::tlc::fold_generated_lambdas(program)
    });

    // TLC exports value ownership permission. egglog owns post-fusion liveness,
    // output routes, resources, and physical entry structure.
    let program = time("apply_ownership", verbose, || {
        wyn_core::tlc::apply_ownership(program)
    });

    Ok(TlcCompilation {
        program,
        source_graph,
        auxiliary,
    })
}

fn read_gpu_costs(path: Option<&Path>) -> Result<wyn_core::egglog::cost::CostModel, DriverError> {
    let mut costs = wyn_core::egglog::cost::CostModel::default();
    if let Some(path) = path {
        let text = fs::read_to_string(path)?;
        let table: toml::Table = toml::from_str(&text)
            .map_err(|error| DriverError::InvalidOption(format!("{}: {error}", path.display())))?;
        for (key, value) in table {
            let number = value
                .as_float()
                .or_else(|| value.as_integer().map(|n| n as f64))
                .ok_or_else(|| DriverError::InvalidOption(format!("GPU cost {key} must be numeric")))?;
            match key.as_str() {
                "compute_ops_per_ns" => costs.compute_ops_per_ns = number,
                "memory_bytes_per_ns" => costs.memory_bytes_per_ns = number,
                "barrier_ns" => costs.barrier_ns = number,
                "launch_ns" => costs.launch_ns = number,
                "readback_ns" => costs.readback_ns = number,
                "resident_workgroups"
                    if number >= 1.0 && number <= u32::MAX as f64 && number.fract() == 0.0 =>
                {
                    costs.resident_workgroups = number as u32
                }
                _ => {
                    return Err(DriverError::InvalidOption(format!(
                        "unknown or invalid GPU cost {key}"
                    )))
                }
            }
        }
    }
    costs.validate().map_err(|message| DriverError::InvalidOption(message.into()))
}

fn compile_egglog(
    program: &OwnershipApplied,
    target: Target,
    algebra: bool,
    direct: bool,
    subgroups: bool,
    gpu_costs: wyn_core::egglog::cost::CostModel,
    verbose: bool,
) -> Result<Elaborated, DriverError> {
    with_timings(verbose, || -> Result<_, DriverError> {
        let program = from_tlc(program)?;
        let program = fuse(program)?;
        let policy = if algebra { ScalarOptimization::Full } else { ScalarOptimization::Basic };
        let program = optimize_with_policy(program, policy)?;
        let topology = if direct {
            PipelineTopologyPolicy::AuthoredOnly
        } else {
            PipelineTopologyPolicy::AllowGenerated
        };
        let program = place_with_cost_model(program, topology, gpu_costs)?;
        let program = schedule_with_cost_model(program, subgroups, gpu_costs)?;
        let program = prepare_interfaces(program)?;
        let program = prepare_host(program)?;
        let ssa = to_ssa(
            program,
            match target {
                Target::Spirv => CodegenTarget::Spirv,
                Target::Wgsl => CodegenTarget::Wgsl,
            },
        )?;
        Ok(ssa)
    })
}

fn compile(
    modules: ParsedModules,
    options: CompileOptions,
    diagnostics: &mut dyn Write,
) -> Result<Compilation, DriverError> {
    let TlcCompilation {
        program,
        source_graph,
        mut auxiliary,
    } = compile_tlc(modules, &options, diagnostics)?;
    let CompileOptions {
        target,
        algebra,
        direct,
        wgsl_emulate_u64,
        subgroups,
        gpu_costs,
        output_mir,
        verbose,
        ..
    } = options;
    let ssa = compile_egglog(&program, target, algebra, direct, subgroups, gpu_costs, verbose)?;

    if let Some(path) = output_mir {
        auxiliary.push(TextArtifact {
            path,
            contents: wyn_core::ssa::print::format_program(&ssa),
        });
    }

    let soac_lowered = ssa;

    let (code, program) = match target {
        Target::Spirv => {
            let lowered = retain_source(
                time("lower", verbose, || wyn_core::lower_ssa_to_spirv(soac_lowered)),
                &source_graph,
            )?;
            (CompiledCode::Spirv(lowered.spirv), lowered.program)
        }
        Target::Wgsl => {
            let options = if wgsl_emulate_u64 {
                wyn_core::wgsl::WgslOptions::U64_EMULATION
            } else {
                wyn_core::wgsl::WgslOptions::default()
            };
            let lowered = retain_source(
                time("wgsl_lower", verbose, || {
                    wyn_core::lower_ssa_to_wgsl_with_program_and_options(soac_lowered, options)
                }),
                &source_graph,
            )?;

            (CompiledCode::Wgsl(lowered.wgsl), lowered.program)
        }
    };

    Ok(Compilation {
        code,
        program,
        auxiliary,
    })
}

fn write_artifacts(
    output_path: &Path,
    compilation: Compilation,
    target_double: TargetDouble,
    verbose: bool,
) -> Result<(), DriverError> {
    let Compilation {
        code,
        program,
        auxiliary,
    } = compilation;

    let shader_format = match &code {
        CompiledCode::Spirv(_) => ShaderFormat::Spirv,
        CompiledCode::Wgsl(_) => ShaderFormat::Wgsl,
    };
    match code {
        CompiledCode::Spirv(words) => {
            let mut file = BufWriter::new(fs::File::create(output_path)?);
            for word in &words {
                file.write_all(&word.to_le_bytes())?;
            }
            file.flush()?;
            if verbose {
                info!(
                    "Wrote {} words of SPIR-V to {}",
                    words.len(),
                    output_path.display()
                );
            }
        }
        CompiledCode::Wgsl(source) => {
            fs::write(output_path, source)?;
            if verbose {
                info!("Wrote WGSL to {}", output_path.display());
            }
        }
    }

    for artifact in auxiliary {
        fs::write(&artifact.path, artifact.contents)?;
        if verbose {
            info!("Wrote compiler output to {}", artifact.path.display());
        }
    }

    let mut host_path = output_path.to_owned();
    host_path.set_extension(match target_double {
        TargetDouble::WhlUnknown => "wynhost",
        TargetDouble::RustWgpu => "rs",
    });
    let Some(module_name) = output_path.file_name().and_then(|name| name.to_str()) else {
        return Err(DriverError::InvalidOption(
            "shader output needs a UTF-8 file name".into(),
        ));
    };
    let source = time("host_emit", verbose, || match target_double {
        TargetDouble::WhlUnknown => program.to_whl(module_name, shader_format),
        TargetDouble::RustWgpu => program.to_rust_wgpu(module_name, shader_format),
    })?;
    fs::write(&host_path, source)?;
    if verbose {
        info!("Wrote host program to {}", host_path.display());
    }

    Ok(())
}

fn check(
    input: PathBuf,
    graphics: bool,
    warning_limit: usize,
    verbose: bool,
    diagnostics: &mut dyn Write,
) -> Result<(), DriverError> {
    if verbose {
        info!("Checking {}...", input.display());
    }

    let program = type_check_input(&input, true, graphics, warning_limit, verbose, diagnostics)?;
    let source_graph = program.source_graph().clone();
    let program = retain_source(wyn_core::tlc::lower_from_ast(program), &source_graph)?;
    let program = retain_source(wyn_core::tlc::validate_ownership(program), &source_graph)?;
    let program = wyn_core::tlc::partial_eval(program);
    let program = retain_source(wyn_core::tlc::specialize_types(program), &source_graph)?;
    let program = wyn_core::tlc::inline_unified_helpers(program);
    let program = retain_source(wyn_core::tlc::extract_stages(program), &source_graph)?;
    retain_source(wyn_core::tlc::pin_entry_buffers(program), &source_graph)?;

    if verbose {
        info!("✓ {} is valid", input.display());
    }

    Ok(())
}
