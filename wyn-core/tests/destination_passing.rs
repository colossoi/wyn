//! Public emission contract for the compiler's destination-only SSA calls.
#[path = "support/pipeline.rs"]
mod pipeline;

#[test]
fn helper_calls_write_destinations_and_compute_with_scalar_registers() {
    let source = pipeline::source(
        r#"
def square(x:i32) i32 = x*x
def relay(x:i32) i32 = square(x)
def pick(x:i32) i32 = if x>0 then relay(100/x) else square(100/(x-1))
def choose(x:i32) i32 = pick(x)+1
def tuple_base(x:i32) (i32,i32) = if x>0 then (choose(x),square(x+1)) else (square(x-1),choose(0-x))
def tuple_relay(x:i32) (i32,i32) = tuple_base(x)
def pair(x:i32) (i32,i32) = tuple_relay(x)
entry main(xs:[4]i32) [4]i32 = map(|x:i32|let (a,b)=pair(x) in a+b,xs)
"#,
    );
    let program = pipeline::lower(&source, wyn_core::CodegenTarget::Portable);
    use wyn_core::ssa::types::InstKind;
    for (name, expected_calls) in [("relay", 1), ("pick", 2)] {
        let function = program.functions.iter().find(|f| f.name == name).unwrap_or_else(|| {
            panic!(
                "missing {name}: {}",
                wyn_core::ssa::print::format_program(&program)
            )
        });
        let body = &function.body;
        let mut calls = 0;
        for node in body.inner.insts.values() {
            match node.data {
                InstKind::Call { destination, .. } => {
                    assert_eq!(
                        destination, body.destination,
                        "{name} must pass its result place directly"
                    );
                    assert!(node.result.is_none());
                    calls += 1;
                }
                InstKind::Alloca { .. } | InstKind::Load { .. } => {
                    panic!(
                        "{name} must not materialize its returned call result\n{}",
                        wyn_core::ssa::print::format_program(&program)
                    );
                }
                _ => {}
            }
        }
        assert_eq!(calls, expected_calls, "{name}");
        assert!(body.inner.blocks.values().all(|block| block.params.is_empty()));
    }
    let spirv = wyn_core::lower_ssa_to_spirv(program.clone()).unwrap();
    use std::io::Write;
    use std::process::{Command, Stdio};
    let mut validator = Command::new("spirv-val")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spirv-val is required for the emission contract");
    {
        let mut input = validator.stdin.take().unwrap();
        for word in &spirv.spirv {
            input.write_all(&word.to_le_bytes()).unwrap();
        }
    }
    let validation = validator.wait_with_output().unwrap();
    assert!(
        validation.status.success(),
        "{}",
        String::from_utf8_lossy(&validation.stderr)
    );
    let module = wspirv::dr::load_words(&spirv.spirv).unwrap();
    let ops: Vec<_> = module
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.instructions)
        .map(|instruction| instruction.class.opcode)
        .collect();
    assert!(ops.contains(&wspirv::spirv::Op::FunctionCall));
    assert!(!ops.contains(&wspirv::spirv::Op::ReturnValue));
    let wgsl = wyn_core::lower_ssa_to_wgsl_with_program(program).unwrap();
    let parsed = naga::front::wgsl::parse_str(&wgsl.wgsl).unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&parsed)
    .unwrap();
    assert!(!parsed.functions.is_empty());
    assert!(parsed.functions.iter().all(|(_, function)| function.result.is_none()));
    assert!(wgsl.wgsl.contains("ptr<function,"));
    assert!(parsed.functions.iter().any(|(_, function)| function
        .expressions
        .iter()
        .any(|(_, expr)| matches!(expr, naga::Expression::Binary { .. }))));
    let parsed =
        naga::front::spv::Frontend::new(spirv.spirv.into_iter(), &Default::default()).parse().unwrap();
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&parsed)
    .unwrap();
}
