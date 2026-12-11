mod support;

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use wspirv::{binary::Assemble, dr::Builder, spirv};

struct TestDirectory(PathBuf);

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn validators_accept_compiled_shaders_and_reject_invalid_output() {
    let directory =
        TestDirectory(std::env::temp_dir().join(format!("wyn_shader_validation_{}", std::process::id())));
    fs::create_dir(&directory.0).unwrap();
    let source = directory.0.join("input.wyn");
    fs::write(&source, "entry main(xs: []i32) []i32 = map(|x| x + 1, xs)").unwrap();
    let missing_validator = directory.0.join("missing-spirv-val");

    for target in ["spirv", "wgsl"] {
        let shader = directory.0.join(format!("output.{target}"));
        let result = Command::new(env!("CARGO_BIN_EXE_wyn"))
            .arg("build")
            .arg(&source)
            .args(["--target", target, "--output"])
            .arg(&shader)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        support::validate_shader(&shader, target);
        // Exercise fallback even on machines that have SPIRV-Tools installed.
        support::validate_shader_with(&shader, target, &missing_validator).unwrap();

        if target == "spirv" {
            let validator = directory.0.join(format!("validator{}", std::env::consts::EXE_SUFFIX));
            let built = Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into()))
                .arg(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/tests/support/validator_stub.rs"
                ))
                .arg("-o")
                .arg(&validator)
                .status()
                .unwrap();
            assert!(built.success());
            let reject = validator.with_extension("reject");
            fs::write(&reject, "").unwrap();
            let error = support::validate_shader_with(&shader, target, &validator).unwrap_err();
            assert!(error.contains("validation-rejected"), "{error}");
            fs::remove_file(reject).unwrap();
            support::validate_shader_with(&shader, target, &validator).unwrap();
            let valid_shader = fs::read(&shader).unwrap();
            fs::write(&shader, "").unwrap();
            let error = support::validate_shader_with(&shader, target, &validator).unwrap_err();
            assert!(error.contains("shader output is empty"), "{error}");
            fs::write(&shader, valid_shader).unwrap();
            // Launch errors other than NotFound must not silently fall back either.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(&validator, fs::Permissions::from_mode(0o600)).unwrap();
                let error = support::validate_shader_with(&shader, target, &validator).unwrap_err();
                assert!(error.contains("could not run spirv-val"), "{error}");
            }
        }

        fs::write(&shader, "invalid shader").unwrap();
        assert!(support::validate_shader_with(&shader, target, &missing_validator).is_err());

        for empty in ["", " \n\t"] {
            fs::write(&shader, empty).unwrap();
            let error = support::validate_shader_with(&shader, target, &missing_validator).unwrap_err();
            assert!(error.contains("shader output is empty"), "{error}");
        }

        if target == "wgsl" {
            // Parseable WGSL that fails semantic validation (wrong return type).
            fs::write(&shader, "fn wrong() -> i32 { return true; }").unwrap();
            let error = support::validate_shader_with(&shader, target, &missing_validator).unwrap_err();
            assert!(error.contains("Naga validation failed"), "{error}");
        }
    }

    let mut builder = Builder::new();
    builder.capability(spirv::Capability::Shader);
    builder.capability(spirv::Capability::Int64);
    builder.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let void = builder.type_void();
    let long = builder.type_int(64, 1);
    let value = builder.constant_bit64(long, 1);
    let signature = builder.type_function(void, []);
    let entry = builder.begin_function(void, None, spirv::FunctionControl::NONE, signature).unwrap();
    builder.begin_block(None).unwrap();
    builder.ret_value(value).unwrap();
    builder.end_function().unwrap();
    builder.entry_point(spirv::ExecutionModel::GLCompute, entry, "main", []);
    builder.execution_mode(entry, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
    let bytes: Vec<_> = builder.module().assemble().iter().flat_map(|word| word.to_le_bytes()).collect();
    wspirv::dr::load_bytes(&bytes).expect("parseable SPIR-V with an invalid return value");
    let shader = directory.0.join("invalid-int64.spv");
    fs::write(&shader, bytes).unwrap();
    assert!(support::validate_shader_with(&shader, "spirv", &missing_validator).is_err());
}
