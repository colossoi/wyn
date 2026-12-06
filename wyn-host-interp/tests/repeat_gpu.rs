#![cfg(feature = "wgpu")]

use std::{env, fs, path::Path, process::Command};
use wyn_host_interp::{Program, gpu::WgpuBackend};

#[test]
#[ignore = "requires a GPU adapter and a release Wyn compiler"]
fn repeat_dispatch_rebinds_carries_without_mutating_input() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let wyn = env::var_os("WYN").map_or_else(
        || workspace.join(format!("target/release/wyn{}", env::consts::EXE_SUFFIX)),
        Into::into,
    );
    let directory = workspace.join("tmp/repeat-gpu");
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("repeat.wyn");
    fs::write(
        &source,
        "entry main(xs:[]i32, trips:[]i32) []i32 =
        loop carry=xs for i<length(trips) do map(|x|2*x+i+1,carry)\n",
    )
    .unwrap();

    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::from_env_or_default());
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).unwrap();

    // A nonuniform input spans more than one workgroup and exposes stale carries.
    let original: Vec<i32> = (0..257).map(|i| i % 17 - 8).collect();
    let bytes = |xs: &[i32]| xs.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let original_bytes = bytes(&original);
    let size = original_bytes.len() as u64;
    for (target, extension) in [("wgsl", "wgsl"), ("spirv", "spv")] {
        let shader = directory.join(format!("{target}.{extension}"));
        let built = Command::new(&wyn)
            .arg("build")
            .arg(&source)
            .args(["--target", target, "-o"])
            .arg(&shader)
            .output()
            .unwrap();
        assert!(
            built.status.success(),
            "{}",
            String::from_utf8_lossy(&built.stderr)
        );
        let host = fs::read_to_string(shader.with_extension("wynhost")).unwrap();
        assert!(host.contains("(dotimes "), "{target} must run the host repeat");
        let program = Program::parse(&host).unwrap();
        let mut gpu = WgpuBackend::new(device.clone(), queue.clone(), &program, &directory).unwrap();
        let input = gpu.allocate_buffer(size).unwrap();
        gpu.write_buffer(&input, 0, &original_bytes).unwrap();
        for trips in [0, 1, 2, 5] {
            let limit = gpu.allocate_buffer(4 * trips as u64).unwrap();
            let result = program.run("main", &[input.clone(), limit], &mut gpu).unwrap();
            let mut expected = original.clone();
            for i in 0..trips {
                for value in &mut expected {
                    *value = 2 * *value + i + 1;
                }
            }
            assert_eq!(gpu.buffer_size(&result).unwrap(), size, "{target}, {trips} trips");
            assert_eq!(
                gpu.read_buffer(&result, 0, size).unwrap(),
                bytes(&expected),
                "{target}, {trips} trips"
            );
            assert_eq!(
                gpu.read_buffer(&input, 0, size).unwrap(),
                original_bytes,
                "{target}, {trips} trips changed the input"
            );
        }
    }
}
