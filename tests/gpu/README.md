# GPU integration tests

Run from the repository root with a local GPU adapter. Build the viewer from the
same checkout so it understands the compiler's emitted host programs.

```sh
cargo build --manifest-path extra/viz/Cargo.toml --target-dir extra/target
cargo integration --gpu --list
cargo integration --gpu --filter select
cargo integration --gpu --keep-going
cargo integration --generated-hosts --keep-going
```

The numerical tests build a shader and execute it with `viz pipeline --headless`.
The generated-host tests compile the emitted Rust bindings against WGPU and run
real dispatches. Both modes enforce the integration runner's five-minute case
deadline. Cases that request explicit SPIR-V validation use `spirv-val` on `PATH`.
Set `VIZ` or `WYN` to use a viewer or compiler at an alternate path.

The generated-host manifests list the Rust test names so `--filter` can select
suites before compiling them. The runner checks the list against the compiled
test harness.

Each JSON file groups related named cases. A case specifies its source, shader
targets, and examples. An example specifies its entry, input words or typed
floats, and expected named results. Use `bytes` to assert the backing buffer
size where it is part of the contract. Use `reference` and `sizes` for test
families that compute independent expected values across boundary sizes. Those
calculations and other specialized assertions live in the compiled Rust test
support under `wyn/tests/support/`.

The loop-buffer compaction fixtures share `data/loop-buffer-seed.i32.bin`, which
contains the integers 0 through 138 as little-endian 32-bit words.
