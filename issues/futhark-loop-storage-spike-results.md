# Futhark-style loop storage spike

Wyn baseline `bc4d6ed0`. Futhark reference `3a5bc16d91763a1d5aa0c66dea0bd0b4287ab68a`. Local Futhark 0.25.35 and 0.29.1 both compiled the top-level mixed example. The explicit-allocation and double-buffer pass sources in 0.25.35 match the pinned checkout.

## Top-level map loop

```futhark
entry mixed [n] (xs: [n]i32) (ys: [n]i32) (trips: i64) =
  loop (a, b) = (xs, ys) for _i < trips do (b, map (+1) b)
```

Both Futhark compilers put this loop on the host. Each iteration requests a device buffer, dispatches the map over `b`, and simultaneously installs the old `b` handle and the map output handle for the next iteration. The explicit-memory IR from 0.25.35 also shows this for independently sized seeds.

Wyn schedules the counted loop from its full state and body. Each array field has an entry operand and a backedge operand. Host and shader plans share the Egglog `Merge` constructor. On the host, a field binds a buffer handle and a logical length. Dispatch and allocation use the current length. The host advances all lengths together and rebinds all handles after the last dispatch. Zero trips exposes the seed state. [Egglog selection](../wyn-core/src/egglog/host_repeat.egg) � [Dispatch lowering](../wyn-core/src/egglog/to_ssa/compute/host_repeat.rs)

The host schedule can contain independent counted loops and dense unary maps consuming their results. Each loop currently needs a runtime entry trip count and a flat product of rank-one array inputs as its seed. Each dispatch binds the carried fields its operands reference. Entry outputs use the existing buffer join to publish their selected fields. The host still allocates a one-element placeholder per carried binding before installing the seed handle.

The entries `previous_indexed`, `previous_only`, and `after_previous` all select the same one-dispatch loop. They return both fields, return the first field, and map over the first field respectively. In `rotate_sizes`, the loop carries three arrays of different lengths, rotates them on each step, and publishes only two. In `independent_loops`, the entry publishes one result from each of two repeats. [Source examples](../tests/compiler/cases/loop_buffer_selection.wyn) � [Plan assertions](../wyn-core/src/egglog/schema_tests.rs)

## Loops that execute inside one shader

| Case | Physical storage |
| --- | --- |
| `if flag then (a,b) else (b,a)` | Seed copies share an arena. The branch selects the block and live length together. The backedge moves only scalars. |
| A loop with writers that stays in a serial shader | A writable group reserves two disjoint slots per field. Each writer targets one field in the next bank. After the body's reads finish, forwarded or duplicate results are copied to their assigned slots. The two banks exchange roles. |
| A row callback that iterates `map(f,a)` with invariant layout and allocation size | Copy the seed once. Each iteration writes the spare block and swaps the offsets. A final copy publishes the row. |

The static shader fallback can copy more data than carrying handles on the host. In the single-row rewrite, the generated WGSL needs only the producer traversal inside the loop. In both Futhark releases, putting the mixed example inside a `map2` with explicit row sizes produced an internal consumption error after the double-buffer pass. [Static shader plan](../wyn-core/src/egglog/merge_storage.egg) · [Row double buffering](../wyn-core/src/egglog/double_buffer.egg)

## Logical aliases

TLC's ownership visitor assigns symbolic owners to the inputs and substitutes seed and backedge owners to a fixed point. In `(a,b,c) → (b,c,c)`, the first field can reach all three seed owners across zero or more iterations. Returning a single map twice shares its producer identity. Consumption propagates back to the seeds, and a consuming return must be exclusive. The 0.25.35 alias dump also identifies both inputs of a conditional swap and the common producer of duplicate map results. [Ownership tests](../wyn-core/src/tlc/ownership_tests.rs)

## Verification

The pre-SSA tests check the launch widths, inter-dispatch dependencies, handle assignments, writer destinations, and fixed shader slots. The CLI fixture checks the number of dispatches in each host loop. GPU tests exercise zero and negative trip counts, empty and unequal input lengths, maps spanning several workgroups, duplicate returns, and reads of both old state and fresh results. [Plan assertions](../wyn-core/src/egglog/schema_tests.rs) · [Physical storage test](../wyn-core/src/egglog/tests/physical_merge.egg) · [Integration fixture](../tests/compiler/cases/loop_buffer_selection.wyn) · [GPU value checks](../scripts/test_compaction_gpu.py)

The unit gate passed 1,226 tests with 13 already ignored and zero timing violations. All 606 integration outcomes matched the previous spike, with 523 passing and 83 failing. The generated Rust/wgpu hosts ran five entries on each of SPIR-V and WGSL for trip counts of −1, 0, 1, and 5. These included the single-output projection, the following map, and rotating lengths. Each returned buffer's logical byte range and values matched the expected result.

The broader compaction GPU script stopped at the loop-free `selected` entry. Given `xs[0] = 17` and `i = 1`, WGSL returned 18 where the fixture expects 19. Running the previous spike's saved shader reproduced the same result. Its generated `selected_compute` function was identical.
