# Futhark-style loop storage spike

Wyn baseline `bc4d6ed0`. Futhark reference `3a5bc16d91763a1d5aa0c66dea0bd0b4287ab68a`. Local Futhark 0.25.35 and 0.29.1 both compiled the top-level mixed example. The explicit-allocation and double-buffer pass sources in 0.25.35 match the pinned checkout.

## Top-level map loop

```futhark
entry mixed [n] (xs: [n]i32) (ys: [n]i32) (trips: i64) =
  loop (a, b) = (xs, ys) for _i < trips do (b, map (+1) b)
```

Both Futhark compilers put this loop on the host. Each iteration requests a device buffer, dispatches the map over `b`, and simultaneously installs the old `b` handle and the map output handle for the next iteration. The explicit-memory IR from 0.25.35 also shows this for independently sized seeds.

Wyn schedules the counted loop from its full state and body. Each array field has an entry operand and a backedge operand. Host and shader plans share the Egglog `Merge` constructor. On the host, a field binds a buffer handle and a logical length. Dispatch and allocation use the current length. The host advances all lengths together and rebinds all handles after the last dispatch. Zero trips exposes the seed state. [Egglog selection](../wyn-core/src/egglog/host_repeat.egg) ï¿½ [Dispatch lowering](../wyn-core/src/egglog/to_ssa/compute/host_repeat.rs)

A counted host loop takes a flat product of rank-one arrays. Each seed field can be an entry parameter or a result field from an already scheduled loop in the same entry. The trip count is a runtime entry parameter. Dense unary maps can consume the loop results. Each dispatch binds the carried fields its operands reference. Entry outputs use the existing buffer join to publish their selected fields. The host still allocates a one-element placeholder per carried binding before installing the seed handle.

The entries `previous_indexed`, `previous_only`, and `after_previous` all select the same one-dispatch loop. They return both fields, return the first field, and map over the first field respectively. In `rotate_sizes`, the loop carries three arrays of different lengths, rotates them on each step, and publishes only two. In `independent_loops`, the entry publishes one result from each of two repeats. In `dependent_loops`, the second repeat takes both results of the first. Each field supplies its final buffer handle and live length, including when either repeat takes zero trips. [Source examples](../tests/compiler/cases/loop_buffer_selection.wyn) ï¿½ [Plan assertions](../wyn-core/src/egglog/schema_tests.rs)

## Loops that execute inside one shader

| Case | Physical storage |
| --- | --- |
| `if flag then (a,b) else (b,a)` | Seed copies share an arena. The branch selects the block and live length together. The backedge moves only scalars. |
| A loop with writers that stays in a serial shader | A writable group reserves two disjoint slots per field. Each writer targets one field in the next bank. After the body's reads finish, forwarded or duplicate results are copied to their assigned slots. The two banks exchange roles. |
| A row callback that iterates `map(f,a)` with invariant layout and allocation size | Copy the seed once. Each iteration writes the spare block and swaps the offsets. A final copy publishes the row. |

The static shader fallback can copy more data than carrying handles on the host. In the single-row rewrite, the generated WGSL needs only the producer traversal inside the loop. In both Futhark releases, putting the mixed example inside a `map2` with explicit row sizes produced an internal consumption error after the double-buffer pass. [Static shader plan](../wyn-core/src/egglog/merge_storage.egg) Â· [Row double buffering](../wyn-core/src/egglog/double_buffer.egg)

## How row double buffering compares with Futhark

Wyn now finishes baseline storage planning before loading the double-buffer rule. The copy-back plan names the body, allocation event and capacity that SSA uses. The baseline and rewritten plans bind the destination at that event. The optimizer joins the returned array's view to that allocation. A dense map, a two-lane indexed write, and a conditional with destination-writing branches qualify. In the full-slice fixture the selected return remains a slice event, and the selected allocation belongs to the earlier map. A forwarded input, shared incoming block, different allocation owner, or unproved capacity or layout keeps its baseline plan. [Baseline facts](../wyn-core/src/egglog/loop_allocations.egg) Â· [Rewrite predicate](../wyn-core/src/egglog/double_buffer.egg) Â· [Phase cases](../wyn-core/src/egglog/tests/loop_scratch.egg)

| Decision | Futhark | Wyn |
| --- | --- | --- |
| Where to look | Traverses loops inside GPU segmented operations, including kernel bodies and lambdas. | Visits loops returned from a directly published device row callback. The outer stage of the current `step_rows` fixture uses a single invocation. |
| What memory is represented | Explicit memory SSA parameters, allocation statements, byte sizes, memory spaces and LMADs. | Loop storage facts identify device blocks, row-major views and capacities in elements. Tuple plans also expose forwarded and duplicate result views. |
| Which blocks qualify | Examines each non-scalar memory parameter, requires variable seeds and results, and finds exactly one array merge parameter using that block. | Examines a selected single-array copy-back plan. Its block must have one carried array parameter. A selected storage action supplies the block identity. The loop can return the whole view through a tuple projection or a full slice. Different branch origins keep their baseline plan. |
| How invariance is proved | Checks the free names of the returned layout and allocation size against loop and body bindings. Can accept invariant strided layouts. | Requires a zero-offset contiguous returned view with every live axis proved invariant. Accepts seed capacity or a vector of host-computable bounds for the reservation. |
| What gets rewritten | Hoists allocations, adds a spare memory parameter, substitutes the writer destination, adjusts layout parameters and marks the array parameter unique in memory IR. | Egglog emits a `MemoryLoop` with two slots, a seed copy, a writer destination, and two simultaneous merge operands. Row and tuple plans share the SSA emitter. A row invocation gets a disjoint slice of the arena, and its caller publishes the final row. |

For `step_rows`, the two merge operands are `current = (initial 0, next spare)` and `spare = (initial 1, next current)`. Only the writer targets `spare`. A read of the old array anywhere in the iteration still uses `current`. The seed copy and final publication each run once per row. The optimized storage plan contains no backedge copy. [Egglog rewrite](../wyn-core/src/egglog/double_buffer.egg) and [shared emitter](../wyn-core/src/egglog/to_ssa/compute/memory_loop.rs)

Wyn and Futhark now agree on the order of the storage decision and on the two backedge operands. Futhark can rewrite one eligible memory parameter among several in an explicit-memory loop. Wyn still selects this rewrite for a single array returned from a direct row callback. Its separate tuple rules can also emit a two-bank plan. The next generalization is to express copy-back through the same memory plan before widening eligibility. This would let the optimizer replace a destination and its backedge copy in one representation.

The reference implementation is the [GPU traversal](../extra/futhark/src/Futhark/Optimise/DoubleBuffer.hs#L151) and [memory-parameter rewrite](../extra/futhark/src/Futhark/Optimise/DoubleBuffer.hs#L225).

## Logical aliases

TLC's ownership visitor assigns symbolic owners to the inputs and substitutes seed and backedge owners to a fixed point. In `(a,b,c) â†’ (b,c,c)`, the first field can reach all three seed owners across zero or more iterations. Returning a single map twice shares its producer identity. Consumption propagates back to the seeds, and a consuming return must be exclusive. The 0.25.35 alias dump also identifies both inputs of a conditional swap and the common producer of duplicate map results. [Ownership tests](../wyn-core/src/tlc/ownership_tests.rs)

## Verification

The pre-SSA tests check the launch widths, inter-dispatch dependencies, handle assignments, writer destinations, and fixed shader slots. The CLI fixture checks the number of dispatches in each host loop. GPU tests exercise zero and negative trip counts, empty and unequal input lengths, maps spanning several workgroups, duplicate returns, and reads of both old state and fresh results. [Plan assertions](../wyn-core/src/egglog/schema_tests.rs) Â· [Physical storage test](../wyn-core/src/egglog/tests/physical_merge.egg) Â· [Integration fixture](../tests/compiler/cases/loop_buffer_selection.wyn) Â· [GPU value checks](../scripts/test_compaction_gpu.py)

The unit gate passed 1,226 tests with 13 already ignored and zero timing violations. All 606 integration outcomes matched the previous spike, with 523 passing and 83 failing. The generated Rust/wgpu hosts ran five entries on each of SPIR-V and WGSL for trip counts of âˆ’1, 0, 1, and 5. These included the single-output projection, the following map, and rotating lengths. Each returned buffer's logical byte range and values matched the expected result.

For dependent loops, the pre-SSA check matches both seed operands to the producer loop's returned fields. GPU tests vary the trip counts independently and compare complete arrays, including empty arrays. The generated Rust hosts also passed 16 count combinations per backend with explicit byte-range checks. A literal-seeded row loop with conditional indexed updates was checked on both backends.

The broader compaction GPU script stopped at the loop-free `selected` entry. Given `xs[0] = 17` and `i = 1`, WGSL returned 18 where the fixture expects 19. Running the previous spike's saved shader reproduced the same result. Its generated `selected_compute` function was identical.
