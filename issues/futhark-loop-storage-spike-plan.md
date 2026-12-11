# Futhark-style loop storage spike

## Next steps from the current spike

Work from the current main checkout. The starting diff is +669 net production lines against HEAD, with a ceiling of +694. Count untracked compiler sources. Each step below is a separate reviewable change. Replace the superseded path as each consumer moves. If a step exceeds the ceiling, report the measured delta before expanding scope.

Target order for the GPU path is fusion, selection of host control and device dispatches, explicit storage for the selected program, optional double buffering, then SSA and host emission. The reference is the [pinned GPU pipeline](../extra/futhark/src/Futhark/Passes.hs#L143) and its [memory rewrite](../extra/futhark/src/Futhark/Optimise/DoubleBuffer.hs#L225).

### 1. Move repeat selection into scheduling

Modify the existing spike first. Today the repeat rules read three late facts: candidate array fields, entry result backing, and input storage slots. Derive eligible flat rank-one fields from the selected loop's merge parameters and types. Read entry result operands from the selected region and declared output interface. Preserve the existing implicit-output, input eligibility, automatic-grid and whole-entry coverage restrictions. Defer the actual binding number until storage planning. Expose the selected loop and ordered body dispatches from the scheduling result. Register the identities needed for extraction there. Remove the late host-repeat selection from interface preparation.

**Independent check.** Stop the phase test after scheduling, before loading storage rules. Assert identical loop merges and one body dispatch for previous_indexed, previous_only and after_previous, with the latter's second dispatch outside the loop. Assert two independent repeats for independent_loops. Include an explicit-output or unsupported-consumer case that still takes its existing path. Compare the final CLI and GPU results to the spike. This changes phase ownership and introduces no new source-language capability.

### 2. Expose the baseline memory for selected arrays

Start with the existing step_rows baseline before applying double buffering. Extend the existing allocation, view, writer-destination and merge vocabulary so a selected result identifies its backing block and layout, and a block identifies its allocation site, enclosing region, memory space and capacity expression. Preserve the distinction between live dimensions and reserved capacity. Give a body-local logical allocation an identity even when SSA eventually realizes it as an offset within a larger arena. Have existing lowering consume the same plan. This is the genuinely new representation capability.

**Independent check.** With the baseline rules alone, trace the returned row to its body allocation, a forwarded input to its incoming block, and two fields returning the same computed array to one block. Include an empty live view with positive physical capacity. Assert that preparing storage preserves the schedule from step 1. Existing copies and output values should match the spike at this step.

### 3. Select double buffering from memory facts

Within an eligible device-parallel region, inspect each sequential loop's memory parameters and returned views. Require one carried array associated with the candidate memory parameter, an identifiable returned allocation inside the body, a compatible memory space, and loop-invariant allocation size and index layout. Check invariance against the loop parameters and body-local definitions. An unknown fact leaves the baseline plan in effect. Replace the callback-to-writer selection rule. Keep the existing seed-copy and swap lowering for the first supported layout.

**Independent check.** Use two different producer operations with equivalent selected allocation and layout facts. Both must select the rewrite. Use the same producer with a varying size or layout, a forwarded result without an allocation, and a block shared by two carried arrays. Each must retain its baseline plan. Check decisions in Egglog before SSA. Use the pinned Futhark pass predicates as the comparison, allowing physical block names and arena offsets to differ.

### 4. Put the rewrite itself in the selected storage plan

Express the pre-loop allocations, seed copy, spare memory parameter, writer destination and simultaneous current/spare swap with ordinary storage operations. Retain the final publication copy wherever the caller requires it. Remove the DoubleBufferRow marker, extraction side table and dedicated Rust swap construction once the generic emitter handles step_rows. Preserve the old value until its last read and the per-lane disjointness of the backing storage. This adds the ability to rewrite an explicit allocation and its uses. The swap algorithm and the host ABI already exist.

**Independent check.** Inspect the rewritten plan for two logical blocks allocated outside the loop, one seed copy and no matched allocation inside it. Execute zero, one, two and several trips, including a late read of the old array and multiple rows, on WGSL and SPIR-V. Compare against the baseline in a phase test without adding a compiler switch.

### 5. Exercise the representation with a dependent second loop

Allow an eligible counted loop to take a previously scheduled array result as its seed. Resolve its incoming block and logical length from that result. Independent repeats already work. This is new scheduling coverage and can land separately from the memory rewrite.

**Independent check.** Feed one returned field of the first loop into the second. Give the loops independent trip counts and unequal seed lengths. Check the inter-loop dependency and incoming operand in Egglog, then compare values and lengths with a CPU reference for both zero-trip paths and multiple trips. Run the public integration fixture through scripts/test_integrations.py and the unit gate through scripts/test_units.py. Compare the full integration outcomes by name with the saved 606-case baseline.

The first milestone is step 1. Steps 2–4 establish the Futhark-style storage boundary. Step 5 checks its usefulness beyond the motivating example. Existing TLC ownership, fusion, rectangular views, counted host control and SSA backedges can be reused. General strided layouts, a separate GPUMem syntax tree, CPU backend IRs and additional compiler switches are outside this migration.

## Original spike plan

Can Wyn compile a loop correctly with ordinary value and memory parameters, then optimize an eligible loop by swapping two blocks? The decisive case is a conditional swap. It should work with double buffering disabled in the phase test. A separate loop that produces a new array on every iteration should demonstrate what the optimization buys.

Use the Futhark checkout in `extra/futhark` at `3a5bc16d91763a1d5aa0c66dea0bd0b4287ab68a` as the reference. Start the implementation from Wyn `bc4d6ed0` in a separate checkout. Keep the staged data flow experiment as a comparison. Its `MayForwardInputs` is one set for the whole body after one iteration. Futhark tracks aliases for **each result** and follows them through **any number of iterations**.

Alias facts and double buffering have different clients. Alias and consumption facts establish which logical values can still be observed. Futhark's double-buffer pass matches explicit memory parameters, array layouts and allocation statements to choose its rewrite.

## 1. Compute the same logical aliases

Futhark pairs each loop parameter with its initial value. The body's ordered results supply the next values simultaneously. Its source checker provisionally permits consumption in the body, observes which parameters it consumes, converges their consumption and alias information, and checks the seeds. In particular, a value returned to a consuming parameter must be safe to consume again next iteration. In the compiler IR, array bindings carry sets of names they may alias, and statements record what they consume. [Loop representation](../extra/futhark/src/Futhark/IR/Syntax.hs) · [Source checker, `checkLoop` and `convergeLoopParam`](../extra/futhark/src/Language/Futhark/TypeChecker/Consumption.hs) · [IR alias analysis](../extra/futhark/src/Futhark/Analysis/Alias.hs)

In Wyn, start with the component-wise alias values and consumption checks in TLC ownership analysis. For each array result, combine the seed aliases with the aliases of the corresponding body result. Whenever that set names another loop parameter, include its aliases too. Repeat until the sets stop growing. Preserve aliases *between results* when they share a body-local producer, then remove names that went out of scope. Follow Futhark's handling of consumed names, unique results and function return aliases. An opaque call needs a conservative call summary. An empty set needs evidence of freshness. Keep the executable condition and the ordered result operands in the IR. A set of possible aliases cannot tell the backend which value a particular iteration returns. [Futhark transfer rules, `matchAliases`, `mutualAliases` and `expAliases`](../extra/futhark/src/Futhark/IR/Prop/Aliases.hs) · [Wyn ownership analysis](../wyn-core/src/tlc/ownership/analysis.rs)

**First evidence.** Compare per-result alias sets against the pinned Futhark compiler's `dev --print-aliases` output on small equivalent programs. For `if flag then (a,b) else (b,a)`, both results can reach either seed. For `(a,b,c) → (b,c,c)`, the first result can reach the third seed after two iterations. For `let v = map(f,b) in (v,v)`, the results share storage with each other even though the map produced a fresh outer array. Add one consuming-update example with a surviving alias to check the safety diagnostic.

Implement the consumption checks at Wyn's existing TLC ownership-validation boundary. Compute the per-result alias information on the normalized TLC that reaches Egglog import, with the names and projections at that point. Validate any changed consumption against the seed and the other returned fields. This keeps the source-level safety decision and the IR facts available to their respective consumers.

## 2. Lower a correct loop before optimizing its storage

Futhark's explicit-allocation pass makes an array's backing block and variable layout information additional loop parameters. It supplies them on entry and on the backedge. For ordinary array memory it arranges the required row-major representation and can insert a layout copy. A conditional supplies the block and layout of the selected arm. This is how the swap can have an unambiguous runtime meaning even when both results have identical may-alias sets. [`allocInLoopParams` and the handlers for `Loop` and `Match`](../extra/futhark/src/Futhark/Pass/ExplicitAllocations.hs)

In Wyn, put this step in `prepare_interfaces`, after Egglog has selected the schedule and before `extract::plan_storage`. Build the baseline from that schedule's producers, allocations and returned values. Carry the block identity, offset and live dimensions required by each array. Represent new producer results with explicit logical allocations. Use the existing physical merge and view operands where they fit. Egglog must be able to select this baseline on its own and Rust must be able to emit it. [Phase boundary](../wyn-core/src/egglog/phases.rs) · [Storage extraction](../wyn-core/src/egglog/extract.rs) · [Loop emission](../wyn-core/src/egglog/to_ssa/compute/memory_loop.rs)

**First executable case.** Run the conditional swap for zero, odd and even trips, with distinguishable seed contents and unequal lengths. Zero trips returns the original pair. On a swap, the lengths travel with the backing storage. Test how Wyn represents a choice between two GPU bindings. A common backing allocation with selectable offsets is one possible realization. If the backend requires a copy or cannot represent the choice, record that at this step. Logical allocations inside a device loop also need a legal bounded realization before shader emission. These are baseline lowering questions.

## 3. Apply the pinned double-buffer rewrite

Futhark runs `doubleBufferGPU` on explicit-memory GPU IR, after initial simplification and entry-point memory handling, before allocation lifting, memory-block merging and allocation expansion. It processes nested bodies first and enables the transformation for sequential loops inside segmented GPU operations. In Wyn, give the rewrite a separate Egglog ruleset over the baseline memory representation from step 2. Run it before final storage selection and extraction. Both the original and transformed forms can then be tested before SSA without adding a compiler switch. [Futhark GPU pass order](../extra/futhark/src/Futhark/Passes.hs) · [Executable match and rewrite, `optimiseLoop`](../extra/futhark/src/Futhark/Optimise/DoubleBuffer.hs)

- **Match.** The carry contains a non-scalar memory block associated with exactly one carried array. The array returned by the body has a known loop-invariant index layout. Its returned block comes from an identifiable allocation in the body with loop-invariant byte size. Look for these memory facts on the selected code. A source occurrence of `map` is neither necessary nor sufficient.
- **Rewrite.** Allocate the input block before the loop, copy the seed into it using the required layout, and hoist the output allocation. Add the spare block as another loop parameter. Redirect the original allocation's uses to the spare. Return the written block as current and the old current block as spare. Update the layout parameters and preserve the uniqueness constraint Futhark uses to prevent reads from being hoisted across the overwrite.
- **Decline.** The executable default in this revision returns the original loop when the match fails. Its module header also describes a possible copy-per-iteration strategy. That second rewrite has no executable branch in this checkout. Any layout copy established by step 2 remains part of the baseline.

## Decision tests

| Case | What to establish |
| --- | --- |
| Conditional swap | The baseline chooses both descriptors from the same arm. The double-buffer rule has no producer allocation to hoist. |
| Sequential map loop inside a GPU map | Use Futhark's own [double-buffer test](../extra/futhark/tests/doublebuffer.fut) and Wyn's [loop-inside-map fixture](../tests/compiler/cases/array_loop_map_cooperative_loop_parallel_assignment_preserves_array_sources_0_swaps.wyn). Inspect the plan for the seed copy, two pre-loop blocks, simultaneous swap, and absence of the matched allocation inside the loop. |
| Late read of the old array | Put a distinguishable read after the producer. Check that it sees the old value with either plan. |
| Duplicate result, shared memory parameter, or variant allocation size | Check result-to-result aliases separately from the physical match. Compare the declined rewrite with the baseline. Run any bounded executable case through both shader backends. |

Use small TLC tests for alias sets, Egglog fixtures for selected plans, and public integration fixtures plus GPU value checks for behavior. Run the repository's unit and integration runners. Compare results with the staged spike on the existing nine examples. Record allocations and copies inside and outside the loop alongside outputs for zero, one and multiple trips.

The decision is whether ordinary loop lowering can handle swaps and duplicates, with the eligible producer case handled by this single memory rewrite. Identify which of Wyn's existing forwarding, destination-selection and spare-slot rules the tested cases can bypass. If a case still needs one, name the missing fact or backend constraint before extending the design.
