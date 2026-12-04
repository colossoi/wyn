# TinyPorto optimization loop

The release compiler at `bc197e41` is the fixed reference. Run the Windows benchmark with a release `wyn.exe`, TinyPorto's unchanged `wyn/main.wyn`, and a results directory. Three separate processes per mode follow one warmup. The wall samples time only `wyn build`. Diagnostic samples additionally inspect the graph and extract the output regions of every `DefinitionBody`. Entry lowering still uses the regular compiler pipeline. A definition can include opaque operations.

The sole performance gate is an increase of more than five seconds in the median wall time of ordinary release `wyn build` on unchanged TinyPorto. The benchmark measures the complete default loop against the previous compiler on the same input. If it crosses the threshold, try one remediation and pause to discuss. Use the same release profile, build arguments and source on both sides.

Rule timing, extraction, diagnostic SSA readout, constructor and analysis rows, container storage, peak memory and stabilized-loop growth are measurements. Historical experiments below used provisional millisecond and growth cutoffs that have been retired. All implemented stages now run together on the normal compiler path.

## First increment on TinyPorto

The branch reference took 3.125 s wall-clock. With the original single-vertex coverage, four additional i32 rewrites took 2.844 ms including registration. Running them before type inference in egglog reduced that to 2.279 ms. Six e-classes merged. The 1 ms budget held fixed.

After preserving event order independently of operands and enabling the four full-screen draws, the matched measurements were:

| Median, three release processes | Control | Increment 1, early |
| --- | ---: | ---: |
| Ordinary build wall time | 2.989 s | 3.032 s |
| Increment registration and saturation | 0 ms | 2.259 ms |
| Production entry extraction | 244.419 ms | 238.611 ms |
| Production lowering, 4 real vertices and 27 stubs | 0.979 ms | 0.966 ms |
| Diagnostic extraction, all 293 body roots | 253.091 ms | 254.877 ms |
| Diagnostic region scheduling, all 293 roots | 7.838 ms | 7.852 ms |
| Core constructor rows | 25,801 | 25,801 |
| Distinct constructor e-classes after rebuild | 25,801 | 25,795 |
| Relation and function rows | 13,056 | 13,050 |
| Interned vectors and sets | 5,293 | 5,293 |
| Container bytes, lower bound | 233,296 | 233,296 |
| Peak working set, ordinary build | 160.39 MiB | 160.27 MiB |
| Private commit at the optimized checkpoint | 107.85 MiB | 108.84 MiB |

Of the fact rows, TypeOf went from 12,372 to 12,366. The local rules had 12 matches. The stock engine reported 0.066 ms combined search and apply, 0.010 ms merge, and 1.096 ms rebuild. A separate serial diagnostic build timed the batched RHS interpreter. Its median was 0.0054 ms executing RHS instructions and 0.0651 ms in the remainder of the search/apply span, including join setup and match collection. Those diagnostic timings are excluded from build wall and budget samples.

Core rows rose 4.7% from the fixed reference before optimization. MustPrecede went from 1,036 to 2,155 because the importer now explicitly orders adjacent events. Going from one to four real draws accounts for ColorTarget (1 to 4), StageDef (2 to 8), VertexBody (1 to 4), FragmentStub (1 to 4), EntryOutput (2 to 8) and six new NamedInput rows. Increment 1 added zero core rows.

The rule budget and whole-definition extraction gate stopped the run at increment 1. Whole-definition extraction exceeded its limit by 0.045 ms, inside the raw control sample spread. The rule overrun reproduced with both schedules. Later increments and long-run memory stability are unmeasured. No conclusion about full SSA emission or fusion follows from these numbers.


## Expanded SSA readout on unchanged TinyPorto

Production shares a single minimum-cost extractor and term DAG across the entry and definition roots. It lowers called helpers as part of the entry body. Four fullscreen vertex bodies and the reflection, HDR, temporal resolve and display fragment bodies reach the backend. The other 23 shader bodies emit placeholders.

Set `WYN_EGGLOG_SSA_READOUT=1` to additionally run the production SSA emitter independently on all 293 imported definition bodies. It finished 281 bodies and produced 79,967 SSA instructions in total. The sum counts inlined helper occurrences at each root. Ten roots stopped at an unsupported array operation and two at a higher-order array operation. Only the production entries proceed to backend generation. The diagnostic profile also independently extracts and schedules all 293 roots to time those operations.

| Median across three fresh release processes per setting | Control | Early local folding |
| --- | ---: | ---: |
| Ordinary `wyn build` wall time | 3.065 s | 3.042 s |
| `wyn build` wall time with all-definition SSA readout | 3.233 s | 3.174 s |
| Import TLC | 42.841 ms | 42.672 ms |
| Shared production extraction | 259.226 ms | 259.496 ms |
| Production entry lowering to SSA | 12.165 ms | 11.980 ms |
| Independent all-definition extraction | 254.829 ms | 252.335 ms |
| Independent all-definition region scheduling | 7.668 ms | 7.672 ms |
| All-definition lowering to SSA | 136.148 ms | 136.845 ms |
| Increment registration and execution | 0 ms | 2.380 ms |
| Core rows / distinct constructor e-classes | 25,801 / 25,801 | 25,801 / 25,795 |
| Relation and function rows | 13,056 | 13,050 |
| Interned containers / payload lower bound | 5,293 / 233,296 B | 5,293 / 233,296 B |
| Ordinary build peak working set | 160.50 MiB | 160.21 MiB |
| Private commit at the optimized checkpoint | 108.47 MiB | 107.76 MiB |

Both settings passed every readout limit. The 2.380 ms folding increment exceeds the original 1 ms rule budget after the earlier scheduling remediation. This run used the retired cutoffs. The control WGSL passed `viz validate` and its SPIR-V passed `spirv-val --target-env vulkan1.3`. These checks establish module validity. Rendering equivalence has not been measured.

## Full loop enabled by default

Unchanged TinyPorto took **3.656 s** for ordinary release `wyn build` (three processes after one warmup). The working compiler runs local i32 simplification and folding, eleven scalar equivalence rules, direct operand dependencies, conservative region liveness and usage, fusion candidate identification, projection fusion, then reanalysis and optimization to a fixed point. It imported all 293 definitions and emitted four fullscreen vertices and four different fragments. The remaining 23 shader bodies used placeholders. A separate diagnostic completed SSA for 281 of the 293 definitions (79,784 instructions). The plain compile was 0.590 s slower than the prior compiler with the same shader coverage. The only build-time gate is an increase above five seconds.

| Profile of the full default compiler | Median |
| --- | ---: |
| Import | 44.77 ms |
| Register optimization rules | 5.82 ms |
| Local simplification | 2.44 ms |
| Eleven equivalence rules | 5.70 ms |
| Direct dependencies | 23.69 ms |
| Liveness and usage | 63.60 ms |
| Fusion candidate detection | 175.09 ms |
| Fuse producers into projections | 10.63 ms |
| Combined fixed-point run plus three stabilized diagnostic revisits | 297.31 ms |
| Shared extraction | 269.41 ms |
| Lower production entries to SSA | 12.22 ms |
| Independent extraction of 293 definitions | 287.52 ms |
| Independent definition scheduling | 7.41 ms |
| Independent definition SSA lowering | 133.79 ms |
| Ordinary build peak working set | 161.29 MiB |
| Private commit at stabilization | 137.32 MiB |

Nine of the ten added equivalence rules matched TinyPorto in the initial equivalence pass (825 matches across the ten rules, plus 450 for integer add). The compiler contains 95 egglog rule and rewrite declarations across its schema and seven-stage loop. Of those, 11 are in the scalar equivalence ruleset. The graph went from 25,801 constructor rows and 25,801 distinct constructor classes at import to 26,895 rows and 25,569 classes after the loop. There were 127,873 non-core rows and 5,280 interned vectors and sets with a 232,732-byte storage lower bound. Three diagnostic revisits produced no matches and no growth in any table, container storage or process private commit in any of the three samples.

The implementation records dependencies by operand slot and counts use sites across alternatives. It roots demand in each imported region return and mandatory evaluation events. Fusion handles projections of tuple/vector constructors and a single lane of a vector add, subtract or multiply. The complete loop modifies the output: SPIR-V contains six fewer composite extracts and two fewer composite constructions than the earlier compiler. WGSL and SPIR-V both passed validation. Runtime rendering was not compared.

## Vertical map fusion in the default loop

**3.659 s** was the three-run median for unchanged TinyPorto. This compiler runs all seven stages listed above, including the eleven equivalence rewrites, and now also fuses a producer/consumer pair of closed unary maps with event-free callbacks. The pair must form a complete region returning the consumer result. The fused map keeps the consumer's logical output slot. Its callbacks run in producer-to-consumer order per element. Egglog selects the single traversal before destination and launch planning.

The 64-element CLI fixture compiles `map(|x| x * 2, map(|x| x + 1, xs))`. Before fusion, one kernel ran two serial loops and allocated a private 64-element array. With fusion, the host issues one dispatch of 64 invocations. Each invocation reads its input once, adds one, multiplies by two and stores into the final output buffer. Both emitted shader formats passed validation.

TinyPorto itself imported zero map operations. The increase from the previous full compiler was 0.004 s, within the three-run spread. Its other coverage remained 293 imported definitions, four real vertex bodies, four real fragment bodies and 23 placeholders. Separate diagnostic lowering completed 281 definitions. The full schema and optimization files now contain 100 rule or rewrite declarations, including typing and analysis. Nine of the ten additional equivalence rewrites matched, with 825 matches in their initial equivalence pass.

The median optimization-loop profile was 595.54 ms, shared extraction 276.27 ms, production entry SSA lowering 11.79 ms and independent whole-definition SSA lowering 132.91 ms. Post-optimization size was 26,895 core rows and 25,569 distinct constructor e-classes. Peak working set was 160.25 MiB in the ordinary build. Private commit at stabilization was 138.05 MiB in the profile. Table sizes, container storage and private commit stayed flat over three further saturated revisits within each profile process.
