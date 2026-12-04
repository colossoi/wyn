# TinyPorto optimization loop

The release compiler at `bc197e41` is the fixed reference. Run the Windows benchmark with a release `wyn.exe`, TinyPorto's unchanged `wyn/main.wyn`, and a results directory. Three separate processes per mode follow one warmup. The wall samples time only `wyn build`. Diagnostic samples additionally inspect the graph and extract the output regions of every `DefinitionBody`. Entry lowering still uses the regular compiler pipeline. A definition can include opaque operations.

| Increment | Allowance (ms) | Basis on the reference branch |
| --- | ---: | --- |
| Local simplification and folding | 1 | Existing whole-graph scalar folding took 0.806–0.837 ms |
| Equivalence generation | 1 | Same scalar pass |
| Direct dependencies | 6 | Whole-graph type queries took 5.114–5.447 ms |
| Liveness and usage | 6 | One further whole-graph analysis at the type-query allowance |
| Candidate identification | 15 | TLC helper candidate selection took 12.112–14.082 ms across all rounds |
| Representative transformations | 29 | Average TLC helper rewrite round took 27.9–28.8 ms |
| Stabilized revisit | 2 | Two scalar-pass allowances for a revisit with no new work |

These are incremental engineering budgets. The last five use analogous passes because this compiler does not yet implement those operations. Compare the median instrument-free loop time to the sum of allowances for the active stages. Keep the original post-import constructor count fixed for the 2× space gate. Report ordinary build wall time separately because frontend variability exceeds some individual pass budgets. Investigate a cumulative breach before proceeding. For a stage costing more than five additional seconds, try one remediation, then pause.

For readout, measure normal entry extraction and SSA lowering first. Then time an independent minimum-cost extraction of all definition outputs and pass each root to the same recursive region scheduler used by SSA lowering. Each median must fit within the slowest matched control sample plus the stage allowance. The fixed constructor reference is 24,649 rows. Relation tables count as facts even when egglog implements them using synthetic sorts. Container bytes include interned vector capacities and set payloads, excluding hash indexes and B-tree node overhead. Retained memory is live process private commit at the post-optimization checkpoint.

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

Both settings passed every readout limit. The 2.380 ms folding increment exceeds the original 1 ms rule budget after the earlier scheduling remediation. Further optimization increments remain paused. The control WGSL passed `viz validate` and its SPIR-V passed `spirv-val --target-env vulkan1.3`. These checks establish module validity. Rendering equivalence has not been measured.
