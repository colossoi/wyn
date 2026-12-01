# Destination passing throughout the compiler

Replace value-producing aggregate computation in TLC and egglog with explicit logical destinations, carrying those destinations through SSA lowering. Keep scalar computation in registers. Independently, give resources stable internal arena identities and move descriptor coordinates and push-constant interface layout into an ABI side table.

The purpose is to remove representation conversions and the bookkeeping they induce. Adding destinations alongside the existing aggregate result model is not the intended endpoint. Each implementation step must name the old representation and consumers it replaces, and delete them in the same cutover.

## Decisions

- The Wyn source language keeps its value semantics. AST-to-TLC lowering introduces destinations; this is not a late conversion inserted just before SSA emission.
- TLC, the executable egglog graph, and SSA agree on who supplies each aggregate result destination. Calls and function completion use explicit result destinations. Scalar arithmetic and scalar control-flow merges remain SSA values.
- A logical destination does not imply a physical allocation. Fusion, layout, address-space selection, allocation, and lifetime-based storage reuse remain later decisions.
- Whole result structure survives until a consumer actually needs a projection. A tuple result has one root destination, with projections derived from that root. Do not split it into unrelated outputs and then add a destination-group table to reconstruct the relationship.
- External identity such as `set 3, binding 4` belongs to interface metadata. It is not an allocation identity, an alias-analysis key, an egglog resource identity, or a monomorphization key.
- No permanent old/new IR modes or compatibility lowerers. Foreign-function and backend ABI adaptation stays at the actual external boundary.

Egglog is likely to contain most of the difficult work: destination-aware graph edits, fusion, effects, shape evidence, and storage planning interact there. A 90% estimate is not established. TLC also requires coordinated changes to substitution, specialization, closures, ownership, and SOAC transformations.

## Current coupling to replace

| Area | Current representation or dependency | Intended replacement |
| --- | --- | --- |
| TLC | `TermKind::App`, `If`, `Loop`, `Tuple`, and array producers produce expression values | Explicit result destinations for calls and aggregate producers; scalar expressions remain pure |
| TLC entry regions | `pin_entry_buffers.rs` substitutes `Buffer(set, binding)` into types before monomorphization | Internal resource or region IDs, with external coordinates recorded separately |
| Source resources | `resolve_resources.rs` turns resource views into concrete binding attributes | Preserve backing-resource and view identities; attach requested interface locations to exports |
| Egglog executable graph | Operation outputs, region yields, and function return slots carry aggregate values | Producer destination operands and region destination parameters, preserving product roots |
| Egglog resource types | `ImageType` contains two integers reconstructed as a `BindingRef` | Internal resource-view ID plus resource properties |
| Execution planning | Reuse and access information sometimes uses `BindingRef` | Internal storage identity and explicit alias/view relationships |
| SSA lowering | Selects result storage, splits results, casts/reconstructs aggregates, and rediscovers provenance | Emit the already-selected logical destinations and their projections |
| Host expressions | `ScalarSource` can contain a binding pair, a push-constant name/offset, or a resource ID | Resource IDs and internal field references throughout compiler-owned host planning |
| Backends and wrappers | Resource identity and descriptor placement are intertwined | Resource operands resolved through the same finalized interface table |

The current SSA spike illustrates the cost of stopping midway. Moving a tuple into a place can hide its existing resource identity, constant contents, and host-known shape from consumers that recognize only tuple-valued instructions. The end-to-end design must preserve that information directly, rather than accumulating more lowering-specific provenance caches.

## Internal resource identity and the interface side table

### Resource arena

Introduce one compiler-owned, program-scoped resource arena, shared through phase contexts. Use typed IDs allocated by that arena; no invented integer IDs derived from descriptor slots or names. Resource records describe semantic properties needed by optimization: kind, element/format information, access permissions, size/shape, lifetime, and backing relationships.

Distinguish a backing allocation from a resource view. A sampled texture and a storage-image view can refer to the same allocation while needing distinct interface bindings. Use a backing-resource ID plus a view ID where the distinction exists; ordinary buffers should not require redundant view objects merely to fit the API.

Local result destinations are not external resources. A destination refers to a logical storage root and a structural projection. Physical planning can later map that root to function-local storage, workgroup storage, or an arena resource. Do not use `ResourceId` interchangeably with a scalar value ID or a destination ID.

The host IR already has `wyn_host::ResourceId`; audit whether its ownership and serialization model can be extended to serve this role. Prefer a shared ID definition and one explicit assembly remap over two independently allocated resource universes joined by binding coordinates.

### Interface table

The interface table is keyed by interface/entry identity and resource or resource-view identity. A resource can participate in more than one entry interface, and one backing allocation can have multiple views. A global `ResourceId -> BindingRef` map is insufficient.

Conceptually:

```text
ResourceArena[ResourceId] = semantic resource description
ResourceViews[ViewId] = backing ResourceId + view description
InterfaceExports[(InterfaceId, exported resource/view)] = AbiLocation

AbiLocation = Descriptor { set, binding }
            | PushConstantRange { offset, size, layout }
            | StageInput { location, ... }
            | StageOutput { location, ... }
```

The exact Rust structs should follow the existing interface families; the important contract is that ABI location is separate from semantic identity. Push constants must not receive fake descriptor coordinates. Internal field selection identifies a field of a push-constant resource; final ABI byte offsets are resolved from its layout.

Explicit source annotations remain constraints in this table. Assign automatic descriptor locations after the resource set is known. Validate collisions per interface, preserve required source coordinates, and allocate deterministically without relying on incidental arena insertion order.

Two unrelated entries using `(3, 4)` do not thereby share a resource. Conversely, two different descriptors of one texture must still participate in alias and hazard analysis as views of the same backing allocation. Preserve externally declared alias contracts; distinct resource IDs alone are not proof of non-aliasing for arbitrary external inputs.

SPIR-V decorations, WGSL binding attributes, reflection, host wrappers, and host-program assembly must consume the same finalized table. A backend-generated uniform-buffer replacement for push constants adds a backend interface realization; it does not change the logical resource identity used by earlier analyses.

### Removing binding coordinates from the middle

1. Allocate resource identities during resource/interface elaboration and carry the arena through TLC, egglog, SSA, and host planning.
2. Replace `TypeName::Buffer(BindingRef)` and storage-image identity with internal region/resource references. If types still need region identity, preserve that semantic constraint; do not simply erase it.
3. Change `PureViewSource::Storage`, storage access maps, reuse plans, shape sources, and host scalar reads to internal IDs.
4. Remove binding-coordinate reconstruction in egglog import and `representation.rs`.
5. Resolve ABI coordinates only in interface import/export, diagnostics, serialization boundaries that expose ABI, and backend emission.
6. Remove compiler-internal `ScalarSource::Binding` and name-based push-constant resolution when all callers use resource IDs. Keep boundary decoding only if an external format requires it.

Renumbering descriptors must not change resource aliasing, fusion legality, storage reuse, or the number of specialized helpers. Retaining internal region IDs in specialization keys initially preserves existing behavior; removing specialization by concrete resource altogether is a separate optimization that needs region-polymorphic call contracts.

## TLC as destination passing IR

### Representation

Keep scalar expressions, literals, and register bindings. Give aggregate-producing statements explicit destination operands. A function has ordinary input parameters and a structured result-destination parameter; its body completes that destination and returns control. Unit results need no storage.

Use a structured result schema shared by signatures, calls, branches, and SOAC bodies. Projections are derived from the declared root and field path. The API must not accept both a separately specified root and arbitrary field destinations that can disagree.

Illustrative operations, not a second parallel IR to retain indefinitely:

```text
compute scalar expression -> scalar value
initialize destination from scalar value
construct product into destination, by projecting its fields
produce array into destination with shape/capacity evidence
call function(arguments, result_destination)
branch condition with shared result_destination
read initialized destination -> scalar value or immutable aggregate view
complete region
```

An aggregate view is a read reference with shape and content-version/provenance information, not another owned aggregate result awaiting bufferization. Reads of mutable storage must identify the relevant content version; scalar purity does not make two reads across a write interchangeable.

For scalar-returning calls, keep the same explicit-result contract as the SSA work. Within a function, arithmetic and ordinary scalar branches can still use registers and merge parameters. The implementation must not force all scalar intermediate values into addressable memory.

### Pass changes

- AST-to-TLC lowering receives an expected result destination for aggregate expressions and function results. A consumer without one creates a fresh logical destination, not an immediate allocation.
- Substitution, cloning, inlining, and specialization freshen local destination identities and substitute destination parameters. Resource identities are preserved or explicitly instantiated; copying a body must not accidentally clone an external allocation.
- Lambda and closure conversion include result destinations in the callable contract. The destination is supplied at invocation, not captured as a mutable result cell in the closure environment.
- Ownership tracks consumption, initialization, and reads of destinations. Destination passing does not itself prove that an input may be overwritten.
- SOAC normalization and struct-of-arrays conversion transform destination structure and projection paths together. They must not flatten outputs and later rediscover product ownership.
- Loops distinguish scalar carried values from aggregate storage state. Reusing one physical destination across iterations requires proof that previous contents are dead; otherwise retain distinct logical versions and allow ping-pong storage.
- Stage extraction transfers resource IDs, shapes, and result destinations across host/device boundaries. Metadata must not be reconstructed from the form of an emitted SSA constructor.

An incremental implementation may keep the old code on the branch while replacing a slice, but each completed cutover removes its superseded variants and adapters. Do not label an end-of-TLC conversion as making the whole TLC phase DPS.

## Egglog as destination passing graph

### Executable identities and equality

Keep operation and region occurrences in the existing flat executable graph. Add explicit destination/root/projection identities to that graph. Do not put mutable destinations into value e-classes or union two writes because their operands are equal.

Scalar expressions can still be equality-saturated. A storage read is eligible for equality only with compatible resource identity, projection, content version, and effects. Calls that may trap and observable writes retain their execution ordering. DCE can discard a write only when its destination contents and its other effects are dead.

Reuse the existing initialization, source-field, flow, and ownership analyses where they express the right facts. Avoid creating a second general effect-token or memory-SSA system merely because destinations are explicit. Identify the missing dependencies first; encode them in the graph's existing occurrence and flow model.

### Calls and structured control flow

Replace aggregate function return slots and call-result value bindings with destination parameters/operands. Keep scalar definitions as values. Branch arms initialize the same result root on mutually exclusive paths; completion requires every required field initialized along every reachable completion path.

Preserve whole tuple destinations through calls and branches. A call returning a pair receives the pair root directly. Passing unrelated pieces to a callee expecting one product is a real copy/assembly operation, not an implicit convention hidden in a map.

Loop graph edges carry scalar registers and explicit destination/version relationships. A previous iteration's immutable result must not silently become a read of the current iteration's storage. Snapshotting, in-place updates, and copying must have distinguishable semantics before scheduling.

### Arrays and fusion

A destination is initially a logical result, not a decision to allocate a buffer. Otherwise early DPS would prevent the fusion that currently eliminates intermediate arrays.

- Map producers write an output element destination for each lane. Fusion substitutes producer computation into the consumer's demanded destination and can eliminate an intermediate logical destination entirely.
- Reductions separate scalar accumulator state from aggregate accumulator storage. Neutral initialization, updates, and final publication share an explicit result contract.
- Scans expose prefix and total destinations with their relationship preserved. Workgroup algorithms still need phase boundaries and barriers.
- Filter/compaction uses a capacity destination plus a logical-length result. Actual length, capacity, and backing identity are separate facts. Reservation-based producers need disjoint-range proofs.
- Scatter/update operations write explicit regions under their existing ownership, bounds, and conflict policies. Changing syntax does not authorize overlapping writes.
- Fusion must preserve multiple consumers, captures, trap behavior, and observation of old contents. Sharing a destination is not a substitute for proving these properties.

Update the executable graph schema, Rust edit APIs, clone/remap machinery, and every fusion rewrite together. A rewrite must transfer destination structure, shape witnesses, initialization, and effects as one operation. Keep graph verification at mutation boundaries while making malformed construction difficult through typed APIs.

### Planning and scheduling

Replace the current transition from aggregate value results to storage candidates with direct planning over logical destination roots and content lifetimes. The planner chooses address space, layout, capacity, allocation, and safe physical reuse. Resource access and hazard tracking use internal backing identities, not ABI slots.

Keep host-known shape and resource provenance attached to graph values/destinations through this pipeline. A tuple projection must not depend on recognizing a particular SSA `Tuple` instruction, and moving a descriptor into a destination must not lose the ability to reuse its buffer.

Scheduling orders initializing writes, reads, observable effects, and publication. Storage reuse is a mapping between logical lifetimes and physical storage; it must not merge their semantic identities. Workgroup escape/publication analysis must follow destination writes and reads, including returned views.

### SSA emission

SSA lowering consumes the destination and storage plan. It should not choose fresh result places merely because a call or product arrived in value form. Emit scalar operations, explicit writes, calls with destinations, projections, and control flow directly.

Retain necessary ABI adaptation and physical layout expansion. Delete aggregate bufferization machinery only after its remaining producers and consumers have been migrated; constant addressing, loop reuse, and backend-required materialization are distinct responsibilities that may remain.

## Implementation sequence and deletion gates

| Step | Complete slice | Required replacement or deletion |
| --- | --- | --- |
| 1 | Internal resource IDs from frontend elaboration through both shader backends and host assembly | Remove binding coordinates from middle-end types, resource operands, access maps, and host references |
| 2 | One result/destination schema and its ownership/initialization contract | Remove redundant whole-result versus field-group representations in the migrated slice |
| 3 | TLC functions, calls, products, and branches; all affected TLC transformations updated | Remove their aggregate value-result forms and result-reconstruction adapters |
| 4 | Egglog import, function/region contracts, and structured control flow consume that schema | Remove aggregate return-slot/value bindings and lowering-time destination inference for those operations |
| 5 | SOACs, fusion rewrites, loops, and accumulator/reservation operations | Remove implicit output construction and parallel value/storage representations per migrated operation family |
| 6 | Destination-native storage planning, host provenance, and SSA emission | Delete superseded bufferization/reconstruction and lowering-specific initializer/group tracking |
| 7 | Backend/interface cleanup and coverage | Remove temporary migration APIs; verify the allowlist of ABI-coordinate users |

Steps 3 and 4 need an initial vertical slice designed together: one caller, a tuple-producing helper, a branch, and a nested scalar consumer. Do not finish a TLC redesign in isolation and then discover that egglog cannot preserve its contract. During the spike, measure what the full slice deletes before broadening it to every operation family.

Resource identity is the first independent cutover because it removes ABI coupling from the subsequent ownership and destination work. Preserve source interface behavior while replacing its internal representation.

## Concrete cleanup targets

These are candidates to prove removable, not promised deletions of whole files:

- The descriptor-coordinate pinning responsibility in `tlc/pin_entry_buffers.rs`; replace it with resource/region introduction. Region inference itself still has work to do.
- Binding-pair construction in `egglog/from_tlc.rs` and reconstruction in `egglog/representation.rs`.
- Multiple unresolved alternatives in compiler-owned host `ScalarSource` values and the late binding/name-to-resource lookup paths.
- Per-result storage inference, whole-result splitting/reassembly, and repeated copies in `egglog/to_ssa/body/destinations.rs` and call lowering.
- Recursive aggregate reconstruction in `canonical_value`, `snapshot`, result packing/unpacking, and SOAC lowering, once their semantic responsibilities have moved into the destination graph.
- The current spike's immutable aggregate initializer cache. Shape and resource provenance should arrive from the graph, not be rediscovered from freshly emitted stores.
- Portions of SSA local-storage lowering that only translate logical aggregate results into places. Retain lifetime/reuse, required snapshots, and real layout lowering until their replacements exist.
- Repeated resource remapping when interface coordinates change. Resource renaming during cloning is a different operation and remains explicit.

For each slice, report production additions/deletions separately from tests and generated files, list the old constructors/callers removed, and show the intermediate graph before and after. A positive line count can be justified by a stronger invariant, but it is not evidence of simplification by itself.

## Verification and completion criteria

Use phase-local tests for destination structure, initialization, resource identity, graph edits, and fusion legality. Keep them within the enforced three-second unit limit. Use public integration tests or CLI fixtures for source-to-SSA and backend contracts; run them through the integration runner's five-minute deadlines.

Required cases:

1. A retained tuple-returning helper forwards the caller's whole destination through a branch without an allocation/call/load/reassembly sequence. Establish that the helper survives the earlier phases; an inlined source test does not prove the call contract.
2. Scalar arithmetic and scalar branch merges remain register-based.
3. Nested products containing resource views preserve backing identity, offsets, host shapes, and constants through calls, loops, and stage boundaries.
4. Both branches initialize required fields; missing initialization, wrong destination types, and invalid overlapping writes are rejected.
5. A loop observes old contents correctly when in-place reuse is illegal, and reuses storage when ownership/liveness makes it legal.
6. Map fusion eliminates an intermediate logical destination without allocating its storage; multi-consumer and may-trap cases remain correct.
7. Filter/scan/scatter cover dynamic length versus capacity, publication, bounds, and workgroup barriers.
8. Changing only descriptor assignments leaves normalized middle-end structure and analysis decisions unchanged. Different entries can use the same descriptor coordinates without aliasing; two views of one resource preserve their shared backing.
9. Push constants retain internal resource identity when WGSL realizes them as a buffer. Host wrappers, reflection, and shader bindings agree with the same interface table.
10. External calls, explicit binding annotations, generated resources, texture feedback, and serialization round trips preserve their external contracts.

Completion requires the new constructors to be the only compiler-internal path, an audited allowlist for uses of external binding coordinates, passing workspace/integration/standalone/shader gates, and removal of superseded adapters. Record full-gate rounds under `tmp/` and regenerate `tmp/full-gates.html`, including failed or interrupted rounds. GPU numerical validation remains separately identified rather than being implied by shader validation.

## Source anchors

- [TLC terms and program representation](wyn-core/src/tlc/mod.rs)
- [TLC resource region pinning](wyn-core/src/tlc/pin_entry_buffers.rs)
- [Frontend resource resolution](wyn-core/src/resolve_resources.rs)
- [Resource-bearing types](wyn-core/src/types/mod.rs)
- [Egglog executable graph API](wyn-core/src/egglog/dataflow/ir.rs)
- [Egglog graph schema](wyn-core/src/egglog/memory/schema.egg)
- [Shared flow and initialization facts](wyn-core/src/egglog/flow.egg)
- [TLC import](wyn-core/src/egglog/from_tlc.rs)
- [Runtime representation](wyn-core/src/egglog/representation.rs)
- [Execution and storage planning contracts](wyn-core/src/egglog/execution.rs)
- [Fusion implementation](wyn-core/src/egglog/fusion/parallel.rs)
- [SSA destination lowering](wyn-core/src/egglog/to_ssa/body/destinations.rs)
- [Host capture and publication](wyn-core/src/egglog/to_ssa/entry.rs)
- [Host scalar resource references](wyn-host/src/scalar.rs)
- [Host resource arena identity](wyn-host/src/program.rs)
