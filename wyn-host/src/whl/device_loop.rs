use super::{resource, string};
use crate::program::walk_operations;
use crate::{
    Allocation, Binding, BufferSource, DispatchLoop, DispatchLoopControl, Entry, Expr, HostError,
    Operation, Program, ResourceId, ScalarExpr, ScalarType,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

pub(super) type DeviceLoops = BTreeMap<usize, DeviceLoop>;

struct Carry {
    current: ResourceId,
    next: ResourceId,
    allocation: ResourceId,
    words: u32,
}

pub(super) struct DeviceLoop {
    region: usize,
    maximum: u32,
    predicate: ResourceId,
    carries: Vec<Carry>,
    grids: BTreeSet<[u32; 3]>,
    masks_indirect: bool,
}

fn fixed_sizes(definitions: BTreeMap<ResourceId, Vec<Expr>>) -> BTreeMap<ResourceId, i64> {
    let mut sizes = BTreeMap::new();
    let evaluate = |expr: &Expr, sizes: &BTreeMap<ResourceId, i64>| {
        expr.constant_with_buffers(|id| sizes.get(&id).copied()).ok().flatten()
    };
    // Seed recursive size definitions from the first known source. Then drop
    // candidates without proof from every assignment, including the backedge.
    loop {
        let before = sizes.len();
        for (resource, expressions) in &definitions {
            if !sizes.contains_key(resource) {
                if let Some(bytes) = expressions.iter().find_map(|expr| evaluate(expr, &sizes)) {
                    sizes.insert(*resource, bytes);
                }
            }
        }
        if sizes.len() == before {
            break;
        }
    }
    loop {
        let previous = sizes.clone();
        sizes
            .retain(|id, size| definitions[id].iter().all(|expr| evaluate(expr, &previous) == Some(*size)));
        if sizes.len() == previous.len() {
            return sizes;
        }
    }
}

fn dimensions(groups: &[Expr; 3]) -> Result<Option<[u32; 3]>, HostError> {
    let mut sizes = [0; 3];
    for (group, size) in groups.iter().zip(&mut sizes) {
        let Some(value @ 1..=65_535) = group.constant()? else {
            return Ok(None);
        };
        *size = value as u32;
    }
    Ok(Some(sizes))
}

impl Program {
    pub(super) fn device_loops(&self, entry: &Entry) -> Result<DeviceLoops, HostError> {
        let loops = walk_operations(&entry.operations)
            .filter(|op| matches!(op, Operation::Loop { .. }))
            .collect::<Vec<_>>();
        if !loops.iter().any(|op| {
            matches!(op, Operation::Loop { region, .. } if
                matches!(self.interface.dispatch_loops[*region].control,
                    DispatchLoopControl::While { maximum: Some(1..=16), .. }))
        }) {
            return Ok(BTreeMap::new());
        }
        let mut definitions = BTreeMap::<_, Vec<_>>::new();
        let mut add_sources = |target, pipeline, sources: &[&BufferSource]| -> Result<(), HostError> {
            for source in sources {
                for binding in source.bindings() {
                    definitions
                        .entry(target)
                        .or_default()
                        .push(Expr::BufferSize(self.scalar_resource(pipeline, binding)?));
                }
            }
            Ok(())
        };
        for op in walk_operations(&entry.operations) {
            match op {
                Operation::Loop { pipeline, region, .. } => {
                    for carry in &self.interface.dispatch_loops[*region].carried {
                        add_sources(
                            self.scalar_resource(*pipeline, &carry.binding)?,
                            *pipeline,
                            &[&carry.initial, &carry.next],
                        )?;
                    }
                }
                Operation::JoinBuffer {
                    pipeline,
                    target,
                    source,
                } => add_sources(*target, *pipeline, &[source])?,
                _ => {}
            }
        }
        for allocation in entry.allocations() {
            if let Allocation::Buffer { resource, bytes, .. } = allocation {
                definitions.entry(*resource).or_default().push(bytes.clone());
            }
        }
        definitions.retain(|id, _| !entry.inputs.contains(id));
        let sizes = fixed_sizes(definitions);
        let mut plans = BTreeMap::new();
        for op in loops.into_iter().rev() {
            let Operation::Loop {
                pipeline,
                region,
                test,
                body,
            } = op
            else {
                continue;
            };
            if test.is_empty() {
                if let Some(plan) =
                    self.plan_device_loop(entry, *pipeline, *region, body, &sizes, &plans)?
                {
                    plans.insert(*region, plan);
                }
            }
        }
        Ok(plans)
    }

    fn plan_device_loop(
        &self,
        entry: &Entry,
        pipeline: usize,
        region: usize,
        body: &[Operation],
        sizes: &BTreeMap<ResourceId, i64>,
        plans: &DeviceLoops,
    ) -> Result<Option<DeviceLoop>, HostError> {
        let repeated = &self.interface.dispatch_loops[region];
        let DispatchLoopControl::While {
            initial_condition,
            condition:
                ScalarExpr::Read {
                    source,
                    offset: 0,
                    ty: ScalarType::Bool,
                },
            maximum: Some(maximum @ 1..=16),
        } = &repeated.control
        else {
            return Ok(None);
        };
        let predicate = self.scalar_resource(pipeline, source)?;
        let mut plan = DeviceLoop {
            region,
            maximum: *maximum,
            predicate,
            carries: Vec::new(),
            grids: BTreeSet::new(),
            masks_indirect: false,
        };
        let mut local = BTreeMap::new();
        if !self.plan_device_body(entry, body, sizes, plans, &mut local, &mut plan)? {
            return Ok(None);
        }
        let mut distinct = BTreeSet::new();
        for carry in &repeated.carried {
            let (BufferSource::Binding(initial), BufferSource::Binding(next)) =
                (&carry.initial, &carry.next)
            else {
                return Ok(None);
            };
            let current = self.scalar_resource(pipeline, &carry.binding)?;
            let initial = self.scalar_resource(pipeline, initial)?;
            let next = self.scalar_resource(pipeline, next)?;
            let Some(&allocation) = local.get(&next) else {
                return Ok(None);
            };
            let Some(&bytes) = sizes.get(&next) else {
                return Ok(None);
            };
            // A guaranteed first round publishes its new backing without copying
            // the input. Every subsequent round starts with the backedge size.
            if local.contains_key(&current)
                || !distinct.insert(allocation)
                || (*initial_condition != Some(true) && sizes.get(&initial) != Some(&bytes))
                || bytes <= 0
                || bytes % 4 != 0
                || (current == predicate && bytes != 4)
            {
                return Ok(None);
            }
            let Ok(words) = u32::try_from(bytes / 4) else {
                return Ok(None);
            };
            plan.carries.push(Carry {
                current,
                next,
                allocation,
                words,
            });
        }
        let max_bindings = repeated
            .body
            .iter()
            .map(|stage| {
                self.parameter_indices(pipeline, Some(*stage))
                    .into_iter()
                    .filter(|&index| {
                        matches!(self.bindings(pipeline)[index], Binding::StorageBuffer { .. })
                    })
                    .count()
            })
            .max()
            .unwrap_or(0);
        if !plan.carries.iter().any(|carry| carry.current == predicate)
            || plan.carries.len() * 2 > max_bindings
        {
            return Ok(None);
        }
        Ok(Some(plan))
    }

    fn plan_device_body(
        &self,
        entry: &Entry,
        body: &[Operation],
        sizes: &BTreeMap<ResourceId, i64>,
        plans: &DeviceLoops,
        local: &mut BTreeMap<ResourceId, ResourceId>,
        plan: &mut DeviceLoop,
    ) -> Result<bool, HostError> {
        for op in body {
            match op {
                Operation::Allocate(Allocation::Buffer { resource, .. })
                    if sizes.get(resource).is_some_and(|size| *size >= 0) =>
                {
                    local.insert(*resource, *resource);
                }
                Operation::Dispatch { groups, .. } => {
                    let Some(groups) = dimensions(groups)? else {
                        return Ok(false);
                    };
                    plan.grids.insert(groups);
                }
                Operation::DispatchIndirect {
                    arguments, offset: 0, ..
                } if sizes.get(arguments).is_some_and(|size| *size >= 12) => {
                    plan.masks_indirect = true;
                }
                Operation::Loop {
                    pipeline,
                    region,
                    test,
                    body,
                } => {
                    let repeated = &self.interface.dispatch_loops[*region];
                    if let Some(nested) = plans.get(region) {
                        for carry in &nested.carries {
                            if !local.contains_key(&carry.current) {
                                return Ok(false);
                            }
                            local.insert(carry.current, carry.allocation);
                        }
                    } else if let DispatchLoopControl::Counted {
                        count: ScalarExpr::I32(1..),
                        index,
                    } = &repeated.control
                    {
                        let index = self.scalar_resource(*pipeline, index)?;
                        if !test.is_empty() || !self.private_loop_index(entry, repeated, index)? {
                            return Ok(false);
                        }
                        for carry in &repeated.carried {
                            let current = self.scalar_resource(*pipeline, &carry.binding)?;
                            if !matches!(carry.initial, BufferSource::Binding(_))
                                || !matches!(carry.next, BufferSource::Binding(_))
                                || local.remove(&current).is_none()
                            {
                                return Ok(false);
                            }
                        }
                        // The counted loop can rebind its carry slots. Its
                        // children can only rebind allocations in its body.
                        if !self.plan_device_body(entry, body, sizes, plans, &mut BTreeMap::new(), plan)? {
                            return Ok(false);
                        }
                    } else {
                        return Ok(false);
                    }
                }
                // A suppressed dispatch may not suppress a host-visible effect.
                _ => return Ok(false),
            }
        }
        Ok(true)
    }

    fn private_loop_index(
        &self,
        entry: &Entry,
        repeated: &DispatchLoop,
        index: ResourceId,
    ) -> Result<bool, HostError> {
        if entry.inputs.contains(&index)
            || entry.results.contains(&index)
            || !entry.allocations().any(|allocation| allocation.resource() == index)
        {
            return Ok(false);
        }
        for op in walk_operations(&entry.operations) {
            if let Operation::Dispatch { pipeline, stage, .. }
            | Operation::DispatchIndirect { pipeline, stage, .. } = op
            {
                if *pipeline == repeated.pipeline && repeated.body.contains(stage) {
                    continue;
                }
            }
            if self.directly_uses_resource(op, index)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub(super) fn write_device_loop(
        &self,
        out: &mut String,
        entry: &Entry,
        pipeline: usize,
        body: &[Operation],
        loops: &DeviceLoops,
        plan: &DeviceLoop,
        parent: Option<&DeviceLoop>,
    ) -> Result<(), HostError> {
        let region = plan.region;
        let repeated = &self.interface.dispatch_loops[region];
        self.write_buffer_bindings(
            out,
            entry,
            pipeline,
            repeated.carried.iter().map(|c| (&c.binding, &c.initial)),
        )?;
        writeln!(out, "    (dotimes (device-loop-iteration (i32 {}))", plan.maximum)?;
        writeln!(
            out,
            "      (let ((loop-grid-{region} (gpu-alloc (i64 {}))))",
            plan.copy_offset() + 12
        )?;
        let condition = resource(plan.predicate);
        let (seed, inputs) = match parent {
            Some(parent) => (
                "nested",
                format!("{condition} loop-grid-{region} loop-grid-{}", parent.region),
            ),
            None => ("seed", format!("{condition} loop-grid-{region}")),
        };
        writeln!(
            out,
            "      (gpu-dispatch 'device-loop-{region}-{seed} :groups (list 1 1 1) :args (list {inputs}))"
        )?;
        self.write_operations(out, entry, body, loops, Some(plan))?;
        let copies = plan
            .carries
            .iter()
            .flat_map(|carry| [resource(carry.current), resource(carry.next)])
            .collect::<Vec<_>>()
            .join(" ");
        writeln!(out, "      (gpu-dispatch 'device-loop-{region}-keep :indirect (list loop-grid-{region} (i64 {})) :args (list {copies}))", plan.copy_offset())?;
        self.write_buffer_bindings(
            out,
            entry,
            pipeline,
            repeated.carried.iter().map(|c| (&c.binding, &c.next)),
        )?;
        writeln!(out, "      (gpu-free loop-grid-{region})))")?;
        Ok(())
    }
}

impl DeviceLoop {
    fn copy_offset(&self) -> usize {
        4 + self.grids.len() * 12
    }

    pub(super) fn direct(&self, groups: &[Expr; 3]) -> Result<String, HostError> {
        let Some(slot) = dimensions(groups)?
            .and_then(|dimensions| self.grids.iter().position(|size| *size == dimensions))
        else {
            return Err(HostError::Invalid("missing device loop dispatch grid".into()));
        };
        Ok(format!(
            ":indirect (list loop-grid-{} (i64 {}))",
            self.region,
            4 + slot * 12
        ))
    }

    pub(super) fn write_indirect(
        &self,
        out: &mut String,
        arguments: ResourceId,
        pipeline: usize,
        stage: usize,
        bindings: &str,
    ) -> Result<(), HostError> {
        let region = self.region;
        let arguments = resource(arguments);
        writeln!(out, "      (let ((loop-arguments (gpu-alloc (i64 12))))")?;
        writeln!(out, "        (gpu-dispatch 'device-loop-{region}-mask :groups (list 1 1 1) :args (list {arguments} loop-arguments loop-grid-{region}))")?;
        writeln!(out, "        (gpu-dispatch 'kernel-{pipeline}-{stage} :indirect (list loop-arguments (i64 0)) :args (list {bindings}))")?;
        writeln!(out, "        (gpu-free loop-arguments))")?;
        Ok(())
    }

    pub(super) fn write_kernels(&self, out: &mut String) -> Result<(), HostError> {
        let region = self.region;
        let groups = self.carries.iter().map(|carry| carry.words.div_ceil(128)).max().unwrap_or(1).min(256);
        let mut source = String::from(
            "
@group(0) @binding(0) var<storage, read> incoming: array<u32>;
@group(0) @binding(1) var<storage, read_write> outgoing: array<u32>;
@group(0) @binding(2) var<storage, read> parent: array<u32>;
fn grids(enabled: bool, keep: bool) {
  outgoing[0] = select(0u, 1u, enabled);
",
        );
        for (i, [x, y, z]) in self.grids.iter().enumerate() {
            let slot = 1 + i * 3;
            writeln!(
                source,
                "  outgoing[{slot}] = select(0u, {x}u, enabled); outgoing[{}] = {y}u; outgoing[{}] = {z}u;",
                slot + 1,
                slot + 2
            )?;
        }
        let slot = self.copy_offset() / 4;
        writeln!(
            source,
            "  outgoing[{slot}] = select(0u, {groups}u, keep); outgoing[{}] = 1u; outgoing[{}] = 1u;\n}}",
            slot + 1,
            slot + 2
        )?;
        source.push_str(
            "
@compute @workgroup_size(1) fn seed() {
  let enabled = incoming[0] != 0u;
  grids(enabled, !enabled);
}
@compute @workgroup_size(1) fn nested() {
  let enter = parent[0] != 0u;
  let enabled = enter && incoming[0] != 0u;
  grids(enabled, enter && !enabled);
}
",
        );
        if self.masks_indirect {
            source.push_str(
                "
@compute @workgroup_size(1) fn mask() {
  if (parent[0] != 0u) {
    outgoing[0] = incoming[0]; outgoing[1] = incoming[1]; outgoing[2] = incoming[2];
  }
}
",
            );
        }
        for i in 0..self.carries.len() {
            writeln!(
                source,
                "@group(0) @binding({}) var<storage, read> old_{i}: array<u32>;",
                3 + i * 2
            )?;
            writeln!(
                source,
                "@group(0) @binding({}) var<storage, read_write> next_{i}: array<u32>;",
                4 + i * 2
            )?;
        }
        writeln!(
            source,
            "@compute @workgroup_size(128) fn keep(@builtin(global_invocation_id) id: vec3<u32>) {{"
        )?;
        for (i, carry) in self.carries.iter().enumerate() {
            writeln!(
                source,
                "  for (var word = id.x; word < {}u; word += {}u) {{ next_{i}[word] = old_{i}[word]; }}",
                carry.words,
                groups * 128
            )?;
        }
        writeln!(source, "}}")?;
        writeln!(
            out,
            "(define-gpu-module 'device-loop-{region} :format :wgsl :source {})",
            string(&source)
        )?;
        for (entry, count) in [("seed", 2), ("nested", 3), ("mask", 3)] {
            if entry != "mask" || self.masks_indirect {
                kernel(out, region, entry, 1, (0..count).map(|i| (i, i == 1)))?;
            }
        }
        kernel(
            out,
            region,
            "keep",
            128,
            (3..3 + self.carries.len() * 2).map(|i| (i, i % 2 == 0)),
        )
    }
}

fn kernel(
    out: &mut String,
    region: usize,
    name: &str,
    width: u32,
    bindings: impl Iterator<Item = (usize, bool)> + Clone,
) -> Result<(), HostError> {
    writeln!(out, "(define-gpu-kernel 'device-loop-{region}-{name} :module 'device-loop-{region} :entry \"{name}\"\n  :workgroup-size '({width} 1 1) :parameters '(")?;
    for (slot, write) in bindings.clone() {
        let access = if write { "read-write" } else { "read" };
        writeln!(out, "    (arg-{slot} :buffer :{access})")?;
    }
    writeln!(out, "  ) :abi '(")?;
    for (slot, _) in bindings {
        writeln!(out, "    (arg-{slot} :storage 0 {slot})")?;
    }
    writeln!(out, "  ))")?;
    Ok(())
}
