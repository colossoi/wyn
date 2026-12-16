use super::*;

use crate::egglog::region::Event;

/// Emit a selected kernel. The same pass loop handles a terminal kernel and
/// one whose results are consumed by subsequent statements.
pub(super) fn emit(
    lowering: &TraversalLowering,
    region: TermId,
    events: &[Event],
    instruction: &Instruction,
    outputs: &[Target<'_>],
    name: &str,
    owner: &str,
    input_axes: &[(TermId, Vec<ScalarExpr>)],
    stages: &mut Stages,
    env: &mut Scope,
    checks: &mut Vec<(TermId, ScalarExpr)>,
) -> Result<(), OptimizeError> {
    let TraversalLowering { src, params, inputs } = *lowering;
    let schedule = src.schedule(region)?;
    let (execution, tile, results, returned) = match instruction {
        Instruction::Entry => (
            *src.physical.stages.get(&region).ok_or_else(|| invalid("entry stage"))?,
            src.physical.tiles.get(&region),
            None,
            schedule.returned_writer,
        ),
        Instruction::Kernel {
            execution,
            tile,
            results,
            ..
        } => (
            *execution,
            tile.as_ref(),
            Some(results),
            events.first().map(|event| event.id),
        ),
        _ => return Err(invalid("device instruction")),
    };
    let entry = results.is_none();
    let passes = tile.map_or(&[][..], |recipe| recipe.passes.as_slice());
    let host_entry =
        entry && src.physical.host_entries.get(name).is_some_and(|regions| regions.contains(&region));
    let fixed = entry.then(|| src.physical.grids.get(&region).copied()).flatten();
    let mut grid = if let Some([x, y, z, n]) = fixed {
        if n != 1
            && (execution.lanes().is_none()
                || src.physical.tiles.get(&region).is_some_and(|p| !p.partial_per_group))
        {
            return Err(OptimizeError::Unsupported("multiple groups for a serial stage"));
        }
        if n.checked_mul(execution.lanes().unwrap_or(1)).is_none() {
            return Err(invalid("dispatch size"));
        }
        DispatchSize::Fixed {
            x,
            y,
            z,
            explicit: true,
        }
    } else {
        execution.grid(|width| {
            // A live dispatch can check its own range as it computes the grid.
            // Replaced dispatches still need their independent checks.
            if !host_entry
                && matches!(
                    execution,
                    StageExecution::GridStride { .. } | StageExecution::Segmented { .. }
                )
            {
                if let Some(i) = checks.iter().position(|(n, _)| *n == width) {
                    return Ok(checks.remove(i).1);
                }
            }
            if entry {
                extent::count(src, params, inputs, width)
            } else {
                env.count(lowering, width)
            }
        })?
    };
    // Even an empty traversal must publish its independent scalar outputs.
    if matches!(execution, StageExecution::GridStride { .. })
        && entry
        && outputs.iter().any(|t| !types::strip_existentials(&t.ty).is_array())
    {
        if let DispatchSize::Computed { groups, .. } = &mut grid {
            groups[0] = Expr::Max(Box::new(Expr::Integer(1)), Box::new(groups[0].clone()));
        }
    }
    let next = &mut *stages.next;
    let fixed_count = fixed.map(|[_, _, _, n]| Expr::Integer(n.into()));
    let partials = if tile.is_some_and(|recipe| recipe.partial_per_group) {
        let length = match (&grid, &fixed_count) {
            (DispatchSize::Computed { groups, .. }, _) => &groups[0],
            (_, Some(n)) => n,
            _ => return Err(invalid("partial grid")),
        };
        let slot = BindingRef::new(crate::interface::lowering::AUTO_STORAGE_SET, *next);
        *next = next.checked_add(1).ok_or_else(|| invalid("partial binding"))?;
        Some((slot, length))
    } else {
        None
    };
    let dimensions = std::cell::RefCell::new(Vec::new());

    for i in 0..passes.len().max(1) {
        let pass = passes.get(i).map(|&(kernel, _)| kernel);
        let last = i + 1 >= passes.len();
        let shader_name = if !entry {
            format!("{name}_stage_{}", stages.phases.len())
        } else if fixed.is_some() && matches!(pass, Some(TilePass::SeededPrefixes)) {
            format!("{name}_offsets")
        } else if last {
            format!("{name}_compute")
        } else {
            format!("{name}_compute_{i}")
        };
        let mut phase = StageBuilder::new(inputs);
        let bindings = BindingAllocator::new(&shader_name, next, &dimensions, partials);
        let roots = events
            .iter()
            .flat_map(|e| [e.op, e.args])
            .chain(entry.then_some(schedule.result))
            .chain(results.into_iter().filter(|_| events.is_empty()).flatten().copied())
            .collect::<Vec<_>>();
        let mut scalars = phase.bind(lowering, &roots, input_axes, &bindings)?;
        let one_group = matches!(passes.get(i), Some((_, TileGrid::OneGroup)));
        if !one_group {
            scalars.grid = fixed;
        }
        let builder = &mut phase.shader;
        if pass.is_some() {
            for input in inputs {
                if let Some(slot) = input.storage_binding() {
                    phase.accesses.remove(&slot);
                }
            }
        }
        env.bind(
            lowering,
            builder,
            &bindings,
            &mut scalars,
            &roots,
            events,
            &schedule.host,
        )?;
        let mut ports = Vec::new();
        let targets = if let Some(results) = results {
            let Instruction::Kernel { types, .. } = instruction else {
                return Err(invalid("kernel event"));
            };
            let fields = src.result_fields(*types)?;
            if fields.len() != results.len() {
                return Err(invalid("kernel result arity"));
            }
            for (&value, ty) in results.iter().zip(fields) {
                let output = env.allocate(lowering, &bindings, &schedule.host, value, &ty)?;
                let destination = Destination::Buffer(bindings.declare(output.storage.clone()));
                env.install(&schedule.host, output, &ty)?;
                ports.push(Target {
                    ty,
                    destination,
                    output: None,
                });
            }
            &ports[..]
        } else {
            outputs
        };
        let mut published = None;
        let mut direct = vec![None; targets.len()];
        let emit = |scope: &mut ScalarScope, body, e, builder: &mut FuncBuilder| {
            lowering.region_event(body, scope, e, builder, None, None, &bindings, None)
        };
        scalars.emit_event = Some(&emit);
        let host_result = if host_entry {
            let [target] = targets else {
                return Err(invalid("host scalar target"));
            };
            let (value, ty) = host_scalar::lower(src, &schedule.events, schedule.result, params, &inputs)?;
            let binding = target.binding()?;
            published = Some(vec![target.resolve(
                src,
                src.scalar_binding()?,
                builder,
                Shape::fixed(1),
                &bindings,
                crate::host::InitialContents::Uninitialized,
            )?]);
            Some(crate::host::ScalarTask {
                stage: shader_name.clone(),
                destination: binding.into(),
                offset: 0,
                value,
                ty,
                replaces_dispatch: true,
            })
        } else {
            None
        };
        for &event in events.iter().filter(|_| host_result.is_none()) {
            let site = event_number(src.dag, event.id)?;
            if let StageExecution::Segmented { lanes, .. } = execution {
                let Some(&inner) = src.physical.row_folds.get(&(region, site)) else {
                    return Err(invalid("row fold"));
                };
                scalars.segment = Some((inner, lanes));
            }
            if let Some(&plan) = src.physical.memory_loops.get(&(region, site)) {
                let value =
                    memory_loop::emit(lowering, plan, event, &mut scalars, builder, &bindings, None)?;
                scalars.results.insert((site, 0), value);
                continue;
            }
            let op = event.op;
            if !src.physical.writers.contains(&(op, site)) {
                scalars.bind_event(src, event, builder, |scope, b| scope.event(src, event, b))?;
                continue;
            }
            let returned = returned == Some(event.id);
            if tile.and_then(|recipe| recipe.private_initializer) == Some(site) {
                let v = emit_private(src, &mut scalars, builder, op, site, event.types)?;
                scalars.results.insert((site, 0), v);
                continue;
            }
            let scratch;
            let destinations = if returned {
                targets
            } else {
                scratch = src
                    .result_fields(event.types)?
                    .into_iter()
                    .enumerate()
                    .map(|(field, ty)| {
                        let placement = src
                            .physical
                            .intermediate
                            .get(&(region, site, field))
                            .ok_or_else(|| invalid("intermediate placement"))?;
                        let destination = match *placement {
                            IntermediateStorage::Output(i) => {
                                return Ok(Target {
                                    ty,
                                    destination: targets[i].destination,
                                    output: targets[i].output,
                                })
                            }
                            IntermediateStorage::Workgroup { id, elements } => {
                                Destination::Workgroup { id, elements }
                            }
                            IntermediateStorage::Borrow => Destination::Borrow,
                            IntermediateStorage::Scratch => Destination::Scratch,
                            IntermediateStorage::Input(binding) => Destination::Input(binding),
                        };
                        Ok(Target {
                            ty,
                            destination,
                            output: None,
                        })
                    })
                    .collect::<Result<Vec<_>, OptimizeError>>()?;
                &scratch
            };
            let arity = src.vector(event.types)?.len();
            let values = if src.physical.branch_destinations.contains_key(&(op, site)) {
                lowering.choose(event, &mut scalars, builder, destinations, &bindings)?
            } else {
                let views = lowering.emit(
                    crate::egglog::region::Event { op, ..event },
                    &scalars,
                    builder,
                    destinations,
                    &bindings,
                    Some(execution),
                    pass,
                )?;
                if returned {
                    published = Some(views);
                    continue;
                }
                bind_results(&mut scalars, builder, destinations, views, arity)?
            };
            for (field, value) in values.into_iter().enumerate() {
                if returned {
                    direct[field] = scalars.arrays.get(&value).cloned();
                } else if let Some(&IntermediateStorage::Output(i)) =
                    src.physical.intermediate.get(&(region, site, field))
                {
                    direct[i] = scalars.arrays.get(&value).cloned();
                }
                scalars.results.insert((site, field), value);
            }
        }
        let published = if let Some(views) = published {
            views
        } else if targets.is_empty() {
            // The scheduled events have run. Unit has no value to publish.
            Vec::new()
        } else {
            let result_term = match results {
                Some(values) => values[0],
                None => schedule.result,
            };
            let result = scalars.value(src, result_term, builder)?;
            lowering.publish_value(
                &scalars,
                result_term,
                builder,
                result,
                targets,
                &bindings,
                None,
                &direct,
                None,
            )?
        };
        let mut counts: LookupMap<ValueRef, ScalarExpr> = LookupMap::default();
        if published.len() != targets.len() {
            return Err(invalid("result extents"));
        }
        let mut outputs = Vec::new();
        if last && entry {
            for (slot, (target, view)) in targets.iter().zip(&published).enumerate() {
                let operand = src.physical.field(schedule.result, slot, targets.len())?;
                outputs.push(entry_output(
                    src,
                    params,
                    inputs,
                    operand,
                    target,
                    Some(view),
                    |v| {
                        if let Some(count) = counts.get(&v) {
                            return Ok(count.clone());
                        }
                        let count = bindings.publish_count(builder, v)?;
                        counts.insert(v, count.clone());
                        Ok(count)
                    },
                )?);
            }
        }
        let (storage_bindings, mut tasks) = bindings.finish();
        tasks.extend(host_result);
        let dispatch = if one_group { StageExecution::groups_x(1) } else { grid.clone() };
        let mut stage = execution.stage(&shader_name, owner, dispatch);
        if i == 0 && entry {
            stage.checks.extend(checks.drain(..).map(|(_, check)| check));
        }
        stages.phases.push(phase.finish(
            stage,
            stages.ids.next_id(),
            outputs,
            (storage_bindings, tasks),
        )?);
    }
    Ok(())
}
