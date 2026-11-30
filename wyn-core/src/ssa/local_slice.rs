//! Assign constant offsets inside a local storage web.
use super::{update, Analysis};
use crate::builtins::catalog;
use crate::op::OpTag;
use crate::ssa::types::{ConstantValue, FuncBody, InstKind, ValueId, ValueRef};
use crate::types::{self, Type, TypeExt, TypeName};
use crate::{LookupMap, LookupSet};

pub(super) fn source(data: &InstKind) -> Option<(ValueRef, i32)> {
    let InstKind::Op {
        tag: OpTag::Intrinsic { id, .. },
        operands,
    } = data
    else {
        return None;
    };
    let [base, ValueRef::Const(ConstantValue::I32(start)), _] = operands.as_slice() else {
        return None;
    };
    (*id == catalog().known().slice).then_some((*base, *start))
}

pub(super) fn layout_source(data: &InstKind) -> Option<(ValueRef, i32)> {
    match data {
        InstKind::Op {
            tag: OpTag::Materialize,
            operands,
        } => Some((operands[0], 0)),
        _ => update(data).map(|values| (values[0], 0)),
    }
}

pub(super) struct Layout {
    pub(super) ty: Type,
    pub(super) offsets: LookupMap<ValueId, i32>,
}

/// An edge forwards the same elements, possibly at a constant offset.
/// A join must agree on the offset of its result along every incoming edge.
pub(super) fn plan(body: &FuncBody, analysis: &Analysis) -> LookupMap<ValueId, Layout> {
    let slice_values: LookupSet<_> = body
        .inner
        .insts
        .values()
        .filter_map(|node| {
            source(&node.data)?;
            node.result.filter(|value| analysis.roots.contains_key(value))
        })
        .collect();
    if slice_values.is_empty() {
        return LookupMap::default();
    }

    let mut edges = LookupMap::<ValueId, Vec<(ValueId, i64)>>::default();
    let mut link = |a: ValueId, b: ValueRef, delta: i32| {
        let Some(b) = b.as_ssa() else {
            return;
        };
        if analysis.roots.contains_key(&a) && analysis.roots.contains_key(&b) {
            let delta = i64::from(delta);
            edges.entry(b).or_default().push((a, delta));
            edges.entry(a).or_default().push((b, -delta));
        }
    };
    let mut allocations = LookupSet::default();
    let mut written = LookupSet::default();
    let mut unsupported = LookupSet::default();
    for node in body.inner.insts.values() {
        if let (Some(value), Some((base, offset))) = (
            node.result,
            source(&node.data).or_else(|| layout_source(&node.data)),
        ) {
            link(value, base, offset);
        }
        if let InstKind::Alloca { result } = node.data {
            allocations.insert(result);
        }
        if !matches!(node.data, InstKind::Load { .. }) {
            written.extend(node.data.place_uses());
        }
        if let InstKind::Op { tag, operands } = &node.data {
            let index = match tag {
                OpTag::Index | OpTag::DynamicExtract => operands.get(1),
                _ => update(&node.data).and_then(|args| args.get(1)),
            };
            let has_scalar_index = index.is_some_and(|index| {
                matches!(
                    body.value_ref_type(*index),
                    Type::Constructed(TypeName::Int(32) | TypeName::UInt(32), _)
                )
            });
            if matches!(tag, OpTag::Tuple) || (index.is_some() && !has_scalar_index) {
                unsupported.extend(operands.iter().filter_map(|arg| arg.as_ssa()));
            }
        }
    }
    for block in body.inner.blocks.values() {
        for (target, args) in block.term.edges() {
            for (&parameter, &argument) in body.inner.blocks[target].params.iter().zip(args) {
                link(parameter, argument, 0);
            }
        }
    }

    let mut visited = LookupSet::default();
    let mut layouts = LookupMap::default();
    for root in slice_values.iter().copied() {
        if visited.contains(&root) {
            continue;
        }
        let Some(layout) = resolve(body, root, &edges) else {
            continue;
        };
        visited.extend(layout.offsets.keys().copied());
        let roots: LookupSet<_> = layout.offsets.keys().map(|v| analysis.roots[v]).collect();
        let origins = roots.iter().flat_map(|root| analysis.origins.get(root).into_iter().flatten());
        // Unwritten scratch can start in the shared backing without a transfer.
        if layout.offsets.keys().any(|v| unsupported.contains(v))
            || !origins.filter(|v| !slice_values.contains(v)).all(|value| {
                let Some(inst) = body.inner.inst_of_value(*value) else {
                    return false;
                };
                matches!(body.inner.insts[inst].data, InstKind::Load { place }
                    if allocations.contains(&place) && !written.contains(&place))
            })
        {
            continue;
        }
        layouts.insert(root, layout);
    }
    layouts
}

fn resolve(
    body: &FuncBody,
    root: ValueId,
    edges: &LookupMap<ValueId, Vec<(ValueId, i64)>>,
) -> Option<Layout> {
    let element = body.get_value_type(root).elem_type()?;
    let mut pending = vec![(root, 0i64)];
    let mut offsets = LookupMap::default();
    let mut start = 0;
    let mut end = 0;
    while let Some((value, offset)) = pending.pop() {
        if let Some(previous) = offsets.insert(value, offset) {
            if offset != previous {
                return None;
            }
            continue;
        }
        let ty = body.get_value_type(value);
        let Some(Type::Constructed(TypeName::Size(size), _)) = ty.array_size() else {
            return None;
        };
        if ty.array_rank() != Some(1) || ty.elem_type() != Some(element) {
            return None;
        }
        start = start.min(offset);
        end = end.max(offset.checked_add(i64::try_from(*size).ok()?)?);
        for &(other, delta) in edges.get(&value).into_iter().flatten() {
            pending.push((other, offset.checked_add(delta)?));
        }
    }
    let size = i32::try_from(end.checked_sub(start)?).ok()? as usize;
    let offsets = offsets.into_iter().map(|(value, offset)| (value, (offset - start) as i32)).collect();
    Some(Layout {
        ty: types::sized_array(size, element.clone()),
        offsets,
    })
}
