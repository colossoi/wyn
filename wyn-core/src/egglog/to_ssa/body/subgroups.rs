//! Native subgroup arithmetic joined through workgroup memory. Logical lane order
//! follows active subgroup ranks, never an assumed mapping from local invocation IDs.
use super::{error, Body, OptimizeError, Typed};
use crate::builtins::{catalog, BuiltinId};
use crate::op::{BinaryOperator, OpTag};
use crate::types::{Type, TypeName};

// Inclusive prefixes, exclusive prefixes, and totals in component order.
type ScanResults = (Vec<Typed>, Vec<Typed>, Vec<Typed>);

#[derive(Clone)]
pub(in crate::egglog::to_ssa) struct Subgroup {
    pub lane: Typed,
    group: Typed,
    rank: Typed,
    groups: Typed,
}

impl Body<'_, '_, '_> {
    fn subgroup_intrinsic(&mut self, id: BuiltinId, args: Vec<Typed>) -> Result<Typed, OptimizeError> {
        let ty = args.first().map_or_else(|| Self::number(0).ty, |value| value.ty.clone());
        self.op(OpTag::Intrinsic { id, overload_idx: 0 }, args, ty)
    }

    pub fn prepare_subgroups(&mut self, width: u32) -> Result<(), OptimizeError> {
        let known = catalog().known();
        let group = self.subgroup_intrinsic(known.subgroup_id, vec![])?;
        let groups = self.subgroup_intrinsic(known.num_subgroups, vec![])?;
        let rank = self.subgroup_intrinsic(known.subgroup_exclusive_add, vec![Self::number(1)])?;
        let count = self.subgroup_intrinsic(known.subgroup_add, vec![Self::number(1)])?;
        let counts = self.workgroup_array(width, &Self::number(0).ty)?;
        let leader = self.binary(BinaryOperator::Equal, rank.clone(), Self::number(0))?;
        self.when(leader, |body| body.store(counts.clone(), group.clone(), count))?;
        self.workgroup_barrier()?;
        let base = self.counted(
            Self::number(0),
            group.clone(),
            Self::number(1),
            vec![Self::number(0)],
            |body, i, state| {
                let count = body.index(counts.clone(), i)?;
                Ok(vec![body.binary(BinaryOperator::Add, state[0].clone(), count)?])
            },
        )?;
        let lane = self.binary(BinaryOperator::Add, base[0].clone(), rank.clone())?;
        self.subgroup = Some(Subgroup {
            lane,
            group,
            rank,
            groups,
        });
        Ok(())
    }

    pub fn subgroup_scan(
        &mut self,
        values: Vec<Typed>,
        width: u32,
        aliases: Option<&[usize]>,
    ) -> Result<ScanResults, OptimizeError> {
        let shapes = values.iter().map(|value| value.ty.clone()).collect::<Vec<_>>();
        let mut leaves = Vec::new();
        for value in values {
            self.subgroup_leaves(value, &mut leaves)?;
        }
        if let Some(aliases) = aliases {
            if aliases.len() != leaves.len() {
                return Err(error("subgroup component alias arity"));
            }
            let mut unique = Vec::new();
            for (value, &index) in leaves.into_iter().zip(aliases) {
                if index == unique.len() {
                    unique.push(value);
                } else if index > unique.len() {
                    return Err(error("subgroup component alias is not defined"));
                }
            }
            leaves = unique;
        }
        let (inclusive, exclusive, totals) = self.subgroup_scan_leaves(leaves, width)?;
        let mut results = Vec::new();
        for values in [inclusive, exclusive, totals] {
            let values = if let Some(aliases) = aliases {
                aliases.iter().map(|&index| values[index].clone()).collect()
            } else {
                values
            };
            let mut values = values.into_iter();
            results.push(
                shapes
                    .iter()
                    .map(|ty| self.subgroup_product(ty, &mut values))
                    .collect::<Result<Vec<_>, _>>()?,
            );
        }
        let [inclusive, exclusive, totals]: [Vec<Typed>; 3] =
            results.try_into().map_err(|_| error("subgroup scan result arity"))?;
        Ok((inclusive, exclusive, totals))
    }

    fn subgroup_leaves(&mut self, value: Typed, leaves: &mut Vec<Typed>) -> Result<(), OptimizeError> {
        if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = &value.ty {
            for index in 0..fields.len() {
                let field = self.field(value.clone(), index)?;
                self.subgroup_leaves(field, leaves)?;
            }
        } else {
            leaves.push(value);
        }
        Ok(())
    }

    fn subgroup_product(
        &mut self,
        ty: &Type,
        leaves: &mut impl Iterator<Item = Typed>,
    ) -> Result<Typed, OptimizeError> {
        if let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) = ty {
            let values = fields
                .iter()
                .map(|field| self.subgroup_product(field, leaves))
                .collect::<Result<Vec<_>, _>>()?;
            return self.op(OpTag::Tuple, values, ty.clone());
        }
        let Some(value) = leaves.next() else {
            return Err(error("missing subgroup component"));
        };
        Ok(value)
    }

    fn subgroup_scan_leaves(
        &mut self,
        values: Vec<Typed>,
        width: u32,
    ) -> Result<ScanResults, OptimizeError> {
        let Some(subgroup) = self.subgroup.clone() else {
            return Err(error("subgroup scan has no lane assignment"));
        };
        let known = catalog().known();
        let mut inclusive = Vec::new();
        let mut exclusive = Vec::new();
        let mut buffers = Vec::new();
        for value in values {
            let total = self.subgroup_intrinsic(known.subgroup_add, vec![value.clone()])?;
            inclusive.push(self.subgroup_intrinsic(known.subgroup_inclusive_add, vec![value.clone()])?);
            exclusive.push(self.subgroup_intrinsic(known.subgroup_exclusive_add, vec![value.clone()])?);
            let buffer = self.workgroup_array(width, &value.ty)?;
            let leader = self.binary(BinaryOperator::Equal, subgroup.rank.clone(), Self::number(0))?;
            self.when(leader, |body| {
                body.store(buffer.clone(), subgroup.group.clone(), total)
            })?;
            buffers.push(buffer);
        }
        self.workgroup_barrier()?;
        let mut initial = Vec::new();
        for value in &inclusive {
            let zero = self.literal(0, &value.ty)?;
            initial.extend([zero.clone(), zero]);
        }
        let sums = self.counted(
            Self::number(0),
            subgroup.groups.clone(),
            Self::number(1),
            initial,
            |body, group, state| {
                let before = body.binary(BinaryOperator::Less, group.clone(), subgroup.group.clone())?;
                let mut next = Vec::new();
                for (i, buffer) in buffers.iter().enumerate() {
                    let value = body.index(buffer.clone(), group.clone())?;
                    let total = body.binary(BinaryOperator::Add, state[2 * i].clone(), value.clone())?;
                    let offset = body.binary(BinaryOperator::Add, state[2 * i + 1].clone(), value)?;
                    next.extend([
                        total,
                        body.select(before.clone(), offset, state[2 * i + 1].clone())?,
                    ]);
                }
                Ok(next)
            },
        )?;
        let mut totals = Vec::new();
        for i in 0..buffers.len() {
            inclusive[i] =
                self.binary(BinaryOperator::Add, sums[2 * i + 1].clone(), inclusive[i].clone())?;
            exclusive[i] =
                self.binary(BinaryOperator::Add, sums[2 * i + 1].clone(), exclusive[i].clone())?;
            totals.push(sums[2 * i].clone());
        }
        self.workgroup_barrier()?;
        Ok((inclusive, exclusive, totals))
    }
}
