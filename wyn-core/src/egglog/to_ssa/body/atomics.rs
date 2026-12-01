use super::{builder_error, error, Body, OptimizeError, Typed};
use crate::egglog::graph::CollectiveInput;
use crate::egglog::payload::Payload;
use crate::op::BinaryOperator;
use crate::ssa::types::{AtomicOp, InstKind, PlaceId};
use crate::types::{self, Type};
use crate::ResourceAccess;
use egglog_engine::Value;

pub(in crate::egglog::to_ssa) enum AtomicUpdate {
    Native(AtomicOp),
    CompareExchange(Value),
}

impl Body<'_, '_, '_> {
    pub(in crate::egglog::to_ssa) fn atomic_policy(
        &self,
        arrays: &[Value],
        policy: Value,
        combine: Option<Value>,
    ) -> Result<Option<AtomicUpdate>, OptimizeError> {
        let [name] = arrays else {
            return Ok(None);
        };
        let execution = self.compiler.execution;
        if !execution.atomic_arrays.contains(name) {
            return Ok(None);
        }
        let ty = if let Some(&place) = self.place_values.get(name) {
            self.builder.place_elem_ty(place)
        } else if let Some(value) = self.values.get(name) {
            &value.ty
        } else {
            return Err(error("atomic array has no emitted binding"));
        };
        if types::array_view_buffer(ty).is_none() {
            return Ok(None);
        }
        let Some(combine) = combine else {
            return Ok(self
                .query()
                .enode("IdenticalWrites", policy)?
                .map(|_| AtomicUpdate::Native(AtomicOp::Exchange)));
        };
        if !self.query().retry_safe(combine)? {
            return Ok(None);
        }
        let Some(opcode) = self.query().native_reducer(combine)? else {
            return Ok(Some(AtomicUpdate::CompareExchange(combine)));
        };
        let op = match opcode {
            Payload::Binary(BinaryOperator::Add) => AtomicOp::Add,
            Payload::Binary(BinaryOperator::BitwiseAnd) => AtomicOp::And,
            Payload::Binary(BinaryOperator::BitwiseOr) => AtomicOp::Or,
            Payload::Binary(BinaryOperator::BitwiseXor) => AtomicOp::Xor,
            _ => return Err(error("unknown native integer reducer")),
        };
        Ok(Some(AtomicUpdate::Native(op)))
    }

    pub(in crate::egglog::to_ssa) fn independent_contributions(
        &self,
        operation: Value,
    ) -> Result<bool, OptimizeError> {
        let query = self.query();
        for clause in 0..query.0.result_count(operation) {
            let kind = query.0.result_kind(operation, clause)?;
            if query.enode("Contributed", kind)?.is_none() {
                return Ok(false);
            }
            for field in 0..query.0.collective_input_count(operation, clause, CollectiveInput::Contribution)
            {
                let name =
                    query.0.collective_input(operation, clause, CollectiveInput::Contribution, field)?;
                let token = query.fields("AccNameRef", name)?[0];
                let (owner, group) = self.query().token_binding(token)?;
                let arrays = query.0.collective_inputs(owner, group, CollectiveInput::Backing);
                let policy = query.0.accumulator_policy(owner, group)?;
                let combine = query.0.combiner_at(owner, group);
                if query.enode("DisjointWrites", policy)?.is_none()
                    && self.atomic_policy(&arrays, policy, combine)?.is_none()
                {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    pub(super) fn atomic(
        &mut self,
        place: PlaceId,
        op: AtomicOp,
        values: Vec<Typed>,
        element: &Type,
    ) -> Result<Typed, OptimizeError> {
        let ty = if op == AtomicOp::CompareExchange {
            types::tuple(vec![element.clone(), types::bool_type()])
        } else {
            element.clone()
        };
        let values = values.into_iter().map(|value| value.value).collect();
        let value = self
            .builder
            .push_inst(InstKind::Atomic { place, op, values }, ty.clone())
            .map_err(builder_error)?;
        Ok(Typed {
            value: value.into(),
            ty,
        })
    }

    pub(in crate::egglog::to_ssa) fn atomic_accumulate(
        &mut self,
        name: Value,
        indices: &[Typed],
        value: Typed,
        update: AtomicUpdate,
    ) -> Result<(), OptimizeError> {
        let array = self.named(name)?;
        let [index] = indices else {
            return Err(error("atomic update requires a scalar cell"));
        };
        self.storage_access(&array.ty, ResourceAccess::ReadWrite);
        let (place, element) = self.index_place(array, index.clone())?;
        let value = self.cast(value, &element)?;
        if let AtomicUpdate::Native(op) = update {
            self.atomic(place, op, vec![value], &element)?;
            return Ok(());
        }
        let AtomicUpdate::CompareExchange(reducer) = update else {
            return Err(error("atomic reducer missing"));
        };
        let previous = self.atomic(place, AtomicOp::Load, vec![], &element)?;
        let pending = self.literal(0, &types::bool_type())?;
        self.while_loop(
            vec![previous, pending.clone()],
            |body, state| body.binary(BinaryOperator::Equal, state[1].clone(), pending),
            |body, state| {
                let combined = body.lambda(reducer, vec![state[0].clone(), value.clone()])?;
                let [next] = combined.as_slice() else {
                    return Err(error("atomic reducer must return one scalar"));
                };
                let next = body.cast(next.clone(), &element)?;
                let observed = body.atomic(
                    place,
                    AtomicOp::CompareExchange,
                    vec![state[0].clone(), next],
                    &element,
                )?;
                body.unpack(observed)
            },
        )?;
        Ok(())
    }
}
