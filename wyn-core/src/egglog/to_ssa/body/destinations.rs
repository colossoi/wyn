//! Select result storage before emitting its producers.
use super::{builder_error, error, Body, OptimizeError, PlaceId, Value};
use crate::egglog::to_ssa::runtime_binding;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{Type, TypeExt, TypeName};

impl Body<'_, '_, '_> {
    pub(super) fn bind_place(&mut self, name: Value, place: PlaceId) -> Result<(), OptimizeError> {
        let target = self.destinations.get(&name).copied().unwrap_or(place);
        if target != place {
            let value = self.load_place(place)?;
            self.store_place(target, value)?;
        }
        self.values.insert(name, super::Binding::Place(target));
        Ok(())
    }

    pub(super) fn aggregate_place(&mut self, name: Value, ty: Type) -> Result<PlaceId, OptimizeError> {
        if let Some(target) = self.destinations.get(&name) {
            return Ok(*target);
        }
        self.local_place(ty)
    }

    pub(super) fn project_place(&mut self, place: PlaceId, index: usize) -> Result<PlaceId, OptimizeError> {
        let ty = self.builder.place_elem_ty(place);
        let ty = match ty {
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => {
                fields.get(index).cloned()
            }
            _ => ty.elem_type().cloned(),
        }
        .ok_or_else(|| error("place projection has no element"))?;
        let result = self.builder.new_place(ty);
        self.builder
            .push_void_inst(InstKind::PlaceIndex {
                place,
                index: ValueRef::Const(ConstantValue::U32(index as u32)),
                result,
            })
            .map_err(builder_error)?;
        Ok(result)
    }

    pub(super) fn result_places(
        &mut self,
        place: PlaceId,
        count: usize,
    ) -> Result<Vec<PlaceId>, OptimizeError> {
        if count == 1 {
            return Ok(vec![place]);
        }
        let fields = self.tuple_places(place)?;
        if fields.len() != count {
            return Err(error("destination result arity mismatch"));
        }
        Ok(fields)
    }

    pub(super) fn tuple_places(&mut self, place: PlaceId) -> Result<Vec<PlaceId>, OptimizeError> {
        let Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) =
            self.builder.place_elem_ty(place)
        else {
            return Err(error("multiple results require a tuple destination"));
        };
        (0..fields.len()).map(|index| self.project_place(place, index)).collect()
    }

    pub(in crate::egglog::to_ssa) fn function_block(&mut self, region: Value) -> Result<(), OptimizeError> {
        let names = self.runtime_results(region)?;
        let places = if let Some(place) = self.builder.destination() {
            self.result_places(place, names.len())?
        } else {
            vec![]
        };
        self.block_into(region, &places)
    }

    fn runtime_results(&self, region: Value) -> Result<Vec<Value>, OptimizeError> {
        self.query()
            .0
            .yield_values(region)
            .into_iter()
            .filter_map(|operand| self.query().value_name(operand).transpose())
            .collect()
    }

    pub(super) fn block_into(&mut self, region: Value, places: &[PlaceId]) -> Result<(), OptimizeError> {
        let names = self.runtime_results(region)?;
        if names.len() != places.len() {
            return Err(error("region destination arity mismatch"));
        }
        let statements = self.query().operations(region)?;
        let mut produced = crate::LookupSet::default();
        for &statement in &statements {
            for binding in self.query().0.outputs(statement) {
                if let Some((name, _)) = runtime_binding(self.query(), binding)? {
                    produced.insert(name);
                }
            }
        }
        let checkpoint = self.destinations.checkpoint();
        for (&name, &place) in names.iter().zip(places) {
            // Captured values are copied, never rebound to an uninitialized destination.
            if produced.contains(&name) && !self.destinations.contains_key(&name) {
                self.destinations.insert(name, place);
            }
        }
        self.statements(&statements)?;
        for (name, &place) in names.into_iter().zip(places) {
            if self.values.get(&name).and_then(super::Binding::place) != Some(place) {
                let value = self.named(name)?;
                self.store_place(place, value)?;
            }
        }
        self.destinations.restore(checkpoint);
        Ok(())
    }
}
