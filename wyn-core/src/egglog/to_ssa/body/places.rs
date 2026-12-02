//! Lower declared logical roots and structural projections to SSA places.
use super::{builder_error, error, Body, OptimizeError, PlaceId, Typed, Value};
use crate::destination::Destination;
use crate::egglog::graph::DestinationSite;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{Type, TypeExt, TypeName};

impl Body<'_, '_, '_> {
    pub(in crate::egglog::to_ssa) fn destination_place(
        &mut self,
        destination: &Destination,
    ) -> Result<PlaceId, OptimizeError> {
        let mut place = if let Some(&place) = self.places.get(&destination.root()) {
            place
        } else {
            let ty = self.query().0.destination_type(&destination.whole())?;
            let place = self.local_place(ty)?;
            self.places.insert(destination.root(), place);
            place
        };
        for &field in destination.fields() {
            place = self.project_place(place, field as usize)?;
        }
        Ok(place)
    }

    pub(in crate::egglog::to_ssa) fn project_place(
        &mut self,
        place: PlaceId,
        index: usize,
    ) -> Result<PlaceId, OptimizeError> {
        let ty = self.builder.place_elem_ty(place);
        let child = match ty {
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => fields.get(index),
            _ => ty.elem_type(),
        };
        let Some(child) = child else {
            return Err(error("place projection has no element"));
        };
        let index =
            u32::try_from(index).map_err(|_| error("place projection exceeds the address range"))?;
        let result = self.builder.new_place(child.clone());
        self.builder
            .push_void_inst(InstKind::PlaceIndex {
                place,
                index: ValueRef::Const(ConstantValue::U32(index)),
                result,
            })
            .map_err(builder_error)?;
        Ok(result)
    }

    /// Materialize the register components required by a scalar consumer's contract.
    pub(in crate::egglog::to_ssa) fn result_registers(
        &mut self,
        place: PlaceId,
        count: usize,
    ) -> Result<Vec<Typed>, OptimizeError> {
        if count == 1 {
            return Ok(vec![self.load_place(place)?]);
        }
        let ty = self.builder.place_elem_ty(place);
        let arity = match ty {
            Type::Constructed(TypeName::Tuple(_) | TypeName::Record(_), fields) => fields.len(),
            Type::Constructed(TypeName::Unit, _) => 0,
            _ => return Err(error("result destination is not a product")),
        };
        if arity != count {
            return Err(error("result destination differs from consumer arity"));
        }
        (0..count)
            .map(|index| {
                let field = self.project_place(place, index)?;
                self.load_place(field)
            })
            .collect()
    }

    pub(in crate::egglog::to_ssa) fn function_block(&mut self, region: Value) -> Result<(), OptimizeError> {
        let destination = self.query().0.destination(DestinationSite::Region(region))?;
        if let Some(place) = self.builder.destination() {
            if !destination.fields().is_empty() {
                return Err(error("function result parameter must be a whole destination"));
            }
            self.places.insert(destination.root(), place);
        }
        let results = self.block(region)?;
        if !results.is_empty() {
            return Err(error("function body yielded register results"));
        }
        Ok(())
    }
}
