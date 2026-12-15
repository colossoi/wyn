use super::{BuilderError, FuncBuilder};
use crate::builtins::catalog;
use crate::op::{BinaryOperator, OpTag, PureViewSource};
use crate::ssa::layout::storage_value_type;
use crate::ssa::types::{ConstantValue, InstKind, PlaceId, ValueRef};
use crate::types::{self, collection_element, fixed_collection_size, Type, TypeExt, TypeName};
use crate::BindingRef;

impl FuncBuilder {
    pub(crate) fn write_output(
        &mut self,
        index: usize,
        ty: Type,
        value: ValueRef,
    ) -> Result<(), BuilderError> {
        let result = self.new_place(ty);
        self.push_void_inst(InstKind::OutputSlot { index, result })?;
        self.push_void_inst(InstKind::Store { place: result, value })?;
        Ok(())
    }

    pub(crate) fn element_place(
        &mut self,
        view: ValueRef,
        index: ValueRef,
    ) -> Result<PlaceId, BuilderError> {
        let element = self
            .func()
            .value_ref_type(view)
            .elem_type()
            .cloned()
            .ok_or_else(|| BuilderError::InvalidOperand("expected storage view element".into()))?;
        let result = self.new_place(element);
        self.push_void_inst(InstKind::ViewIndex { view, index, result })?;
        Ok(result)
    }

    pub(crate) fn read_element(
        &mut self,
        view: ValueRef,
        index: ValueRef,
        logical: &Type,
    ) -> Result<ValueRef, BuilderError> {
        let place = self.element_place(view, index)?;
        let value = self.load(place)?;
        self.storage_cast(value, logical)
    }

    pub(crate) fn store(&mut self, place: PlaceId, value: ValueRef) -> Result<(), BuilderError> {
        let ty = self.place_elem_ty(place).clone();
        let value = self.storage_cast(value, &ty)?;
        self.push_void_inst(InstKind::Store { place, value })?;
        Ok(())
    }

    /// Decode a stored value when binding it to a logical type. Array views can
    /// have a more specific representation than the source type.
    pub(crate) fn decode_storage(
        &mut self,
        value: ValueRef,
        logical: &Type,
    ) -> Result<ValueRef, BuilderError> {
        let actual = self.func().value_ref_type(value);
        if &actual != logical && actual == storage_value_type(logical) {
            self.storage_cast(value, logical)
        } else {
            Ok(value)
        }
    }

    pub(crate) fn storage_cast(
        &mut self,
        value: ValueRef,
        target: &Type,
    ) -> Result<ValueRef, BuilderError> {
        self.storage_cast_with(value, target, &|_, _, _| Ok(None))
    }

    pub(crate) fn storage_cast_with<E: From<BuilderError>>(
        &mut self,
        value: ValueRef,
        target: &Type,
        materialize: &impl Fn(&mut Self, ValueRef, &Type) -> Result<Option<ValueRef>, E>,
    ) -> Result<ValueRef, E> {
        let ty = self.func().value_ref_type(value);
        if &ty == target {
            return Ok(value);
        }
        if let Some(owned) = materialize(self, value, target)? {
            return Ok(self.storage_cast(owned, target)?);
        }
        if target.is_array()
            && !target.array_variant().is_some_and(types::is_array_variant_composite)
            && ty == storage_value_type(target)
        {
            return Ok(value);
        }
        if let (
            Type::Constructed(from @ (TypeName::Tuple(_) | TypeName::Record(_)), fields),
            Type::Constructed(to @ (TypeName::Tuple(_) | TypeName::Record(_)), targets),
        ) = (&ty, target)
        {
            if from != to || fields.len() != targets.len() {
                return Err(BuilderError::InvalidOperand(
                    "expected matching storage product fields".into(),
                )
                .into());
            }
            let mut values = Vec::new();
            for (i, (from, to)) in fields.iter().zip(targets).enumerate() {
                let field = self.project_field(value, i as u32, from)?;
                values.push(self.storage_cast_with(field, to, materialize)?);
            }
            return Ok(self.tuple(values, target.clone())?);
        }
        Ok(self.cast_leaf_storage(value, &ty, target)?)
    }

    fn cast_leaf_storage(
        &mut self,
        value: ValueRef,
        ty: &Type,
        target: &Type,
    ) -> Result<ValueRef, BuilderError> {
        if let (Some(fields), Some(n)) = (types::as_soa_tuple(target), fixed_collection_size(target)) {
            if ty
                .array_variant()
                .is_some_and(|v| types::is_array_variant_composite(v) || types::is_array_variant_view(v))
                && fixed_collection_size(ty) == Some(n)
            {
                let width = ValueRef::u32(u32::try_from(n).map_err(|_| {
                    BuilderError::InvalidOperand("expected representable product array length".into())
                })?);
                let mut storage = Vec::with_capacity(fields.len());
                for field in fields {
                    let elem = collection_element(field).ok_or_else(|| {
                        BuilderError::InvalidOperand("expected array field element".into())
                    })?;
                    storage.push((self.allocate_local(n, &elem)?, elem));
                }
                if !matches!(collection_element(ty), Some(Type::Constructed(TypeName::Tuple(_), items)) if items.len() == fields.len())
                {
                    return Err(BuilderError::InvalidOperand(
                        "expected matching product fields".into(),
                    ));
                }
                let paths = (0..fields.len()).map(|i| vec![i]).collect::<Vec<_>>();
                self.copy_product_rows(value, width, &paths, |b, j, i| {
                    let (place, elem) = &storage[i];
                    b.place_index(*place, j, elem)
                })?;
                let mut columns = Vec::with_capacity(fields.len());
                for ((place, _), field) in storage.into_iter().zip(fields) {
                    let column = self.load(place)?;
                    columns.push(self.storage_cast(column, field)?);
                }
                return self.tuple(columns, target.clone());
            }
        }
        if target.array_variant().is_some_and(types::is_array_variant_composite)
            && ty.array_variant().is_some_and(|v| {
                types::is_array_variant_virtual(v)
                    || types::is_array_variant_view(v)
                    || types::is_array_variant_composite(v)
            })
            && ty.array_size() == target.array_size()
        {
            if let Some(n) = fixed_collection_size(target) {
                let elem = collection_element(target).ok_or_else(|| {
                    BuilderError::InvalidOperand("expected materialized array element".into())
                })?;
                let source_elem = collection_element(ty)
                    .ok_or_else(|| BuilderError::InvalidOperand("expected source array element".into()))?;
                let width = u32::try_from(n).map_err(|_| {
                    BuilderError::InvalidOperand("expected materialized array length".into())
                })?;
                if !ty.array_variant().is_some_and(types::is_array_variant_composite) {
                    return self.build_private(n, &elem, ValueRef::u32(width), false, |b, i| {
                        let item = b.read_item(value, i, &source_elem)?;
                        b.storage_cast(item, &elem)
                    });
                }
                let mut values = Vec::with_capacity(n);
                for i in 0..width {
                    let item = self.read_item(value, ValueRef::u32(i), &source_elem)?;
                    values.push(self.storage_cast(item, &elem)?);
                }
                return Ok(self
                    .push_inst(
                        InstKind::Op {
                            tag: OpTag::ArrayLit,
                            operands: values,
                        },
                        target.clone(),
                    )?
                    .into());
            }
        }
        let bool_ty = types::bool_type();
        let uint = types::u32();
        let zero = ValueRef::u32(0);
        if ty == &bool_ty && *target == uint {
            return Ok(self.push_inst(InstKind::select(zero, ValueRef::u32(1), value), uint)?.into());
        }
        if ty == &uint && *target == bool_ty {
            return self.binary(BinaryOperator::NotEqual, value, zero, &bool_ty);
        }
        Err(BuilderError::InvalidOperand(format!(
            "cannot convert storage value {ty} to {target}"
        )))
    }

    pub(crate) fn copy_product_rows(
        &mut self,
        source: ValueRef,
        width: ValueRef,
        paths: &[Vec<usize>],
        mut destination: impl FnMut(&mut Self, ValueRef, usize) -> Result<PlaceId, BuilderError>,
    ) -> Result<(), BuilderError> {
        let row = collection_element(&self.func().value_ref_type(source))
            .ok_or_else(|| BuilderError::InvalidOperand("expected product array".into()))?;
        self.serial_range(width, |b, j| {
            let item = b.read_item(source, j, &row)?;
            for (i, path) in paths.iter().enumerate() {
                let dest = destination(b, j, i)?;
                let field = b.field_path(item, path)?;
                b.store(dest, field)?;
            }
            Ok(())
        })
    }

    pub(crate) fn read_item(
        &mut self,
        value: ValueRef,
        index: ValueRef,
        ty: &Type,
    ) -> Result<ValueRef, BuilderError> {
        let array = self.func().value_ref_type(value);
        if let Some(fields) = types::as_soa_tuple(&array) {
            let Type::Constructed(TypeName::Tuple(_), items) = ty else {
                return Err(BuilderError::InvalidOperand("expected zipped row".into()));
            };
            let mut values = Vec::new();
            for (i, (field, item)) in fields.iter().zip(items).enumerate() {
                let xs = self.project_field(value, i as u32, field)?;
                values.push(self.read_item(xs, index, item)?);
            }
            return self.tuple(values, ty.clone());
        }
        if array.array_variant().is_some_and(types::is_array_variant_view) {
            return self.read_element(value, index, ty);
        }
        let ty = if ty.is_array() && array.array_variant().is_some_and(types::is_array_variant_composite) {
            array.elem_type().filter(|elem| elem.is_array()).unwrap_or(ty)
        } else {
            ty
        };
        if let Some(item) = self.constructor_element(value, index, ty) {
            return Ok(item);
        }
        let index = if array.array_variant().is_some_and(types::is_array_variant_virtual) {
            self.integer_cast(index, ty)?
        } else {
            index
        };
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::Index,
                    operands: vec![value, index],
                },
                ty.clone(),
            )?
            .into())
    }

    pub(crate) fn array_length(&mut self, value: ValueRef) -> Result<ValueRef, BuilderError> {
        let uint = types::u32();
        if let Some(length) = self.recorded_length(value) {
            return self.integer_cast(length, &uint);
        }
        let ty = self.func().value_ref_type(value);
        if ty.array_variant().is_some_and(types::is_array_variant_bounded) {
            let len = self.project_field(value, 1, &types::i32())?;
            return self.integer_cast(len, &uint);
        }
        if let Some(fields) = types::as_soa_tuple(&ty) {
            let field = self.project_field(value, 0, &fields[0])?;
            return self.array_length(field);
        }
        if ty.array_variant().is_some_and(types::is_array_variant_virtual) {
            let Some(element) = ty.elem_type() else {
                return Err(BuilderError::InvalidOperand("expected range element".into()));
            };
            let len = self.project_field(value, 2, element)?;
            return self.integer_cast(len, &uint);
        }
        if ty.array_variant().is_some_and(types::is_array_variant_view) {
            return Ok(self
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::StorageViewLen,
                        operands: vec![value],
                    },
                    uint,
                )?
                .into());
        }
        if matches!(
            ty.array_variant(),
            Some(Type::Constructed(TypeName::ArrayVariantComposite, _))
        ) {
            let len = self.push_inst(
                InstKind::Op {
                    tag: OpTag::Intrinsic {
                        id: catalog().known().length,
                        overload_idx: 0,
                    },
                    operands: vec![value],
                },
                types::i32(),
            )?;
            return self.integer_cast(len.into(), &uint);
        }
        Err(BuilderError::InvalidOperand("expected collection length".into()))
    }

    pub(crate) fn variable(&mut self, value: ValueRef) -> Result<PlaceId, BuilderError> {
        let place = self.alloca(self.func().value_ref_type(value))?;
        self.store(place, value)?;
        Ok(place)
    }

    pub(crate) fn load(&mut self, place: PlaceId) -> Result<ValueRef, BuilderError> {
        Ok(self.push_inst(InstKind::Load { place }, self.place_elem_ty(place).clone())?.into())
    }

    pub(crate) fn storage_view(
        &mut self,
        binding: BindingRef,
        element: &Type,
        length: ValueRef,
    ) -> Result<ValueRef, BuilderError> {
        let size = match length {
            ValueRef::Const(ConstantValue::U32(n)) => Type::Constructed(TypeName::Size(n as usize), vec![]),
            _ => Type::Constructed(TypeName::SizePlaceholder, vec![]),
        };
        let ty =
            types::view_array_with_size(&storage_value_type(element), size, types::buffer_tag(binding));
        self.binding_view(binding, length, ty)
    }

    /// Use the declared extent for fixed inputs and query the binding for runtime-sized inputs.
    pub(crate) fn input_view(&mut self, binding: BindingRef, ty: &Type) -> Result<ValueRef, BuilderError> {
        let length = match ty.array_size() {
            Some(Type::Constructed(TypeName::Size(n), _)) => ValueRef::u32(
                u32::try_from(*n)
                    .map_err(|_| BuilderError::InvalidOperand("input extent exceeds u32".into()))?,
            ),
            _ => self
                .push_inst(
                    InstKind::Op {
                        tag: OpTag::Intrinsic {
                            id: catalog().known().storage_len,
                            overload_idx: 0,
                        },
                        operands: vec![ValueRef::u32(binding.set), ValueRef::u32(binding.binding)],
                    },
                    types::u32(),
                )?
                .into(),
        };
        self.binding_view(binding, length, ty.clone())
    }

    fn binding_view(
        &mut self,
        binding: BindingRef,
        length: ValueRef,
        ty: Type,
    ) -> Result<ValueRef, BuilderError> {
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                    operands: vec![ValueRef::u32(0), length],
                },
                ty,
            )?
            .into())
    }

    pub(crate) fn fixed_scratch(&mut self, ty: &Type, id: u32, n: u32) -> Result<ValueRef, BuilderError> {
        let stored = storage_value_type(ty);
        let view_ty = types::view_array_with_size(
            &stored,
            Type::Constructed(TypeName::Size(n as usize), vec![]),
            types::no_buffer(),
        );
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageView(PureViewSource::Workgroup { id, count: n }),
                    operands: vec![ValueRef::u32(0), ValueRef::u32(n)],
                },
                view_ty,
            )?
            .into())
    }

    pub(crate) fn build_private<E: From<BuilderError>>(
        &mut self,
        capacity: usize,
        elem: &Type,
        width: ValueRef,
        bounded: bool,
        item: impl FnOnce(&mut FuncBuilder, ValueRef) -> Result<ValueRef, E>,
    ) -> Result<ValueRef, E> {
        let place = self.allocate_local(capacity, elem)?;
        self.serial_range::<E>(width, |body, i| {
            let value = item(body, i)?;
            let dest = body.place_index(place, i, elem)?;
            Ok(body.store(dest, value)?)
        })?;
        Ok(self.local_value(place, bounded.then_some(width))?)
    }

    pub(crate) fn allocate_local(&mut self, n: usize, elem: &Type) -> Result<PlaceId, BuilderError> {
        self.alloca(types::sized_array(n, elem.clone()))
    }

    pub(crate) fn alloca(&mut self, ty: Type) -> Result<PlaceId, BuilderError> {
        let place = self.new_place(ty);
        self.push_void_inst(InstKind::Alloca { result: place })?;
        Ok(place)
    }

    pub(crate) fn local_value(
        &mut self,
        place: PlaceId,
        length: Option<ValueRef>,
    ) -> Result<ValueRef, BuilderError> {
        let data = self.load(place)?;
        let Some(length) = length else {
            return Ok(data);
        };
        let ty = self.place_elem_ty(place);
        let size = ty
            .array_size()
            .ok_or_else(|| BuilderError::InvalidOperand("expected private allocation size".into()))?
            .clone();
        let elem = collection_element(ty)
            .ok_or_else(|| BuilderError::InvalidOperand("expected private allocation element".into()))?;
        let bounded = types::make_array1(elem, types::array_variant_bounded(), size, types::no_buffer());
        let length = self.integer_cast(length, &types::i32())?;
        self.tuple(vec![data, length], bounded)
    }

    pub(crate) fn place_index(
        &mut self,
        place: PlaceId,
        index: ValueRef,
        element: &Type,
    ) -> Result<PlaceId, BuilderError> {
        let result = self.new_place(element.clone());
        self.push_void_inst(InstKind::PlaceIndex { place, index, result })?;
        Ok(result)
    }

    pub(crate) fn subview(
        &mut self,
        base: ValueRef,
        offset: ValueRef,
        length: ValueRef,
    ) -> Result<ValueRef, BuilderError> {
        let ty = self.func().value_ref_type(base);
        let Some(leaf) = ty.elem_type() else {
            return Err(BuilderError::InvalidOperand("expected view leaf type".into()));
        };
        let Some(backing) = ty.array_buffer() else {
            return Err(BuilderError::InvalidOperand("expected view buffer".into()));
        };
        let ty = types::view_array_with_size(
            leaf,
            Type::Constructed(TypeName::SizePlaceholder, vec![]),
            backing.clone(),
        );
        Ok(self
            .push_inst(
                InstKind::Op {
                    tag: OpTag::StorageView(PureViewSource::Inherited),
                    operands: vec![offset, length, base],
                },
                ty,
            )?
            .into())
    }
}
