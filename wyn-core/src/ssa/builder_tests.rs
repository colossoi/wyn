use super::{BuilderError, FuncBuilder};
use crate::op::OpTag;
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types;
use crate::{BindingRef, ResourceAccess};

#[test]
fn only_known_in_bounds_indices_select_literal_operands() {
    let ty = types::u32();
    let mut b = FuncBuilder::new(vec![ty.clone()], ty.clone());
    let x = b.get_param(0).into();
    let y = ValueRef::u32(42);
    let array = b
        .push_inst(
            InstKind::Op {
                tag: OpTag::ArrayLit,
                operands: vec![x, y],
            },
            types::sized_array(2, ty.clone()),
        )
        .unwrap()
        .into();
    let signed = |i| ValueRef::Const(ConstantValue::I32(i));
    assert_eq!(b.read_item(array, ValueRef::u32(0), &ty).unwrap(), x);
    assert_eq!(b.read_item(array, signed(1), &ty).unwrap(), y);
    assert_eq!(b.func().insts.len(), 1);
    for index in [x, signed(-1), ValueRef::u32(2)] {
        let item = b.read_item(array, index, &ty).unwrap();
        let def = b.func().inst_of_value(item.as_ssa().unwrap()).unwrap();
        assert!(matches!(&b.func().insts[def].data,
            InstKind::Op { tag: OpTag::Index, operands } if operands == &[array, index]));
    }
}

#[test]
fn one_element_domain_still_checks_a_dynamic_start() {
    let mut b = FuncBuilder::new(vec![types::u32()], types::unit());
    let one = ValueRef::u32(1);
    let mut indices = Vec::new();
    b.serial_range(one, |_, i| {
        indices.push(i);
        Ok::<_, BuilderError>(())
    })
    .unwrap();
    assert_eq!(indices, [ValueRef::u32(0)]);
    assert_eq!(b.func().blocks.len(), 1);
    let start = b.get_param(0).into();
    b.strided_range(one, start, one, |_, i| {
        indices.push(i);
        Ok::<_, BuilderError>(())
    })
    .unwrap();
    assert!(b.func().blocks.len() > 1);
    assert_ne!(indices[1], ValueRef::u32(0));
}

#[test]
fn array_materialization_code_size_is_independent_of_buffer_or_range_length() {
    for variant in [
        types::array_variant_view(),
        types::Type::Constructed(types::TypeName::ArrayVariantVirtual, vec![]),
    ] {
        let mut counts = Vec::new();
        for n in [4, 4096] {
            let source = types::make_array1(
                types::i32(),
                variant.clone(),
                crate::types::Type::Constructed(crate::types::TypeName::Size(n), vec![]),
                types::no_buffer(),
            );
            let target = types::sized_array(n, types::i32());
            let mut builder = FuncBuilder::new(vec![source], target.clone());
            let value = builder.get_param(0).into();
            builder.storage_cast(value, &target).unwrap();
            counts.push(builder.func().insts.len());
        }
        assert_eq!(counts[0], counts[1], "{variant:?}");
    }
}

#[test]
fn records_buffer_access_and_view_length_during_emission() {
    let element = types::i32();
    let uint = types::u32();
    let mut builder = FuncBuilder::new(vec![uint], types::unit());
    let length = builder.get_param(0).into();
    let zero = ValueRef::u32(0);
    let binding = BindingRef::new(0, 1);
    builder.track_buffer_accesses();

    let view = builder.storage_view(binding, &element, length).unwrap();
    let pair = builder.pack(vec![view, zero]).unwrap();
    let field = builder.field(pair, 0).unwrap();
    assert_eq!(field, view);
    assert_eq!(builder.array_length(field).unwrap(), length);

    let read = builder.element_place(field, zero).unwrap();
    let write = builder.element_place(view, zero).unwrap();
    let local = builder.alloca(element.clone()).unwrap();
    let loaded = builder.push_evaluation(InstKind::Load { place: read }, element, None).unwrap();
    for place in [local, write] {
        builder
            .push_void_inst_with_span(
                InstKind::Store {
                    place,
                    value: loaded.into(),
                },
                None,
            )
            .unwrap();
    }

    assert_eq!(
        builder.take_buffer_accesses(),
        [(binding, ResourceAccess::ReadWrite)].into_iter().collect()
    );
}
