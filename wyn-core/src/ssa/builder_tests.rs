use super::FuncBuilder;
use crate::op::{OpTag, PureViewSource};
use crate::ssa::types::{ConstantValue, InstKind, ValueRef};
use crate::types::{self, Type, TypeName};
use crate::{BindingRef, ResourceAccess};

#[test]
fn records_buffer_access_and_view_length_during_emission() {
    let element = types::i32();
    let uint = Type::Constructed(TypeName::UInt(32), vec![]);
    let mut builder = FuncBuilder::new(vec![uint], types::unit());
    let length = builder.get_param(0).into();
    let zero = ValueRef::Const(ConstantValue::U32(0));
    let binding = BindingRef::new(0, 1);
    builder.track_buffer_accesses();

    let view_ty = types::view_array_with_size(
        &element,
        Type::Constructed(TypeName::SizePlaceholder, vec![]),
        types::buffer_tag(binding),
    );
    let view = builder
        .push_inst(
            InstKind::Op {
                tag: OpTag::StorageView(PureViewSource::Storage(binding)),
                operands: vec![zero, length],
            },
            view_ty,
        )
        .unwrap()
        .into();
    assert_eq!(builder.recorded_length(view), Some(length));

    let read = builder.new_place(element.clone());
    let write = builder.new_place(element.clone());
    let local = builder.new_place(element.clone());
    for result in [read, write] {
        builder
            .push_void_inst(InstKind::ViewIndex {
                view,
                index: zero,
                result,
            })
            .unwrap();
    }
    builder.push_void_inst(InstKind::Alloca { result: local }).unwrap();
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
