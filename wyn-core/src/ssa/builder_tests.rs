use super::FuncBuilder;
use crate::ssa::types::{InstKind, ValueRef};
use crate::types;
use crate::{BindingRef, ResourceAccess};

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
