use super::native_type;
use crate::types::{self, Type, TypeName};
use wyn_host::ResourceId;

#[test]
fn runtime_extents_ignore_source_variable_names_but_preserve_fixed_sizes() {
    let array = |extent| {
        types::make_array1(
            types::i32(),
            types::array_variant_composite(),
            extent,
            Type::Variable(3),
        )
    };
    let expected = types::make_array1(
        types::i32(),
        types::array_variant_composite(),
        Type::Constructed(TypeName::SizePlaceholder, vec![]),
        types::no_buffer(),
    );
    for extent in [
        Type::Variable(1),
        Type::Variable(2),
        Type::Constructed(TypeName::SizeVar("n".into()), vec![]),
    ] {
        assert_eq!(native_type(&array(extent)), expected);
    }
    assert_eq!(
        native_type(&array(Type::Constructed(TypeName::Size(4), vec![]))),
        types::sized_array(4, types::i32())
    );
    assert_ne!(
        native_type(&types::sized_array(4, types::i32())),
        native_type(&types::sized_array(5, types::i32()))
    );
}

#[test]
fn native_types_preserve_view_resource_identity_inside_products() {
    let view = |resource| {
        types::tuple(vec![types::view_array_with_size(
            &types::i32(),
            Type::Variable(0),
            types::buffer_tag(ResourceId(resource)),
        )])
    };
    let left = native_type(&view(0));
    let right = native_type(&view(1));
    assert_ne!(left, right);
    assert_eq!(native_type(&left), left);
}
