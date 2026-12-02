use super::*;
use crate::types;

#[test]
fn projected_fields_keep_the_root_and_type() {
    let mut arena = Destinations::default();
    let root = arena.alloc(types::tuple(vec![
        types::i32(),
        types::tuple(vec![types::bool_type()]),
    ]));
    let nested = arena.project(&root, 1).unwrap();
    let field = arena.project(&nested, 0).unwrap();
    assert_eq!(root.root(), field.root());
    assert_eq!(field.fields(), &[1, 0]);
    assert_eq!(arena.ty(&field).unwrap(), &types::bool_type());
    assert!(arena.project(&root, 2).is_err());
    assert!(arena.project(&field, 0).is_err());
}

#[test]
fn cloning_preserves_one_root_for_all_fields() {
    let mut arena = Destinations::default();
    let root = arena.alloc(types::tuple(vec![types::i32(), types::bool_type()]));
    let field = arena.project(&root, 1).unwrap();
    let mut remap = LookupMap::new();
    let cloned_field = arena.freshen(&field, &mut remap).unwrap();
    let cloned_root = arena.freshen(&root, &mut remap).unwrap();
    assert_eq!(cloned_field.root(), cloned_root.root());
    assert_ne!(cloned_root.root(), root.root());
    assert_eq!(cloned_field.fields(), &[1]);
}

#[test]
fn cloning_into_a_caller_field_preserves_the_projection_prefix() {
    let mut arena = Destinations::default();
    let result_type = types::tuple(vec![types::i32(), types::bool_type()]);
    let formal = arena.alloc(result_type.clone());
    let caller = arena.alloc(types::tuple(vec![types::i32(), result_type]));
    let actual = arena.project(&caller, 1).unwrap();
    let field = arena.project(&formal, 1).unwrap();
    let mut remap = LookupMap::new();
    remap.insert(formal.root(), actual.clone());
    assert_eq!(arena.freshen(&formal, &mut remap).unwrap(), actual);
    let cloned_field = arena.freshen(&field, &mut remap).unwrap();
    assert_eq!(cloned_field.root(), caller.root());
    assert_eq!(cloned_field.fields(), &[1, 1]);
    assert_eq!(arena.ty(&cloned_field).unwrap(), &types::bool_type());
}

#[test]
fn cloning_rejects_a_different_destination_type() {
    let mut arena = Destinations::default();
    let formal = arena.alloc(types::i32());
    let actual = arena.alloc(types::bool_type());
    let mut remap = LookupMap::new();
    remap.insert(formal.root(), actual);
    assert!(arena.freshen(&formal, &mut remap).is_err());
}

#[test]
fn fixed_array_elements_share_their_storage_root_and_check_bounds() {
    let mut arena = Destinations::default();
    let array = arena.alloc(types::sized_array(2, types::tuple(vec![types::i32()])));
    let element = arena.project(&array, 1).unwrap();
    let field = arena.project(&element, 0).unwrap();
    assert_eq!(field.root(), array.root());
    assert_eq!(field.fields(), &[1, 0]);
    assert_eq!(arena.ty(&field).unwrap(), &types::i32());
    assert!(arena.project(&array, 2).is_err());
}
