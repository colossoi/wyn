//! Tests for AST→TLC sum-type lowering, focused on the `build_blank`
//! generator that fills dead variant slots at Constructor expressions.

use super::*;
use crate::ast_type_holes;
use crate::compile_thru_frontend;
use crate::tlc::Producer;

fn unit_test_term(ids: &mut TermIdSource, kind: TermKind) -> Term {
    Term {
        id: ids.next_id(),
        ty: Type::Constructed(TypeName::Unit, vec![]),
        span: Span::generated(),
        kind,
    }
}

#[test]
fn mapping_children_assigns_caller_provided_parent_id() {
    let mut ids = TermIdSource::new();
    let child = unit_test_term(&mut ids, TermKind::UnitLit);
    let original_child_id = child.id;
    let parent = Term::produce(
        &mut ids,
        crate::types::tuple(vec![crate::types::unit()]),
        Span::generated(),
        Producer::Product(vec![child]),
    );
    let original_parent_id = parent.id;

    let fresh_child_id = ids.next_id();
    let fresh_parent_id = ids.next_id();
    let rewritten = parent.map_children(fresh_parent_id, &mut |mut child| {
        child.id = fresh_child_id;
        child
    });
    let TermKind::Produce {
        operation: Producer::Product(children),
        ..
    } = rewritten.kind
    else {
        panic!("expected tuple");
    };

    assert_eq!(children[0].id, fresh_child_id);
    assert_eq!(rewritten.id, fresh_parent_id);
    assert_ne!(children[0].id, original_child_id);
    assert_ne!(rewritten.id, original_parent_id);
}

/// Compile a source string down to the raw TLC program produced by
/// `to_tlc`, skipping every post-TLC pass so the Constructor lowering
/// is observable verbatim.
fn compile_to_tlc_raw(source: &str) -> stage::Transformed {
    let type_checked = compile_thru_frontend(source).expect("type_check");
    let program = ast_type_holes::reject_type_holes(type_checked).expect("type holes");
    lower_from_ast(program).expect("lower_from_ast")
}

#[test]
fn record_update_stays_compact_through_helper_normalization() {
    let source = "type state = { x: i32, y: i32, z: i32 }
        def advance(s: state) state =
        let s = s with x = (if s.x < s.y then s.z else s.y) in
        let s = s with y = s.x + s.z in
        s with z = s.x + s.y
        entry main(s: state) state = advance(s)";
    let raw = compile_to_tlc_raw(source);
    fn counts<C: Payload, S: Payload>(term: &Term<C, S>) -> (usize, usize) {
        let mut updates = usize::from(matches!(&term.kind,
            TermKind::Produce { operation: Producer::Call { func, .. }, .. }
                if matches!(func.kind, TermKind::Var(VarRef::Builtin { id, .. })
                    if id == crate::builtins::catalog().known().record_with)));
        let mut tuples = usize::from(matches!(
            term.kind,
            TermKind::Produce {
                operation: Producer::Product(_),
                ..
            }
        ));
        term.for_each_child(&mut |child| {
            let (u, t) = counts(child);
            updates += u;
            tuples += t;
        });
        (updates, tuples)
    }
    assert_eq!(counts(find_def_body(&raw, "advance")), (3, 0));
    let program = super::partial_eval(super::validate_ownership(raw).unwrap());
    let program = super::inline_unified_helpers(super::specialize_types(program).unwrap());
    let retained: (usize, usize) =
        program.defs.iter().map(|def| counts(&def.body)).fold((0, 0), |(u, t), (v, w)| (u + v, t + w));
    assert_eq!(
        retained,
        (3, 0),
        "normalization must retain updates, not rebuild records"
    );
}

/// Check the Map interface before partial evaluation, specialization, or SoA
/// lowering has an opportunity to repair it.
fn assert_map_input_parameters(term: &Term) -> usize {
    let mut count = 0;
    if let TermKind::Produce {
        operation: Producer::Soac(SoacOp::Map { lam, inputs, .. }),
        ..
    } = &term.kind
    {
        assert_eq!(lam.lam.params.len(), inputs.len());
        for ((_, param_ty), input) in lam.lam.params.iter().zip(inputs) {
            assert_eq!(Some(param_ty), crate::types::array_elem(&input.array_type()));
        }
        count += 1;
    }
    term.for_each_child(&mut |child| count += assert_map_input_parameters(child));
    count
}

#[test]
fn map_zip_parameters_match_inputs_at_construction() {
    let program = compile_to_tlc_raw("entry main(xs: []i32, ys: []i32) []i32 = map(|(x,y)|x+y,zip(xs,ys))");
    assert_eq!(assert_map_input_parameters(find_def_body(&program, "main")), 1);
}

#[test]
fn map_nested_zip_keeps_nested_tuple_elements_at_construction() {
    let program = compile_to_tlc_raw(
        "entry main(xs: []i32, ys: []i32, zs: []i32) []i32 =
         map(|(x,(y,z))|x+y+z,zip(xs,zip(ys,zs)))",
    );
    assert_eq!(assert_map_input_parameters(find_def_body(&program, "main")), 1);
}

#[test]
fn map_zip_parameters_match_before_generic_instantiation() {
    let program = compile_to_tlc_raw(
        "def pairs<[n], A>(xs: [n]A, ys: [n]i32) [n](A,i32) =
         map(|pair|pair,zip(xs,ys))
         entry main(xs: [4](i32,i32), ys: [4]i32) [4]((i32,i32),i32) = pairs(xs,ys)",
    );
    assert_eq!(assert_map_input_parameters(find_def_body(&program, "pairs")), 1);
}

#[test]
fn nested_soac_input_bindings_are_flat_at_construction() {
    let program = compile_to_tlc_raw(
        "entry main(xs: []i32) []i32 =
         map(|x|x*2, let ys=(let zs=map(|x|x+1,xs) in zs) in map(|x|x+3,ys))",
    );
    let body = find_def_body(&program, "main");
    fn check(term: &Term) {
        if let TermKind::Let { rhs, .. } = &term.kind {
            assert!(
                !matches!(rhs.kind, TermKind::Let { .. }),
                "AST lowering left a nested let RHS"
            );
        }
        term.for_each_child(&mut check);
    }
    check(body);
    assert_eq!(assert_map_input_parameters(body), 3);
}

fn find_def_body<'a>(program: &'a stage::Transformed, name: &str) -> &'a Term {
    let def = program
        .defs
        .iter()
        .find(|d| program.symbols.get(d.name).map(|s| s.as_str()) == Some(name))
        .unwrap_or_else(|| panic!("no def named {name}"));
    &def.body
}

/// Sum constructor expressions lower to a flat Tuple. Returns the
/// (tag-term, payload-slot-terms) destructured from the def body.
fn assert_constructor_tuple<'a>(body: &'a Term) -> &'a [Term] {
    match &body.kind {
        TermKind::Produce {
            operation: Producer::Product(slots),
            ..
        } => slots,
        other => panic!(
            "expected Constructor to lower to TermKind::Tuple, got {:?}",
            other
        ),
    }
}

#[test]
fn blank_for_array_payload() {
    // #small is active; #big's [4]i32 payload slot must be blank-filled
    // with an ArrayExpr::Literal of four zero i32 terms.
    let program = compile_to_tlc_raw(
        r#"
def make: #big([4]i32) | #small(i32) | #empty = #small(7)
"#,
    );
    let slots = assert_constructor_tuple(find_def_body(&program, "make"));
    // Slots: [tag=1, big_payload(blank [4]i32), small_payload(7)]
    assert_eq!(
        slots.len(),
        3,
        "expected tag + 2 payload slots, got {}",
        slots.len()
    );

    // tag = 1 (#small is source-index 1)
    assert!(
        matches!(&slots[0].kind, TermKind::IntLit(s) if s == "1"),
        "tag slot: {:?}",
        slots[0].kind
    );

    // big_payload (dead): ArrayExpr::Literal of 4 IntLit("0")
    let elems = match &slots[1].kind {
        TermKind::Produce {
            operation: Producer::Array(ArrayExpr::Literal(es)),
            ..
        } => es,
        other => panic!(
            "expected ArrayExpr::Literal for blank array slot, got {:?}",
            other
        ),
    };
    assert_eq!(elems.len(), 4, "array blank should have 4 elements");
    for (i, e) in elems.iter().enumerate() {
        assert!(
            matches!(&e.kind, TermKind::IntLit(s) if s == "0"),
            "elem {i} should be IntLit(\"0\"), got {:?}",
            e.kind
        );
    }

    // small_payload (live): IntLit("7")
    assert!(
        matches!(&slots[2].kind, TermKind::IntLit(s) if s == "7"),
        "live slot: {:?}",
        slots[2].kind
    );
}

#[test]
fn blank_for_nested_sum_payload() {
    // Nested sums: lower_type rewrites the inner Sum to a Tuple before
    // build_blank sees it, so the outer blank for #outer's payload is
    // itself a Tuple matching the inner sum's lowered layout.
    let program = compile_to_tlc_raw(
        r#"
def make: #outer(#inner(i32) | #other) | #flat(i32) = #flat(1)
"#,
    );
    let slots = assert_constructor_tuple(find_def_body(&program, "make"));
    // Slots: [tag=1, outer_payload(blank inner-sum-as-tuple), flat_payload(1)]
    assert_eq!(slots.len(), 3);

    assert!(matches!(&slots[0].kind, TermKind::IntLit(s) if s == "1"));

    // Inner-sum slot is itself a Tuple. Inner sum has layout:
    //   slot 0: u32 tag
    //   slot 1: i32 (#inner's payload)
    // (#other has no payload, so no further slots.)
    // Blank for this lowered tuple type is (IntLit("0"), IntLit("0")).
    let inner_slots = match &slots[1].kind {
        TermKind::Produce {
            operation: Producer::Product(s),
            ..
        } => s,
        other => panic!("expected nested Tuple for blanked inner sum, got {:?}", other),
    };
    assert_eq!(
        inner_slots.len(),
        2,
        "inner sum lowered tuple should have 2 slots"
    );
    for (i, e) in inner_slots.iter().enumerate() {
        assert!(
            matches!(&e.kind, TermKind::IntLit(s) if s == "0"),
            "inner slot {i} should be IntLit(\"0\"), got {:?}",
            e.kind
        );
    }

    assert!(matches!(&slots[2].kind, TermKind::IntLit(s) if s == "1"));
}

#[test]
fn blank_for_vec_payload() {
    // vec3f32 payload: dead slot is VecLit of 3 zero floats.
    let program = compile_to_tlc_raw(
        r#"
def make: #v(vec3f32) | #s(i32) = #s(1)
"#,
    );
    let slots = assert_constructor_tuple(find_def_body(&program, "make"));
    // Slots: [tag=1, v_payload(blank vec3), s_payload(1)]
    assert_eq!(slots.len(), 3);

    assert!(matches!(&slots[0].kind, TermKind::IntLit(s) if s == "1"));

    let vec_elems = match &slots[1].kind {
        TermKind::VecLit(es) => es,
        other => panic!("expected VecLit for blank vec slot, got {:?}", other),
    };
    assert_eq!(vec_elems.len(), 3, "vec3 blank should have 3 elements");
    for (i, e) in vec_elems.iter().enumerate() {
        assert!(
            matches!(&e.kind, TermKind::FloatLit(v) if *v == 0.0),
            "vec elem {i} should be FloatLit(0.0), got {:?}",
            e.kind
        );
    }

    assert!(matches!(&slots[2].kind, TermKind::IntLit(s) if s == "1"));
}

#[test]
fn blank_recursive_array_of_arrays() {
    // [2][3]i32 payload: outer Literal of 2 inner Literals of 3 IntLit("0").
    let program = compile_to_tlc_raw(
        r#"
def make: #m([2][3]i32) | #s(i32) = #s(0)
"#,
    );
    let slots = assert_constructor_tuple(find_def_body(&program, "make"));
    assert_eq!(slots.len(), 3);

    assert!(matches!(&slots[0].kind, TermKind::IntLit(s) if s == "1"));

    let outer_elems = match &slots[1].kind {
        TermKind::Produce {
            operation: Producer::Array(ArrayExpr::Literal(es)),
            ..
        } => es,
        other => panic!(
            "expected outer ArrayExpr::Literal for [2][3]i32 blank, got {:?}",
            other
        ),
    };
    assert_eq!(outer_elems.len(), 2, "outer dimension should have 2 elements");
    for (i, row) in outer_elems.iter().enumerate() {
        let inner = match &row.kind {
            TermKind::Produce {
                operation: Producer::Array(ArrayExpr::Literal(es)),
                ..
            } => es,
            other => panic!("row {i} should be inner ArrayExpr::Literal, got {:?}", other),
        };
        assert_eq!(inner.len(), 3, "inner dimension should have 3 elements");
        for (j, e) in inner.iter().enumerate() {
            assert!(
                matches!(&e.kind, TermKind::IntLit(s) if s == "0"),
                "row {i} col {j} should be IntLit(\"0\"), got {:?}",
                e.kind
            );
        }
    }
}

// A top-level `def` whose name collides with a SOAC (`map`) type-checks as the
// user signature, and TLC lowers the call to match: SOAC identity is a
// structural tag set by the frontend resolver (which honours shadowing — local
// and top-level), so `map(y)` is an ordinary application of the user def, not a
// `Soac(Map)` node.
#[test]
fn user_def_shadowing_soac_map_is_a_normal_call() {
    let program = compile_to_tlc_raw(
        r#"
def map(x: i32) i32 = x
def use_it(y: i32) i32 = map(y)
"#,
    );
    let body = find_def_body(&program, "use_it");
    let call = match &body.kind {
        TermKind::Lambda(lam) => &lam.body,
        other => panic!("expected `use_it` to be a Lambda, got {:?}", other),
    };
    match &call.kind {
        TermKind::Produce {
            operation: Producer::Call { func, .. },
            ..
        } => assert!(
            matches!(&func.kind, TermKind::Var(VarRef::Symbol(_))),
            "callee should be the user `map` symbol, not a SOAC/builtin; got {:?}",
            func.kind
        ),
        other => panic!(
            "user `def map` should lower to a normal application, not a SOAC; got {:?}",
            other
        ),
    }
}

#[test]
fn replicate_lowers_to_a_map_over_a_range() {
    let program = compile_to_tlc_raw("entry fill() [4]u32 = replicate(4, 7u32)");
    let body = find_def_body(&program, "fill");
    let TermKind::Let { rhs, body: map, .. } = &body.kind else {
        panic!(
            "replicate should bind its value before the map, got {:?}",
            body.kind
        );
    };
    assert!(matches!(&rhs.kind, TermKind::IntLit(value) if value == "7"));
    let TermKind::Produce {
        operation: Producer::Soac(SoacOp::Map { lam, inputs, .. }),
        ..
    } = &map.kind
    else {
        panic!("replicate should lower to a map, got {:?}", map.kind);
    };
    assert_eq!(lam.lam.params.len(), 1);
    assert!(matches!(lam.lam.body.kind, TermKind::Var(VarRef::Symbol(_))));
    assert!(matches!(
        inputs.as_slice(),
        [ArrayExpr::Range { start, len, step: None }]
            if matches!(start.kind, TermKind::IntLit(ref value) if value == "0")
                && matches!(len.kind, TermKind::IntLit(ref value) if value == "4")
    ));
}

#[test]
fn user_def_shadowing_replicate_is_a_normal_call() {
    let program = compile_to_tlc_raw(
        r#"
def replicate(x: i32) i32 = x
def use_it(y: i32) i32 = replicate(y)
"#,
    );
    let body = find_def_body(&program, "use_it");
    let call = match &body.kind {
        TermKind::Lambda(lam) => &lam.body,
        other => panic!("expected `use_it` to be a Lambda, got {:?}", other),
    };
    assert!(matches!(
        &call.kind,
        TermKind::Produce { operation: Producer::Call { func, .. }, .. } if matches!(func.kind, TermKind::Var(VarRef::Symbol(_)))
    ));
}

/// Walk a let-chain body to the first `scatter` SOAC.
fn find_scatter(mut t: &Term) -> &SoacOp {
    loop {
        match &t.kind {
            TermKind::Produce {
                operation: Producer::Soac(op @ SoacOp::Scatter { .. }),
                ..
            } => return op,
            TermKind::Lambda(lam) => t = &lam.body,
            TermKind::Let { rhs, body, .. } => {
                if let TermKind::Produce {
                    operation: Producer::Soac(op @ SoacOp::Scatter { .. }),
                    ..
                } = &rhs.kind
                {
                    return op;
                }
                t = body;
            }
            other => panic!("no scatter SOAC in body; got {other:?}"),
        }
    }
}

// `scatter(dest, is, vs)` lowers to a `Scatter` carrying the identity envelope
// `λ(i, v) → (i, v)` over `inputs = [is, vs]`. Map→scatter fusion later composes
// producers into this envelope, so its exact shape is load-bearing.
#[test]
fn plain_scatter_carries_identity_envelope() {
    let program = compile_to_tlc_raw(
        r#"
def N:i32 = 5
entry rasterize(positions: []vec4f32,
                fb: []vec4f32) () =
  let pts  = positions[0..N] in
  let idxs = map(|p:vec4f32| i32.f32(p.y) * 512 + i32.f32(p.x), pts) in
  let vals = map(|p:vec4f32| @[1.0, 1.0, 1.0, 1.0], pts) in
  let _ = scatter(fb, idxs, vals) in ()
"#,
    );
    let body = find_def_body(&program, "rasterize");
    let SoacOp::Scatter { lam, inputs, .. } = find_scatter(body) else {
        unreachable!("find_scatter returns a Scatter")
    };

    // Two raw inputs: the index array and the value array.
    assert_eq!(inputs.len(), 2, "plain scatter keeps [indices, values]");

    // Identity envelope: two params, returning the 2-tuple of those same params.
    assert_eq!(lam.lam.params.len(), 2, "envelope takes (i, v)");
    assert_eq!(
        lam.data,
        (),
        "pre-defunctionalization envelope has no capture payload"
    );
    assert!(
        matches!(
            program.destinations().ty(&lam.lam.destination).unwrap(),
            Type::Constructed(TypeName::Tuple(2), _)
        ),
        "envelope returns a 2-tuple, got {:?}",
        program.destinations().ty(&lam.lam.destination).unwrap()
    );
    let i_sym = lam.lam.params[0].0;
    let v_sym = lam.lam.params[1].0;
    match &lam.lam.body.kind {
        TermKind::Produce {
            operation: Producer::Product(parts),
            ..
        } => {
            assert_eq!(parts.len(), 2, "body is the pair (i, v)");
            assert!(
                matches!(&parts[0].kind, TermKind::Var(VarRef::Symbol(s)) if *s == i_sym),
                "tuple slot 0 is the index param"
            );
            assert!(
                matches!(&parts[1].kind, TermKind::Var(VarRef::Symbol(s)) if *s == v_sym),
                "tuple slot 1 is the value param"
            );
        }
        other => panic!("identity envelope body must be a 2-tuple, got {other:?}"),
    }
}

#[test]
fn loop_initializer_and_domain_resolve_before_shadowing_binders() {
    let program = compile_to_tlc_raw(
        r#"
def preserve(x: i32) i32 =
  loop x = x for i < x do x
"#,
    );
    let (inner, params) = extract_lambda_params_ref(find_def_body(&program, "preserve"));
    let outer_x = params[0].0;
    let TermKind::Loop {
        loop_var,
        init,
        kind: LoopKind::ForRange { bound, .. },
        body,
        ..
    } = &inner.kind
    else {
        panic!("expected range loop, got {:?}", inner.kind);
    };

    assert_ne!(
        *loop_var, outer_x,
        "the loop binder must shadow with a fresh SymbolId"
    );
    assert!(
        matches!(&init.kind, TermKind::Var(VarRef::Symbol(symbol)) if *symbol == outer_x),
        "initializer must reference the outer x: {:?}",
        init.kind
    );
    assert!(
        matches!(&bound.kind, TermKind::Var(VarRef::Symbol(symbol)) if *symbol == outer_x),
        "iteration bound must reference the outer x: {:?}",
        bound.kind
    );
    assert!(
        matches!(&body.kind, TermKind::Var(VarRef::Symbol(symbol)) if *symbol == *loop_var),
        "loop body must reference the loop-carried x: {:?}",
        body.kind
    );
}
