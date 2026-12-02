use super::super::SoacOp;
use super::{analyze, build, AnalysisState, Origin, VarRef};
use crate::ast_type_holes;
use crate::builtins;
use crate::compile_thru_frontend;
use crate::compile_thru_tlc;
use crate::error;
use crate::tlc::Producer;
use crate::tlc::{self, Program, Term, TermKind};
use crate::types;

use crate::SymbolId;
use crate::SymbolTable;

#[test]
fn origin_mutability() {
    assert!(Origin::Fresh.is_mutable());
    assert!(Origin::UniqueParam.is_mutable());
    assert!(Origin::Entry.is_mutable());
    assert!(Origin::BorrowedMutableElement.is_mutable());
    assert!(!Origin::NonUniqueParam.is_mutable());
    assert!(!Origin::Borrowed.is_mutable());
}

#[test]
fn empty_model_lookups() {
    let model = AnalysisState::new();
    assert!(model.var_to_owner.is_empty());
    assert!(model.origins.is_empty());
    assert!(model.uses.is_empty());
    assert!(model.kills.is_empty());
    assert!(model.defs.is_empty());
    assert!(model.live_out.is_empty());
}

fn compile_to_tlc(source: &str) -> tlc::stage::PartialEvaled {
    let type_checked = compile_thru_frontend(source).expect("type_check");
    let program = ast_type_holes::reject_type_holes(type_checked).expect("type holes");
    let program = tlc::lower_from_ast(program).expect("lower_from_ast");
    let program = tlc::validate_ownership(program).expect("validate_ownership");
    tlc::partial_eval(program)
}

fn find_def<'a, Tag, F: tlc::Family, GlobalContext>(
    program: &'a Program<Tag, F, GlobalContext>,
    name: &str,
) -> &'a tlc::Def<F> {
    program
        .defs
        .iter()
        .find(|d| program.symbols.get(d.name).map(|s| s.as_str()) == Some(name))
        .unwrap_or_else(|| panic!("no def named {name}"))
}

fn param_origin(
    model: &AnalysisState,
    def: &tlc::Def<tlc::run::UnpinnedPolymorphic>,
    param_index: usize,
) -> Origin {
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!("def body is not a lambda"),
    };
    let (sym, _) = lam.params[param_index];
    let owner = model.owner_of(sym).expect("expected non-copy param to have an owner");
    model.origin(owner).expect("owner should have an origin")
}

#[test]
fn unique_param_origin_is_unique_param() {
    let program = compile_to_tlc(
        r#"
def f(a: *[4]i32) i32 = a[0]
"#,
    );
    let model = build(&program);
    let def = find_def(&program, "f");
    assert_eq!(param_origin(&model, def, 0), Origin::UniqueParam);
}

#[test]
fn non_unique_array_param_origin_is_non_unique_param() {
    let program = compile_to_tlc(
        r#"
def f(a: [4]i32) i32 = a[0]
"#,
    );
    let model = build(&program);
    let def = find_def(&program, "f");
    assert_eq!(param_origin(&model, def, 0), Origin::NonUniqueParam);
}

#[test]
fn copy_param_has_no_owner() {
    let program = compile_to_tlc(
        r#"
def f(x: i32) i32 = x + 1
"#,
    );
    let model = build(&program);
    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!("def body is not a lambda"),
    };
    let (sym, _) = lam.params[0];
    assert!(model.owner_of(sym).is_none());
}

/// Build a Let term by hand and run `build` on a synthesized program.
/// Bypasses partial_eval, which would otherwise inline trivial
/// `let x = y in body` aliases away before they reach our pass.
fn synth_program_with_alias_let() -> (tlc::stage::PartialEvaled, SymbolId, SymbolId) {
    use crate::ast::{Span, TypeName};
    use crate::tlc::{Def, DefMeta, Lambda, Term, TermIdSource, TermKind};
    use polytype::Type;

    let mut symbols = SymbolTable::new();
    let mut ids = TermIdSource::new();

    let f_sym = symbols.alloc("f".to_string());
    let a_sym = symbols.alloc("a".to_string());
    let b_sym = symbols.alloc("b".to_string());

    // Type: *[4]i32  —  Unique(Array<i32>)
    let i32_ty = Type::Constructed(TypeName::Int(32), vec![]);
    let arr_ty = Type::Constructed(
        TypeName::Array,
        vec![
            i32_ty.clone(),
            Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
            Type::Variable(0),
            types::no_buffer(),
        ],
    );
    // `*` is a signature diet now, not part of the type; the consuming
    // contract is set on the def's `param_diets` below.
    let unique_arr_ty = arr_ty.clone();

    // Body: Let b = a in 0    (rhs `a` aliases `b`; `0` body keeps test trivial)
    let var_a = Term {
        id: ids.next_id(),
        ty: unique_arr_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Var(VarRef::Symbol(a_sym)),
    };
    let body_zero = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let let_term = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Let {
            name: b_sym,
            name_ty: unique_arr_ty.clone(),
            rhs: Box::new(var_a),
            body: Box::new(body_zero),
        },
    };

    let lam_body_id = let_term.id;
    let lambda = {
        let destination = ids.destinations.alloc((i32_ty.clone()).clone());
        Lambda {
            params: vec![(a_sym, unique_arr_ty.clone())],
            body: Box::new(let_term),
            destination,
        }
    };
    let lambda_term = Term {
        id: ids.next_id(),
        ty: Type::Constructed(TypeName::Arrow, vec![unique_arr_ty, i32_ty]),
        span: Span::generated(),
        kind: TermKind::Lambda(lambda),
    };

    let def = Def {
        data: tlc::data::PolymorphicDefinition { scheme: None },
        name: f_sym,
        package: None,
        ty: lambda_term.ty.clone(),
        body: lambda_term,
        meta: DefMeta::Function,
        arity: 1,
        param_diets: vec![types::Diet::Leaf(true)],
        return_diet: types::Diet::observing(),
    };
    let program = Program::from_parts(
        vec![def],
        symbols,
        ids,
        tlc::context::TransformedGlobal {
            known_defs: Default::default(),
            auto_storage_binding_ids: Default::default(),
        },
    );
    let _ = lam_body_id; // silence unused (kept for documentation)
    (program, a_sym, b_sym)
}

#[test]
fn let_aliases_existing_owner() {
    let (program, a_sym, b_sym) = synth_program_with_alias_let();
    let model = build(&program);

    let a_owner = model.owner_of(a_sym).expect("`a` should have an owner");
    let b_owner = model.owner_of(b_sym).expect("`b` should have an owner");
    assert_eq!(a_owner, b_owner, "alias-let should share owner");

    // No defs anywhere — `b` aliases existing owner, never allocates fresh.
    assert!(
        model.defs.values().all(|s| s.is_empty()),
        "alias-let should not record a fresh owner under defs"
    );

    // Origin should be UniqueParam (inherited from `a`).
    assert_eq!(model.origin(a_owner), Some(super::Origin::UniqueParam));
}

#[test]
fn app_with_unique_arg_records_kill() {
    let program = compile_to_tlc(
        r#"
def consume(x: *[4]i32) i32 = x[0]
def main(a: *[4]i32) i32 = consume(a)
"#,
    );
    let model = build(&program);

    let main_def = find_def(&program, "main");
    let lam = match &main_def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[0].0).unwrap();

    // The `consume(a)` App must record a kill of `a`'s owner.
    let killed_anywhere = model.kills.values().any(|set| set.contains(&a_owner));
    assert!(
        killed_anywhere,
        "expected `a`'s owner to be killed by the consume(a) App"
    );
}

#[test]
fn app_with_non_unique_arg_records_no_kill() {
    let program = compile_to_tlc(
        r#"
def borrow(x: [4]i32) i32 = x[0]
def main(a: *[4]i32) i32 = borrow(a)
"#,
    );
    let model = build(&program);

    let main_def = find_def(&program, "main");
    let lam = match &main_def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[0].0).unwrap();

    // borrow takes T (no `*`) — no kill recorded for `a`.
    let killed_anywhere = model.kills.values().any(|set| set.contains(&a_owner));
    assert!(
        !killed_anywhere,
        "expected no kill — borrow takes a non-unique parameter"
    );
}

#[test]
fn soac_element_param_gets_borrowed_mutable_element_when_non_copy() {
    // Map over a 2D array — the lambda's element param has type [4]i32
    // (non-copy), so it should be tracked as a per-iteration view of a
    // mutable input.
    let program = compile_to_tlc(
        r#"
def f(rows: *[3][4]i32) [3][4]i32 = map(|row| row, rows)
"#,
    );
    let model = build(&program);

    let elem_count =
        model.origins.values().filter(|o| **o == super::Origin::BorrowedMutableElement).count();
    let unique_count = model.origins.values().filter(|o| **o == super::Origin::UniqueParam).count();
    assert!(unique_count >= 1, "expected at least one UniqueParam owner");
    assert!(
        elem_count >= 1,
        "expected at least one BorrowedMutableElement owner for the SOAC element param"
    );
}

#[test]
fn var_use_recorded_for_tracked_owner() {
    let program = compile_to_tlc(
        r#"
def f(a: *[4]i32) i32 = a[0]
"#,
    );
    let model = build(&program);

    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let owner = model.owner_of(lam.params[0].0).unwrap();

    // Some term in the body must record `owner` as a use.
    let used_anywhere = model.uses.values().any(|set| set.contains(&owner));
    assert!(used_anywhere, "expected owner of `a` to appear in a uses set");
}

// =============================================================================
// Backward liveness
// =============================================================================

/// Locate the App term whose func is a `Var` resolving to any of the
/// given names. Accepts both array_with intrinsic variants so the
/// helper works whether or not promotion has fired.
fn find_app_call_to<'a>(
    body: &'a Term,
    names: &[&str],
    program: &tlc::stage::PartialEvaled,
) -> Option<&'a Term> {
    fn func_matches(t: &Term, names: &[&str], program: &tlc::stage::PartialEvaled) -> bool {
        match &t.kind {
            TermKind::Var(VarRef::Symbol(sym)) => {
                program.symbols.get(*sym).map(|s| names.contains(&s.as_str())).unwrap_or(false)
            }
            TermKind::Var(VarRef::Builtin { id, .. }) => {
                let def = builtins::by_id(*id);
                names.contains(&def.raw.surface_name)
                    || def.intrinsic_source_names().iter().any(|n| names.contains(n))
                    || def.impl_source_names().iter().any(|n| names.contains(n))
            }
            _ => false,
        }
    }
    fn walk<'a>(t: &'a Term, names: &[&str], program: &tlc::stage::PartialEvaled) -> Option<&'a Term> {
        if let TermKind::Produce {
            operation: Producer::Call { func, args },
            ..
        } = &t.kind
        {
            if func_matches(func, names, program) {
                return Some(t);
            }
            if let Some(hit) = walk(func, names, program) {
                return Some(hit);
            }
            for a in args {
                if let Some(hit) = walk(a, names, program) {
                    return Some(hit);
                }
            }
            return None;
        }
        match &t.kind {
            TermKind::Let { rhs, body, .. } => {
                walk(rhs, names, program).or_else(|| walk(body, names, program))
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => walk(cond, names, program)
                .or_else(|| walk(then_branch, names, program))
                .or_else(|| walk(else_branch, names, program)),
            TermKind::Lambda(lam) => walk(&lam.body, names, program),
            TermKind::Loop {
                init,
                init_bindings,
                body,
                ..
            } => {
                if let Some(hit) = walk(init, names, program) {
                    return Some(hit);
                }
                for (_, _, e) in init_bindings {
                    if let Some(hit) = walk(e, names, program) {
                        return Some(hit);
                    }
                }
                walk(body, names, program)
            }
            _ => None,
        }
    }
    walk(body, names, program)
}

const ARRAY_WITH_INTRINSICS: &[&str] = &["_w_intrinsic_array_with", "_w_intrinsic_array_with_inplace"];

#[test]
fn liveness_dead_after_array_with_when_source_is_last_use() {
    // a is used only inside the array_with — should not appear in
    // live_out at the array_with's term.
    let program = compile_to_tlc(
        r#"
def f(a: *[4]i32) *[4]i32 = a with [0] = 1
"#,
    );
    let model = analyze(&program).unwrap();

    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[0].0).unwrap();

    let aw = find_app_call_to(&lam.body, ARRAY_WITH_INTRINSICS, &program)
        .expect("expected an array_with call in f's body");
    let live = model.live_out.get(&aw.id).expect("live_out missing");
    assert!(
        !live.contains(&a_owner),
        "expected `a`'s owner to be dead-after the array_with (live={:?})",
        live
    );
}

#[test]
fn liveness_alive_after_array_with_when_source_used_after() {
    // Non-unique source: `with` makes a fresh copy, doesn't consume.
    // The else-branch returns `a`, so liveness must report `a` as
    // live at the array_with's term. The promotion check would also
    // reject because `a`'s origin is NonUniqueParam, but we're
    // testing the liveness fact independently.
    let program = compile_to_tlc(
        r#"
def f(a: [4]i32, k: i32) [4]i32 =
    let b = a with [0] = 1 in
    if k > 0 then b else a
"#,
    );
    let model = analyze(&program).unwrap();

    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[0].0).unwrap();

    let aw =
        find_app_call_to(&lam.body, ARRAY_WITH_INTRINSICS, &program).expect("expected an array_with call");
    let live = model.live_out.get(&aw.id).expect("live_out missing");
    assert!(
        live.contains(&a_owner),
        "expected `a`'s owner live after the array_with (else branch returns it); live={:?}",
        live
    );
}

#[test]
fn liveness_kill_inside_one_branch_does_not_leak_to_other() {
    // Else branch consumes `a`; then-branch reads `a[0]` without
    // consuming. After the if the function returns, so live_out at
    // the if = ∅. At the consume call (in else), live_out = ∅
    // (else's tail) — confirms the kill site sees no surviving uses.
    // At the if's own term, live_out = ∅ (function exit). Live_in at
    // the if's cond should still include `a`'s owner because both
    // branches reference it.
    let program = compile_to_tlc(
        r#"
def consume(x: *[4]i32) i32 = x[0]
def f(cond: bool, a: *[4]i32) i32 =
    if cond then a[0] else consume(a)
"#,
    );
    let model = analyze(&program).unwrap();

    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[1].0).unwrap();

    let body_live = model.live_out.get(&lam.body.id).unwrap();
    assert!(body_live.is_empty(), "function body's live_out should be ∅");

    let consume_call = find_app_call_to(&lam.body, &["consume"], &program)
        .expect("expected a consume call in the else branch");
    let live = model.live_out.get(&consume_call.id).expect("live_out missing");
    assert!(
        !live.contains(&a_owner),
        "expected `a` dead after consume(a) — nothing in its branch's tail uses it; live={:?}",
        live
    );
}

#[test]
fn liveness_loop_body_use_propagates_via_fixed_point() {
    // Read `a` inside a for-loop body without consuming. The body
    // re-iterates and reads `a` again on each pass, so `a`'s owner
    // must be live across the body — that's the fixed-point's job.
    let program = compile_to_tlc(
        r#"
def f(a: [4]i32, n: i32) i32 =
    loop acc = 0 for i < n do
        acc + a[i]
"#,
    );
    let model = analyze(&program).unwrap();

    let def = find_def(&program, "f");
    let lam = match &def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let a_owner = model.owner_of(lam.params[0].0).unwrap();

    // Find the loop term inside the body. (The Lambda body's first
    // term should be the Loop — partial_eval can't strip it.)
    let loop_term = match &lam.body.kind {
        TermKind::Loop { .. } => &lam.body,
        _ => {
            // If the body is a Let or wrapper, drill in. Conservative:
            // walk via the structured matcher we already have.
            panic!("expected a loop at the body's top level");
        }
    };
    let loop_live = model.live_out.get(&loop_term.id).expect("loop live_out");

    // Outer caller has nothing live after the loop returns (function
    // exits with the loop's value), so loop_live is ∅ at the loop's
    // OWN site. The interesting fact is inside the body: the body's
    // live_in must contain `a`'s owner (uses on every iteration).
    assert!(
        loop_live.is_empty(),
        "loop's outer live_out should be ∅; got {:?}",
        loop_live
    );

    // Verify `a`'s owner appears in some live_out inside the body —
    // the fixed-point should have propagated it.
    let any_alive = model.live_out.values().any(|set| set.contains(&a_owner));
    assert!(
        any_alive,
        "expected `a`'s owner to be live somewhere inside the loop body via fixed-point"
    );
}

// =============================================================================
// Use-after-move diagnostics — exercise `tlc::ownership::check`
// =============================================================================

/// Run the front-end through to the point where ownership analysis
/// can be invoked, then return whether the program has a
/// use-after-move violation.
fn has_use_after_move(source: &str) -> bool {
    let type_checked = compile_thru_frontend(source).expect("type_check");
    let program = ast_type_holes::reject_type_holes(type_checked).expect("type holes");
    let program = tlc::lower_from_ast(program).expect("lower_from_ast");
    super::check(&program).is_err()
}

#[test]
fn no_error_simple_arithmetic() {
    assert!(!has_use_after_move(r#"def main(x: i32) i32 = x + 1"#));
}

#[test]
fn use_after_move_consume_then_use() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: *[4]i32) i32 =
    let _ = consume(arr) in
    arr[0]
"#;
    assert!(has_use_after_move(source));
}

#[test]
fn while_conditions_observe_captured_values_on_each_iteration() {
    let program = compile_to_tlc("def main(a: [4]i32) i32 = loop i = 0 while a[0] > i do i + 1");
    let model = analyze(&program).unwrap();
    let (body, parameters) = tlc::extract_lambda_params_ref(&find_def(&program, "main").body);
    let owner = model.owner_of(parameters[0].0).unwrap();
    let mut checked = false;
    body.walk(&mut |term: &Term| {
        if let TermKind::Loop { body, .. } = &term.kind {
            assert!(
                model.live_out[&body.id].contains(&owner),
                "the next condition still needs a"
            );
            checked = true;
        }
        tlc::WalkDecision::Recurse
    });
    assert!(checked);
}

#[test]
fn consuming_call_rejects_observing_parameter_origin() {
    // Shape checking alone cannot distinguish a fresh local array from an
    // observing parameter of the same `T`. The ownership model can: a
    // NonUniqueParam is retained by the caller and must not be consumed.
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: [4]i32) i32 = consume(arr)
"#;
    assert!(
        has_use_after_move(source),
        "an observing function parameter must not satisfy a consuming call",
    );
}

#[test]
fn consuming_call_accepts_fresh_local_origin() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main: i32 =
    let arr = [1, 2, 3, 4] in
    consume(arr)
"#;
    assert!(
        !has_use_after_move(source),
        "a fresh alias-free local should satisfy a consuming call",
    );
}

#[test]
fn tuple_literal_cannot_launder_observing_storage() {
    let source = r#"
def consume_pair(p: (*[4]i32, i32)) i32 = p.0[0]
def main(a: [4]i32) i32 = consume_pair((a, 0))
"#;
    assert!(
        has_use_after_move(source),
        "an observing array remains observing when wrapped in a tuple",
    );
}

#[test]
fn mixed_unique_result_retains_observing_component_alias() {
    let source = r#"
def mixed(x: [4]i32, y: *[4]i32) (*[4]i32, [4]i32) = (y, x)
def consume_pair(p: (*[4]i32, [4]i32)) i32 = p.0[0]
def main(x: [4]i32, y: *[4]i32) i32 = consume_pair(mixed(x, y))
"#;
    assert!(
        has_use_after_move(source),
        "a nested unique result must not make its observing sibling consumable",
    );
}

#[test]
fn mixed_result_projections_keep_component_ownership_separate() {
    let sibling_use = r#"
def mixed(x: [4]i32, y: *[4]i32) (*[4]i32, [4]i32) = (y, x)
def consume(a: *[4]i32) i32 = a[0]
def main(x: [4]i32, y: *[4]i32) i32 =
    let p = mixed(x, y) in
    let _ = consume(p.0) in
    p.1[0]
"#;
    assert!(
        !has_use_after_move(sibling_use),
        "consuming the unique component must not consume its observing sibling",
    );

    let consumed_component_reuse = r#"
def mixed(x: [4]i32, y: *[4]i32) (*[4]i32, [4]i32) = (y, x)
def consume(a: *[4]i32) i32 = a[0]
def main(x: [4]i32, y: *[4]i32) i32 =
    let p = mixed(x, y) in
    let _ = consume(p.0) in
    p.0[0]
"#;
    assert!(
        has_use_after_move(consumed_component_reuse),
        "the consumed component itself must still be dead",
    );
}

#[test]
fn record_update_preserves_field_aliases() {
    let prefix = "type state = { a: [4]i32, b: [4]i32 }
        def consume(xs: *[4]i32) i32 = xs[0]
        def main(x: *[4]i32, y: *[4]i32, z: *[4]i32) i32 =
          let original = { a = x, b = y } in
          let next = original with a = z in
          let n = consume(next.a) in ";
    let allowed = format!("{prefix} original.a[0] + next.b[0] + n");
    let typed = ast_type_holes::reject_type_holes(compile_thru_frontend(&allowed).unwrap()).unwrap();
    let program = tlc::lower_from_ast(typed).unwrap();
    super::check(&program).expect("replacing a field must detach the old field's owner");
    assert!(
        !has_use_after_move(&format!(
            "{} original.a[0] + next.b[0] + n",
            prefix.replace("with a = z", "with a = [1, 2, 3, 4]")
        )),
        "a newly allocated replacement field must retain fresh ownership"
    );
    assert!(
        has_use_after_move(&format!("{prefix} z[0] + n")),
        "the replacement retains its owner's identity"
    );
    let source = prefix.replace("consume(next.a)", "consume(next.b)");
    assert!(
        has_use_after_move(&format!("{source} original.b[0] + n")),
        "unchanged fields still alias the original"
    );
}

#[test]
fn allocating_expressions_may_feed_consuming_parameters() {
    let map_result = r#"
def consume(a: *[4]i32) i32 = a[0]
def main(a: [4]i32) i32 = consume(map(|x: i32| x + 1, a))
"#;
    assert!(!has_use_after_move(map_result), "map allocates a fresh result");

    let helper_result = r#"
def consume(a: *[4]i32) i32 = a[0]
def update(a: *[4]i32) *[4]i32 = a with [0] = 1
def main(a: *[4]i32) i32 = consume(update(a))
"#;
    assert!(
        !has_use_after_move(helper_result),
        "a helper's top-level unique result is alias-free",
    );

    let conditional_result = r#"
def consume(a: *[4]i32) i32 = a[0]
def update(a: *[4]i32) *[4]i32 = a with [0] = 1
def main(c: bool, a: *[4]i32, b: *[4]i32) i32 =
    consume(if c then update(a) else update(b))
"#;
    assert!(
        !has_use_after_move(conditional_result),
        "an if whose branches are alias-free remains alias-free",
    );
}

#[test]
fn storage_image_with_threads_linear_handle() {
    let source = r#"
def update_twice(img: *storage_image, xy: vec2i32, color: vec4f32) *storage_image =
    let img = img with [xy] = color in
    img with [xy] = color
"#;
    assert!(
        !has_use_after_move(source),
        "threading the returned storage-image handle through another update is valid",
    );
}

#[test]
fn storage_image_with_rejects_old_handle_reuse() {
    let source = r#"
def bad(img: *storage_image, xy: vec2i32, color: vec4f32) *storage_image =
    let next = img with [xy] = color in
    img with [xy] = color
"#;
    assert!(
        has_use_after_move(source),
        "using the old image handle after an update must be rejected",
    );
}

#[test]
fn storage_image_with_result_must_be_threaded() {
    let source = r#"
def bad(img: *storage_image, xy: vec2i32, color: vec4f32) () =
    let _ = img with [xy] = color in
    ()
"#;
    assert!(
        has_use_after_move(source),
        "dropping the returned image handle must be rejected",
    );
}

#[test]
fn storage_image_with_inline_tuple_projection_must_not_drop_handle() {
    let source = r#"
def bad(img: *storage_image, xy: vec2i32, color: vec4f32) i32 =
    (img with [xy] = color, 5).1
"#;
    assert!(
        has_use_after_move(source),
        "inline image updates must not be droppable through tuple projection",
    );
}

#[test]
fn storage_image_with_named_handle_may_be_observed() {
    let source = r#"
def read_after_write(img: *storage_image, xy: vec2i32, color: vec4f32) vec4f32 =
    let img2 = img with [xy] = color in
    image_load(img2, xy)
"#;
    assert!(
        !has_use_after_move(source),
        "observing the next storage-image handle with image_load should count as threading",
    );
}

#[test]
fn storage_image_with_inline_handle_may_be_observed() {
    let source = r#"
def read_after_write(img: *storage_image, xy: vec2i32, color: vec4f32) vec4f32 =
    image_load(img with [xy] = color, xy)
"#;
    assert!(
        !has_use_after_move(source),
        "inline observation through image_load should be accepted consistently with named handles",
    );
}

#[test]
fn storage_image_with_rejects_observing_handle() {
    let source = r#"
def bad(img: storage_image, xy: vec2i32, color: vec4f32) storage_image =
    img with [xy] = color
"#;
    assert!(
        has_use_after_move(source),
        "an observing storage_image parameter must not satisfy a linear update",
    );
}

#[test]
fn storage_image_with_rejects_soac_body() {
    let source = r#"
def bad(img: *storage_image, xs: [4]i32, color: vec4f32) [4]i32 =
    map(|x: i32| let _ = img with [@[x, 0]] = color in x, xs)
"#;
    assert!(
        has_use_after_move(source),
        "linear image updates are serial-only in v1",
    );
}

#[test]
fn globals_may_be_freely_observed() {
    // Globals are non-consumable observing values (they have no owner),
    // so referencing one in any position is fine as long as it is never
    // consumed — the consumption checks below are what keep it sound.
    let index_base = r#"
def table: [4]i32 = [1, 2, 3, 4]
def main(i: i32) i32 = table[i]
"#;
    assert!(
        !has_use_after_move(index_base),
        "observing a global via index is fine"
    );

    let let_then_observe = r#"
def table: [4]i32 = [1, 2, 3, 4]
def main(i: i32) i32 = let t = table in t[i]
"#;
    assert!(
        !has_use_after_move(let_then_observe),
        "let-binding a global and observing it is fine",
    );

    let returned_then_observed = r#"
def table: [4]i32 = [1, 2, 3, 4]
def get(i: i32) [4]i32 = table
def main(i: i32) i32 = get(i)[i]
"#;
    assert!(
        !has_use_after_move(returned_then_observed),
        "returning a global as a non-unique result and observing it is fine",
    );
}

#[test]
fn globals_cannot_be_consumed() {
    let direct = r#"
def table: [4]i32 = [1, 2, 3, 4]
def consume(a: *[4]i32) i32 = a[0]
def main(i: i32) i32 = consume(table)
"#;
    assert!(has_use_after_move(direct), "a global has no owner to surrender");

    let via_let = r#"
def table: [4]i32 = [1, 2, 3, 4]
def consume(a: *[4]i32) i32 = a[0]
def main(i: i32) i32 = let t = table in consume(t)
"#;
    assert!(
        has_use_after_move(via_let),
        "a let-bound global is borrowed, not consumable"
    );
}

#[test]
fn call_result_aliasing_global_storage_is_not_consumable() {
    let source = r#"
def table: [4]i32 = [1, 2, 3, 4]
def get(i: i32) [4]i32 = table
def consume(a: *[4]i32) i32 = a[0]
def main(i: i32) i32 = consume(get(i))
"#;
    assert!(
        has_use_after_move(source),
        "a call result reaching a top-level constant must not be consumable",
    );
}

#[test]
fn zero_trip_loop_result_keeps_init_alias() {
    let source = r#"
def table: [4]i32 = [1, 2, 3, 4]
def consume(a: *[4]i32) i32 = a[0]
def main(c: bool) i32 =
    consume(loop x = table while c do map(|v: i32| v, x))
"#;
    assert!(
        has_use_after_move(source),
        "with zero trips the consumed value IS the loop's init",
    );
}

#[test]
fn control_flow_join_keeps_unannotated_parameter_observing() {
    let source = r#"
def f(x, y: *[4]i32, c: bool) [4]i32 =
    if c then x else y

def main(obs: [4]i32, own: *[4]i32, c: bool) i32 =
    let r = f(obs, own, c) in r[0]
"#;
    assert!(
        !has_use_after_move(source),
        "an if branch carries no uniqueness, so `x` stays observing and \
         an observing caller argument is accepted",
    );
}

#[test]
fn observing_return_rejected_by_ownership() {
    // A `*` return must be freshly allocated or a consumed parameter;
    // returning an observing parameter directly is rejected.
    let observing_param = r#"
def bad(x: [4]i32) *[4]i32 = x
def main(y: [4]i32) i32 = bad(y)[0]
"#;
    assert!(
        has_use_after_move(observing_param),
        "observing param is not alias-free"
    );

    // Unlike the observing case, returning a consumed unique parameter or
    // a freshly allocated value satisfies the contract.
    let consumed_param = r#"
def ok(x: *[4]i32) *[4]i32 = x
def main(x: *[4]i32) i32 = ok(x)[0]
"#;
    assert!(
        !has_use_after_move(consumed_param),
        "a consumed unique param is alias-free"
    );

    let fresh = r#"
def ok(x: *[4]i32) *[4]i32 = x with [0] = 1
def main(x: *[4]i32) i32 = ok(x)[0]
"#;
    assert!(
        !has_use_after_move(fresh),
        "a freshly updated array is alias-free"
    );
}

#[test]
fn unannotated_parameter_star_return_is_rejected() {
    // `def pass(x) *[4]i32 = x` shape-checks (no uniqueness inference),
    // but the observing parameter cannot satisfy the `*` return.
    let source = r#"
def pass(x) *[4]i32 = x
def main(a: [4]i32) i32 = pass(a)[0]
"#;
    assert!(
        has_use_after_move(source),
        "uniqueness is not inferred; annotate the parameter to consume it",
    );
}

#[test]
fn polymorphic_passthrough_does_not_launder_observing_storage() {
    // A polymorphic function is never instantiated at a unique type, so
    // its result aliases its (observing) argument and cannot be consumed.
    let source = r#"
def id(x) = x
def consume(a: *[4]i32) i32 = a[0]
def main(a: [4]i32) i32 = consume(id(a))
"#;
    assert!(
        has_use_after_move(source),
        "id(a) aliases the observing argument a; consuming it is illegal",
    );
}

#[test]
fn compile_pipeline_checks_consumption_before_optimization() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: [4]i32) i32 = consume(arr)
"#;
    let error = match compile_thru_tlc(source) {
        Ok(_) => panic!("compile must reject observing consumption"),
        Err(error) => error,
    };
    assert!(matches!(error, error::CompilerError::AliasError(_, _)));
}

#[test]
fn use_after_move_via_let_alias() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: *[4]i32) i32 =
    let alias = arr in
    let _ = consume(arr) in
    alias[0]
"#;
    assert!(has_use_after_move(source));
}

#[test]
fn copy_type_no_use_after_move() {
    let source = r#"
def main(x: i32) i32 =
    let y = x in
    let z = x in
    y + z
"#;
    assert!(!has_use_after_move(source));
}

// Inner shadowed `x` is its own owner; the outer `x` is untouched
// by `consume(inner_x)`. The TLC transformer's `LetIn` arm
// snapshots and restores `scope` around the body so the inner
// `let x` doesn't leak out and pollute the outer body's `Var(x)`
// resolution.
#[test]
fn shadowing_does_not_violate() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: *[4]i32) i32 =
    let x = arr in
    let result =
        let x = [1, 2, 3, 4] in
        consume(x)
    in
    x[0]
"#;
    assert!(!has_use_after_move(source));
}

#[test]
fn self_aliasing_in_unique_args() {
    // Passing the same backing store to two `*T` parameters in the
    // same call consumes it twice. Sound treatment is to reject.
    let source = r#"
def both(a: *[4]i32, b: *[4]i32) i32 = a[0] + b[0]
def main(arr: *[4]i32) i32 = both(arr, arr)
"#;
    assert!(
        has_use_after_move(source),
        "passing arr to two `*T` params in one call should be rejected"
    );
}

#[test]
fn lambda_kill_of_capture() {
    // Lambdas may be invoked any number of times. A body that kills
    // a captured store turns one consumption into N. Sound treatment
    // is to reject any kill of a capture.
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: *[4]i32) i32 =
    let f = |x: i32| consume(arr) in
    f(0) + f(1)
"#;
    assert!(
        has_use_after_move(source),
        "a lambda body that consumes a capture should be rejected"
    );
}

#[test]
fn use_after_move_consume_alias_use_original() {
    let source = r#"
def consume(arr: *[4]i32) i32 = arr[0]
def main(arr: *[4]i32) i32 =
    let alias = arr in
    let _ = consume(alias) in
    arr[0]
"#;
    assert!(has_use_after_move(source));
}

// =============================================================================
// Aliasing intrinsics + Borrowed origin
// =============================================================================

/// Walk `f`'s body looking for a `Let { name, ... }` whose name's
/// symbol resolves to `var_name`, and return that name's owner +
/// origin. Scoping the search inside the named def avoids
/// false-positive matches against prelude symbols with the same
/// surface name.
fn binder_origin(
    program: &tlc::stage::PartialEvaled,
    fn_name: &str,
    var_name: &str,
) -> (super::OwnerId, Origin) {
    fn find_let_sym(t: &Term, var_name: &str, program: &tlc::stage::PartialEvaled) -> Option<SymbolId> {
        if let TermKind::Let { name, .. } = &t.kind {
            if program.symbols.get(*name).map(|s| s.as_str()) == Some(var_name) {
                return Some(*name);
            }
        }
        let mut found = None;
        match &t.kind {
            TermKind::Let { rhs, body, .. } => {
                found =
                    find_let_sym(rhs, var_name, program).or_else(|| find_let_sym(body, var_name, program));
            }
            TermKind::Produce {
                operation: Producer::Call { func, args },
                ..
            } => {
                found = find_let_sym(func, var_name, program);
                for a in args {
                    if found.is_some() {
                        break;
                    }
                    found = find_let_sym(a, var_name, program);
                }
            }
            TermKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                found = find_let_sym(cond, var_name, program)
                    .or_else(|| find_let_sym(then_branch, var_name, program))
                    .or_else(|| find_let_sym(else_branch, var_name, program));
            }
            TermKind::Lambda(lam) => {
                found = find_let_sym(&lam.body, var_name, program);
            }
            TermKind::Loop { init, body, .. } => {
                found =
                    find_let_sym(init, var_name, program).or_else(|| find_let_sym(body, var_name, program));
            }
            _ => {}
        }
        found
    }

    let f_def = find_def(program, fn_name);
    let model = build(program);
    let sym = find_let_sym(&f_def.body, var_name, program).unwrap_or_else(|| {
        panic!(
            "no let-binding named `{}` in `{}` (partial_eval may have inlined it)",
            var_name, fn_name
        )
    });
    let owner = model
        .owner_of(sym)
        .unwrap_or_else(|| panic!("`{}` should have an owner in `{}`", var_name, fn_name));
    let origin =
        model.origin(owner).unwrap_or_else(|| panic!("owner of `{}` should have an origin", var_name));
    (owner, origin)
}

#[test]
fn array_index_aliases_base_when_result_is_non_copy() {
    // `let row = grid[i]` — row should share grid's owner because
    // `_w_index` returns a view, not a fresh allocation.
    let program = compile_to_tlc(
        r#"
def f(grid: *[3][4]i32, i: i32) i32 =
    let row = grid[i] in row[0]
"#,
    );
    let model = build(&program);

    let f_def = find_def(&program, "f");
    let lam = match &f_def.body.kind {
        TermKind::Lambda(l) => l,
        _ => panic!(),
    };
    let grid_sym = lam.params[0].0;
    let grid_owner = model.owner_of(grid_sym).unwrap();

    let row_sym = program
        .symbols
        .iter()
        .find_map(|(s, n)| if n == "row" { Some(*s) } else { None })
        .expect("symbol `row` not found");
    let row_owner = model.owner_of(row_sym).expect("`row` should have an owner");

    assert_eq!(grid_owner, row_owner, "row = grid[i] should alias grid's owner",);
}

#[test]
fn observing_call_result_retains_argument_alias() {
    // A non-unique call result may alias its observing arguments, so `r`
    // shares `arr`'s immutable owner.
    let program = compile_to_tlc(
        r#"
def view(a: [4]i32) [4]i32 = a
def main(arr: [4]i32) i32 =
    let r = view(arr) in r[0]
"#,
    );
    let model = build(&program);
    let (result_owner, origin) = binder_origin(&program, "main", "r");
    let main_lam = match &find_def(&program, "main").body.kind {
        TermKind::Lambda(lam) => lam,
        _ => panic!("main should be a lambda"),
    };
    let arr_owner = model.owner_of(main_lam.params[0].0).expect("arr owner");
    assert_eq!(result_owner, arr_owner);
    assert_eq!(origin, Origin::NonUniqueParam);
}

#[test]
fn unique_returning_call_is_fresh() {
    // A function that declares `*[4]i32` return is fresh by Wyn's
    // uniqueness contract — no inter-procedural analysis required.
    let program = compile_to_tlc(
        r#"
def bump(a: *[4]i32) *[4]i32 = a with [0] = 1
def main(a: *[4]i32) i32 =
    let r = bump(a) in r[0]
"#,
    );
    let (_, origin) = binder_origin(&program, "main", "r");
    assert_eq!(
        origin,
        Origin::Fresh,
        "result of a `*T`-returning call should be Fresh",
    );
}

#[test]
fn array_literal_let_is_fresh() {
    // `_w_array_lit` is a recognized fresh-producer, so promotion
    // stays open downstream. Two distinct indices keep partial_eval
    // from inlining the let away.
    let program = compile_to_tlc(
        r#"
def main(i: i32, j: i32) i32 =
    let arr = [1, 2, 3, 4] in arr[i] + arr[j]
"#,
    );
    let (_, origin) = binder_origin(&program, "main", "arr");
    assert_eq!(origin, Origin::Fresh);
}

#[test]
fn map_element_param_mutable_when_input_unique() {
    // Symmetric to the gap test: map over a `*` 2D array. The
    // element view aliases mutable memory the caller surrendered, so
    // the element param is itself mutable — preserves promotion of
    // an inner `with` inside the body for in-place SOACs.
    //
    // The declared return is `[3][4]i32`, not `*[3][4]i32`, because
    // map's polymorphic signature currently strips `*` at the
    // parameter site, so `map(|row| row, *arr)` infers a non-unique
    // result. Once DPS codegen for in-place SOACs preserves `*` on
    // the output (or the type checker grows uniqueness inference
    // through SOACs), the return type here can become `*[3][4]i32`.
    let program = compile_to_tlc(
        r#"
def main(arr: *[3][4]i32) [3][4]i32 = map(|row| row, arr)
"#,
    );
    let model = build(&program);
    let main_def = find_def(&program, "main");
    fn first_map_elem_param(t: &Term) -> Option<SymbolId> {
        if let TermKind::Produce {
            operation: Producer::Soac(SoacOp::Map { lam, .. }),
            ..
        } = &t.kind
        {
            return Some(lam.lam.params[0].0);
        }
        let mut found = None;
        t.for_each_child(&mut |child| {
            if found.is_none() {
                found = first_map_elem_param(child);
            }
        });
        found
    }
    let row_sym = first_map_elem_param(&main_def.body).expect("expected a Map SOAC");
    let row_owner = model.owner_of(row_sym).expect("row should have an owner");
    let row_origin = model.origin(row_owner).expect("origin");
    assert!(
        row_origin.is_mutable(),
        "map's element param over `*` input should be mutable; got {:?}",
        row_origin,
    );
}

#[test]
fn map_element_param_inherits_input_mutability() {
    // Map over a non-unique 2D array. The element param `row` IS
    // a slot in the caller's `arr` — mutating it would clobber the
    // caller's data. Element-param origin must reflect arr's
    // non-mutability (Borrowed), not bare Fresh.
    let program = compile_to_tlc(
        r#"
def main(arr: [3][4]i32) [3][4]i32 = map(|row| row, arr)
"#,
    );
    let model = build(&program);
    let main_def = find_def(&program, "main");
    // Walk main's body looking for a Soac::Map and inspect its
    // first lambda param's owner.
    fn first_map_elem_param(t: &Term) -> Option<SymbolId> {
        if let TermKind::Produce {
            operation: Producer::Soac(SoacOp::Map { lam, .. }),
            ..
        } = &t.kind
        {
            return Some(lam.lam.params[0].0);
        }
        let mut found = None;
        t.for_each_child(&mut |child| {
            if found.is_none() {
                found = first_map_elem_param(child);
            }
        });
        found
    }
    let row_sym = first_map_elem_param(&main_def.body).expect("expected a Map SOAC in main's body");
    let row_owner = model.owner_of(row_sym).expect("row should have an owner");
    let row_origin = model.origin(row_owner).expect("row owner should have an origin");
    assert!(
        !row_origin.is_mutable(),
        "map's element param over non-unique input should be immutable; got {:?}",
        row_origin,
    );
}

// =============================================================================
// Per-iteration ownership validation
// =============================================================================

#[test]
fn map_body_consuming_fresh_element_param_is_accepted() {
    // Each map iteration receives a distinct element view from a unique
    // input. Alias analysis therefore classifies the element as mutable and
    // permits it to flow to a consuming parameter even though its local
    // surface type is written without `*`.
    let source = r#"
def consume(x: *[4]i32) i32 = x[0]
def main(rows: *[3][4]i32) [3]i32 = map(|row: [4]i32| consume(row), rows)
"#;
    assert!(
        !has_use_after_move(source),
        "a distinct element view from a unique SOAC input should be consumable",
    );
}

// =============================================================================
// Explicit SOAC captures
//
// Captures live on the SoacBody wrapper (alongside the inner Lambda),
// not on the Lambda struct itself. These tests construct a
// SoacOp::Map whose `lam: SoacBody` carries a populated `captures`
// list, then exercise the ownership analysis to confirm capture-kill
// detection and capture-term liveness propagate through.

fn synth_program_with_populated_soac_captures() -> tlc::stage::GeneratedLambdasFolded {
    use crate::ast::{Span, TypeName};
    use crate::tlc::data::{ExplicitCaptures, ExplicitCapturesPayload, ExplicitClosurePayload};
    use crate::tlc::{Def, DefMeta, Lambda, SoacBody, Term, TermIdSource, TermKind};
    use polytype::Type;

    let mut symbols = SymbolTable::new();
    let mut ids = TermIdSource::new();

    let consume_sym = symbols.alloc("consume".to_string());
    let main_sym = symbols.alloc("main".to_string());

    let consume_arg_sym = symbols.alloc("x".to_string());
    let outer_sym = symbols.alloc("outer".to_string());
    let f_sym = symbols.alloc("f".to_string());
    let lambda_param_sym = symbols.alloc("_x".to_string());
    let cap_sym = symbols.alloc("cap".to_string());

    let i32_ty = Type::Constructed(TypeName::Int(32), vec![]);
    let arr_ty = Type::Constructed(
        TypeName::Array,
        vec![
            i32_ty.clone(),
            Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
            Type::Variable(0),
            types::no_buffer(),
        ],
    );
    let unique_arr_ty = arr_ty.clone();
    let consume_ty = Type::Constructed(TypeName::Arrow, vec![unique_arr_ty.clone(), i32_ty.clone()]);

    let consume_body = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let consume_lam = {
        let destination = ids.destinations.alloc((i32_ty.clone()).clone());
        Lambda {
            params: vec![(consume_arg_sym, unique_arr_ty.clone())],
            body: Box::new(consume_body),
            destination,
        }
    };
    let consume_lam_term = Term {
        id: ids.next_id(),
        ty: consume_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Lambda(consume_lam),
    };
    let consume_def = Def {
        data: (),
        name: consume_sym,
        package: None,
        ty: consume_ty.clone(),
        body: consume_lam_term,
        meta: DefMeta::Function,
        arity: 1,
        param_diets: vec![types::Diet::Leaf(true)],
        return_diet: types::Diet::observing(),
    };

    let var_consume = Term {
        id: ids.next_id(),
        ty: consume_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Var(VarRef::Symbol(consume_sym)),
    };
    let var_cap = Term {
        id: ids.next_id(),
        ty: unique_arr_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Var(VarRef::Symbol(cap_sym)),
    };
    let consume_call = {
        let destination = ids.destinations.alloc((i32_ty.clone()).clone());
        Term {
            id: ids.next_id(),
            ty: i32_ty.clone(),
            span: Span::generated(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Call {
                    func: Box::new(var_consume),
                    args: vec![var_cap],
                },
            },
        }
    };

    let var_outer = Term {
        id: ids.next_id(),
        ty: unique_arr_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Var(VarRef::Symbol(outer_sym)),
    };

    let lambda = {
        let destination = ids.destinations.alloc((i32_ty.clone()).clone());
        Lambda {
            params: vec![(lambda_param_sym, i32_ty.clone())],
            body: Box::new(consume_call),
            destination,
        }
    };

    let zero_lit = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let one_lit = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("1".to_string()),
    };
    let range_input = tlc::ArrayExpr::Range {
        start: Box::new(zero_lit),
        len: Box::new(one_lit),
        step: None,
    };

    // SoacBody carries (cap_sym, *[4]i32, Var(outer_sym)) — the capture
    // local plus the outer term that supplies its value at SOAC creation.
    let map_term = {
        let destination = ids.destinations.alloc(
            (Type::Constructed(
                TypeName::Array,
                vec![
                    i32_ty.clone(),
                    Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
                    Type::Variable(0),
                    types::no_buffer(),
                ],
            ))
            .clone(),
        );
        Term {
            id: ids.next_id(),
            ty: Type::Constructed(
                TypeName::Array,
                vec![
                    i32_ty.clone(),
                    Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
                    Type::Variable(0),
                    types::no_buffer(),
                ],
            ),
            span: Span::generated(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Soac(SoacOp::Map {
                    lam: SoacBody {
                        lam: lambda,
                        data: ExplicitCaptures {
                            captures: vec![(cap_sym, unique_arr_ty.clone(), var_outer)],
                        },
                    },
                    inputs: vec![range_input],
                }),
            },
        }
    };

    let inner_let_body = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let inner_let = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Let {
            name: f_sym,
            name_ty: Type::Constructed(
                TypeName::Array,
                vec![
                    i32_ty.clone(),
                    Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
                    Type::Variable(0),
                ],
            ),
            rhs: Box::new(map_term),
            body: Box::new(inner_let_body),
        },
    };

    fn int_lit(ids: &mut TermIdSource, n: &str) -> Term<ExplicitClosurePayload, ExplicitCapturesPayload> {
        Term {
            id: ids.next_id(),
            ty: Type::Constructed(TypeName::Int(32), vec![]),
            span: Span::generated(),
            kind: TermKind::IntLit(n.to_string()),
        }
    }
    let arr_lit = {
        let destination = ids.destinations.alloc((unique_arr_ty.clone()).clone());
        Term {
            id: ids.next_id(),
            ty: unique_arr_ty.clone(),
            span: Span::generated(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Array(tlc::ArrayExpr::Literal(vec![
                    int_lit(&mut ids, "1"),
                    int_lit(&mut ids, "2"),
                    int_lit(&mut ids, "3"),
                    int_lit(&mut ids, "4"),
                ])),
            },
        }
    };
    let outer_let = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Let {
            name: outer_sym,
            name_ty: unique_arr_ty.clone(),
            rhs: Box::new(arr_lit),
            body: Box::new(inner_let),
        },
    };

    let main_def = Def {
        data: (),
        name: main_sym,
        package: None,
        ty: i32_ty.clone(),
        body: outer_let,
        meta: DefMeta::Function,
        arity: 0,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    };

    Program::from_parts(
        vec![consume_def, main_def],
        symbols,
        ids,
        tlc::context::PostClosureGlobal {
            auto_storage_binding_ids: Default::default(),
        },
    )
}

#[test]
fn soac_with_populated_captures_detects_capture_kill() {
    // SOAC envelope shape: SoacOp::Map { lam: SoacBody { lam, captures }, .. }.
    // The lambda body consumes `cap` (a populated capture); analysis must
    // propagate the kill to `outer`'s owner and reject the program — a
    // SOAC body that consumes a capture across hypothetical re-invocations
    // is a use-after-move.
    let program = synth_program_with_populated_soac_captures();
    let model = super::analyze(&program).unwrap();
    let outer_sym = program
        .symbols
        .iter()
        .find_map(|(symbol, name)| (name == "outer").then_some(*symbol))
        .expect("outer symbol");
    let outer_owner = model.owner_of(outer_sym).expect("outer owner");
    assert!(
        model.kills.values().any(|kills| kills.contains(&outer_owner)),
        "SOAC body consumption should kill the captured outer owner",
    );
}

#[test]
fn soac_capture_term_is_analyzed_for_liveness() {
    // The capture term itself is a sub-expression with its own
    // TermId. Liveness must flow through it — otherwise reads/kills
    // inside the capture term go unchecked. We assert by building a
    // program with a populated capture and confirming `live_out` is
    // populated for the capture term's id after `analyze`.
    use crate::ast::{Span, TypeName};
    use crate::tlc::data::{ExplicitCaptures, ExplicitCapturesPayload, ExplicitClosurePayload};
    use crate::tlc::{Def, DefMeta, Lambda, SoacBody, Term, TermIdSource, TermKind};
    use polytype::Type;

    let mut symbols = SymbolTable::new();
    let mut ids = TermIdSource::new();

    let main_sym = symbols.alloc("main".to_string());
    let outer_sym = symbols.alloc("outer".to_string());
    let f_sym = symbols.alloc("f".to_string());
    let cap_sym = symbols.alloc("cap".to_string());
    let lambda_param_sym = symbols.alloc("_x".to_string());

    let i32_ty = Type::Constructed(TypeName::Int(32), vec![]);
    let arr_ty = Type::Constructed(
        TypeName::Array,
        vec![
            i32_ty.clone(),
            Type::Constructed(TypeName::ArrayVariantComposite, vec![]),
            Type::Variable(0),
            types::no_buffer(),
        ],
    );

    let var_outer = Term {
        id: ids.next_id(),
        ty: arr_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Var(VarRef::Symbol(outer_sym)),
    };
    let capture_term_id = var_outer.id;

    let body_zero = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };

    let lambda = {
        let destination = ids.destinations.alloc((i32_ty.clone()).clone());
        Lambda {
            params: vec![(lambda_param_sym, i32_ty.clone())],
            body: Box::new(body_zero),
            destination,
        }
    };

    let zero_lit = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let one_lit = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("1".to_string()),
    };
    let range_input = tlc::ArrayExpr::Range {
        start: Box::new(zero_lit),
        len: Box::new(one_lit),
        step: None,
    };

    let map_term = {
        let destination = ids.destinations.alloc((arr_ty.clone()).clone());
        Term {
            id: ids.next_id(),
            ty: arr_ty.clone(),
            span: Span::generated(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Soac(SoacOp::Map {
                    lam: SoacBody {
                        lam: lambda,
                        data: ExplicitCaptures {
                            captures: vec![(cap_sym, arr_ty.clone(), var_outer)],
                        },
                    },
                    inputs: vec![range_input],
                }),
            },
        }
    };

    let zero_body = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::IntLit("0".to_string()),
    };
    let inner_let = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Let {
            name: f_sym,
            name_ty: arr_ty.clone(),
            rhs: Box::new(map_term),
            body: Box::new(zero_body),
        },
    };

    fn int_lit(ids: &mut TermIdSource, n: &str) -> Term<ExplicitClosurePayload, ExplicitCapturesPayload> {
        Term {
            id: ids.next_id(),
            ty: Type::Constructed(TypeName::Int(32), vec![]),
            span: Span::generated(),
            kind: TermKind::IntLit(n.to_string()),
        }
    }
    let arr_lit = {
        let destination = ids.destinations.alloc((arr_ty.clone()).clone());
        Term {
            id: ids.next_id(),
            ty: arr_ty.clone(),
            span: Span::generated(),
            kind: TermKind::Produce {
                destination,
                operation: Producer::Array(tlc::ArrayExpr::Literal(vec![
                    int_lit(&mut ids, "1"),
                    int_lit(&mut ids, "2"),
                    int_lit(&mut ids, "3"),
                    int_lit(&mut ids, "4"),
                ])),
            },
        }
    };
    let outer_let = Term {
        id: ids.next_id(),
        ty: i32_ty.clone(),
        span: Span::generated(),
        kind: TermKind::Let {
            name: outer_sym,
            name_ty: arr_ty.clone(),
            rhs: Box::new(arr_lit),
            body: Box::new(inner_let),
        },
    };

    let main_def = Def {
        data: (),
        name: main_sym,
        package: None,
        ty: i32_ty.clone(),
        body: outer_let,
        meta: DefMeta::Function,
        arity: 0,
        param_diets: vec![],
        return_diet: types::Diet::observing(),
    };

    let program: tlc::stage::GeneratedLambdasFolded = Program::from_parts(
        vec![main_def],
        symbols,
        ids,
        tlc::context::PostClosureGlobal {
            auto_storage_binding_ids: Default::default(),
        },
    );

    let model = super::analyze(&program).unwrap();
    assert!(
        model.live_out.contains_key(&capture_term_id),
        "capture term's TermId should appear in live_out after analyze — \
         otherwise reads/kills inside the capture term aren't being walked",
    );
}
