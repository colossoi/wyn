use super::VarRef;
use super::{clone_term_with_fresh_ids, Lambda, Producer, SoacBody, SoacOp, Term, TermIdSource, TermKind};
use crate::ast::Span;
use crate::types::{self, Type};
use crate::SymbolId;

fn literal(ids: &mut TermIdSource) -> Term {
    Term::fresh(ids, types::i32(), Span::generated(), TermKind::IntLit("7".into()))
}

#[test]
fn branch_construction_keeps_scalar_merges_and_assigns_aggregate_destinations() {
    let mut ids = TermIdSource::new();
    let cond = Term::fresh(
        &mut ids,
        types::bool_type(),
        Span::generated(),
        TermKind::BoolLit(true),
    );
    let yes = literal(&mut ids);
    let no = literal(&mut ids);
    let scalar = Term::branch(&mut ids, types::i32(), Span::generated(), cond.clone(), yes, no);
    assert!(matches!(scalar.kind, TermKind::If { .. }));

    let ty = types::tuple(vec![types::i32()]);
    let field = literal(&mut ids);
    let yes = Term::produce(
        &mut ids,
        ty.clone(),
        Span::generated(),
        Producer::Product(vec![field]),
    );
    let no = clone_term_with_fresh_ids(&yes, &mut ids);
    let branch = Term::branch(&mut ids, ty.clone(), Span::generated(), cond, yes, no);
    let TermKind::Produce {
        destination,
        operation:
            Producer::Branch {
                then_branch,
                else_branch,
                ..
            },
    } = branch.kind
    else {
        panic!("aggregate branch must carry its result destination");
    };
    assert_eq!(ids.destinations.ty(&destination).unwrap(), &ty);
    for arm in [then_branch, else_branch] {
        let TermKind::Produce {
            destination: arm_destination,
            ..
        } = arm.kind
        else {
            panic!("branch constructor lost its producer");
        };
        assert_eq!(arm_destination, destination);
    }
}

#[test]
fn function_product_fields_share_the_result_root_without_retargeting_arguments() {
    let mut ids = TermIdSource::new();
    let argument = literal(&mut ids);
    let function = literal(&mut ids);
    let call = Term::produce(
        &mut ids,
        types::i32(),
        Span::generated(),
        Producer::Call {
            func: Box::new(function),
            args: vec![argument],
        },
    );
    let inner = Term::produce(
        &mut ids,
        types::tuple(vec![types::i32()]),
        Span::generated(),
        Producer::Product(vec![call]),
    );
    let outer_ty = types::tuple(vec![inner.ty.clone()]);
    let body = Term::produce(
        &mut ids,
        outer_ty,
        Span::generated(),
        Producer::Product(vec![inner]),
    );
    let lambda = Lambda::new(&mut ids, vec![], body);
    let TermKind::Produce {
        destination,
        operation: Producer::Product(fields),
    } = lambda.body.kind
    else {
        unreachable!();
    };
    assert_eq!(destination, lambda.destination);
    let TermKind::Produce {
        destination: inner,
        operation: Producer::Product(fields),
    } = &fields[0].kind
    else {
        unreachable!();
    };
    assert_eq!(inner.root(), destination.root());
    assert_eq!(inner.fields(), &[0]);
    let TermKind::Produce {
        destination: call, ..
    } = &fields[0].kind
    else {
        unreachable!();
    };
    assert_eq!(call.root(), destination.root());
    assert_eq!(call.fields(), &[0, 0]);
}

#[test]
fn cloning_callback_freshens_its_result_and_body_as_one_root() {
    let mut ids = TermIdSource::new();
    let ty = types::tuple(vec![types::i32()]);
    let field = literal(&mut ids);
    let body = Term::produce(
        &mut ids,
        ty.clone(),
        Span::generated(),
        Producer::Product(vec![field]),
    );
    let TermKind::Produce { destination, .. } = &body.kind else {
        unreachable!()
    };
    let original = destination.clone();
    let callback = Lambda {
        params: vec![],
        destination: original.clone(),
        body: Box::new(body),
    };
    let map = Term::produce(
        &mut ids,
        types::sized_array(1, ty),
        Span::generated(),
        Producer::Soac(SoacOp::Map {
            lam: SoacBody {
                lam: callback,
                data: (),
            },
            inputs: vec![],
        }),
    );
    let copy = clone_term_with_fresh_ids(&map, &mut ids);
    let TermKind::Produce {
        operation: Producer::Soac(SoacOp::Map { lam, .. }),
        ..
    } = copy.kind
    else {
        unreachable!()
    };
    let TermKind::Produce { destination, .. } = lam.lam.body.kind else {
        unreachable!()
    };
    assert_eq!(lam.lam.destination, destination);
    assert_ne!(destination.root(), original.root());
}

#[test]
fn destination_extent_specializes_a_branch_producer_and_its_callee() {
    let mut ids = TermIdSource::new();
    let result = types::make_array1(
        types::i32(),
        types::array_variant_composite(),
        Type::Variable(0),
        types::no_buffer(),
    );
    let function = Term::fresh(
        &mut ids,
        super::curried_function_type([types::i32()].iter(), &result),
        Span::generated(),
        TermKind::Var(VarRef::Symbol(SymbolId(0))),
    );
    let argument = literal(&mut ids);
    let yes = Term::produce(
        &mut ids,
        result,
        Span::generated(),
        Producer::Call {
            func: Box::new(function),
            args: vec![argument],
        },
    );
    let no = clone_term_with_fresh_ids(&yes, &mut ids);
    let condition = Term::fresh(
        &mut ids,
        types::bool_type(),
        Span::generated(),
        TermKind::BoolLit(true),
    );
    let result = types::sized_array(4, types::i32());
    let branch = Term::branch(&mut ids, result.clone(), Span::generated(), condition, yes, no);
    let TermKind::Produce {
        destination,
        operation:
            Producer::Branch {
                then_branch,
                else_branch,
                ..
            },
    } = branch.kind
    else {
        unreachable!()
    };
    for arm in [then_branch, else_branch] {
        assert_eq!(arm.ty, result);
        let TermKind::Produce {
            destination: actual,
            operation: Producer::Call { func, args },
        } = arm.kind
        else {
            unreachable!()
        };
        assert_eq!(actual, destination);
        assert_eq!(
            func.ty,
            super::curried_function_type(args.iter().map(|arg| &arg.ty), &result)
        );
        assert_eq!(args[0].ty, types::i32());
    }
}
