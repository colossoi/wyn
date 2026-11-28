use crate::{Backend, Error, Form, Number, Options, Program, Result, Value};

#[path = "test_backend.rs"]
mod test_backend;
use test_backend::Trace;

fn expression(body: &str) -> Result<Value> {
    let program = Program::parse(&format!(
        "(define-host-program :version 1)
         (define-host-entry 'main :source-name \"main\" :function 'host-main :parameters '() :results '((answer :i64)))
         (defun host-main () {body})"
    ))?;
    crate::eval::run(&program, "host-main", &[], &mut Trace::default()).and_then(Value::materialize)
}

#[test]
fn uninitialized_allocations_are_not_modeled_as_zeroed() {
    let program = Program::default();
    let mut backend = Trace::default();
    let allocation = backend
        .call(
            &program,
            "gpu-alloc-uninitialized",
            &[Value::Number(Number::U64(4))],
        )
        .unwrap();
    assert_eq!(backend.buffers[&allocation.handle().unwrap()], [0xa5; 4]);

    let scratch = backend
        .call(
            &program,
            "gpu-scratch",
            &[Value::Symbol("slot".into()), Value::Number(Number::U64(4))],
        )
        .unwrap();
    assert_eq!(backend.buffers[&scratch.handle().unwrap()], [0xa5; 4]);
}

#[test]
fn select_is_eager_and_preserves_operand_order() {
    for (condition, expected) in [("t", 9), ("nil", 3)] {
        assert_eq!(
            expression(&format!("(wyn-i32-select (i32 3) (i32 9) {condition})")).unwrap(),
            Value::Number(Number::I32(expected))
        );
    }
    assert!(expression("(wyn-i32-select (/ 1 0) (i32 9) t)").is_err());
    assert!(expression("(wyn-i32-select (i32 3) (/ 1 0) nil)").is_err());
    assert_eq!(expression("(wyn-bool-select nil t t)").unwrap(), Value::True);
}

#[test]
fn wyn_scalar_arithmetic_wraps_and_preserves_nonfinite_floats() {
    for (source, expected) in [
        ("(wyn-i32-add (i32 2147483647) (i32 1))", Number::I32(i32::MIN)),
        ("(wyn-i32-sub (i32 -2147483648) (i32 1))", Number::I32(i32::MAX)),
        ("(wyn-i32-mul (i32 2147483647) (i32 2))", Number::I32(-2)),
        ("(wyn-u32-add (u32 4294967295) (u32 1))", Number::U32(0)),
        ("(wyn-u32-sub (u32 0) (u32 1))", Number::U32(u32::MAX)),
        (
            "(wyn-u32-mul (u32 4294967295) (u32 2))",
            Number::U32(u32::MAX - 1),
        ),
        (
            "(wyn-f32-add (f32 3.4e38) (f32 3.4e38))",
            Number::F32(f32::INFINITY),
        ),
    ] {
        assert_eq!(expression(source).unwrap(), Value::Number(expected), "{source}");
    }
    let value = expression("(wyn-f32-sub (wyn-f32-bits (u32 2139095040)) (wyn-f32-bits (u32 2139095040)))")
        .unwrap();
    assert!(matches!(value, Value::Number(Number::F32(n)) if n.is_nan()));
    // General WHL arithmetic still checks capacities and other host bookkeeping.
    assert!(expression("(+ (u32 4294967295) (u32 1))").is_err());
}

#[test]
fn lexical_bindings_short_circuit_and_parallel_loop_steps() {
    assert_eq!(
        expression("(let ((x 4)) (let ((x 7) (y x)) (+ x y)))").unwrap(),
        Value::Number(Number::I32(11))
    );
    assert_eq!(
        expression("(let* ((x 4) (y (+ x 3))) (+ x y))").unwrap(),
        Value::Number(Number::I32(11))
    );
    assert_eq!(
        expression("(if (and nil (/ 1 0)) 3 (or nil 9))").unwrap(),
        Value::Number(Number::I32(9))
    );
    assert_eq!(
        expression("(do ((a 1 b) (b 2 a) (i 0 (+ i 1))) ((= i 3) a))").unwrap(),
        Value::Number(Number::I32(2))
    );
    assert_eq!(
        expression("(let ((sum 0)) (dotimes (i 5 sum) (setq sum (+ sum i))))").unwrap(),
        Value::Number(Number::I32(10))
    );
    assert!(expression("(dotimes (i 2) (setq i 0))").is_err());
}

#[test]
fn fixed_width_numeric_contracts() {
    assert_eq!(
        expression("(* (u64 4294967295) (u64 16))").unwrap(),
        Value::Number(Number::U64(68_719_476_720))
    );
    assert_eq!(
        expression("(u32-add (u32 4294967295) 1)").unwrap(),
        Value::Number(Number::U32(0))
    );
    assert_eq!(
        expression("(i32-add 2147483647 1)").unwrap(),
        Value::Number(Number::I32(i32::MIN))
    );
    assert_eq!(
        expression("(ceiling (u32 4294967295) 64)").unwrap(),
        Value::Number(Number::U32(67_108_864))
    );
    assert_eq!(
        expression("(floor -5 2)").unwrap(),
        Value::Number(Number::I32(-3))
    );
    assert_eq!(expression("(mod 5 -2)").unwrap(), Value::Number(Number::I32(-1)));
    for source in [
        "(+ 2147483647 1)",
        "(+ (u32 1) (i32 1))",
        "(/ 3 2)",
        "(/ 1 0)",
        "(i32 4294967295)",
        "(* (u64 18446744073709551615) 2)",
        "(floor (i64 -9223372036854775808) (i64 -1))",
    ] {
        assert!(expression(source).is_err(), "{source}");
    }
}

#[test]
fn reader_handles_quotes_comments_case_and_literal_string_escapes() {
    let forms = crate::read(";comment\n'(ABC :READ \"C:\\\\x\\\"y\" 3.5d0)").unwrap();
    let Form::List(quote) = &forms[0] else {
        panic!("quote");
    };
    let Form::List(values) = &quote[1] else {
        panic!("list");
    };
    assert_eq!(values[0], Form::Symbol("abc".into()));
    assert_eq!(values[2], Form::String("C:\\x\"y".into()));
    for bad in [
        "#.(evil)",
        "(a . b)",
        "`(a)",
        "(a",
        "\"unfinished",
        "1/3",
        "18446744073709551616",
        "9999999999999999999999999999999999999999999999",
    ] {
        assert!(crate::read(bad).is_err(), "{bad}");
    }
    assert_eq!(
        expression("(LET* ((X 1) (Y (+ X 2))) Y)").unwrap(),
        Value::Number(Number::I32(3))
    );
}

#[test]
fn rejects_duplicate_options_and_recursion_without_executing_code() {
    assert!(Program::parse("(define-host-program :version 1 :version 1)").is_err());
    assert!(Program::parse("(define-host-program :version 1)(defun recurse () (recurse))").is_err());
    assert!(Program::parse(
        "(define-host-program :version 1)(defun first () (second))(defun second () (first))"
    )
    .is_err());
    assert!(expression("(setq missing 1)").is_err());
    assert!(expression("(let ((t 4)) t)").is_err());
    assert!(expression("(let)").is_err());
    assert!(expression("(dotimes (i 1) tag)").is_err());
    assert!(expression("(mod -2147483648 -1)").is_err());
}

#[test]
fn entries_apply_declared_literal_types_and_reject_mismatched_values() {
    let program = Program::parse(
        "(define-host-program :version 1)
        (define-host-entry 'main :function 'host-main :parameters '((n :u32)) :results '((result :u32)))
        (defun host-main (n) (if (= n 0) 4294967295 n))",
    )
    .unwrap();
    let mut backend = Trace::default();
    assert_eq!(
        program.run("main", &[Value::Number(Number::Literal(0))], &mut backend).unwrap(),
        Value::Number(Number::U32(u32::MAX))
    );
    assert!(program.run("main", &[Value::Number(Number::I32(0))], &mut backend).is_err());
    assert!(program.run("main", &[], &mut backend).is_err());
}

#[test]
fn invalid_return_shape_is_reported_to_backend_cleanup() {
    struct Cleanup(bool);
    impl Backend for Cleanup {
        fn call(&mut self, _: &Program, _: &str, _: &[Value]) -> Result<Value> {
            unreachable!()
        }
        fn finish(&mut self, result: &Result<Value>) -> Result<()> {
            self.0 = result.is_err();
            Ok(())
        }
    }
    let program = Program::parse(
        "(define-host-program :version 1)
        (define-host-entry 'main :function 'host-main :parameters '() :results '())
        (defun host-main () 42)",
    )
    .unwrap();
    let mut backend = Cleanup(false);
    assert!(program.run("main", &[], &mut backend).is_err());
    assert!(backend.0);
}

#[test]
fn scalar_arithmetic_and_short_circuit_values() {
    for (source, expected) in [
        (
            "(let ((n (i32 7))) (wyn-i32-add (wyn-i32-mul n n) (i32 1)))",
            Number::I32(50),
        ),
        (
            "(let ((x (f32 0.5))) (wyn-f32-add (wyn-f32-sin x) (wyn-f32-mul x x)))",
            Number::F32(0.5f32.sin() + 0.25),
        ),
        (
            "(let ((n (i32 0))) (if (wyn-i32-eq n (i32 0)) (i32 7) (wyn-i32-div (i32 12) n)))",
            Number::I32(7),
        ),
        (
            "(if (wyn-f32-ne (wyn-f32-bits (u32 2143289344)) (f32 0)) 1 0)",
            Number::I32(0),
        ),
    ] {
        assert_eq!(expression(source).unwrap(), Value::Number(expected), "{source}");
    }
    for n in [0, 5] {
        let source = format!("(do ((i (i32 0) (wyn-i32-add i (i32 1))) (acc (i32 0) (wyn-i32-add acc (wyn-i32-mul i i)))) ((wyn-i32-ge i (i32 {n})) acc))");
        assert_eq!(
            expression(&source).unwrap(),
            Value::Number(Number::I32((0..n).map(|i| i * i).sum()))
        );
    }
    for (source, nan) in [
        ("(wyn-f32-div (f32 1) (f32 0))", false),
        ("(wyn-f32-sqrt (f32 -1))", true),
    ] {
        let Value::Number(Number::F32(value)) = expression(source).unwrap() else {
            panic!("f32 result");
        };
        assert_eq!(value.is_nan(), nan);
        assert!(value.is_nan() || value.is_infinite());
    }
}

#[test]
fn scalar_calls_bind_independent_invocations_and_loop_scope() {
    let program = Program::parse(
        "(define-host-program :version 1)
        (defun square (n) (wyn-i32-mul n n))
        (defun twice (n) (wyn-i32-add n n))
        (defun calls (n) (wyn-i32-add (square n) (square (wyn-i32-add n (i32 1)))))
        (defun loops (n) (do ((acc (i32 0) (wyn-i32-add (twice acc) (i32 1)))) ((wyn-i32-ge acc n) acc)))",
    )
    .unwrap();
    for (function, argument, expected) in [("calls", 3, 25), ("loops", 10, 15)] {
        assert_eq!(
            crate::eval::run(
                &program,
                function,
                &[Value::Number(Number::I32(argument))],
                &mut Trace::default()
            )
            .unwrap()
            .materialize()
            .unwrap(),
            Value::Number(Number::I32(expected))
        );
    }
}

#[test]
fn packed_scalar_words_preserve_unsigned_and_boolean_values() {
    let program = Program::parse(
        "(define-host-program :version 1)
        (defun difference (buffer)
          (let ((a (host-read-scalar buffer 0 'u32)) (b (host-read-scalar buffer 4 'u32)))
            (if (wyn-u32-gt a b) (wyn-u32-sub a b) (wyn-u32-sub b a))))
        (defun enabled (buffer)
          (let ((enabled (host-read-scalar buffer 0 'bool)) (n (host-read-scalar buffer 4 'i32)))
            (if enabled (wyn-i32-mul n n) n)))
        (defun boolean (buffer) (gpu-write-scalar buffer 0 'bool (wyn-i32-gt (i32 3) (i32 2))))",
    )
    .unwrap();
    for (function, words, expected) in [
        ("difference", [u32::MAX, 1], Number::U32(u32::MAX - 1)),
        ("enabled", [1, 3], Number::I32(9)),
        ("enabled", [0, 3], Number::I32(3)),
    ] {
        let mut backend = Trace::default();
        let buffer = backend.input(words.into_iter().flat_map(u32::to_le_bytes).collect());
        assert_eq!(
            crate::eval::run(&program, function, &[buffer], &mut backend).unwrap().materialize().unwrap(),
            Value::Number(expected)
        );
        assert!(backend.device_reads.is_empty());
    }
    let mut backend = Trace::default();
    let buffer = backend.input(vec![0; 4]);
    crate::eval::run(&program, "boolean", &[buffer.clone()], &mut backend).unwrap();
    assert_eq!(backend.buffers[&buffer.handle().unwrap()], 1u32.to_le_bytes());
}
