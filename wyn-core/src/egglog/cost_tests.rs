use super::CostModel;

#[test]
fn costs_require_finite_throughput_and_latency() {
    let model = CostModel::default();
    assert!(model.validate().is_ok());
    for invalid in [
        CostModel {
            readback_ns: f64::NAN,
            ..model
        },
        CostModel {
            memory_bytes_per_ns: f64::NAN,
            ..model
        },
        CostModel {
            compute_ops_per_ns: 0.0,
            ..model
        },
        CostModel {
            launch_ns: -1.0,
            ..model
        },
        CostModel {
            resident_workgroups: 0,
            ..model
        },
    ] {
        assert!(invalid.validate().is_err(), "{invalid:?}");
    }
}
