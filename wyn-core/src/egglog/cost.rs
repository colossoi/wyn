#[derive(Clone, Copy, Debug)]
pub struct CostModel {
    pub compute_ops_per_ns: f64,
    pub memory_bytes_per_ns: f64,
    pub barrier_ns: f64,
    pub launch_ns: f64,
    pub readback_ns: f64,
    pub resident_workgroups: u32,
}

impl Default for CostModel {
    fn default() -> Self {
        // Conservative portable priors, not measurements of a particular GPU.
        Self {
            compute_ops_per_ns: 256.0,
            memory_bytes_per_ns: 64.0,
            barrier_ns: 20.0,
            launch_ns: 5000.0,
            readback_ns: 100_000.0,
            resident_workgroups: 256,
        }
    }
}

impl CostModel {
    pub fn validate(self) -> Result<Self, &'static str> {
        if !self.compute_ops_per_ns.is_finite()
            || self.compute_ops_per_ns <= 0.0
            || !self.memory_bytes_per_ns.is_finite()
            || self.memory_bytes_per_ns <= 0.0
            || !self.barrier_ns.is_finite()
            || self.barrier_ns < 0.0
            || !self.launch_ns.is_finite()
            || self.launch_ns < 0.0
            || !self.readback_ns.is_finite()
            || self.readback_ns < 0.0
            || self.resident_workgroups == 0
        {
            return Err("GPU costs require finite positive throughput/residency and nonnegative latency");
        }
        Ok(self)
    }
}

#[cfg(test)]
#[path = "cost_tests.rs"]
mod tests;
