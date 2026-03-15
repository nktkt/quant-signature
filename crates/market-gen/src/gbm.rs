use ndarray::Array2;
use rand::rng;
use rand_distr::{Distribution, Normal};
use signature_core::path::Path;

/// Geometric Brownian Motion simulator for generating training paths.
///
/// dS_t = μ S_t dt + σ S_t dW_t
///
/// Used as a baseline model for calibration and testing.
pub struct GeometricBrownianMotion {
    pub s0: f64,
    pub mu: f64,
    pub sigma: f64,
    pub dt: f64,
    pub n_steps: usize,
}

impl GeometricBrownianMotion {
    pub fn new(s0: f64, mu: f64, sigma: f64, maturity: f64, n_steps: usize) -> Self {
        Self {
            s0,
            mu,
            sigma,
            dt: maturity / n_steps as f64,
            n_steps,
        }
    }

    /// Generate a single sample path.
    pub fn sample(&self) -> Path {
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut rng = rng();

        let mut data = Array2::zeros((self.n_steps + 1, 1));
        data[[0, 0]] = self.s0;

        for i in 0..self.n_steps {
            let z: f64 = normal.sample(&mut rng);
            let drift = (self.mu - 0.5 * self.sigma * self.sigma) * self.dt;
            let diffusion = self.sigma * self.dt.sqrt() * z;
            data[[i + 1, 0]] = data[[i, 0]] * (drift + diffusion).exp();
        }

        Path::new(data).unwrap()
    }

    /// Generate multiple sample paths.
    pub fn sample_paths(&self, n_paths: usize) -> Vec<Path> {
        (0..n_paths).map(|_| self.sample()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gbm_paths() {
        let gbm = GeometricBrownianMotion::new(100.0, 0.05, 0.2, 1.0, 252);
        let paths = gbm.sample_paths(100);
        assert_eq!(paths.len(), 100);
        assert_eq!(paths[0].len(), 253);
        assert_eq!(paths[0].dim(), 1);
    }
}
