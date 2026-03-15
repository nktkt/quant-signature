use ndarray::{Array1, Array2};
use rayon::prelude::*;
use signature_core::path::Path;
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::tensor::TensorAlgebra;
use signature_core::SignatureError;

use crate::expected_signature::expected_signature_mc;

/// Signature-based pricer using the expected signature method.
///
/// Step 1 (Calibration): Given sample paths and a payoff function,
///   solve for the linear functional ℓ via least-squares regression:
///     payoff_i ≈ <ℓ, S(X_i)>
///
/// Step 2 (Pricing): For a new model (new E[S(X)]),
///     price ≈ <ℓ, E[S(X)]>
///
/// This decouples model from payoff — change the model without re-calibrating ℓ!
pub struct SignaturePricer {
    /// The learned linear functional (one weight per signature coefficient).
    pub weights: Vec<f64>,
    /// Signature config used during calibration.
    pub config: SignatureConfig,
}

impl SignaturePricer {
    /// Calibrate the pricer from sample paths and their payoffs.
    ///
    /// Uses ordinary least squares: min_ℓ Σ_i (payoff_i - <ℓ, S(X_i)>)^2
    pub fn calibrate(
        paths: &[Path],
        payoffs: &[f64],
        config: &SignatureConfig,
    ) -> Result<Self, SignatureError> {
        let n = paths.len();
        assert_eq!(n, payoffs.len());

        // Compute signature features for all paths
        let features: Vec<Vec<f64>> = paths
            .par_iter()
            .map(|path| {
                let sig = compute_signature(path, config)?;
                Ok(sig.to_features())
            })
            .collect::<Result<Vec<_>, SignatureError>>()?;

        let p = features[0].len();

        // Build design matrix X (n x p) and target y (n x 1)
        let mut x_mat = Array2::zeros((n, p));
        let mut y_vec = Array1::zeros(n);

        for i in 0..n {
            for j in 0..p {
                x_mat[[i, j]] = features[i][j];
            }
            y_vec[i] = payoffs[i];
        }

        // Solve normal equations: (X^T X) w = X^T y
        // Using simple Cholesky-like approach for numerical stability
        let weights = solve_least_squares(&x_mat, &y_vec);

        Ok(Self {
            weights,
            config: config.clone(),
        })
    }

    /// Price using a pre-computed expected signature.
    pub fn price(&self, expected_sig: &TensorAlgebra) -> f64 {
        let features = expected_sig.flatten();
        assert_eq!(features.len(), self.weights.len());
        features
            .iter()
            .zip(self.weights.iter())
            .map(|(f, w)| f * w)
            .sum()
    }

    /// Price by computing expected signature from sample paths.
    pub fn price_from_paths(&self, paths: &[Path]) -> Result<f64, SignatureError> {
        let esig = expected_signature_mc(paths, &self.config)?;
        Ok(self.price(&esig))
    }
}

/// Simple least squares via normal equations with Tikhonov regularization.
fn solve_least_squares(x: &Array2<f64>, y: &Array1<f64>) -> Vec<f64> {
    let n = x.nrows();
    let p = x.ncols();
    let lambda = 1e-6; // regularization

    // X^T X + λI
    let mut xtx = Array2::zeros((p, p));
    for i in 0..n {
        for j in 0..p {
            for k in 0..p {
                xtx[[j, k]] += x[[i, j]] * x[[i, k]];
            }
        }
    }
    for j in 0..p {
        xtx[[j, j]] += lambda;
    }

    // X^T y
    let mut xty = Array1::zeros(p);
    for i in 0..n {
        for j in 0..p {
            xty[j] += x[[i, j]] * y[i];
        }
    }

    // Solve via Cholesky decomposition
    cholesky_solve(&xtx, &xty)
}

/// Solve Ax = b where A is symmetric positive definite via Cholesky.
fn cholesky_solve(a: &Array2<f64>, b: &Array1<f64>) -> Vec<f64> {
    let n = a.nrows();
    let mut l = Array2::zeros((n, n));

    // Cholesky: A = L L^T
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.0;
            for k in 0..j {
                sum += l[[i, k]] * l[[j, k]];
            }
            if i == j {
                let diag = a[[i, i]] - sum;
                l[[i, j]] = if diag > 0.0 { diag.sqrt() } else { 1e-10 };
            } else {
                l[[i, j]] = (a[[i, j]] - sum) / l[[j, j]];
            }
        }
    }

    // Forward substitution: L y = b
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..i {
            sum += l[[i, j]] * y[j];
        }
        y[i] = (b[i] - sum) / l[[i, i]];
    }

    // Backward substitution: L^T x = y
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut sum = 0.0;
        for j in (i + 1)..n {
            sum += l[[j, i]] * x[j];
        }
        x[i] = (y[i] - sum) / l[[i, i]];
    }

    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cholesky_solve() {
        // A = [[4, 2], [2, 3]], b = [1, 2]
        // Solution: x = [-1/8, 3/4] = [-0.125, 0.75]
        let a = Array2::from_shape_vec((2, 2), vec![4.0, 2.0, 2.0, 3.0]).unwrap();
        let b = Array1::from_vec(vec![1.0, 2.0]);
        let x = cholesky_solve(&a, &b);
        assert!((x[0] - (-0.125)).abs() < 1e-10);
        assert!((x[1] - 0.75).abs() < 1e-10);
    }
}
