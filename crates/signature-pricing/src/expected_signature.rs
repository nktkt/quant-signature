use rayon::prelude::*;
use signature_core::path::Path;
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::tensor::TensorAlgebra;
use signature_core::SignatureError;

/// Compute the expected signature E[S(X)] from a collection of sample paths
/// via Monte Carlo averaging.
///
/// Each path should have the same dimension.
pub fn expected_signature_mc(
    paths: &[Path],
    config: &SignatureConfig,
) -> Result<TensorAlgebra, SignatureError> {
    if paths.is_empty() {
        return Err(SignatureError::Numerical("no paths provided".into()));
    }

    let dim = paths[0].dim();
    let depth = config.depth;
    let n_paths = paths.len() as f64;

    // Compute all signatures in parallel
    let sigs: Vec<TensorAlgebra> = paths
        .par_iter()
        .map(|path| compute_signature(path, config).map(|s| s.tensor))
        .collect::<Result<Vec<_>, _>>()?;

    // Average
    let mut expected = TensorAlgebra::zero(dim, depth);
    for sig in &sigs {
        for k in 0..=depth {
            for i in 0..expected.levels[k].len() {
                expected.levels[k][i] += sig.levels[k][i] / n_paths;
            }
        }
    }

    Ok(expected)
}

/// Compute expected signature analytically for a Brownian motion in R^d.
///
/// For standard BM on [0,T], the expected signature has a known closed form:
///   E[S(B)^{i_1...i_k}] = T^{k/2} / (k/2)! if the multi-index is "paired" (all even), 0 otherwise.
///
/// More precisely, using the Stratonovich convention:
///   E[S(B)] = exp(T/2 * Σ e_i ⊗ e_i)
pub fn expected_signature_brownian(dim: usize, depth: usize, time: f64) -> TensorAlgebra {
    // Construct the "generator" g = (T/2) * Σ_{i=1}^{d} e_i ⊗ e_i
    let mut generator = TensorAlgebra::zero(dim, depth);

    // Level 2 component: (T/2) * δ_{ij}
    for i in 0..dim {
        let flat_idx = i * dim + i; // diagonal
        generator.levels[2][flat_idx] = time / 2.0;
    }

    // exp(generator) in the truncated tensor algebra
    TensorAlgebra::exp(&generator)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_expected_sig_brownian() {
        let esig = expected_signature_brownian(2, 4, 1.0);

        // Scalar part = 1
        assert!((esig.levels[0][0] - 1.0).abs() < 1e-10);

        // Level 1 = 0 (BM has zero mean increment)
        for &v in &esig.levels[1] {
            assert!(v.abs() < 1e-10);
        }

        // Level 2: diagonal = T/2 = 0.5, off-diagonal = 0
        assert!((esig.levels[2][0] - 0.5).abs() < 1e-10); // (0,0)
        assert!(esig.levels[2][1].abs() < 1e-10); // (0,1)
        assert!(esig.levels[2][2].abs() < 1e-10); // (1,0)
        assert!((esig.levels[2][3] - 0.5).abs() < 1e-10); // (1,1)
    }
}
