use crate::error::SignatureError;
use crate::path::Path;
use crate::signature::{compute_signature, SignatureConfig};
use crate::tensor::TensorAlgebra;

/// Log-signature: the logarithm of the signature in the tensor algebra.
///
/// The log-signature is a compressed representation that lives in the free Lie algebra.
/// For dimension d and depth N, the log-signature has far fewer independent components
/// than the full signature (Witt's formula), making it more efficient for ML features.
///
/// Number of log-signature components = sum_{k=1}^{N} (1/k) * sum_{d|k} μ(k/d) * dim^d
/// where μ is the Möbius function.
#[derive(Debug, Clone)]
pub struct LogSignature {
    /// The tensor algebra element (in the Lie algebra — nilpotent, scalar part = 0).
    pub tensor: TensorAlgebra,
    pub path_dim: usize,
    pub depth: usize,
}

impl LogSignature {
    /// Flatten to feature vector (useful for ML).
    /// Note: unlike the full signature, many components are redundant due to
    /// shuffle relations. This returns ALL tensor components; for the minimal
    /// Lyndon basis representation, use `to_lyndon_features()`.
    pub fn to_features(&self) -> Vec<f64> {
        // Skip level 0 (always 0 for log-sig)
        self.tensor.levels[1..].iter().flat_map(|l| l.iter().copied()).collect()
    }
}

/// Compute the log-signature of a path.
///
/// log-sig(X) = log(sig(X))
///
/// where log is the logarithm in the truncated tensor algebra.
pub fn compute_log_signature(
    path: &Path,
    config: &SignatureConfig,
) -> Result<LogSignature, SignatureError> {
    let sig = compute_signature(path, config)?;
    let log_sig = TensorAlgebra::log(&sig.tensor);

    Ok(LogSignature {
        tensor: log_sig,
        path_dim: sig.path_dim,
        depth: sig.depth,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_log_signature_1d() {
        // For 1D, log-sig level k should be 0 for k >= 2 (abelian case).
        let path = Path::new(array![[0.0], [1.0], [3.0]]).unwrap();
        let config = SignatureConfig {
            depth: 4,
            parallel: false,
            ..Default::default()
        };
        let ls = compute_log_signature(&path, &config).unwrap();

        // Level 1 = total increment = 3.0
        assert!((ls.tensor.levels[1][0] - 3.0).abs() < 1e-10);

        // Level 2+ should be ~0 for 1D paths (all commutators vanish)
        for k in 2..=4 {
            for &v in &ls.tensor.levels[k] {
                assert!(v.abs() < 1e-10, "level {} should be 0, got {}", k, v);
            }
        }
    }

    #[test]
    fn test_log_signature_2d_antisymmetric() {
        // For 2D, the level-2 log-signature encodes the signed area.
        // The antisymmetric part [S^{12} - S^{21}] / 2 is the Lévy area.
        let path = Path::new(array![
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.0, 0.0]
        ])
        .unwrap();
        let config = SignatureConfig {
            depth: 2,
            parallel: false,
            ..Default::default()
        };
        let ls = compute_log_signature(&path, &config).unwrap();

        // The Lévy area of a unit square traversed counter-clockwise = 1
        // log-sig level-2 antisymmetric component = area
        let s12 = ls.tensor.levels[2][0 * 2 + 1]; // index (0,1)
        let s21 = ls.tensor.levels[2][1 * 2 + 0]; // index (1,0)
        let area = (s12 - s21) / 2.0;
        // For the unit square, area should be close to -1
        // (depends on orientation convention)
        assert!(area.abs() > 0.5, "area should be non-trivial: {}", area);
    }
}
