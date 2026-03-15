use rayon::prelude::*;

use crate::error::SignatureError;
use crate::path::Path;
use crate::tensor::{tensor_multiply, TensorAlgebra};

/// Configuration for signature computation.
#[derive(Debug, Clone)]
pub struct SignatureConfig {
    /// Truncation depth N (level of iterated integrals).
    pub depth: usize,
    /// Whether to use parallel computation via Chen's identity.
    pub parallel: bool,
    /// Chunk size for parallel splitting (number of path segments per chunk).
    /// Larger = fewer merge steps but less parallelism.
    pub chunk_size: usize,
}

impl Default for SignatureConfig {
    fn default() -> Self {
        Self {
            depth: 4,
            parallel: true,
            chunk_size: 64,
        }
    }
}

/// The computed signature of a path.
#[derive(Debug, Clone)]
pub struct Signature {
    /// The tensor algebra element containing all signature components.
    pub tensor: TensorAlgebra,
    /// Dimension of the path that produced this signature.
    pub path_dim: usize,
    /// Truncation depth used.
    pub depth: usize,
}

impl Signature {
    /// Get the signature coefficients at a specific level as a flat vector.
    pub fn level(&self, k: usize) -> &[f64] {
        &self.tensor.levels[k]
    }

    /// Flatten all signature coefficients into a single feature vector.
    /// Useful as input to ML models.
    pub fn to_features(&self) -> Vec<f64> {
        self.tensor.flatten()
    }

    /// Number of features (total coefficients across all levels).
    pub fn num_features(&self) -> usize {
        self.tensor.total_size()
    }
}

/// Compute the signature of a path up to depth N.
///
/// Uses Chen's identity for parallelization:
///   S(X)_{s,u} = S(X)_{s,t} ⊗ S(X)_{t,u}
///
/// This means we can compute signatures of sub-intervals independently
/// and then combine them via tensor multiplication.
pub fn compute_signature(path: &Path, config: &SignatureConfig) -> Result<Signature, SignatureError> {
    if config.depth == 0 {
        return Err(SignatureError::InvalidTruncationLevel(0));
    }

    let n = path.len();
    let depth = config.depth;

    if config.parallel && n > config.chunk_size * 2 {
        compute_signature_parallel(path, config)
    } else {
        compute_signature_sequential(path, depth)
    }
}

/// Sequential signature computation: accumulate one increment at a time.
///
/// For each increment dX_i, compute exp(dX_i) and multiply into the running signature.
/// S(X)_{0,n} = exp(dX_0) ⊗ exp(dX_1) ⊗ ... ⊗ exp(dX_{n-1})
fn compute_signature_sequential(path: &Path, depth: usize) -> Result<Signature, SignatureError> {
    let dim = path.dim();
    let increments = path.increments();
    let n_inc = increments.nrows();

    let mut sig = TensorAlgebra::identity(dim, depth);

    for i in 0..n_inc {
        let dx: Vec<f64> = (0..dim).map(|j| increments[[i, j]]).collect();
        let lie_element = TensorAlgebra::from_increment(&dx, depth);
        let exp_dx = TensorAlgebra::exp(&lie_element);
        sig = tensor_multiply(&sig, &exp_dx, depth);
    }

    Ok(Signature {
        tensor: sig,
        path_dim: dim,
        depth,
    })
}

/// Parallel signature computation using Chen's identity.
///
/// 1. Split the path into chunks.
/// 2. Compute the signature of each chunk independently (in parallel).
/// 3. Merge adjacent signatures via tensor multiplication (parallel reduce).
fn compute_signature_parallel(path: &Path, config: &SignatureConfig) -> Result<Signature, SignatureError> {
    let dim = path.dim();
    let n = path.len();
    let depth = config.depth;
    let chunk_size = config.chunk_size;

    // Split into overlapping chunks (each chunk shares its last point with the next chunk's first)
    let chunk_starts: Vec<usize> = (0..n - 1).step_by(chunk_size).collect();

    // Compute chunk signatures in parallel
    let chunk_sigs: Vec<TensorAlgebra> = chunk_starts
        .par_iter()
        .map(|&start| {
            let end = (start + chunk_size).min(n - 1);
            let chunk_path = path.segment(start, end).unwrap();
            let result = compute_signature_sequential(&chunk_path, depth).unwrap();
            result.tensor
        })
        .collect();

    // Parallel reduce: merge signatures using Chen's identity
    let merged = parallel_reduce(chunk_sigs, dim, depth);

    Ok(Signature {
        tensor: merged,
        path_dim: dim,
        depth,
    })
}

/// Parallel tree reduction of tensor algebra elements via multiplication.
fn parallel_reduce(mut elements: Vec<TensorAlgebra>, dim: usize, depth: usize) -> TensorAlgebra {
    while elements.len() > 1 {
        let n = elements.len();
        let half = n / 2;

        let mut merged: Vec<TensorAlgebra> = elements[..half * 2]
            .chunks(2)
            .collect::<Vec<_>>()
            .par_iter()
            .map(|pair| tensor_multiply(&pair[0], &pair[1], depth))
            .collect();

        // If odd number, carry the last element forward
        if n % 2 == 1 {
            merged.push(elements.pop().unwrap());
        }

        elements = merged;
    }

    elements.into_iter().next().unwrap_or_else(|| TensorAlgebra::identity(dim, depth))
}

/// Compute signatures for a batch of paths in parallel.
pub fn compute_signatures_batch(
    paths: &[Path],
    config: &SignatureConfig,
) -> Result<Vec<Signature>, SignatureError> {
    paths
        .par_iter()
        .map(|path| compute_signature(path, config))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_signature_1d() {
        // For a 1D path [0, 1, 3], the signature level-1 should be the total increment = 3.
        let path = Path::new(array![[0.0], [1.0], [3.0]]).unwrap();
        let config = SignatureConfig {
            depth: 3,
            parallel: false,
            ..Default::default()
        };
        let sig = compute_signature(&path, &config).unwrap();

        // Level 1: ∫ dX = 3.0
        assert!((sig.level(1)[0] - 3.0).abs() < 1e-10);
        // Level 2: ∫∫ dX dX = 3^2/2 = 4.5
        assert!((sig.level(2)[0] - 4.5).abs() < 1e-10);
        // Level 3: ∫∫∫ dX dX dX = 3^3/6 = 4.5
        assert!((sig.level(3)[0] - 4.5).abs() < 1e-10);
    }

    #[test]
    fn test_signature_2d() {
        // For a 2D path, check dimensions are correct
        let path = Path::new(array![
            [0.0, 0.0],
            [1.0, 0.5],
            [2.0, 1.5],
            [1.5, 2.0]
        ])
        .unwrap();
        let config = SignatureConfig {
            depth: 3,
            parallel: false,
            ..Default::default()
        };
        let sig = compute_signature(&path, &config).unwrap();

        assert_eq!(sig.path_dim, 2);
        assert_eq!(sig.level(1).len(), 2);
        assert_eq!(sig.level(2).len(), 4);
        assert_eq!(sig.level(3).len(), 8);

        // Level 1 = total increment
        assert!((sig.level(1)[0] - 1.5).abs() < 1e-10);
        assert!((sig.level(1)[1] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_chens_identity() {
        // S(X)_{0,3} = S(X)_{0,1} ⊗ S(X)_{1,3}
        let path = Path::new(array![
            [0.0, 0.0],
            [1.0, 0.5],
            [2.0, 1.5],
            [1.5, 2.0]
        ])
        .unwrap();
        let config = SignatureConfig {
            depth: 3,
            parallel: false,
            ..Default::default()
        };

        let sig_full = compute_signature(&path, &config).unwrap();

        let p1 = path.segment(0, 1).unwrap();
        let p2 = path.segment(1, 3).unwrap();
        let sig1 = compute_signature(&p1, &config).unwrap();
        let sig2 = compute_signature(&p2, &config).unwrap();
        let sig_combined = tensor_multiply(&sig1.tensor, &sig2.tensor, config.depth);

        // Should match
        for k in 0..=config.depth {
            for i in 0..sig_full.level(k).len() {
                assert!(
                    (sig_full.level(k)[i] - sig_combined.levels[k][i]).abs() < 1e-10,
                    "mismatch at level {} index {}: {} vs {}",
                    k,
                    i,
                    sig_full.level(k)[i],
                    sig_combined.levels[k][i]
                );
            }
        }
    }

    #[test]
    fn test_signature_features() {
        let path = Path::new(array![[0.0, 0.0], [1.0, 2.0]]).unwrap();
        let config = SignatureConfig {
            depth: 2,
            parallel: false,
            ..Default::default()
        };
        let sig = compute_signature(&path, &config).unwrap();
        let features = sig.to_features();
        // 1 + 2 + 4 = 7
        assert_eq!(features.len(), 7);
    }
}
