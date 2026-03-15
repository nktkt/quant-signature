use ndarray::Array2;

use crate::path::Path;

/// Invisibility-reset augmentation: append the reverse path to make sig = identity.
/// Useful for testing and for building "basepoint-free" signatures.
pub fn invisibility_reset(path: &Path) -> Path {
    let n = path.len();
    let d = path.dim();
    let mut data = Array2::zeros((2 * n - 1, d));

    // Forward path
    for i in 0..n {
        for j in 0..d {
            data[[i, j]] = path.data()[[i, j]];
        }
    }
    // Reverse path (excluding first point to avoid duplication)
    for i in 1..n {
        for j in 0..d {
            data[[n + i - 1, j]] = path.data()[[n - 1 - i, j]];
        }
    }

    Path::new(data).unwrap()
}

/// Cumulative sum augmentation: replace path values with running sums.
/// Useful for transforming returns into prices.
pub fn cumsum(values: &[f64]) -> Vec<f64> {
    let mut result = Vec::with_capacity(values.len());
    let mut sum = 0.0;
    for &v in values {
        sum += v;
        result.push(sum);
    }
    result
}

/// Basepoint augmentation: prepend a zero vector to the path.
/// Ensures the signature starts from a canonical point.
pub fn add_basepoint(path: &Path) -> Path {
    let n = path.len();
    let d = path.dim();
    let mut data = Array2::zeros((n + 1, d));
    for i in 0..n {
        for j in 0..d {
            data[[i + 1, j]] = path.data()[[i, j]];
        }
    }
    Path::new(data).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signature::{compute_signature, SignatureConfig};
    use ndarray::array;

    #[test]
    fn test_invisibility() {
        // Signature of path + reverse should be close to identity
        let path = Path::new(array![[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]]).unwrap();
        let reset = invisibility_reset(&path);

        let config = SignatureConfig {
            depth: 3,
            parallel: false,
            ..Default::default()
        };
        let sig = compute_signature(&reset, &config).unwrap();

        // Scalar part should be 1
        assert!((sig.level(0)[0] - 1.0).abs() < 1e-10);
        // All other levels should be ~0
        for k in 1..=3 {
            for &v in sig.level(k) {
                assert!(v.abs() < 1e-8, "level {} not zero: {}", k, v);
            }
        }
    }

    #[test]
    fn test_cumsum() {
        let vals = vec![1.0, 2.0, 3.0, -1.0];
        let cs = cumsum(&vals);
        assert_eq!(cs, vec![1.0, 3.0, 6.0, 5.0]);
    }
}
