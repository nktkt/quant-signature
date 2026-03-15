use rayon::prelude::*;
use signature_core::path::Path;
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::SignatureError;

/// Signature kernel: k(X, Y) = <S(X), S(Y)>
///
/// This is a universal characteristic kernel on path space (Chevyrev-Oberhauser 2022).
/// It can distinguish ANY two distinct measures on path space, making it ideal for:
/// - Two-sample testing (is synthetic data realistic?)
/// - Distribution matching (training generators)
/// - Kernel regression (pricing)
pub fn signature_kernel(
    path_x: &Path,
    path_y: &Path,
    config: &SignatureConfig,
) -> Result<f64, SignatureError> {
    let sig_x = compute_signature(path_x, config)?;
    let sig_y = compute_signature(path_y, config)?;

    let feat_x = sig_x.to_features();
    let feat_y = sig_y.to_features();

    let dot: f64 = feat_x.iter().zip(feat_y.iter()).map(|(a, b)| a * b).sum();
    Ok(dot)
}

/// Compute the Gram matrix K_{ij} = k(X_i, X_j) for a set of paths.
pub fn gram_matrix(
    paths: &[Path],
    config: &SignatureConfig,
) -> Result<Vec<Vec<f64>>, SignatureError> {
    let n = paths.len();

    // Pre-compute all signatures
    let sigs: Vec<Vec<f64>> = paths
        .par_iter()
        .map(|path| {
            let sig = compute_signature(path, config)?;
            Ok(sig.to_features())
        })
        .collect::<Result<Vec<_>, SignatureError>>()?;

    // Compute Gram matrix (symmetric, so only compute upper triangle)
    let mut gram = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in i..n {
            let dot: f64 = sigs[i].iter().zip(sigs[j].iter()).map(|(a, b)| a * b).sum();
            gram[i][j] = dot;
            gram[j][i] = dot;
        }
    }

    Ok(gram)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_signature_kernel_self() {
        let path = Path::new(array![[0.0], [1.0], [2.0]]).unwrap();
        let config = SignatureConfig {
            depth: 2,
            parallel: false,
            ..Default::default()
        };
        let k = signature_kernel(&path, &path, &config).unwrap();
        // Self-kernel should be positive
        assert!(k > 0.0);
    }

    #[test]
    fn test_gram_matrix_symmetric() {
        let paths = vec![
            Path::new(array![[0.0], [1.0], [2.0]]).unwrap(),
            Path::new(array![[0.0], [0.5], [3.0]]).unwrap(),
        ];
        let config = SignatureConfig {
            depth: 2,
            parallel: false,
            ..Default::default()
        };
        let gram = gram_matrix(&paths, &config).unwrap();
        assert!((gram[0][1] - gram[1][0]).abs() < 1e-12);
    }
}
