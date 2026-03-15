use rayon::prelude::*;
use signature_core::path::Path;
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::SignatureError;

/// Maximum Mean Discrepancy (MMD) with signature kernel.
///
/// MMD²(P, Q) = E_{x,x'~P}[k(x,x')] - 2 E_{x~P,y~Q}[k(x,y)] + E_{y,y'~Q}[k(y,y')]
///
/// This measures the "distance" between two distributions over paths.
/// MMD = 0 iff P = Q (since signature kernel is characteristic).
///
/// Use cases:
/// - Evaluate quality of synthetic market data
/// - Loss function for training market generators
/// - Model selection / goodness-of-fit testing
pub fn signature_mmd_squared(
    real_paths: &[Path],
    synthetic_paths: &[Path],
    config: &SignatureConfig,
) -> Result<f64, SignatureError> {
    // Pre-compute all signature features
    let real_sigs: Vec<Vec<f64>> = real_paths
        .par_iter()
        .map(|p| Ok(compute_signature(p, config)?.to_features()))
        .collect::<Result<Vec<_>, SignatureError>>()?;

    let syn_sigs: Vec<Vec<f64>> = synthetic_paths
        .par_iter()
        .map(|p| Ok(compute_signature(p, config)?.to_features()))
        .collect::<Result<Vec<_>, SignatureError>>()?;

    let n = real_sigs.len() as f64;
    let m = syn_sigs.len() as f64;

    // E[k(x,x')]
    let mut kxx = 0.0;
    for i in 0..real_sigs.len() {
        for j in 0..real_sigs.len() {
            kxx += dot(&real_sigs[i], &real_sigs[j]);
        }
    }
    kxx /= n * n;

    // E[k(y,y')]
    let mut kyy = 0.0;
    for i in 0..syn_sigs.len() {
        for j in 0..syn_sigs.len() {
            kyy += dot(&syn_sigs[i], &syn_sigs[j]);
        }
    }
    kyy /= m * m;

    // E[k(x,y)]
    let mut kxy = 0.0;
    for i in 0..real_sigs.len() {
        for j in 0..syn_sigs.len() {
            kxy += dot(&real_sigs[i], &syn_sigs[j]);
        }
    }
    kxy /= n * m;

    Ok(kxx - 2.0 * kxy + kyy)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gbm::GeometricBrownianMotion;

    #[test]
    fn test_mmd_same_distribution() {
        let gbm = GeometricBrownianMotion::new(100.0, 0.05, 0.2, 0.1, 20);
        let paths1 = gbm.sample_paths(30);
        let paths2 = gbm.sample_paths(30);

        let config = SignatureConfig {
            depth: 2,
            parallel: false,
            ..Default::default()
        };
        let mmd = signature_mmd_squared(&paths1, &paths2, &config).unwrap();
        // MMD between two samples from the same distribution should be small
        // (but not exactly 0 due to finite sample)
        assert!(mmd.abs() < 100.0, "MMD too large: {}", mmd);
    }
}
