use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::path::Path;
use signature_core::SignatureError;

/// RDE Cell: the core building block of a Neural RDE.
///
/// At each time step, the cell:
/// 1. Takes the log-signature of the driving path over a window
/// 2. Feeds it through a neural network to get the "vector field"
/// 3. Updates the hidden state via a rough integral step
///
/// For now, this implements a linear RDE (no neural network),
/// which is already useful for signature-linear models.
#[derive(Debug, Clone)]
pub struct RdeCell {
    /// Dimension of the hidden state.
    pub hidden_dim: usize,
    /// Dimension of the driving signal.
    pub input_dim: usize,
    /// Signature depth for the driving signal.
    pub sig_depth: usize,
    /// Linear map from signature features to hidden state update.
    /// Shape: (hidden_dim, num_sig_features)
    pub weights: Vec<Vec<f64>>,
}

impl RdeCell {
    /// Create a new RDE cell with random initialization.
    pub fn new(hidden_dim: usize, input_dim: usize, sig_depth: usize) -> Self {
        let num_features = signature_core::tensor::signature_size(input_dim, sig_depth);

        // Xavier initialization
        let scale = (2.0 / (hidden_dim + num_features) as f64).sqrt();
        let weights = (0..hidden_dim)
            .map(|_| {
                (0..num_features)
                    .map(|_| scale * (rand_simple() * 2.0 - 1.0))
                    .collect()
            })
            .collect();

        Self {
            hidden_dim,
            input_dim,
            sig_depth,
            weights,
        }
    }

    /// Forward pass: compute hidden state update from a path segment.
    ///
    /// h_{t+1} = h_t + W * sig(X_{t, t+1})
    pub fn forward(
        &self,
        hidden: &[f64],
        path_segment: &Path,
    ) -> Result<Vec<f64>, SignatureError> {
        let config = SignatureConfig {
            depth: self.sig_depth,
            parallel: false,
            ..Default::default()
        };
        let sig = compute_signature(path_segment, &config)?;
        let features = sig.to_features();

        let mut new_hidden = hidden.to_vec();
        for i in 0..self.hidden_dim {
            let mut update = 0.0;
            for j in 0..features.len() {
                update += self.weights[i][j] * features[j];
            }
            new_hidden[i] += update;
        }

        Ok(new_hidden)
    }

    /// Run the RDE over an entire path, splitting into windows.
    ///
    /// `window_size` must be >= 1.
    pub fn run(
        &self,
        path: &Path,
        window_size: usize,
    ) -> Result<Vec<Vec<f64>>, SignatureError> {
        if window_size == 0 {
            return Err(SignatureError::InvalidTruncationLevel(0));
        }
        let n = path.len();
        let mut hidden = vec![0.0; self.hidden_dim];
        let mut trajectory = vec![hidden.clone()];

        let mut t = 0;
        while t + 1 < n {
            let end = (t + window_size).min(n - 1);
            let segment = path.segment(t, end)?;
            hidden = self.forward(&hidden, &segment)?;
            trajectory.push(hidden.clone());
            t = end;
        }

        Ok(trajectory)
    }
}

/// Simple deterministic pseudo-random (for reproducibility without pulling in rand).
fn rand_simple() -> f64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEED: AtomicU64 = AtomicU64::new(12345);
    let s = SEED
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |s| {
            let mut next = s;
            next ^= next << 13;
            next ^= next >> 7;
            next ^= next << 17;
            // Ensure we never produce zero (xorshift fixpoint)
            Some(if next == 0 { 1 } else { next })
        })
        .unwrap(); // fetch_update with Some always succeeds
    (s as f64) / (u64::MAX as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_rde_cell_forward() {
        let cell = RdeCell::new(4, 2, 2);
        let path = Path::new(array![[0.0, 0.0], [1.0, 0.5], [2.0, 1.0]]).unwrap();
        let hidden = vec![0.0; 4];
        let new_hidden = cell.forward(&hidden, &path).unwrap();
        assert_eq!(new_hidden.len(), 4);
        // Hidden state should have changed from zero
        assert!(new_hidden.iter().any(|&v| v.abs() > 1e-10));
    }

    #[test]
    fn test_rde_run() {
        let cell = RdeCell::new(3, 1, 2);
        let path = Path::new(array![[0.0], [1.0], [3.0], [2.0], [5.0], [4.0]]).unwrap();
        let trajectory = cell.run(&path, 2).unwrap();
        assert!(trajectory.len() >= 2);
    }
}
