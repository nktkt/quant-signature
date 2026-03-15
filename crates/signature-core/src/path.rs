use ndarray::{Array2, ArrayView1, ArrayView2, s};

use crate::error::SignatureError;

/// A multi-dimensional path X: [0,T] -> R^d represented as discrete time steps.
///
/// Shape: (num_steps, dim) where each row is a point in R^d.
#[derive(Debug, Clone)]
pub struct Path {
    data: Array2<f64>,
}

impl Path {
    /// Create a path from a 2D array of shape (num_steps, dim).
    pub fn new(data: Array2<f64>) -> Result<Self, SignatureError> {
        if data.nrows() < 2 {
            return Err(SignatureError::PathTooShort(data.nrows()));
        }
        Ok(Self { data })
    }

    /// Create from a 1D time series (single channel).
    pub fn from_1d(values: &[f64]) -> Result<Self, SignatureError> {
        let n = values.len();
        if n < 2 {
            return Err(SignatureError::PathTooShort(n));
        }
        let data = Array2::from_shape_fn((n, 1), |(i, _)| values[i]);
        Ok(Self { data })
    }

    /// Number of time steps.
    pub fn len(&self) -> usize {
        self.data.nrows()
    }

    /// Whether the path is empty (always false for valid paths, since min length is 2).
    pub fn is_empty(&self) -> bool {
        self.data.nrows() == 0
    }

    /// Dimension of the path (number of channels).
    pub fn dim(&self) -> usize {
        self.data.ncols()
    }

    /// Get the increments dX_i = X_{i+1} - X_i, shape (num_steps-1, dim).
    pub fn increments(&self) -> Array2<f64> {
        let n = self.data.nrows();
        let d = self.data.ncols();
        let mut inc = Array2::zeros((n - 1, d));
        for i in 0..n - 1 {
            for j in 0..d {
                inc[[i, j]] = self.data[[i + 1, j]] - self.data[[i, j]];
            }
        }
        inc
    }

    /// View the raw data.
    pub fn data(&self) -> ArrayView2<'_, f64> {
        self.data.view()
    }

    /// Get a single time step.
    pub fn step(&self, i: usize) -> ArrayView1<'_, f64> {
        self.data.row(i)
    }

    /// Extract a sub-path from index `start` to `end` (inclusive).
    pub fn segment(&self, start: usize, end: usize) -> Result<Self, SignatureError> {
        if end <= start {
            return Err(SignatureError::EmptySegment);
        }
        let data = self.data.slice(s![start..=end, ..]).to_owned();
        Self::new(data)
    }
}

/// Path augmentation: add a time channel as the first dimension.
/// This is standard practice — makes the signature "see" the parameterization.
pub fn add_time_channel(path: &Path) -> Path {
    let n = path.len();
    let d = path.dim();
    let mut augmented = Array2::zeros((n, d + 1));

    for i in 0..n {
        // Time channel: linearly spaced [0, 1]
        augmented[[i, 0]] = i as f64 / (n - 1) as f64;
        for j in 0..d {
            augmented[[i, j + 1]] = path.data()[[i, j]];
        }
    }

    Path { data: augmented }
}

/// Lead-lag transformation: doubles the dimension, captures quadratic variation.
/// Essential for capturing volatility information in signatures.
pub fn lead_lag_transform(path: &Path) -> Path {
    let n = path.len();
    let d = path.dim();
    // Lead-lag creates a path of length 2*(n-1)+1 in R^{2d}
    let new_len = 2 * (n - 1) + 1;
    let mut ll = Array2::zeros((new_len, 2 * d));

    // Initial point
    for j in 0..d {
        ll[[0, j]] = path.data()[[0, j]];
        ll[[0, d + j]] = path.data()[[0, j]];
    }

    for i in 0..(n - 1) {
        // Lead step: update first d coordinates
        let idx_lead = 2 * i + 1;
        for j in 0..d {
            ll[[idx_lead, j]] = path.data()[[i + 1, j]]; // lead updates
            ll[[idx_lead, d + j]] = path.data()[[i, j]]; // lag stays
        }
        // Lag step: update last d coordinates
        let idx_lag = 2 * i + 2;
        for j in 0..d {
            ll[[idx_lag, j]] = path.data()[[i + 1, j]]; // lead stays
            ll[[idx_lag, d + j]] = path.data()[[i + 1, j]]; // lag catches up
        }
    }

    Path { data: ll }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_path_creation() {
        let data = array![[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]];
        let path = Path::new(data).unwrap();
        assert_eq!(path.len(), 3);
        assert_eq!(path.dim(), 2);
    }

    #[test]
    fn test_increments() {
        let data = array![[0.0], [1.0], [4.0]];
        let path = Path::new(data).unwrap();
        let inc = path.increments();
        assert_eq!(inc[[0, 0]], 1.0);
        assert_eq!(inc[[1, 0]], 3.0);
    }

    #[test]
    fn test_add_time() {
        let data = array![[5.0], [10.0], [15.0]];
        let path = Path::new(data).unwrap();
        let aug = add_time_channel(&path);
        assert_eq!(aug.dim(), 2);
        assert_eq!(aug.data()[[0, 0]], 0.0);
        assert_eq!(aug.data()[[2, 0]], 1.0);
    }

    #[test]
    fn test_lead_lag() {
        let data = array![[1.0], [2.0], [4.0]];
        let path = Path::new(data).unwrap();
        let ll = lead_lag_transform(&path);
        assert_eq!(ll.dim(), 2); // doubled dimension
        assert_eq!(ll.len(), 5); // 2*(3-1)+1
    }
}
