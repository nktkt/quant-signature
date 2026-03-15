/// Truncated Tensor Algebra element: T(R^d) truncated at level N.
///
/// Stores the components (1, v^1, v^2, ..., v^N) where v^k is a tensor in (R^d)^{⊗k}.
/// Each level-k component is stored as a flat Vec<f64> of length d^k.
///
/// This is the algebraic structure that signatures live in.
#[derive(Debug, Clone)]
pub struct TensorAlgebra {
    /// Dimension of the underlying vector space.
    pub dim: usize,
    /// Truncation level.
    pub depth: usize,
    /// Level 0 is the scalar part. Level k has d^k entries stored row-major.
    pub levels: Vec<Vec<f64>>,
}

impl TensorAlgebra {
    /// Create the identity element (1, 0, 0, ..., 0).
    pub fn identity(dim: usize, depth: usize) -> Self {
        let mut levels = Vec::with_capacity(depth + 1);
        levels.push(vec![1.0]); // scalar = 1
        for k in 1..=depth {
            levels.push(vec![0.0; dim.pow(k as u32)]);
        }
        Self { dim, depth, levels }
    }

    /// Create the zero element (0, 0, ..., 0).
    pub fn zero(dim: usize, depth: usize) -> Self {
        let mut levels = Vec::with_capacity(depth + 1);
        for k in 0..=depth {
            levels.push(vec![0.0; if k == 0 { 1 } else { dim.pow(k as u32) }]);
        }
        Self { dim, depth, levels }
    }

    /// Create a level-1 element from a vector (used for path increments).
    /// Result: (0, v, 0, 0, ..., 0)  — note scalar part is 0, not 1.
    pub fn from_increment(v: &[f64], depth: usize) -> Self {
        let dim = v.len();
        let mut ta = Self::zero(dim, depth);
        ta.levels[1] = v.to_vec();
        ta
    }

    /// Exponential in the tensor algebra: exp(x) = 1 + x + x⊗x/2! + ...
    /// Truncated at the given depth.
    pub fn exp(x: &TensorAlgebra) -> Self {
        let mut result = Self::identity(x.dim, x.depth);
        let mut power = Self::identity(x.dim, x.depth); // x^0 = 1

        for k in 1..=x.depth {
            power = tensor_multiply(&power, x, x.depth);
            let factor = 1.0 / factorial(k);
            for level in 0..=x.depth {
                for i in 0..result.levels[level].len() {
                    result.levels[level][i] += factor * power.levels[level][i];
                }
            }
        }
        result
    }

    /// Logarithm in the tensor algebra: log(1 + x) = x - x^2/2 + x^3/3 - ...
    /// Input must have scalar part = 1.
    pub fn log(s: &TensorAlgebra) -> Self {
        // x = s - 1 (subtract identity)
        let mut x = s.clone();
        x.levels[0][0] -= 1.0;

        let mut result = Self::zero(s.dim, s.depth);
        let mut power = Self::identity(s.dim, s.depth);

        for k in 1..=s.depth {
            power = tensor_multiply(&power, &x, s.depth);
            let sign = if k % 2 == 0 { -1.0 } else { 1.0 };
            let factor = sign / k as f64;
            for level in 0..=s.depth {
                for i in 0..result.levels[level].len() {
                    result.levels[level][i] += factor * power.levels[level][i];
                }
            }
        }
        result
    }

    /// Total number of coefficients across all levels.
    pub fn total_size(&self) -> usize {
        self.levels.iter().map(|l| l.len()).sum()
    }

    /// Flatten all levels into a single vector (useful for ML features).
    pub fn flatten(&self) -> Vec<f64> {
        let mut flat = Vec::with_capacity(self.total_size());
        for level in &self.levels {
            flat.extend_from_slice(level);
        }
        flat
    }

    /// Access a specific multi-index entry at level k.
    /// For level k, indices is a slice of length k, each in [0, dim).
    pub fn get(&self, level: usize, indices: &[usize]) -> f64 {
        assert_eq!(indices.len(), level);
        let flat_idx = multi_index_to_flat(indices, self.dim);
        self.levels[level][flat_idx]
    }

    /// Set a specific multi-index entry.
    pub fn set(&mut self, level: usize, indices: &[usize], value: f64) {
        assert_eq!(indices.len(), level);
        let flat_idx = multi_index_to_flat(indices, self.dim);
        self.levels[level][flat_idx] = value;
    }
}

/// Tensor product (multiplication in the truncated tensor algebra).
///
/// (a ⊗ b)^k = sum_{j=0}^{k} a^j ⊗ b^{k-j}
///
/// This is THE hot loop for signature computation.
pub fn tensor_multiply(a: &TensorAlgebra, b: &TensorAlgebra, depth: usize) -> TensorAlgebra {
    assert_eq!(a.dim, b.dim);
    let dim = a.dim;
    let mut result = TensorAlgebra::zero(dim, depth);

    for k in 0..=depth {
        for j in 0..=k {
            let level_a = j;
            let level_b = k - j;
            if level_a > a.depth || level_b > b.depth {
                continue;
            }
            // Tensor product of level-j and level-(k-j) components
            // Result lives in level k with d^k entries
            tensor_product_add(
                &a.levels[level_a],
                &b.levels[level_b],
                &mut result.levels[k],
                dim,
                level_a,
                level_b,
            );
        }
    }
    result
}

/// Add the tensor product a^j ⊗ b^{k-j} into the target buffer.
fn tensor_product_add(
    a: &[f64],
    b: &[f64],
    target: &mut [f64],
    _dim: usize,
    _level_a: usize,
    _level_b: usize,
) {
    if a.is_empty() || b.is_empty() {
        return;
    }

    let size_a = a.len();
    let size_b = b.len();

    // For each combination of indices in a and b, add a[i]*b[j] at position i*size_b + j
    for i in 0..size_a {
        if a[i] == 0.0 {
            continue; // Skip zero entries for speed
        }
        let base = i * size_b;
        for j in 0..size_b {
            target[base + j] += a[i] * b[j];
        }
    }
}

/// Convert multi-index (i_1, i_2, ..., i_k) to flat index in row-major order.
fn multi_index_to_flat(indices: &[usize], dim: usize) -> usize {
    let mut flat = 0;
    for &idx in indices {
        flat = flat * dim + idx;
    }
    flat
}

fn factorial(n: usize) -> f64 {
    (1..=n).map(|i| i as f64).product()
}

/// Compute the total number of signature coefficients up to level N for dimension d.
/// = 1 + d + d^2 + ... + d^N = (d^{N+1} - 1) / (d - 1) for d > 1
pub fn signature_size(dim: usize, depth: usize) -> usize {
    if dim == 1 {
        return depth + 1;
    }
    (dim.pow(depth as u32 + 1) - 1) / (dim - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_identity() {
        let id = TensorAlgebra::identity(2, 3);
        assert_eq!(id.levels[0][0], 1.0);
        assert_eq!(id.levels[1].len(), 2); // d=2, level 1
        assert_eq!(id.levels[2].len(), 4); // d^2=4, level 2
        assert_eq!(id.levels[3].len(), 8); // d^3=8, level 3
    }

    #[test]
    fn test_tensor_multiply_scalars() {
        // Two scalars: 2.0 * 3.0 = 6.0
        let mut a = TensorAlgebra::zero(2, 2);
        a.levels[0][0] = 2.0;
        let mut b = TensorAlgebra::zero(2, 2);
        b.levels[0][0] = 3.0;
        let c = tensor_multiply(&a, &b, 2);
        assert!((c.levels[0][0] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_tensor_multiply_vectors() {
        // (1, [a,b], 0) ⊗ (1, [c,d], 0) should have level-2 = [ac, ad, bc, bd]
        let dim = 2;
        let mut a = TensorAlgebra::identity(dim, 2);
        a.levels[1] = vec![1.0, 2.0];
        let mut b = TensorAlgebra::identity(dim, 2);
        b.levels[1] = vec![3.0, 4.0];

        let c = tensor_multiply(&a, &b, 2);
        // Level 2 = a^1 ⊗ b^1 + a^0 ⊗ b^2 + a^2 ⊗ b^0
        // = [1,2]⊗[3,4] + 1*[0,0,0,0] + [0,0,0,0]*1
        // = [3, 4, 6, 8]
        assert!((c.levels[2][0] - 3.0).abs() < 1e-12);
        assert!((c.levels[2][1] - 4.0).abs() < 1e-12);
        assert!((c.levels[2][2] - 6.0).abs() < 1e-12);
        assert!((c.levels[2][3] - 8.0).abs() < 1e-12);
    }

    #[test]
    fn test_exp_log_roundtrip() {
        let dim = 2;
        let depth = 4;
        let mut x = TensorAlgebra::zero(dim, depth);
        x.levels[1] = vec![0.5, -0.3];

        let exp_x = TensorAlgebra::exp(&x);
        let log_exp_x = TensorAlgebra::log(&exp_x);

        // log(exp(x)) should recover x (up to truncation)
        for i in 0..dim {
            assert!(
                (log_exp_x.levels[1][i] - x.levels[1][i]).abs() < 1e-10,
                "level 1 mismatch at {}: {} vs {}",
                i,
                log_exp_x.levels[1][i],
                x.levels[1][i]
            );
        }
    }

    #[test]
    fn test_signature_size() {
        assert_eq!(signature_size(2, 3), 1 + 2 + 4 + 8); // 15
        assert_eq!(signature_size(3, 2), 1 + 3 + 9); // 13
        assert_eq!(signature_size(1, 5), 6);
    }
}
