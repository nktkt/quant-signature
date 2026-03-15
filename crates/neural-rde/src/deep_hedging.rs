use signature_core::path::Path;
use signature_core::signature::{compute_signature, SignatureConfig};
use signature_core::SignatureError;

/// Signature-based deep hedging strategy.
///
/// The hedging problem: given a derivative with payoff g(X), find a trading
/// strategy δ_t that minimizes the hedging error:
///   risk( g(X) - ∫ δ_t dS_t - cost(δ) )
///
/// Using signatures, we parameterize δ_t = <w, S(X)_{0,t}> — a linear function
/// of the signature computed up to time t. This is powerful because:
/// 1. Signatures are universal nonlinear features of the path
/// 2. The strategy automatically adapts to path-dependent patterns
/// 3. Transaction costs can be incorporated into the loss function
pub struct SignatureHedger {
    /// Weights for the hedging strategy: δ_t = <weights, sig(X_{0,t})>
    pub weights: Vec<f64>,
    pub config: SignatureConfig,
    /// Transaction cost (proportional)
    pub cost_rate: f64,
}

impl SignatureHedger {
    /// Compute the hedge ratio at each time step.
    ///
    /// Returns n-2 ratios: δ_t for t = 1, ..., n-2.
    /// δ_t uses information from path[0..=t] and is meant to be held over [t, t+1].
    ///
    /// We need at least 2 points to compute a signature, so the earliest
    /// computable hedge is at t=1 (using path[0..=1]). The last hedge at
    /// t=n-2 is applied to the price change S_{n-1} - S_{n-2}.
    pub fn compute_hedge_ratios(&self, path: &Path) -> Result<Vec<f64>, SignatureError> {
        let n = path.len();
        if n < 3 {
            return Ok(vec![]);
        }
        let mut ratios = Vec::with_capacity(n - 2);

        // δ_t for t = 1, ..., n-2: use info up to time t, apply to [t, t+1]
        for t in 1..n - 1 {
            let sub_path = path.segment(0, t)?;
            let sig = compute_signature(&sub_path, &self.config)?;
            let features = sig.to_features();

            let ratio: f64 = features
                .iter()
                .zip(self.weights.iter())
                .map(|(f, w)| f * w)
                .sum();
            ratios.push(ratio);
        }

        Ok(ratios)
    }

    /// Compute the P&L of the hedging strategy (including transaction costs).
    ///
    /// P&L = Σ_{t=1}^{n-2} δ_t * (S_{t+1} - S_t) - transaction_costs
    /// Hedging error = payoff - hedge_gain - total_cost
    pub fn compute_pnl(
        &self,
        path: &Path,
        payoff: f64,
    ) -> Result<f64, SignatureError> {
        let ratios = self.compute_hedge_ratios(path)?;
        let price_col = 0; // first column is the asset price

        let mut hedge_gain = 0.0;
        let mut total_cost = 0.0;
        let mut prev_ratio = 0.0;

        for (i, &ratio) in ratios.iter().enumerate() {
            // ratios[i] = δ_{i+1}, applied to price change S_{i+2} - S_{i+1}
            let t = i + 1;
            let ds = path.data()[[t + 1, price_col]] - path.data()[[t, price_col]];
            hedge_gain += ratio * ds;

            // Transaction cost at time of rebalancing
            let trade_size = (ratio - prev_ratio).abs();
            total_cost += self.cost_rate * trade_size * path.data()[[t, price_col]];
            prev_ratio = ratio;
        }

        // Hedging error = payoff - hedge_gain - cost
        Ok(payoff - hedge_gain - total_cost)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use signature_core::tensor::signature_size;

    #[test]
    fn test_hedge_ratios() {
        let dim = 1;
        let depth = 2;
        let n_features = signature_size(dim, depth);

        let hedger = SignatureHedger {
            weights: vec![0.0; n_features],
            config: SignatureConfig {
                depth,
                parallel: false,
                ..Default::default()
            },
            cost_rate: 0.001,
        };

        // 4 points → n-2 = 2 hedge ratios (at t=1 and t=2)
        let path = Path::new(array![[100.0], [101.0], [99.0], [102.0]]).unwrap();
        let ratios = hedger.compute_hedge_ratios(&path).unwrap();
        assert_eq!(ratios.len(), 2);
    }

    #[test]
    fn test_hedge_ratios_short_path() {
        let dim = 1;
        let depth = 2;
        let n_features = signature_size(dim, depth);

        let hedger = SignatureHedger {
            weights: vec![0.0; n_features],
            config: SignatureConfig {
                depth,
                parallel: false,
                ..Default::default()
            },
            cost_rate: 0.001,
        };

        // 2 points → 0 hedge ratios (can't hedge with only 2 points)
        let path = Path::new(array![[100.0], [101.0]]).unwrap();
        let ratios = hedger.compute_hedge_ratios(&path).unwrap();
        assert_eq!(ratios.len(), 0);
    }
}
