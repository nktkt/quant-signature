use signature_core::path::Path;

/// Payoff functions for path-dependent derivatives.
///
/// In the expected signature framework, we learn a linear functional ℓ such that
/// E[payoff(X)] ≈ <ℓ, E[S(X)]>. These functions compute the actual payoff for
/// calibration / regression.

/// European call payoff: max(S_T - K, 0)
pub fn european_call(path: &Path, strike: f64) -> f64 {
    let terminal = path.data()[[path.len() - 1, 0]];
    (terminal - strike).max(0.0)
}

/// European put payoff: max(K - S_T, 0)
pub fn european_put(path: &Path, strike: f64) -> f64 {
    let terminal = path.data()[[path.len() - 1, 0]];
    (strike - terminal).max(0.0)
}

/// Asian call payoff (arithmetic average): max(avg(S) - K, 0)
pub fn asian_call_arithmetic(path: &Path, strike: f64) -> f64 {
    let n = path.len() as f64;
    let avg: f64 = (0..path.len())
        .map(|i| path.data()[[i, 0]])
        .sum::<f64>()
        / n;
    (avg - strike).max(0.0)
}

/// Lookback call payoff: S_T - min(S)
pub fn lookback_call(path: &Path) -> f64 {
    let terminal = path.data()[[path.len() - 1, 0]];
    let min_val = (0..path.len())
        .map(|i| path.data()[[i, 0]])
        .fold(f64::INFINITY, f64::min);
    terminal - min_val
}

/// Up-and-out barrier call: European call that knocks out if S ever exceeds barrier.
pub fn barrier_up_out_call(path: &Path, strike: f64, barrier: f64) -> f64 {
    let knocked_out = (0..path.len()).any(|i| path.data()[[i, 0]] >= barrier);
    if knocked_out {
        0.0
    } else {
        european_call(path, strike)
    }
}

/// Generic payoff as a callable.
pub type PayoffFn = Box<dyn Fn(&Path) -> f64 + Send + Sync>;
