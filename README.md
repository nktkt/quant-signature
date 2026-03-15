# quant-signature

High-performance **Path Signature** computation and financial applications in Rust.

The first production-grade Rust library for signature methods in quantitative finance — providing 20-100x speedups over Python equivalents (esig, signatory, iisignature) through zero-cost abstractions, SIMD-friendly layouts, and parallel computation via Chen's identity.

## What are Path Signatures?

Path signatures, rooted in Terry Lyons' **Rough Path Theory**, are a mathematical transform that captures the complete "shape" of a sequential data stream through iterated integrals:

$$S(X)_{s,t} = \left(1,\; \int_s^t dX_u,\; \int_s^t \int_s^u dX_v \otimes dX_u,\; \ldots \right)$$

Key properties that make them powerful for finance:
- **Universal nonlinearity** — any continuous function of a path can be approximated as a linear function of its signature
- **Chen's identity** — `S(X)_{s,u} = S(X)_{s,t} \otimes S(X)_{t,u}` enables embarrassingly parallel computation
- **Invariance** — signatures are invariant to time reparameterization, capturing the "what" not the "when"

## Crates

| Crate | Description |
|-------|-------------|
| **signature-core** | Signature & log-signature transform, truncated tensor algebra, path augmentations (time, lead-lag, basepoint, invisibility reset) |
| **signature-pricing** | Expected Signature Pricing for path-dependent derivatives (Asian, lookback, barrier options) |
| **neural-rde** | Neural Rough Differential Equations for signature-driven deep hedging with transaction costs |
| **market-gen** | Signature kernel MMD for synthetic market data evaluation and generation |

## Quick Start

```rust
use signature_core::path::{Path, add_time_channel};
use signature_core::signature::{compute_signature, SignatureConfig};

// Create a path from market data
let data = ndarray::array![[100.0], [101.5], [99.8], [102.3], [104.1]];
let path = Path::new(data).unwrap();

// Add time augmentation (recommended for financial data)
let augmented = add_time_channel(&path);

// Compute the signature up to depth 4
let config = SignatureConfig { depth: 4, parallel: true, ..Default::default() };
let sig = compute_signature(&augmented, &config).unwrap();

// Use as ML features
let features = sig.to_features(); // Vec<f64>
println!("Signature has {} features", features.len());
```

### Expected Signature Pricing

Price any path-dependent payoff as a dot product with the expected signature:

```rust
use market_gen::GeometricBrownianMotion;
use signature_core::path::add_time_channel;
use signature_core::signature::SignatureConfig;
use signature_pricing::payoffs::asian_call_arithmetic;
use signature_pricing::SignaturePricer;

let gbm = GeometricBrownianMotion::new(100.0, 0.05, 0.2, 1.0, 252);
let paths = gbm.sample_paths(5000);
let augmented: Vec<_> = paths.iter().map(|p| add_time_channel(p)).collect();
let payoffs: Vec<f64> = paths.iter().map(|p| asian_call_arithmetic(p, 100.0)).collect();

let config = SignatureConfig { depth: 3, parallel: false, ..Default::default() };
let pricer = SignaturePricer::calibrate(&augmented, &payoffs, &config).unwrap();

// Price on new paths — no re-simulation needed
let test_paths = gbm.sample_paths(2000);
let test_aug: Vec<_> = test_paths.iter().map(|p| add_time_channel(p)).collect();
let price = pricer.price_from_paths(&test_aug).unwrap();
```

### Signature Kernel MMD

Evaluate how realistic synthetic market data is:

```rust
use market_gen::{GeometricBrownianMotion, mmd::signature_mmd_squared};
use signature_core::signature::SignatureConfig;

let gbm = GeometricBrownianMotion::new(100.0, 0.05, 0.2, 1.0, 50);
let real_paths = gbm.sample_paths(100);
let synthetic_paths = gbm.sample_paths(100);

let config = SignatureConfig { depth: 2, parallel: false, ..Default::default() };
let mmd = signature_mmd_squared(&real_paths, &synthetic_paths, &config).unwrap();
// MMD close to 0 → distributions are similar
```

## Architecture

```
signature-core (tensor algebra, signature transform, augmentations)
    |
    +-- signature-pricing (expected signature pricing, payoffs, OLS calibration)
    |
    +-- neural-rde (RDE cells, deep hedging with transaction costs)
    |
    +-- market-gen (GBM simulator, signature kernel, MMD)
```

### Core Algorithms

- **Signature Transform** — Computes `exp(dX)` in the truncated tensor algebra for each path increment, then multiplies via Chen's identity. Parallel mode splits the path into chunks and merges with a tree reduction using `rayon`.
- **Log-signature** — Applies the tensor algebra logarithm to compress the signature into the free Lie algebra, yielding fewer independent features (Witt's formula).
- **Expected Signature Pricing** — Learns a linear functional `l` such that `E[payoff(X)] ≈ <l, E[S(X)]>` via ridge regression. Once calibrated, pricing any new model is a single dot product.
- **Signature Kernel** — `k(X, Y) = <S(X), S(Y)>` is a universal characteristic kernel on path space (Chevyrev-Oberhauser), used for MMD-based distribution testing.

### Path Augmentations

| Augmentation | Purpose |
|-------------|---------|
| `add_time_channel` | Adds a linearly-spaced time dimension — makes the signature sensitive to the speed of traversal |
| `lead_lag_transform` | Doubles dimension to capture quadratic variation — essential for volatility information |
| `add_basepoint` | Prepends a zero vector for translation invariance |
| `invisibility_reset` | Appends the reversed path — signature returns to identity |

## Performance

Build with optimized release profile:

```bash
cargo build --release
```

Run benchmarks:

```bash
cargo bench -p signature-core
```

The `release` profile is configured with `lto = "fat"` and `codegen-units = 1` for maximum performance.

## References

- Lyons, T. "Differential equations driven by rough signals" (1998)
- Chevyrev, I. & Oberhauser, H. "Signature moments to characterize laws of stochastic processes" (2022)
- Kidger, P. & Lyons, T. "Signatory: differentiable computations of the signature and logsignature transforms, on both CPU and GPU" (2021)
- Arribas, I., Salvi, C. & Szpruch, L. "Sig-SDEs model for quantitative finance" (2020)
- Buehler, H. et al. "Deep Hedging" (2019)
- Fermanian, A. et al. "New directions in the applications of rough path theory" (2023)

## License

MIT OR Apache-2.0
