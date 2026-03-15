//! # market-gen
//!
//! Signature-based synthetic market data generation.
//!
//! Uses the Maximum Mean Discrepancy (MMD) with signature kernels to generate
//! synthetic market paths that are statistically indistinguishable from real data.
//!
//! The signature kernel k(X, Y) = <S(X), S(Y)> provides a universal characteristic
//! kernel on path space — it can distinguish any two distributions over paths.

pub mod gbm;
pub mod signature_kernel;
pub mod mmd;

pub use gbm::GeometricBrownianMotion;
