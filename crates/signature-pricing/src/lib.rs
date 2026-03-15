//! # signature-pricing
//!
//! Expected Signature Pricing: price path-dependent options using the expected signature.
//!
//! The key insight (Lyons-Ni, Arribas-Salvi-Szpruch):
//!   E[f(X)] ≈ <ℓ, E[S(X)]>
//!
//! where ℓ is a linear functional on the tensor algebra, learned from payoff structure.
//! Once E[S(X)] is computed (by Monte Carlo or analytically), pricing ANY path-dependent
//! payoff becomes a simple dot product — no new simulation needed.

pub mod expected_signature;
pub mod payoffs;
pub mod pricer;

pub use pricer::SignaturePricer;
