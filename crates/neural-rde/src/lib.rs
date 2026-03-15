//! # neural-rde
//!
//! Neural Rough Differential Equations for deep hedging.
//!
//! A Neural RDE models the hidden state evolution as:
//!   dY_t = f_θ(Y_t) dX_t
//!
//! where X is the driving signal (market data) lifted to its log-signature,
//! and f_θ is a neural network. This captures rough path effects while being
//! trainable end-to-end.
//!
//! Application: Deep Hedging with transaction costs — learn an optimal hedging
//! strategy directly from market signature features.

pub mod rde_cell;
pub mod deep_hedging;

pub use rde_cell::RdeCell;
