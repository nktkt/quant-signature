//! # signature-core
//!
//! High-performance path signature computation in Rust.
//!
//! Implements the signature transform from rough path theory — the fundamental
//! mathematical object that captures the "shape" of a path through iterated integrals.
//!
//! ## Key concepts
//!
//! - **Signature**: A sequence of iterated integrals S(X)_0,T = (1, S^1, S^2, ..., S^N)
//!   where S^k lives in the k-fold tensor product of R^d.
//! - **Log-signature**: The logarithm of the signature in the tensor algebra,
//!   providing a compressed representation.
//! - **Truncation level N**: Controls the trade-off between accuracy and computation.

pub mod error;
pub mod path;
pub mod signature;
pub mod log_signature;
pub mod tensor;
pub mod augmentations;

pub use error::SignatureError;
pub use path::Path;
pub use signature::{Signature, SignatureConfig};
pub use log_signature::LogSignature;
pub use tensor::TensorAlgebra;
