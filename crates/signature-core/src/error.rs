use thiserror::Error;

#[derive(Debug, Error)]
pub enum SignatureError {
    #[error("path must have at least 2 time steps, got {0}")]
    PathTooShort(usize),

    #[error("dimension mismatch: expected {expected}, got {got}")]
    DimensionMismatch { expected: usize, got: usize },

    #[error("truncation level must be >= 1, got {0}")]
    InvalidTruncationLevel(usize),

    #[error("empty path segment")]
    EmptySegment,

    #[error("numerical error: {0}")]
    Numerical(String),
}
