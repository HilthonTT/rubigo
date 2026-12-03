use std::fmt;
use std::io;

/// Everything that can go wrong while fitting, transforming or loading data.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// A hyperparameter is out of range, e.g. a negative learning rate or `k = 0`.
    InvalidParameter(String),
    /// Two inputs do not fit together, e.g. 10 records but 9 targets.
    Shape(String),
    /// The dataset has no records (or too few for the algorithm).
    EmptyDataset,
    /// A matrix is singular or not positive definite.
    Linalg(String),
    /// An iterative algorithm stopped without meeting its tolerance.
    NotConverged(String),
    /// Malformed input, e.g. an unparsable CSV cell.
    Parse(String),
    Io(io::Error),
}

impl Error {
    pub fn invalid_parameter(message: impl Into<String>) -> Self {
        Error::InvalidParameter(message.into())
    }

    pub fn shape(message: impl Into<String>) -> Self {
        Error::Shape(message.into())
    }

    pub fn linalg(message: impl Into<String>) -> Self {
        Error::Linalg(message.into())
    }

    pub fn parse(message: impl Into<String>) -> Self {
        Error::Parse(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidParameter(m) => write!(f, "invalid parameter: {m}"),
            Error::Shape(m) => write!(f, "shape mismatch: {m}"),
            Error::EmptyDataset => f.write_str("the dataset is empty"),
            Error::Linalg(m) => write!(f, "linear algebra: {m}"),
            Error::NotConverged(m) => write!(f, "did not converge: {m}"),
            Error::Parse(m) => f.write_str(m),
            Error::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Returns an [`Error::InvalidParameter`] unless `condition` holds.
///
/// ```
/// # use rubigo_core::{ensure, Result};
/// fn check(k: usize) -> Result<()> {
///     ensure!(k > 0, "k must be at least 1, got {k}");
///     Ok(())
/// }
/// assert!(check(0).is_err());
/// ```
#[macro_export]
macro_rules! ensure {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {
            return Err($crate::Error::InvalidParameter(format!($($message)+)));
        }
    };
}
