use std::fmt;
use std::io;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Io(io::Error),
    /// A file (model, dataset or image) is malformed.
    Format(String),
    /// A hyperparameter is out of range, e.g. a negative learning rate.
    InvalidParameter(String),
    /// Training produced a non-finite loss, so the weights can no longer be trusted.
    Diverged(String),
}

impl Error {
    pub(crate) fn format(message: impl Into<String>) -> Self {
        Error::Format(message.into())
    }

    pub(crate) fn invalid_parameter(message: impl Into<String>) -> Self {
        Error::InvalidParameter(message.into())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "{e}"),
            Error::Format(message)
            | Error::InvalidParameter(message)
            | Error::Diverged(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            Error::Format(_) | Error::InvalidParameter(_) | Error::Diverged(_) => None,
        }
    }
}

impl From<rubigo_nn::Error> for Error {
    fn from(e: rubigo_nn::Error) -> Self {
        match e {
            rubigo_nn::Error::Io(e) => Error::Io(e),
            rubigo_nn::Error::InvalidParameter(message) => Error::InvalidParameter(message),
            rubigo_nn::Error::Format(message) => Error::Format(message),
            other => Error::Format(other.to_string()),
        }
    }
}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
