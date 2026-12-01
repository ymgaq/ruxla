//! Error types.

use std::path::PathBuf;

/// A specialized [`Result`](std::result::Result) for PJRT operations.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors returned by this crate.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The plugin's shared library could not be loaded.
    #[error("failed to load PJRT plugin `{}`", path.display())]
    Load {
        /// The path of the plugin.
        path: PathBuf,
        /// The underlying error from the dynamic loader.
        #[source]
        source: libloading::Error,
    },

    /// The plugin does not provide a function this crate needs.
    ///
    /// This happens when the plugin implements an older version of the PJRT
    /// C API than the one this crate was built against.
    #[error("the PJRT plugin does not provide `{0}`")]
    MissingFunction(&'static str),

    /// A PJRT function returned an error.
    #[error("PJRT error ({code:?}): {message}")]
    Pjrt {
        /// The error code.
        code: ErrorCode,
        /// The error message from the plugin.
        message: String,
    },

    /// A host buffer does not match the shape and element type it is used with.
    #[error("host buffer mismatch: {0}")]
    HostBuffer(String),
}

/// Error codes of the PJRT C API.
///
/// These follow the canonical error codes of Abseil (`absl::StatusCode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
// The variants are Abseil's status codes, documented there.
#[allow(missing_docs)]
pub enum ErrorCode {
    Cancelled,
    Unknown,
    InvalidArgument,
    DeadlineExceeded,
    NotFound,
    AlreadyExists,
    PermissionDenied,
    ResourceExhausted,
    FailedPrecondition,
    Aborted,
    OutOfRange,
    Unimplemented,
    Internal,
    Unavailable,
    DataLoss,
    Unauthenticated,
    /// A code that this crate does not know.
    Other(u32),
}

impl ErrorCode {
    pub(crate) fn from_raw(code: u32) -> Self {
        match code {
            1 => Self::Cancelled,
            2 => Self::Unknown,
            3 => Self::InvalidArgument,
            4 => Self::DeadlineExceeded,
            5 => Self::NotFound,
            6 => Self::AlreadyExists,
            7 => Self::PermissionDenied,
            8 => Self::ResourceExhausted,
            9 => Self::FailedPrecondition,
            10 => Self::Aborted,
            11 => Self::OutOfRange,
            12 => Self::Unimplemented,
            13 => Self::Internal,
            14 => Self::Unavailable,
            15 => Self::DataLoss,
            16 => Self::Unauthenticated,
            other => Self::Other(other),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_code_from_raw_matches_absl() {
        assert_eq!(ErrorCode::from_raw(3), ErrorCode::InvalidArgument);
        assert_eq!(ErrorCode::from_raw(16), ErrorCode::Unauthenticated);
        assert_eq!(ErrorCode::from_raw(99), ErrorCode::Other(99));
    }
}
