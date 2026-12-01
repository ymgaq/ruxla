//! Errors.

/// A specialized result type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Errors found in the IR or while evaluating it.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A primitive was applied to inputs or parameters it does not accept.
    #[error("{prim}: {message}")]
    Type {
        /// The primitive.
        prim: &'static str,
        /// What is wrong.
        message: String,
    },
    /// A primitive or rule is not implemented for these inputs yet.
    #[error("{prim}: unsupported: {message}")]
    Unsupported {
        /// The primitive.
        prim: &'static str,
        /// What is not supported.
        message: String,
    },
    /// A function or serialized function is not well formed.
    #[error("malformed IR: {0}")]
    Malformed(String),
}

impl Error {
    /// Creates an [`Error::Type`].
    pub fn type_error(prim: &'static str, message: impl Into<String>) -> Self {
        Self::Type {
            prim,
            message: message.into(),
        }
    }

    /// Creates an [`Error::Unsupported`].
    pub fn unsupported(prim: &'static str, message: impl Into<String>) -> Self {
        Self::Unsupported {
            prim,
            message: message.into(),
        }
    }
}
