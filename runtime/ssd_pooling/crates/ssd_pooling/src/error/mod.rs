// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Crate error type. Each variant maps to one Python exception class.

/// Python exception class an [`Error`] maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// `ValueError`.
    Value,
    /// `RuntimeError`.
    Runtime,
}

/// SsdPooling error.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid argument or configuration -> `ValueError`.
    #[error("{0}")]
    InvalidArgument(String),
    /// Operational failure -> `RuntimeError`.
    #[error("{0}")]
    Runtime(String),
    /// NIXL runtime bridge failure -> `RuntimeError`.
    ///
    /// The source is boxed so this module stays a leaf; `nixl_rt` provides the `From` conversion.
    #[error("{0}")]
    Rt(Box<dyn std::error::Error + Send + Sync>),
    /// OS failure -> `RuntimeError`.
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

/// Crate result alias.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// `ValueError` constructor.
    pub fn invalid(msg: impl Into<String>) -> Self {
        Error::InvalidArgument(msg.into())
    }

    /// `RuntimeError` constructor.
    pub fn runtime(msg: impl Into<String>) -> Self {
        Error::Runtime(msg.into())
    }

    /// Python exception class for this error.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Error::InvalidArgument(_) => ErrorKind::Value,
            Error::Runtime(_) | Error::Rt(_) | Error::Io(_) => ErrorKind::Runtime,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds() {
        assert_eq!(Error::invalid("x").kind(), ErrorKind::Value);
        assert_eq!(Error::runtime("x").kind(), ErrorKind::Runtime);
        let rt = Error::Rt(Box::new(std::fmt::Error));
        assert_eq!(rt.kind(), ErrorKind::Runtime);
        assert_eq!(Error::invalid("boom").to_string(), "boom");
    }
}
