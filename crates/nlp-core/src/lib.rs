//! # nlp-core
//!
//! A pure-Rust port of Torchship's NPC speech matcher, `$intent_matcher` (MOO, v2.0, rev 17):
//! the same tokenizer, phrase index, typo repair, IDF-weighted F-score, guards, rules and result
//! map, verb for verb. The goal is exact parity: every golden case recorded from the live MOO
//! must give the same result here (see `tests/golden.rs`).
//!
//! The crate knows nothing about the daemon. Values cross into it as [`val::Val`], which keeps
//! MOO's semantics (case-insensitive strings, sorted maps). The native-verb layer (`moor-nlp`)
//! converts daemon values to and from it.

pub mod config;
pub mod index;
pub mod json;
pub mod matcher;
pub mod stages;
pub mod text;
pub mod val;

pub use config::Config;
pub use matcher::{Env, Matcher, Outcome, Rescue, Rescuer, Scoped};
pub use val::{Val, VMap};

/// What can go wrong, by the MOO error the native layer raises for it.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// E_TYPE: an argument of the wrong type
    Type(String),
    /// E_RANGE: a list too short
    Range(String),
    /// E_INVARG: the matcher's own tables are unusable
    Config(String),
}

impl Error {
    pub fn code(&self) -> &'static str {
        match self {
            Error::Type(_) => "E_TYPE",
            Error::Range(_) => "E_RANGE",
            Error::Config(_) => "E_INVARG",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            Error::Type(m) | Error::Range(m) | Error::Config(m) => m,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code(), self.message())
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
