//! EdgeNG model-agnostic serving layer: Canonical IR, Codec SPI, Tokio
//! `AsyncFd(eventfd)` bridge, multi-protocol Axum adapters, and grouped CLI.

pub mod adapters;
pub mod app;
pub mod bench;
pub mod cli;
pub mod codec;
pub mod engine;
pub mod hf;
pub mod ir;
pub mod runner;

pub use edgeng_core_ffi;
