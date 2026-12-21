//! Thin workspace-level EdgeNG CLI assembly binary.
//!
//! Model codec plugins are enabled via Cargo features (mirroring `EDGENG_MODELS`
//! in the root `CMakeLists.txt`), keeping `packages/serve/` strictly free of
//! model-specific dependencies.

use std::process::ExitCode;

fn main() -> ExitCode {
    #[cfg(feature = "model-qwen4-moe")]
    edgeng_model_qwen4::register();

    edgeng_serve::cli::run_cli()
}
