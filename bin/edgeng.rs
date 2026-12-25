//! Thin workspace-level EdgeNG CLI assembly binary.
//!
//! Compiles and registers all supported model plugins into a single binary,
//! keeping `packages/serve/` strictly free of model-specific dependencies.

use std::process::ExitCode;

fn main() -> ExitCode {
    edgeng_model_qwen4::register();
    edgeng_model_qwen3_5::register();

    edgeng_serve::cli::run_cli()
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_cpp_model_backends_are_statically_registered() {
        let backends = edgeng_core_ffi::list_backends();
        for expected in ["qwen4_moe", "qwen3_5"] {
            assert!(
                backends.iter().any(|b| b == expected),
                "expected C++ backend '{expected}' in single-binary build; got {backends:?}"
            );
        }
    }
}
