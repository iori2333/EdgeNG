use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // packages/models/qwen4_moe/rust -> repo root is 4 levels up.
    if let Some(repo_root) = manifest_dir.ancestors().nth(4) {
        let candidate = env::var("EDGENG_CORE_LIB_DIR")
            .ok()
            .map(PathBuf::from)
            .or_else(|| {
                env::var("EDGENG_BUILD_DIR")
                    .ok()
                    .map(|b| PathBuf::from(b).join("packages/core"))
            })
            .or_else(|| {
                for rel in [
                    "build/p0-sm86/packages/core",
                    "build/debug-sm86/packages/core",
                    "build/packages/core",
                ] {
                    let p = repo_root.join(rel);
                    if p.join("libedgeng_core.so").is_file() {
                        return Some(p);
                    }
                }
                None
            });
        if let Some(dir) = candidate {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
        }
    }
    println!("cargo:rerun-if-env-changed=EDGENG_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=EDGENG_CORE_LIB_DIR");
}
