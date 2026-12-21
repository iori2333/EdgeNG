use std::env;
use std::path::{Path, PathBuf};

fn find_core_lib_dir(repo_root: &Path) -> PathBuf {
    if let Ok(dir) = env::var("EDGENG_CORE_LIB_DIR") {
        let p = PathBuf::from(dir);
        if p.join("libedgeng_core.so").is_file() {
            return p;
        }
    }
    if let Ok(bdir) = env::var("EDGENG_BUILD_DIR") {
        let p = PathBuf::from(bdir).join("packages/core");
        if p.join("libedgeng_core.so").is_file() {
            return p;
        }
    }
    for rel in [
        "build/p0-sm86/packages/core",
        "build/debug-sm86/packages/core",
        "build/packages/core",
    ] {
        let p = repo_root.join(rel);
        if p.join("libedgeng_core.so").is_file() {
            return p;
        }
    }
    panic!(
        "libedgeng_core.so not found. Build packages/core with CMake first, or set \
         EDGENG_BUILD_DIR / EDGENG_CORE_LIB_DIR."
    );
}

fn find_cuda_include_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("CUDA_INCLUDE_DIR") {
        let p = PathBuf::from(dir);
        if p.join("cuda_runtime.h").is_file() {
            return Some(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"] {
        if let Ok(root) = env::var(var) {
            let p = PathBuf::from(root).join("include");
            if p.join("cuda_runtime.h").is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(out) = std::process::Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let nvcc_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Some(root) = Path::new(&nvcc_str).parent().and_then(Path::parent) {
                let p = root.join("include");
                if p.join("cuda_runtime.h").is_file() {
                    return Some(p);
                }
            }
        }
    }
    for candidate in ["/usr/local/cuda/include", "/usr/include"] {
        let p = PathBuf::from(candidate);
        if p.join("cuda_runtime.h").is_file() {
            return Some(p);
        }
    }
    None
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // packages/serve/ffi -> repo root is 3 levels up.
    let repo_root = manifest_dir
        .ancestors()
        .nth(3)
        .expect("Failed to locate EdgeNG repository root")
        .to_path_buf();
    let core_include_dir = repo_root.join("packages/core/include");
    let core_lib_dir = find_core_lib_dir(&repo_root);

    let mut build = cxx_build::bridge("src/lib.rs");
    build
        .file("csrc/bridge.cpp")
        .include(&core_include_dir)
        .include(&manifest_dir)
        .flag("-std=c++20")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter")
        .flag_if_supported("-Wno-maybe-uninitialized");
    if let Some(cuda_inc) = find_cuda_include_dir() {
        build.include(cuda_inc);
    }
    build.compile("edgeng_core_ffi");

    println!("cargo:lib_dir={}", core_lib_dir.display());
    println!("cargo:rustc-link-search=native={}", core_lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=edgeng_core");
    println!(
        "cargo:rustc-link-arg=-Wl,-rpath,{}",
        core_lib_dir.display()
    );
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../core");

    println!("cargo:rerun-if-env-changed=EDGENG_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=EDGENG_CORE_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=csrc/bridge.h");
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");
    println!(
        "cargo:rerun-if-changed={}",
        core_include_dir
            .join("edgeng/runtime/async_serving_engine.h")
            .display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        core_include_dir
            .join("edgeng/spi/serving_engine.h")
            .display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        core_include_dir.join("edgeng/spi/parallel.h").display()
    );
}
