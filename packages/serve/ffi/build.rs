use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_root() -> Option<PathBuf> {
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"] {
        if let Ok(root) = env::var(var) {
            let p = PathBuf::from(root);
            if p.join("include/cuda_runtime.h").is_file() {
                return Some(p);
            }
        }
    }
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let nvcc_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Some(root) = Path::new(&nvcc_str).parent().and_then(Path::parent) {
                if root.join("include/cuda_runtime.h").is_file() {
                    return Some(root.to_path_buf());
                }
            }
        }
    }
    let default_root = PathBuf::from("/usr/local/cuda");
    if default_root.join("include/cuda_runtime.h").is_file() {
        return Some(default_root);
    }
    None
}

fn find_cuda_include_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("CUDA_INCLUDE_DIR") {
        let p = PathBuf::from(dir);
        if p.join("cuda_runtime.h").is_file() {
            return Some(p);
        }
    }
    if let Some(root) = find_cuda_root() {
        return Some(root.join("include"));
    }
    let sys = PathBuf::from("/usr/include");
    if sys.join("cuda_runtime.h").is_file() {
        return Some(sys);
    }
    None
}

fn find_cuda_lib_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("CUDA_LIB_DIR") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    if let Some(root) = find_cuda_root() {
        for sub in ["lib64", "targets/x86_64-linux/lib", "lib"] {
            let p = root.join(sub);
            if p.join("libcudart.so").exists() || p.join("libcudart.a").exists() {
                return Some(p);
            }
        }
    }
    for cand in ["/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"] {
        let p = PathBuf::from(cand);
        if p.join("libcudart.so").exists() {
            return Some(p);
        }
    }
    None
}

fn target_root(repo_root: &Path) -> PathBuf {
    if let Ok(dir) = env::var("CARGO_TARGET_DIR") {
        return PathBuf::from(dir);
    }
    repo_root.join("target")
}

fn emit_rerun_recursive(path: &Path) {
    if path.is_file() {
        println!("cargo:rerun-if-changed={}", path.display());
        return;
    }
    if let Ok(entries) = std::fs::read_dir(path) {
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        for child in children {
            emit_rerun_recursive(&child);
        }
    }
}

fn has_ninja() -> bool {
    Command::new("ninja")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn resolve_cuda_archs() -> String {
    if let Ok(explicit) = env::var("EDGENG_CUDA_ARCHS") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    let mut archs: Vec<&str> = Vec::new();
    for (env_key, sm) in [
        ("CARGO_FEATURE_SM86", "86"),
        ("CARGO_FEATURE_SM89", "89"),
        ("CARGO_FEATURE_SM120", "120"),
    ] {
        if env::var_os(env_key).is_some() {
            archs.push(sm);
        }
    }
    if archs.is_empty() {
        "86".to_string()
    } else {
        archs.join(";")
    }
}

fn build_static_core(repo_root: &Path, cuda_archs: &str) -> PathBuf {
    let cmake_build_type =
        env::var("EDGENG_CMAKE_BUILD_TYPE").unwrap_or_else(|_| "Release".to_string());
    let arch_slug = cuda_archs.replace(';', "_");
    let build_dir = target_root(repo_root)
        .join("cmake-build")
        .join(format!("core-{}-sm{}", cmake_build_type.to_lowercase(), arch_slug));

    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg(repo_root)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={cmake_build_type}"))
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg(format!("-DEDGENG_CUDA_ARCHS={cuda_archs}"))
        .arg("-DEDGENG_COMM_BACKENDS=")
        .arg("-DEDGENG_BUILD_KERNELS=OFF")
        .arg("-DEDGENG_BUILD_MODELS=OFF")
        .arg("-DEDGENG_BUILD_TESTS=OFF")
        .arg("-DEDGENG_BUILD_BENCHMARKS=OFF");
    if has_ninja() {
        cfg.arg("-G").arg("Ninja");
    }

    let status = cfg.status().expect("Failed to invoke cmake configure for edgeng_core");
    assert!(status.success(), "CMake configure for edgeng_core failed");

    let build_status = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("edgeng_core")
        .arg("--parallel")
        .status()
        .expect("Failed to invoke cmake build for edgeng_core");
    assert!(build_status.success(), "CMake build for edgeng_core failed");

    let core_lib_dir = build_dir.join("packages/core");
    assert!(
        core_lib_dir.join("libedgeng_core.a").is_file(),
        "Expected static library not found: {}",
        core_lib_dir.join("libedgeng_core.a").display()
    );
    core_lib_dir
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

    let cuda_archs = resolve_cuda_archs();
    let core_lib_dir = build_static_core(&repo_root, &cuda_archs);
    let cuda_inc = find_cuda_include_dir();
    let cuda_lib = find_cuda_lib_dir().expect("CUDA lib64 directory containing libcudart.so not found");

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
    if let Some(inc) = &cuda_inc {
        build.include(inc);
    }
    build.compile("edgeng_core_ffi");

    println!("cargo:cuda_lib_dir={}", cuda_lib.display());
    println!("cargo:cuda_archs={cuda_archs}");
    println!("cargo:rustc-env=EDGENG_COMPILED_CUDA_ARCHS={cuda_archs}");
    println!("cargo:rustc-link-search=native={}", core_lib_dir.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=static:-bundle=edgeng_core");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=dl");
    println!("cargo:rustc-link-lib=dylib=pthread");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());

    println!("cargo:rerun-if-env-changed=EDGENG_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=EDGENG_CMAKE_BUILD_TYPE");
    println!("cargo:rerun-if-env-changed=CUDA_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=csrc/bridge.h");
    println!("cargo:rerun-if-changed=csrc/bridge.cpp");
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("packages/core/CMakeLists.txt").display()
    );
    emit_rerun_recursive(&repo_root.join("packages/core/include"));
    emit_rerun_recursive(&repo_root.join("packages/core/src"));
}
