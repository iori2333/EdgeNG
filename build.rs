use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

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

fn main() {
    let repo_root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cuda_dir = env::var("DEP_EDGENG_CORE_CUDA_LIB_DIR").ok();
    let cuda_archs = env::var("DEP_EDGENG_CORE_CUDA_ARCHS").unwrap_or_else(|_| "86".to_string());

    if let Some(dir) = &cuda_dir {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{dir}");
    }
    println!("cargo:rustc-env=EDGENG_COMPILED_CUDA_ARCHS={cuda_archs}");

    println!("cargo:rerun-if-env-changed=EDGENG_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=EDGENG_CMAKE_BUILD_TYPE");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let cmake_build_type =
        env::var("EDGENG_CMAKE_BUILD_TYPE").unwrap_or_else(|_| "Release".to_string());
    let arch_slug = cuda_archs.replace(';', "_");
    let build_dir = target_root(&repo_root).join("cmake-build").join(format!(
        "native-{}-sm{}",
        cmake_build_type.to_lowercase(),
        arch_slug
    ));

    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg(&repo_root)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={cmake_build_type}"))
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg(format!("-DEDGENG_CUDA_ARCHS={cuda_archs}"))
        .arg("-DEDGENG_COMM_BACKENDS=pcie_dual")
        .arg("-DEDGENG_BUILD_KERNELS=ON")
        .arg("-DEDGENG_BUILD_MODELS=ON")
        .arg("-DEDGENG_BUILD_TESTS=OFF")
        .arg("-DEDGENG_BUILD_BENCHMARKS=OFF");
    if has_ninja() {
        cfg.arg("-G").arg("Ninja");
    }

    let status = cfg
        .status()
        .expect("Failed to invoke cmake configure for edgeng_models");
    assert!(status.success(), "CMake configure for edgeng_models failed");

    let build_status = Command::new("cmake")
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("edgeng_models")
        .arg("edgeng_kernels")
        .arg("edgeng_comm_pcie")
        .arg("--parallel")
        .status()
        .expect("Failed to invoke cmake build for edgeng_models");
    assert!(build_status.success(), "CMake build for edgeng_models failed");

    println!(
        "cargo:rustc-link-search=native={}",
        build_dir.join("packages/models").display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build_dir.join("packages/kernels").display()
    );
    println!(
        "cargo:rustc-link-search=native={}",
        build_dir.join("packages/comm/pcie_dual").display()
    );
    if let Some(dir) = &cuda_dir {
        println!("cargo:rustc-link-search=native={dir}");
    }

    // Link unified `edgeng_models` with `+whole-archive` so every model's
    // static ServingBackendRegistry registrar is preserved.
    println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=edgeng_models");
    println!("cargo:rustc-link-lib=static:-bundle=edgeng_comm_pcie");
    println!("cargo:rustc-link-lib=static:-bundle=edgeng_kernels");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cudart");

    for file in [
        "CMakeLists.txt",
        "cmake/EdgeNgCudaArch.cmake",
        "packages/models/CMakeLists.txt",
        "packages/kernels/CMakeLists.txt",
        "packages/comm/pcie_dual/CMakeLists.txt",
    ] {
        println!("cargo:rerun-if-changed={}", repo_root.join(file).display());
    }
    let models_dir = repo_root.join("packages/models");
    println!("cargo:rerun-if-changed={}", models_dir.display());
    if let Ok(entries) = std::fs::read_dir(&models_dir) {
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        for child in children {
            if child.join("src").is_dir() {
                if child.join("arch.cmake").is_file() {
                    println!("cargo:rerun-if-changed={}", child.join("arch.cmake").display());
                }
                emit_rerun_recursive(&child.join("include"));
                emit_rerun_recursive(&child.join("src"));
            }
        }
    }
    emit_rerun_recursive(&repo_root.join("packages/kernels/include"));
    emit_rerun_recursive(&repo_root.join("packages/kernels/src"));
    emit_rerun_recursive(&repo_root.join("packages/comm/pcie_dual/include"));
    emit_rerun_recursive(&repo_root.join("packages/comm/pcie_dual/src"));
}
