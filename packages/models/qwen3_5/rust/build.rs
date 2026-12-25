use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_cuda_lib_dir() -> Option<PathBuf> {
    if let Ok(dir) = env::var("CUDA_LIB_DIR") {
        let p = PathBuf::from(dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    for var in ["CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"] {
        if let Ok(root) = env::var(var) {
            for sub in ["lib64", "targets/x86_64-linux/lib", "lib"] {
                let p = PathBuf::from(&root).join(sub);
                if p.join("libcudart.so").exists() {
                    return Some(p);
                }
            }
        }
    }
    if let Ok(out) = Command::new("which").arg("nvcc").output() {
        if out.status.success() {
            let nvcc_str = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if let Some(root) = Path::new(&nvcc_str).parent().and_then(Path::parent) {
                for sub in ["lib64", "targets/x86_64-linux/lib", "lib"] {
                    let p = root.join(sub);
                    if p.join("libcudart.so").exists() {
                        return Some(p);
                    }
                }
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
    let mut feat_sms: Vec<&str> = Vec::new();
    for (env_key, sm) in [
        ("CARGO_FEATURE_SM86", "86"),
        ("CARGO_FEATURE_SM89", "89"),
        ("CARGO_FEATURE_SM120", "120"),
    ] {
        if env::var_os(env_key).is_some() {
            feat_sms.push(sm);
        }
    }
    if let Ok(explicit) = env::var("EDGENG_CUDA_ARCHS") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if feat_sms.is_empty() {
        "86".to_string()
    } else {
        feat_sms.join(";")
    }
}

fn resolve_comm_packages() -> Vec<(String, String)> {
    let mut comms: Vec<(String, String)> = Vec::new();
    if env::var_os("CARGO_FEATURE_COMM_PCIE_DUAL").is_some() {
        comms.push(("pcie_dual".to_string(), "edgeng_comm_pcie".to_string()));
    }
    if comms.is_empty() {
        comms.push(("pcie_dual".to_string(), "edgeng_comm_pcie".to_string()));
    }
    comms
}

fn main() {
    // When imported with `default-features = false` (e.g. by `edgeng-model-qwen4`
    // for shared tokenizer/stream_parser/image_processor), skip CMake/CUDA completely.
    if env::var_os("CARGO_FEATURE_NATIVE").is_none() {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // packages/models/qwen3_5/rust -> repo root is 4 levels up.
    let repo_root = manifest_dir
        .ancestors()
        .nth(4)
        .expect("Failed to locate EdgeNG repository root")
        .to_path_buf();

    let cuda_archs = resolve_cuda_archs();
    let comm_pkgs = resolve_comm_packages();
    let comm_csv = comm_pkgs
        .iter()
        .map(|(pkg, _)| pkg.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let cmake_build_type =
        env::var("EDGENG_CMAKE_BUILD_TYPE").unwrap_or_else(|_| "Release".to_string());
    let arch_slug = cuda_archs.replace(';', "_");
    let build_dir = target_root(&repo_root).join("cmake-build").join(format!(
        "qwen3_5-{}-sm{}",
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
        .arg(format!("-DEDGENG_COMM_BACKENDS={comm_csv}"))
        .arg("-DEDGENG_BUILD_KERNELS=ON")
        .arg("-DEDGENG_MODELS=qwen3_5")
        .arg("-DEDGENG_BUILD_TESTS=OFF")
        .arg("-DEDGENG_BUILD_BENCHMARKS=OFF");
    if has_ninja() {
        cfg.arg("-G").arg("Ninja");
    }

    let status = cfg
        .status()
        .expect("Failed to invoke cmake configure for qwen3_5");
    assert!(status.success(), "CMake configure for qwen3_5 failed");

    let mut build_cmd = Command::new("cmake");
    build_cmd
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("edgeng_model_qwen3_5")
        .arg("edgeng_qwen_vision")
        .arg("edgeng_kernels");
    for (_, target) in &comm_pkgs {
        build_cmd.arg(target);
    }
    build_cmd.arg("--parallel");

    let build_status = build_cmd
        .status()
        .expect("Failed to invoke cmake build for qwen3_5");
    assert!(build_status.success(), "CMake build for qwen3_5 failed");

    let qwen35_dir = build_dir.join("packages/models/qwen3_5");
    let kernels_dir = build_dir.join("packages/kernels");
    let cuda_lib =
        find_cuda_lib_dir().expect("CUDA lib64 directory containing libcudart.so not found");

    println!("cargo:rustc-link-search=native={}", qwen35_dir.display());
    println!("cargo:rustc-link-search=native={}", kernels_dir.display());
    for (cpkg, _) in &comm_pkgs {
        println!(
            "cargo:rustc-link-search=native={}",
            build_dir.join("packages/comm").join(cpkg).display()
        );
    }
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());

    // Link model backend with `+whole-archive` so static ServingBackendRegistry
    // registrar is preserved; link shared static libraries (vision, kernels,
    // comm) without `+whole-archive` so multi-model binaries deduplicate cleanly.
    println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=edgeng_model_qwen3_5");
    println!("cargo:rustc-link-lib=static:-bundle=edgeng_qwen_vision");
    for (_, target) in &comm_pkgs {
        println!("cargo:rustc-link-lib=static:-bundle={target}");
    }
    println!("cargo:rustc-link-lib=static:-bundle=edgeng_kernels");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", cuda_lib.display());

    println!("cargo:rerun-if-env-changed=EDGENG_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=EDGENG_CMAKE_BUILD_TYPE");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("CMakeLists.txt").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("cmake/EdgeNgCudaArch.cmake").display()
    );
    for rel in [
        "packages/models/qwen3_5/CMakeLists.txt",
        "packages/models/qwen3_5/vision.cmake",
        "packages/models/qwen3_5/include",
        "packages/models/qwen3_5/src",
        "packages/kernels/CMakeLists.txt",
        "packages/kernels/include",
        "packages/kernels/src",
    ] {
        emit_rerun_recursive(&repo_root.join(rel));
    }
    for (cpkg, _) in &comm_pkgs {
        for sub in ["CMakeLists.txt", "include", "src"] {
            emit_rerun_recursive(&repo_root.join("packages/comm").join(cpkg).join(sub));
        }
    }
}
