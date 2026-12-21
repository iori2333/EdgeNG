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

fn resolve_cuda_archs() -> (String, Vec<String>) {
    let mut feat_sms: Vec<String> = Vec::new();
    for (env_key, sm) in [
        ("CARGO_FEATURE_SM86", "86"),
        ("CARGO_FEATURE_SM89", "89"),
        ("CARGO_FEATURE_SM120", "120"),
    ] {
        if env::var_os(env_key).is_some() {
            feat_sms.push(sm.to_string());
        }
    }
    if let Ok(explicit) = env::var("EDGENG_CUDA_ARCHS") {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() {
            let list: Vec<String> = trimmed
                .split(';')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            return (trimmed.to_string(), list);
        }
    }
    if feat_sms.is_empty() {
        ("86".to_string(), vec!["86".to_string()])
    } else {
        (feat_sms.join(";"), feat_sms)
    }
}

fn resolve_kernel_packages(repo_root: &Path, arch_list: &[String]) -> Vec<String> {
    // qwen4_moe currently links against `edgeng::kernels_sm86` as its baseline
    // PTX kernel suite (which also compiles cleanly for sm_89 / sm_120). Any
    // dedicated `packages/kernels/sm<N>` added for selected SMs is also picked up.
    let mut pkgs: Vec<String> = vec!["sm86".to_string()];
    for sm in arch_list {
        let pkg = format!("sm{sm}");
        if !pkgs.contains(&pkg)
            && repo_root
                .join("packages/kernels")
                .join(&pkg)
                .join("CMakeLists.txt")
                .is_file()
        {
            pkgs.push(pkg);
        }
    }
    pkgs
}

fn resolve_comm_packages() -> Vec<(String, String)> {
    let mut comms: Vec<(String, String)> = Vec::new();
    if env::var_os("CARGO_FEATURE_COMM_PCIE_DUAL").is_some() {
        comms.push(("pcie_dual".to_string(), "edgeng_comm_pcie".to_string()));
    }
    // qwen4_moe currently requires `pcie_dual`; default to it if no comm-* feature was specified.
    if comms.is_empty() {
        comms.push(("pcie_dual".to_string(), "edgeng_comm_pcie".to_string()));
    }
    comms
}

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // packages/models/qwen4_moe/rust -> repo root is 4 levels up.
    let repo_root = manifest_dir
        .ancestors()
        .nth(4)
        .expect("Failed to locate EdgeNG repository root")
        .to_path_buf();

    let (cuda_archs, arch_list) = resolve_cuda_archs();
    let kernel_pkgs = resolve_kernel_packages(&repo_root, &arch_list);
    let comm_pkgs = resolve_comm_packages();
    let kernel_csv = kernel_pkgs.join(";");
    let comm_csv = comm_pkgs
        .iter()
        .map(|(pkg, _)| pkg.as_str())
        .collect::<Vec<_>>()
        .join(";");

    let cmake_build_type =
        env::var("EDGENG_CMAKE_BUILD_TYPE").unwrap_or_else(|_| "Release".to_string());
    let arch_slug = cuda_archs.replace(';', "_");
    let build_dir = target_root(&repo_root)
        .join("cmake-build")
        .join(format!("qwen4-{}-sm{}", cmake_build_type.to_lowercase(), arch_slug));

    let mut cfg = Command::new("cmake");
    cfg.arg("-S")
        .arg(&repo_root)
        .arg("-B")
        .arg(&build_dir)
        .arg(format!("-DCMAKE_BUILD_TYPE={cmake_build_type}"))
        .arg("-DBUILD_SHARED_LIBS=OFF")
        .arg(format!("-DEDGENG_CUDA_ARCHS={cuda_archs}"))
        .arg(format!("-DEDGENG_COMM_BACKENDS={comm_csv}"))
        .arg(format!("-DEDGENG_KERNEL_ARCHS={kernel_csv}"))
        .arg("-DEDGENG_MODELS=qwen4_moe")
        .arg("-DEDGENG_BUILD_TESTS=OFF")
        .arg("-DEDGENG_BUILD_BENCHMARKS=OFF");
    if has_ninja() {
        cfg.arg("-G").arg("Ninja");
    }

    let status = cfg
        .status()
        .expect("Failed to invoke cmake configure for qwen4_moe");
    assert!(status.success(), "CMake configure for qwen4_moe failed");

    let mut build_cmd = Command::new("cmake");
    build_cmd
        .arg("--build")
        .arg(&build_dir)
        .arg("--target")
        .arg("edgeng_model_qwen4_moe");
    for kpkg in &kernel_pkgs {
        build_cmd.arg(format!("edgeng_kernels_{kpkg}"));
    }
    for (_, target) in &comm_pkgs {
        build_cmd.arg(target);
    }
    build_cmd.arg("--parallel");

    let build_status = build_cmd
        .status()
        .expect("Failed to invoke cmake build for qwen4_moe");
    assert!(build_status.success(), "CMake build for qwen4_moe failed");

    let qwen4_dir = build_dir.join("packages/models/qwen4_moe");
    let cuda_lib =
        find_cuda_lib_dir().expect("CUDA lib64 directory containing libcudart.so not found");

    println!("cargo:rustc-link-search=native={}", qwen4_dir.display());
    for kpkg in &kernel_pkgs {
        println!(
            "cargo:rustc-link-search=native={}",
            build_dir.join("packages/kernels").join(kpkg).display()
        );
    }
    for (cpkg, _) in &comm_pkgs {
        println!(
            "cargo:rustc-link-search=native={}",
            build_dir.join("packages/comm").join(cpkg).display()
        );
    }
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());

    // Link model and comm backends with `+whole-archive` so C++ static
    // registrars (ServingBackendRegistry / CommFactoryRegistry) and CUDA fatbin
    // constructors are preserved inside the single self-contained binary.
    println!("cargo:rustc-link-lib=static:+whole-archive,-bundle=edgeng_model_qwen4_moe");
    for (_, target) in &comm_pkgs {
        println!("cargo:rustc-link-lib=static:+whole-archive,-bundle={target}");
    }
    for kpkg in &kernel_pkgs {
        println!("cargo:rustc-link-lib=static:-bundle=edgeng_kernels_{kpkg}");
    }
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
    for rel in [
        "packages/models/qwen4_moe/CMakeLists.txt",
        "packages/models/qwen4_moe/include",
        "packages/models/qwen4_moe/src",
    ] {
        emit_rerun_recursive(&repo_root.join(rel));
    }
    for kpkg in &kernel_pkgs {
        for sub in ["CMakeLists.txt", "include", "src"] {
            emit_rerun_recursive(&repo_root.join("packages/kernels").join(kpkg).join(sub));
        }
    }
    for (cpkg, _) in &comm_pkgs {
        for sub in ["CMakeLists.txt", "include", "src"] {
            emit_rerun_recursive(&repo_root.join("packages/comm").join(cpkg).join(sub));
        }
    }
}
