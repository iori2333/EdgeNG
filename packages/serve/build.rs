fn main() {
    if let Ok(cuda_dir) = std::env::var("DEP_EDGENG_CORE_CUDA_LIB_DIR") {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{cuda_dir}");
    }
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
}
