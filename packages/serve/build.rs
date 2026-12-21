fn main() {
    if let Ok(lib_dir) = std::env::var("DEP_EDGENG_CORE_LIB_DIR") {
        println!("cargo:rustc-env=EDGENG_DEFAULT_CORE_LIB_DIR={lib_dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../core");
    }
    println!("cargo:rerun-if-env-changed=EDGENG_BUILD_DIR");
    println!("cargo:rerun-if-env-changed=EDGENG_CORE_LIB_DIR");
}
