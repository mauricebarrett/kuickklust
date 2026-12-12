fn main() {
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_GPU");
    println!("cargo:rerun-if-env-changed=CONDA_PREFIX");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");

    if std::env::var_os("CARGO_FEATURE_GPU").is_none() {
        return;
    }

    for var in ["CONDA_PREFIX", "CUDA_HOME"] {
        if let Ok(prefix) = std::env::var(var)
            && !prefix.is_empty()
        {
            let lib_dir = format!("{prefix}/lib");
            println!("cargo:rustc-link-search=native={lib_dir}");
            println!("cargo:rustc-link-arg=-L{lib_dir}");
            println!("cargo:rustc-link-arg=-Wl,-rpath,{lib_dir}");
        }
    }
}
