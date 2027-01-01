//! Build script compiling stateless C++20 SIMD/VNNI micro-kernels (`kernels/cpu/*.cpp`)
//! into a static archive `libinferx_cpu_kernels.a` with zero external build-crate dependencies.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let workspace_root = manifest_dir.parent().unwrap().parent().unwrap();
    let kernels_dir = workspace_root.join("kernels");
    let include_dir = kernels_dir.join("include");
    let cpu_dir = kernels_dir.join("cpu");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    println!(
        "cargo:rerun-if-changed={}",
        include_dir.join("inferx_kernels.h").display()
    );
    println!(
        "cargo:rerun-if-changed={}",
        cpu_dir.join("thread_pool.hpp").display()
    );

    let sources = [
        ("gemm_avx2", cpu_dir.join("gemm_avx2.cpp")),
        ("quant_vnni", cpu_dir.join("quant_vnni.cpp")),
        ("ops_avx2", cpu_dir.join("ops_avx2.cpp")),
    ];

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let mut obj_files = Vec::with_capacity(sources.len());

    for (stem, src_path) in &sources {
        println!("cargo:rerun-if-changed={}", src_path.display());
        let obj_path = out_dir.join(format!("{stem}.o"));

        let status = Command::new(&cxx)
            .arg("-std=c++20")
            .arg("-O3")
            .arg("-fno-exceptions")
            .arg("-fno-rtti")
            .arg("-fPIC")
            .arg("-pthread")
            .arg("-Wall")
            .arg("-Wextra")
            .arg("-Werror")
            .arg(format!("-I{}", include_dir.display()))
            .arg(format!("-I{}", cpu_dir.display()))
            .arg("-c")
            .arg(src_path)
            .arg("-o")
            .arg(&obj_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to spawn C++ compiler '{cxx}': {e}"));

        assert!(
            status.success(),
            "C++ compilation failed for {}",
            src_path.display()
        );
        obj_files.push(obj_path);
    }

    let archive_path = out_dir.join("libinferx_cpu_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive_path);
    for obj in &obj_files {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to invoke `ar`");
    assert!(
        ar_status.success(),
        "archiving libinferx_cpu_kernels.a failed"
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=inferx_cpu_kernels");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=c++");
    } else {
        println!("cargo:rustc-link-lib=stdc++");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
}
