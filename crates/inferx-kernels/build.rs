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

    // Optional CUDA compilation gated behind `--features cuda`
    if env::var("CARGO_FEATURE_CUDA").is_ok() {
        let cuda_dir = kernels_dir.join("cuda");
        let arch = env::var("CUDA_ARCH").unwrap_or_else(|_| "sm_75".to_string());
        println!(
            "cargo:rerun-if-changed={}",
            include_dir.join("inferx_cuda.h").display()
        );

        let cu_sources = [
            ("device_arena", cuda_dir.join("device_arena.cu")),
            ("ops_cuda", cuda_dir.join("ops_cuda.cu")),
        ];
        let mut cu_objs = Vec::with_capacity(cu_sources.len());
        for (stem, src) in &cu_sources {
            println!("cargo:rerun-if-changed={}", src.display());
            let obj = out_dir.join(format!("{stem}.cu.o"));
            let st = Command::new("nvcc")
                .arg("-O3")
                .arg("--use_fast_math")
                .arg(format!("-arch={arch}"))
                .arg("-Xcompiler")
                .arg("-fPIC")
                .arg(format!("-I{}", include_dir.display()))
                .arg("-c")
                .arg(src)
                .arg("-o")
                .arg(&obj)
                .status()
                .expect("failed to invoke `nvcc` for --features cuda");
            assert!(
                st.success(),
                "nvcc compilation failed for {}",
                src.display()
            );
            cu_objs.push(obj);
        }

        let cuda_lib = out_dir.join("libinferx_cuda_kernels.a");
        let mut ar_cu = Command::new("ar");
        ar_cu.arg("rcs").arg(&cuda_lib);
        for obj in &cu_objs {
            ar_cu.arg(obj);
        }
        assert!(ar_cu.status().unwrap().success());
        println!("cargo:rustc-link-lib=static=inferx_cuda_kernels");
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
        println!("cargo:rustc-link-lib=cudart");
    }
}
