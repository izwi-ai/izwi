use std::env;
use std::path::PathBuf;

const PORTABLE_CUDA_COMPUTE_CAP: &str = "80";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=src/kernels/cuda/qwen35.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/qwen38.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/fp8.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/qwen36moe.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/sampling.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/physical_state.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/mamba2.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/moe_relu2.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/moe_gelu.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/moe_packed.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/inkling2_rows.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/paged_bias_sink.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/row_gemv.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/residual_norm.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/qk_norm_rope.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/greedy.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/race_sampler.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/swiglu.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/gelu_gate.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/snake.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/depth_ops.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/depthwise_conv.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/adain1d.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/penalized_topk.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/counter_noise.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/relpos_attention.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/transducer_greedy.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/small_attention.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/bias_rows.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/rope_pairs.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/gated_residual.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/sigmoid_gate.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/conformer_step.cu");
    println!("cargo:rerun-if-changed=src/kernels/cuda/add_layer_norm.cu");

    println!("cargo::rustc-check-cfg=cfg(izwi_cublas_grouped)");

    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return Ok(());
    }
    // cudarc binds `cublasGemmGroupedBatchedEx` only for CUDA 12.5 and
    // later, read from the same `nvcc --version` line it reads.
    if nvcc_release().is_some_and(|release| release >= (12, 5)) {
        println!("cargo:rustc-cfg=izwi_cublas_grouped");
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR")?);
    // Release CUDA artifacts target the same Ampere floor used by the Docker
    // and CI builds instead of inheriting whichever GPU happens to be visible
    // on the build host. PTX compiled for compute_80 remains forward compatible
    // with newer NVIDIA architectures. Operators may still request another
    // deployment target explicitly through CUDA_COMPUTE_CAP.
    let compute_cap =
        env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| PORTABLE_CUDA_COMPUTE_CAP.to_string());
    cudaforge::GpuArch::parse(&compute_cap)?;
    let bindings = cudaforge::KernelBuilder::new()
        .compute_cap_arch(&compute_cap)
        .source_files(vec![
            "src/kernels/cuda/qwen35.cu",
            "src/kernels/cuda/qwen38.cu",
            "src/kernels/cuda/fp8.cu",
            "src/kernels/cuda/qwen36moe.cu",
            "src/kernels/cuda/sampling.cu",
            "src/kernels/cuda/physical_state.cu",
            "src/kernels/cuda/mamba2.cu",
            "src/kernels/cuda/moe_relu2.cu",
            "src/kernels/cuda/moe_gelu.cu",
            "src/kernels/cuda/moe_packed.cu",
            "src/kernels/cuda/inkling2_rows.cu",
            "src/kernels/cuda/paged_bias_sink.cu",
            "src/kernels/cuda/row_gemv.cu",
            "src/kernels/cuda/residual_norm.cu",
            "src/kernels/cuda/qk_norm_rope.cu",
            "src/kernels/cuda/greedy.cu",
            "src/kernels/cuda/race_sampler.cu",
            "src/kernels/cuda/swiglu.cu",
            "src/kernels/cuda/gelu_gate.cu",
            "src/kernels/cuda/depthwise_conv.cu",
            "src/kernels/cuda/adain1d.cu",
            "src/kernels/cuda/penalized_topk.cu",
            "src/kernels/cuda/counter_noise.cu",
            "src/kernels/cuda/relpos_attention.cu",
            "src/kernels/cuda/transducer_greedy.cu",
            "src/kernels/cuda/small_attention.cu",
            "src/kernels/cuda/bias_rows.cu",
            "src/kernels/cuda/rope_pairs.cu",
            "src/kernels/cuda/snake.cu",
            "src/kernels/cuda/depth_ops.cu",
            "src/kernels/cuda/gated_residual.cu",
            "src/kernels/cuda/sigmoid_gate.cu",
            "src/kernels/cuda/conformer_step.cu",
            "src/kernels/cuda/add_layer_norm.cu",
        ])
        .arg("-std=c++17")
        .arg("-O3")
        .build_ptx()?;
    bindings.write(out_dir.join("qwen35_ptx.rs"))?;
    Ok(())
}

/// The toolkit release `nvcc --version` reports on its fourth line
/// ("Cuda compilation tools, release 13.0, V13.0.88"), as cudarc reads it.
fn nvcc_release() -> Option<(u32, u32)> {
    let output = std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .ok()?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let release = stdout
        .lines()
        .nth(3)?
        .split(", ")
        .nth(1)?
        .split(' ')
        .nth(1)?;
    let (major, minor) = release.split_once('.')?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}
