//! Stride-1 conv1d (and the 2x-overlap transposed conv1d) on Metal as one
//! tiled compute kernel each, with no im2col.
//!
//! Candle lowers a Metal conv1d to an im2col kernel (a `k`-times copy of
//! the input), a GEMM, and a strided copy of the time-major result. For a
//! long audio decoder that is three passes over hundreds of megabytes per
//! convolution.
//!
//! Here each GPU thread computes a tile of the output directly: eight output
//! channels by four time steps, held in eight `float4` accumulators. Per
//! input channel and tap it loads two `float4` of weights (the eight output
//! channels, laid out contiguously at load) and one `float4` of input, and
//! does 32 multiply-adds. Tiles inside the input read unchecked; tiles that
//! touch the zero padding check each read.
//!
//! The tile is as large as the GPU's registers allow. Measured on an M1 Pro
//! (`tests::metal_tile_conv1d_bench`, 128 channels, k = 11, 105,600 steps,
//! 38 GFLOP): 8x4 runs in 33 ms (1.17 TFLOP/s) and 4x8 in 37 ms; any tile
//! with sixteen or more accumulators (8x8, 4x16, 16x8) takes 330-430 ms.
//! Candle's im2col + GEMM takes 145 ms for the same convolution.
//!
//! An output's sum runs over input channels and taps in a fixed order, so a
//! row gets the same bits alone as inside any batch.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::{
    bail, CpuStorage, CustomOp3, DType, Layout, MetalStorage, Result, Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputePipeline, Device as MetalDevice};
use candle_nn::Conv1d;

use super::metal_encoder::IzwiMetalCommandEncoderExt;

/// Output channels per thread (a multiple of four: `float4`s of weights).
const TILE_CHANNELS: usize = 8;
/// `float4` vectors of output steps per thread.
const TILE_VECTORS: usize = 1;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// OC: output channels per thread (a multiple of 4); TV: float4 vectors of
// output steps per thread. Both are set by the pipeline's preamble.

struct Conv1dParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint c_out_pad;  // c_out rounded up to a multiple of OC
    uint time;       // input steps
    uint t_out;      // output steps
    uint taps;
    uint dilation;
    uint padding;
};

kernel void izwi_conv1d_f32(
    device const float* x [[buffer(0)]],        // [B, C_in, T]
    device const float* weight [[buffer(1)]],   // [C_in * K, C_out_pad]
    device const float* bias [[buffer(2)]],     // [C_out_pad]
    device float* y [[buffer(3)]],              // [B, C_out, T_out]
    constant Conv1dParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]       // x: time tile, y: batch * channel tiles + tile
) {
    const uint tiles = p.c_out_pad / OC;
    const uint t0 = gid.x * (TV * 4);
    const uint o0 = (gid.y % tiles) * OC;
    const uint b = gid.y / tiles;
    if (t0 >= p.t_out || b >= p.batch) {
        return;
    }

    float4 acc[OC][TV];
    for (uint c = 0; c < OC; ++c) {
        for (uint v = 0; v < TV; ++v) {
            acc[c][v] = float4(bias[o0 + c]);
        }
    }

    const int first = int(t0) - int(p.padding);
    const int last = first + int(TV * 4 - 1) + int((p.taps - 1) * p.dilation);
    const bool interior = first >= 0 && last < int(p.time);
    device const float* x_row = x + (ulong)b * p.c_in * p.time;

    for (uint i = 0; i < p.c_in; ++i) {
        device const float* xi = x_row + (ulong)i * p.time;
        device const float* wi = weight + (ulong)i * p.taps * p.c_out_pad + o0;
        for (uint j = 0; j < p.taps; ++j) {
            const int base = first + int(j * p.dilation);
            float4 xs[TV];
            if (interior) {
                for (uint v = 0; v < TV; ++v) {
                    xs[v] = *((device const packed_float4*)(xi + base + int(v * 4)));
                }
            } else {
                for (uint v = 0; v < TV; ++v) {
                    for (int e = 0; e < 4; ++e) {
                        const int s = base + int(v * 4) + e;
                        xs[v][e] = (s >= 0 && s < int(p.time)) ? xi[s] : 0.0f;
                    }
                }
            }
            device const float* wj = wi + j * p.c_out_pad;
            for (uint q = 0; q < OC / 4; ++q) {
                const float4 w = *((device const packed_float4*)(wj + q * 4));
                for (uint v = 0; v < TV; ++v) {
                    acc[q * 4 + 0][v] += w.x * xs[v];
                    acc[q * 4 + 1][v] += w.y * xs[v];
                    acc[q * 4 + 2][v] += w.z * xs[v];
                    acc[q * 4 + 3][v] += w.w * xs[v];
                }
            }
        }
    }

    for (uint c = 0; c < OC; ++c) {
        const uint o = o0 + c;
        if (o >= p.c_out) {
            break;
        }
        device float* out = y + ((ulong)b * p.c_out + o) * p.t_out + t0;
        for (uint v = 0; v < TV; ++v) {
            const uint t = t0 + v * 4;
            if (t + 4 <= p.t_out) {
                *((device packed_float4*)(out + v * 4)) = acc[c][v];
            } else {
                for (uint e = 0; e < 4 && t + e < p.t_out; ++e) {
                    out[v * 4 + e] = acc[c][v][e];
                }
            }
        }
    }
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Params {
    batch: u32,
    c_in: u32,
    c_out: u32,
    c_out_pad: u32,
    time: u32,
    t_out: u32,
    kernel: u32,
    dilation: u32,
    padding: u32,
}

/// A stride-1, ungrouped F32 conv1d prepared for the Metal tile kernel.
#[derive(Debug, Clone)]
pub struct MetalConv1d {
    /// `[C_in · K, C_out_pad]`: the output channels of each (input channel,
    /// tap) contiguous, zero-padded to a multiple of four.
    weight: Tensor,
    /// `[C_out_pad]`, zeros without a bias.
    bias: Tensor,
    op: MetalConv1dOp,
}

#[derive(Debug, Clone, Copy)]
struct MetalConv1dOp {
    c_in: usize,
    c_out: usize,
    kernel: usize,
    dilation: usize,
    padding: usize,
}

impl MetalConv1d {
    /// The tile-kernel form of `conv`, or `None` when it is strided,
    /// grouped, not F32, or its weights are not on Metal.
    pub fn from_conv(conv: &Conv1d) -> Result<Option<Self>> {
        let cfg = conv.config();
        let weight = conv.weight();
        if cfg.stride != 1
            || cfg.groups != 1
            || cfg.dilation == 0
            || weight.dtype() != DType::F32
            || !weight.device().is_metal()
        {
            return Ok(None);
        }
        let (c_out, c_in, kernel) = weight.dims3()?;
        let c_out_pad = c_out.div_ceil(TILE_CHANNELS) * TILE_CHANNELS;
        let flat = weight.flatten_all()?.to_vec1::<f32>()?;
        let mut laid = vec![0.0f32; c_in * kernel * c_out_pad];
        for o in 0..c_out {
            for i in 0..c_in {
                for j in 0..kernel {
                    laid[(i * kernel + j) * c_out_pad + o] = flat[(o * c_in + i) * kernel + j];
                }
            }
        }
        let mut bias = vec![0.0f32; c_out_pad];
        if let Some(b) = conv.bias() {
            bias[..c_out].copy_from_slice(&b.flatten_all()?.to_vec1::<f32>()?);
        }
        let device = weight.device();
        Ok(Some(Self {
            weight: Tensor::from_vec(laid, (c_in * kernel, c_out_pad), device)?,
            bias: Tensor::from_vec(bias, c_out_pad, device)?,
            op: MetalConv1dOp {
                c_in,
                c_out,
                kernel,
                dilation: cfg.dilation,
                padding: cfg.padding,
            },
        }))
    }

    /// Whether `x` can take [`Self::forward`].
    pub fn accepts(&self, x: &Tensor) -> bool {
        x.device().is_metal() && x.dtype() == DType::F32
    }

    /// The convolution of an F32 Metal tensor `[B, C_in, T]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?
            .apply_op3_no_bwd(&self.weight, &self.bias, &self.op)
    }
}

impl CustomOp3 for MetalConv1dOp {
    fn name(&self) -> &'static str {
        "conv1d-tile-metal"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("conv1d-tile-metal requires Metal tensors")
    }

    fn metal_fwd(
        &self,
        x_storage: &MetalStorage,
        x_layout: &Layout,
        w_storage: &MetalStorage,
        w_layout: &Layout,
        b_storage: &MetalStorage,
        b_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if x_storage.dtype() != DType::F32 {
            bail!("conv1d-tile-metal only supports F32 input")
        }
        if !x_layout.is_contiguous() || !w_layout.is_contiguous() || !b_layout.is_contiguous() {
            bail!("conv1d-tile-metal requires contiguous tensors")
        }
        let (batch, c_in, time) = x_layout.shape().dims3()?;
        if c_in != self.c_in {
            bail!(
                "conv1d-tile-metal expects {} input channels, got {c_in}",
                self.c_in
            )
        }
        let reach = self.dilation * (self.kernel - 1);
        let padded = time + 2 * self.padding;
        if padded <= reach {
            bail!("conv1d-tile-metal input of {time} steps is shorter than its kernel")
        }
        let t_out = padded - reach;
        let (tile_channels, tile_vectors) = (TILE_CHANNELS, TILE_VECTORS);
        let c_out_pad = self.c_out.div_ceil(tile_channels) * tile_channels;
        let elem_count = batch * self.c_out * t_out;
        if [
            batch * c_in * time,
            elem_count,
            self.c_in * self.kernel * c_out_pad,
        ]
        .iter()
        .any(|&n| n > u32::MAX as usize)
        {
            bail!("conv1d-tile-metal tensor is too large")
        }
        let params = Params {
            batch: batch as u32,
            c_in: c_in as u32,
            c_out: self.c_out as u32,
            c_out_pad: c_out_pad as u32,
            time: time as u32,
            t_out: t_out as u32,
            kernel: self.kernel as u32,
            dilation: self.dilation as u32,
            padding: self.padding as u32,
        };

        let device = x_storage.device().clone();
        let output = device.new_buffer(elem_count, DType::F32, "conv1d-tile")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("conv1d-tile");
        let pipeline = pipeline(device.metal_device())?;
        encoder.set_compute_pipeline_state(&pipeline);
        let bytes = DType::F32.size_in_bytes();
        encoder.set_input_buffer(0, Some(x_storage.buffer()), x_layout.start_offset() * bytes);
        encoder.set_input_buffer(1, Some(w_storage.buffer()), w_layout.start_offset() * bytes);
        encoder.set_input_buffer(2, Some(b_storage.buffer()), b_layout.start_offset() * bytes);
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &params);

        // A threadgroup is a run of adjacent time tiles of one channel quad:
        // its threads share the quad's weights and neighbouring input.
        let group_width = pipeline.max_total_threads_per_threadgroup().clamp(1, 32);
        encoder.dispatch_threads(
            objc2_metal::MTLSize {
                width: t_out.div_ceil(tile_vectors * 4),
                height: batch * (c_out_pad / tile_channels),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: group_width,
                height: 1,
                depth: 1,
            },
        );
        drop(encoder);

        Ok((
            MetalStorage::new(output, device, elem_count, DType::F32),
            Shape::from((batch, self.c_out, t_out)),
        ))
    }
}

fn pipeline(device: &MetalDevice) -> Result<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
    cached_pipeline(
        &PIPELINES,
        device,
        &format!("#define OC {TILE_CHANNELS}\n#define TV {TILE_VECTORS}\n{SOURCE}"),
        "izwi_conv1d_f32",
    )
}

const TRANSPOSE_SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ConvTransposeParams {
    uint batch;
    uint c_in;
    uint c_out;
    uint c_out_pad;  // c_out rounded up to a multiple of 8
    uint time;       // input steps
    uint stride;
    uint padding;
    uint quads;      // ceil(stride / 4)
};

// Output step m * stride + r (phase r) reads input step m through tap
// r + padding and one neighbour: step m - 1 for r < stride - padding, step
// m + 1 otherwise. A thread owns one input step, four phases and eight
// output channels.
kernel void izwi_conv_transpose1d_f32(
    device const float* x [[buffer(0)]],        // [B, C_in, T]
    device const float* weight [[buffer(1)]],   // [C_in, 2, quads, C_out_pad, 4]
    device const float* bias [[buffer(2)]],     // [C_out_pad]
    device float* y [[buffer(3)]],              // [B, C_out, T * stride]
    constant ConvTransposeParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint tiles = p.c_out_pad / 8;
    const uint m = gid.x;
    const uint o0 = (gid.y % tiles) * 8;
    const uint q = (gid.y / tiles) % p.quads;
    const uint b = gid.y / (tiles * p.quads);
    if (m >= p.time || b >= p.batch) {
        return;
    }

    float4 acc[8];
    for (uint c = 0; c < 8; ++c) {
        acc[c] = float4(bias[o0 + c]);
    }
    const uint early = p.stride - p.padding;
    const bool4 uses_previous = uint4(q * 4, q * 4 + 1, q * 4 + 2, q * 4 + 3) < uint4(early);
    const bool has_previous = m > 0;
    const bool has_next = m + 1 < p.time;
    device const float* x_row = x + (ulong)b * p.c_in * p.time + m;
    const ulong set_stride = (ulong)p.quads * p.c_out_pad * 4;
    device const float* w_tile = weight + ((ulong)q * p.c_out_pad + o0) * 4;

    for (uint i = 0; i < p.c_in; ++i) {
        device const float* xi = x_row + (ulong)i * p.time;
        const float centre = xi[0];
        const float previous = has_previous ? xi[-1] : 0.0f;
        const float next = has_next ? xi[1] : 0.0f;
        const float4 neighbour = select(float4(next), float4(previous), uses_previous);
        device const packed_float4* wc = (device const packed_float4*)(w_tile + (ulong)i * 2 * set_stride);
        device const packed_float4* wn = (device const packed_float4*)(w_tile + ((ulong)i * 2 + 1) * set_stride);
        for (uint c = 0; c < 8; ++c) {
            acc[c] += float4(wc[c]) * centre + float4(wn[c]) * neighbour;
        }
    }

    const uint t_out = p.time * p.stride;
    for (uint c = 0; c < 8; ++c) {
        const uint o = o0 + c;
        if (o >= p.c_out) {
            break;
        }
        device float* out = y + ((ulong)b * p.c_out + o) * t_out + m * p.stride + q * 4;
        for (uint e = 0; e < 4 && q * 4 + e < p.stride; ++e) {
            out[e] = acc[c][e];
        }
    }
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct TransposeParams {
    batch: u32,
    c_in: u32,
    c_out: u32,
    c_out_pad: u32,
    time: u32,
    stride: u32,
    padding: u32,
    quads: u32,
}

/// A transposed conv1d with `kernel = 2 · stride` and `padding = stride / 2`
/// (the 2x-overlap upsampler, output length `T · stride`) prepared for the
/// Metal phase kernel.
#[derive(Debug, Clone)]
pub struct MetalConvTranspose1d {
    /// `[C_in, 2, quads, C_out_pad, 4]`: for each input channel the centre
    /// taps then the neighbour taps of every (phase quad, output channel).
    weight: Tensor,
    /// `[C_out_pad]`, zeros without a bias.
    bias: Tensor,
    op: MetalConvTranspose1dOp,
}

#[derive(Debug, Clone, Copy)]
struct MetalConvTranspose1dOp {
    c_in: usize,
    c_out: usize,
    stride: usize,
    padding: usize,
}

impl MetalConvTranspose1d {
    /// The phase-kernel form of `conv`, or `None` when its shape is not the
    /// 2x-overlap upsampler, it is not F32, or its weights are not on Metal.
    pub fn from_conv(conv: &candle_nn::ConvTranspose1d) -> Result<Option<Self>> {
        let cfg = conv.config();
        let weight = conv.weight();
        let (c_in, c_out, kernel) = weight.dims3()?;
        let stride = cfg.stride;
        if stride < 2
            || kernel != 2 * stride
            || cfg.padding * 2 != stride
            || cfg.output_padding != 0
            || cfg.dilation != 1
            || cfg.groups != 1
            || weight.dtype() != DType::F32
            || !weight.device().is_metal()
        {
            return Ok(None);
        }
        let padding = cfg.padding;
        let early = stride - padding;
        let quads = stride.div_ceil(4);
        let c_out_pad = c_out.div_ceil(8) * 8;
        let flat = weight.flatten_all()?.to_vec1::<f32>()?;
        let mut laid = vec![0.0f32; c_in * 2 * quads * c_out_pad * 4];
        for i in 0..c_in {
            for o in 0..c_out {
                for r in 0..stride {
                    let centre = r + padding;
                    let neighbour = if r < early {
                        r + padding + stride
                    } else {
                        r + padding - stride
                    };
                    let at =
                        |set: usize| (((i * 2 + set) * quads + r / 4) * c_out_pad + o) * 4 + r % 4;
                    laid[at(0)] = flat[(i * c_out + o) * kernel + centre];
                    laid[at(1)] = flat[(i * c_out + o) * kernel + neighbour];
                }
            }
        }
        let mut bias = vec![0.0f32; c_out_pad];
        if let Some(b) = conv.bias() {
            bias[..c_out].copy_from_slice(&b.flatten_all()?.to_vec1::<f32>()?);
        }
        let device = weight.device();
        Ok(Some(Self {
            weight: Tensor::from_vec(laid, (c_in * 2 * quads, c_out_pad * 4), device)?,
            bias: Tensor::from_vec(bias, c_out_pad, device)?,
            op: MetalConvTranspose1dOp {
                c_in,
                c_out,
                stride,
                padding,
            },
        }))
    }

    /// Whether `x` can take [`Self::forward`].
    pub fn accepts(&self, x: &Tensor) -> bool {
        x.device().is_metal() && x.dtype() == DType::F32
    }

    /// The transposed convolution of an F32 Metal tensor `[B, C_in, T]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?
            .apply_op3_no_bwd(&self.weight, &self.bias, &self.op)
    }
}

impl CustomOp3 for MetalConvTranspose1dOp {
    fn name(&self) -> &'static str {
        "conv-transpose1d-phase-metal"
    }

    fn cpu_fwd(
        &self,
        _s1: &CpuStorage,
        _l1: &Layout,
        _s2: &CpuStorage,
        _l2: &Layout,
        _s3: &CpuStorage,
        _l3: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        bail!("conv-transpose1d-phase-metal requires Metal tensors")
    }

    fn metal_fwd(
        &self,
        x_storage: &MetalStorage,
        x_layout: &Layout,
        w_storage: &MetalStorage,
        w_layout: &Layout,
        b_storage: &MetalStorage,
        b_layout: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        if x_storage.dtype() != DType::F32 {
            bail!("conv-transpose1d-phase-metal only supports F32 input")
        }
        if !x_layout.is_contiguous() || !w_layout.is_contiguous() || !b_layout.is_contiguous() {
            bail!("conv-transpose1d-phase-metal requires contiguous tensors")
        }
        let (batch, c_in, time) = x_layout.shape().dims3()?;
        if c_in != self.c_in || time == 0 {
            bail!(
                "conv-transpose1d-phase-metal expects [B, {}, T > 0], got [{batch}, {c_in}, {time}]",
                self.c_in
            )
        }
        let quads = self.stride.div_ceil(4);
        let c_out_pad = self.c_out.div_ceil(8) * 8;
        let t_out = time * self.stride;
        let elem_count = batch * self.c_out * t_out;
        if [
            batch * c_in * time,
            elem_count,
            w_layout.shape().elem_count(),
        ]
        .iter()
        .any(|&n| n > u32::MAX as usize)
        {
            bail!("conv-transpose1d-phase-metal tensor is too large")
        }
        let params = TransposeParams {
            batch: batch as u32,
            c_in: c_in as u32,
            c_out: self.c_out as u32,
            c_out_pad: c_out_pad as u32,
            time: time as u32,
            stride: self.stride as u32,
            padding: self.padding as u32,
            quads: quads as u32,
        };

        let device = x_storage.device().clone();
        let output = device.new_buffer(elem_count, DType::F32, "conv-transpose1d-phase")?;
        let encoder = device.command_encoder()?;
        encoder.set_label("conv-transpose1d-phase");
        let pipeline = transpose_pipeline(device.metal_device())?;
        encoder.set_compute_pipeline_state(&pipeline);
        let bytes = DType::F32.size_in_bytes();
        encoder.set_input_buffer(0, Some(x_storage.buffer()), x_layout.start_offset() * bytes);
        encoder.set_input_buffer(1, Some(w_storage.buffer()), w_layout.start_offset() * bytes);
        encoder.set_input_buffer(2, Some(b_storage.buffer()), b_layout.start_offset() * bytes);
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &params);
        let group_width = pipeline.max_total_threads_per_threadgroup().clamp(1, 32);
        encoder.dispatch_threads(
            objc2_metal::MTLSize {
                width: time,
                height: batch * quads * (c_out_pad / 8),
                depth: 1,
            },
            objc2_metal::MTLSize {
                width: group_width,
                height: 1,
                depth: 1,
            },
        );
        drop(encoder);

        Ok((
            MetalStorage::new(output, device, elem_count, DType::F32),
            Shape::from((batch, self.c_out, t_out)),
        ))
    }
}

fn transpose_pipeline(device: &MetalDevice) -> Result<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<u64, ComputePipeline>>> = OnceLock::new();
    cached_pipeline(
        &PIPELINES,
        device,
        TRANSPOSE_SOURCE,
        "izwi_conv_transpose1d_f32",
    )
}

fn cached_pipeline(
    cache: &OnceLock<Mutex<HashMap<u64, ComputePipeline>>>,
    device: &MetalDevice,
    source: &str,
    function: &str,
) -> Result<ComputePipeline> {
    let registry_id = device.registry_id();
    let pipelines = cache.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(pipeline) = pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .get(&registry_id)
        .cloned()
    {
        return Ok(pipeline);
    }
    let library = device
        .new_library_with_source(source, None)
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(function, None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    pipelines
        .lock()
        .map_err(|err| candle_core::Error::Msg(err.to_string()))?
        .insert(registry_id, pipeline.clone());
    Ok(pipeline)
}

/// Compiles both kernels for `device` (a no-op off Metal), so the first
/// request does not pay for it.
pub fn warm(device: &candle_core::Device) -> Result<()> {
    if let candle_core::Device::Metal(metal) = device {
        pipeline(metal.metal_device())?;
        transpose_pipeline(metal.metal_device())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};
    use candle_core::Device;
    use candle_nn::{Conv1dConfig, Module};

    fn cfg(padding: usize, dilation: usize) -> Conv1dConfig {
        Conv1dConfig {
            padding,
            stride: 1,
            dilation,
            groups: 1,
            cudnn_fwd_algo: None,
        }
    }

    /// The tile kernel on Metal equals Candle's CPU conv1d: same-padded
    /// dilated kernels, channel counts that are not multiples of four,
    /// lengths that are not multiples of eight, inputs shorter than the
    /// kernel reach, a batch, with and without bias.
    #[test]
    fn metal_tile_conv1d_matches_cpu() {
        let Some((metal, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_tile_conv1d_matches_cpu")
        else {
            return;
        };
        let cpu = Device::Cpu;
        for (case, (c_in, c_out, k, dilation, time, batch, bias)) in [
            (8usize, 8usize, 3usize, 1usize, 64usize, 1usize, true),
            (12, 22, 7, 1, 203, 2, true),
            (16, 16, 11, 5, 517, 1, false),
            (5, 6, 11, 5, 9, 1, true),
            (7, 3, 1, 1, 50, 3, true),
            (9, 13, 7, 3, 1_000, 2, true),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 900 + case as u64 * 10;
            let padding = dilation * (k - 1) / 2;
            let weight = xorshift_tensor(&[c_out, c_in, k], seed, 0.2, &cpu).unwrap();
            let bias_t = bias.then(|| xorshift_tensor(&[c_out], seed + 1, 0.5, &cpu).unwrap());
            let x = xorshift_tensor(&[batch, c_in, time], seed + 2, 1.0, &cpu).unwrap();
            let expected = Conv1d::new(weight.clone(), bias_t.clone(), cfg(padding, dilation))
                .forward(&x)
                .unwrap();

            let conv = Conv1d::new(
                weight.to_device(&metal).unwrap(),
                bias_t.map(|b| b.to_device(&metal).unwrap()),
                cfg(padding, dilation),
            );
            let tile = MetalConv1d::from_conv(&conv).unwrap().unwrap();
            let x = x.to_device(&metal).unwrap();
            assert!(tile.accepts(&x));
            let got = tile.forward(&x).unwrap();
            assert_eq!(got.dims(), expected.dims());
            let diff = max_abs_diff(&host_f32(&got).unwrap(), &host_f32(&expected).unwrap());
            assert!(
                diff < 1e-3,
                "case {case} k={k} d={dilation} T={time}: {diff}"
            );
        }
    }

    /// Timing (run with `--ignored --nocapture`): Kokoro's last-stage and
    /// first-stage k=11 convolutions for 22 s of audio, synchronized.
    #[test]
    #[ignore = "timing probe"]
    fn metal_tile_conv1d_bench() {
        let Some((metal, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_tile_conv1d_bench")
        else {
            return;
        };
        for (channels, k, dilation, time) in [
            (128usize, 11usize, 1usize, 105_600usize),
            (256, 11, 5, 17_600),
            (128, 3, 1, 105_600),
        ] {
            let weight = xorshift_tensor(&[channels, channels, k], 5, 0.05, &metal).unwrap();
            let conv = Conv1d::new(weight, None, cfg(dilation * (k - 1) / 2, dilation));
            let tile = MetalConv1d::from_conv(&conv).unwrap().unwrap();
            let x = xorshift_tensor(&[1, channels, time], 6, 1.0, &metal).unwrap();
            let gflop = (2 * channels * channels * k * time) as f64 / 1e9;
            for (name, run) in [
                (
                    "tile",
                    &(|x: &Tensor| tile.forward(x).unwrap()) as &dyn Fn(&Tensor) -> Tensor,
                ),
                ("candle", &|x: &Tensor| conv.forward(x).unwrap()),
            ] {
                let mut best = f64::MAX;
                for _ in 0..5 {
                    metal.synchronize().unwrap();
                    let t0 = std::time::Instant::now();
                    let y = run(&x);
                    metal.synchronize().unwrap();
                    drop(y);
                    best = best.min(t0.elapsed().as_secs_f64());
                }
                eprintln!(
                    "conv bench {name} c={channels} k={k} d={dilation} T={time}: {:.1} ms, {:.0} GFLOP/s",
                    best * 1e3,
                    gflop / best
                );
            }
        }
    }

    /// The phase kernel on Metal equals Candle's CPU transposed conv for
    /// the 2x-overlap upsampler shapes (Kokoro's 10/20 and 6/12 among
    /// them), with channel counts off the tile size and one-step inputs.
    #[test]
    fn metal_phase_conv_transpose1d_matches_cpu() {
        use candle_nn::{ConvTranspose1d, ConvTranspose1dConfig};
        let Some((metal, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_phase_conv_transpose1d_matches_cpu")
        else {
            return;
        };
        let cpu = Device::Cpu;
        for (case, (c_in, c_out, stride, time, batch, bias)) in [
            (6usize, 8usize, 10usize, 37usize, 2usize, true),
            (5, 3, 6, 64, 1, true),
            (4, 12, 2, 1, 1, false),
            (3, 5, 4, 2, 3, true),
            (16, 9, 6, 301, 1, false),
        ]
        .into_iter()
        .enumerate()
        {
            let seed = 1_200 + case as u64 * 10;
            let config = ConvTranspose1dConfig {
                padding: stride / 2,
                output_padding: 0,
                stride,
                dilation: 1,
                groups: 1,
            };
            let weight = xorshift_tensor(&[c_in, c_out, 2 * stride], seed, 0.2, &cpu).unwrap();
            let bias_t = bias.then(|| xorshift_tensor(&[c_out], seed + 1, 0.5, &cpu).unwrap());
            let x = xorshift_tensor(&[batch, c_in, time], seed + 2, 1.0, &cpu).unwrap();
            let expected = ConvTranspose1d::new(weight.clone(), bias_t.clone(), config)
                .forward(&x)
                .unwrap();
            let conv = ConvTranspose1d::new(
                weight.to_device(&metal).unwrap(),
                bias_t.map(|b| b.to_device(&metal).unwrap()),
                config,
            );
            let phase = MetalConvTranspose1d::from_conv(&conv).unwrap().unwrap();
            let got = phase.forward(&x.to_device(&metal).unwrap()).unwrap();
            assert_eq!(got.dims(), expected.dims());
            let diff = max_abs_diff(&host_f32(&got).unwrap(), &host_f32(&expected).unwrap());
            assert!(diff < 1e-3, "case {case} stride {stride} T={time}: {diff}");
        }
    }

    /// A row's output does not depend on its batch.
    #[test]
    fn metal_tile_conv1d_is_batch_invariant() {
        let Some((metal, _lease)) =
            crate::backends::metal_test_device_or_skip("metal_tile_conv1d_is_batch_invariant")
        else {
            return;
        };
        let weight = xorshift_tensor(&[8, 6, 7], 31, 0.2, &metal).unwrap();
        let conv = Conv1d::new(weight, None, cfg(9, 3));
        let tile = MetalConv1d::from_conv(&conv).unwrap().unwrap();
        let x = xorshift_tensor(&[3, 6, 333], 32, 1.0, &metal).unwrap();
        let batched = host_f32(&tile.forward(&x).unwrap()).unwrap();
        let row = host_f32(&tile.forward(&x.narrow(0, 1, 1).unwrap()).unwrap()).unwrap();
        let per_row = batched.len() / 3;
        assert_eq!(&batched[per_row..2 * per_row], &row[..]);
    }
}
