//! The encoder's convolutions on Metal, one launch each.
//!
//! Candle has no depthwise convolution on Metal, so the shared
//! `kernels::depthwise_conv` compositions run there: two padded copies of
//! the input and two element-wise launches per tap. For a 26 s row on an M1
//! Pro the two stride-2 depthwise stages of the subsampling took 165 ms of
//! a 420 ms encoder pass that way, the stem convolution (im2col and a
//! GEMM over a one-channel input) 59 ms, and the 24 blocks' 9-tap depthwise
//! convolutions about 45 ms.
//!
//! Each kernel here computes one output per GPU thread. The two depthwise
//! kernels keep their composition's arithmetic: the first tap's product
//! starts the sum, each further tap adds its product in tap order, the
//! bias comes last, and the library is compiled without fast math so the
//! sums are neither reordered nor fused. A padded tap contributes the same
//! zero product. The stem kernel sums its nine taps in row-major order and
//! then the bias, which is not the order of Candle's GEMM.
//!
//! `IZWI_COHERE_TRANSCRIBE2_METAL_CONV=0` keeps the compositions.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::backend::BackendStorage;
use candle_core::{
    bail, CpuStorage, CustomOp3, DType, Device, Layout, MetalStorage, Result, Shape, Tensor,
};
use candle_metal_kernels::metal::{ComputePipeline, Device as MetalDevice};
use objc2_metal::{MTLCompileOptions, MTLSize};

use crate::kernels::metal_encoder::IzwiMetalCommandEncoderExt;

pub(super) const COHERE_TRANSCRIBE2_METAL_CONV_ENV: &str = "IZWI_COHERE_TRANSCRIBE2_METAL_CONV";

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct ConvParams {
    uint batch;
    uint channels;
    uint in_h;
    uint in_w;
    uint out_h;
    uint out_w;
    uint kernel_h;
    uint kernel_w;
    uint stride;
    uint padding;
};

// x [B, C, H, W], weight [C, KH, KW], bias [C], y [B, C, OH, OW].
kernel void cohere_transcribe2_depthwise_conv2d_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint plane = p.out_h * p.out_w;
    if (gid >= p.batch * p.channels * plane) {
        return;
    }
    const uint ow = gid % p.out_w;
    const uint oh = (gid / p.out_w) % p.out_h;
    const uint c = (gid / plane) % p.channels;
    const uint b = gid / (plane * p.channels);
    device const float* xc = x + ((ulong)b * p.channels + c) * p.in_h * p.in_w;
    device const float* wc = weight + (ulong)c * p.kernel_h * p.kernel_w;
    const int h0 = int(oh * p.stride) - int(p.padding);
    const int w0 = int(ow * p.stride) - int(p.padding);
    float acc = 0.0f;
    for (uint i = 0; i < p.kernel_h; ++i) {
        const int h = h0 + int(i);
        const bool row = h >= 0 && h < int(p.in_h);
        for (uint j = 0; j < p.kernel_w; ++j) {
            const int w = w0 + int(j);
            const float v = (row && w >= 0 && w < int(p.in_w)) ? xc[(uint)h * p.in_w + (uint)w] : 0.0f;
            const float term = v * wc[i * p.kernel_w + j];
            acc = (i == 0 && j == 0) ? term : acc + term;
        }
    }
    y[gid] = acc + bias[c];
}

// x [B, T, C], weight [C, K], bias [C], y [B, T, C]: stride 1, `padding`
// zeros on both sides. in_h = out_h = T, kernel_h = K.
kernel void cohere_transcribe2_depthwise_conv1d_cl_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.batch * p.in_h * p.channels) {
        return;
    }
    const uint c = gid % p.channels;
    const uint t = (gid / p.channels) % p.in_h;
    const uint b = gid / (p.channels * p.in_h);
    device const float* xb = x + (ulong)b * p.in_h * p.channels + c;
    device const float* wc = weight + (ulong)c * p.kernel_h;
    const int t0 = int(t) - int(p.padding);
    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_h; ++k) {
        const int s = t0 + int(k);
        const float v = (s >= 0 && s < int(p.in_h)) ? xb[(ulong)s * p.channels] : 0.0f;
        const float term = v * wc[k];
        acc = (k == 0) ? term : acc + term;
    }
    y[gid] = acc + bias[c];
}

// x [B, H, W] (one input channel), weight [C, KH, KW], bias [C],
// y [B, C, OH, OW].
kernel void cohere_transcribe2_stem_conv2d_f32(
    device const float* x [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant ConvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint plane = p.out_h * p.out_w;
    if (gid >= p.batch * p.channels * plane) {
        return;
    }
    const uint ow = gid % p.out_w;
    const uint oh = (gid / p.out_w) % p.out_h;
    const uint c = (gid / plane) % p.channels;
    const uint b = gid / (plane * p.channels);
    device const float* xb = x + (ulong)b * p.in_h * p.in_w;
    device const float* wc = weight + (ulong)c * p.kernel_h * p.kernel_w;
    const int h0 = int(oh * p.stride) - int(p.padding);
    const int w0 = int(ow * p.stride) - int(p.padding);
    float acc = 0.0f;
    for (uint i = 0; i < p.kernel_h; ++i) {
        const int h = h0 + int(i);
        if (h < 0 || h >= int(p.in_h)) {
            continue;
        }
        for (uint j = 0; j < p.kernel_w; ++j) {
            const int w = w0 + int(j);
            if (w >= 0 && w < int(p.in_w)) {
                acc += xb[(uint)h * p.in_w + (uint)w] * wc[i * p.kernel_w + j];
            }
        }
    }
    y[gid] = acc + bias[c];
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct Params {
    batch: u32,
    channels: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    kernel_h: u32,
    kernel_w: u32,
    stride: u32,
    padding: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    /// `[B, C, H, W]` by `[C, 1, KH, KW]`.
    Depthwise2d,
    /// `[B, T, C]` by `[C, 1, K]`, stride 1.
    Depthwise1dChannelsLast,
    /// `[B, H, W]` by `[C, 1, KH, KW]`.
    Stem2d,
}

impl Kind {
    fn function(self) -> &'static str {
        match self {
            Self::Depthwise2d => "cohere_transcribe2_depthwise_conv2d_f32",
            Self::Depthwise1dChannelsLast => "cohere_transcribe2_depthwise_conv1d_cl_f32",
            Self::Stem2d => "cohere_transcribe2_stem_conv2d_f32",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ConvOp {
    kind: Kind,
    stride: usize,
    padding: usize,
}

impl CustomOp3 for ConvOp {
    fn name(&self) -> &'static str {
        self.kind.function()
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
        bail!("{} requires Metal tensors", self.name())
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
        let name = self.name();
        if [x_storage, w_storage, b_storage]
            .iter()
            .any(|storage| storage.dtype() != DType::F32)
        {
            bail!("{name} only supports F32 tensors")
        }
        if !x_layout.is_contiguous() || !w_layout.is_contiguous() || !b_layout.is_contiguous() {
            bail!("{name} requires contiguous tensors")
        }
        let window = |size: usize, kernel: usize| -> Result<usize> {
            let padded = size + 2 * self.padding;
            if kernel == 0 || self.stride == 0 || padded < kernel {
                bail!("{name}: a {size}-long axis does not hold a {kernel}-tap kernel")
            }
            Ok((padded - kernel) / self.stride + 1)
        };
        let x = x_layout.dims();
        let w = w_layout.dims();
        let (params, shape) = match (self.kind, x, w) {
            (Kind::Depthwise2d, [batch, channels, in_h, in_w], [c, 1, kernel_h, kernel_w])
                if c == channels =>
            {
                let (out_h, out_w) = (window(*in_h, *kernel_h)?, window(*in_w, *kernel_w)?);
                (
                    [
                        *batch, *channels, *in_h, *in_w, out_h, out_w, *kernel_h, *kernel_w,
                    ],
                    Shape::from((*batch, *channels, out_h, out_w)),
                )
            }
            (Kind::Depthwise1dChannelsLast, [batch, time, channels], [c, 1, kernel])
                if c == channels && self.stride == 1 && 2 * self.padding + 1 == *kernel =>
            {
                (
                    [*batch, *channels, *time, 1, *time, 1, *kernel, 1],
                    Shape::from((*batch, *time, *channels)),
                )
            }
            (Kind::Stem2d, [batch, in_h, in_w], [channels, 1, kernel_h, kernel_w]) => {
                let (out_h, out_w) = (window(*in_h, *kernel_h)?, window(*in_w, *kernel_w)?);
                (
                    [
                        *batch, *channels, *in_h, *in_w, out_h, out_w, *kernel_h, *kernel_w,
                    ],
                    Shape::from((*batch, *channels, out_h, out_w)),
                )
            }
            _ => bail!("{name}: input {x:?} does not fit weight {w:?}"),
        };
        if b_layout.dims() != [params[1]] {
            bail!(
                "{name}: bias {:?} for {} channels",
                b_layout.dims(),
                params[1]
            )
        }
        let elem_count = shape.elem_count();
        if elem_count == 0
            || elem_count > u32::MAX as usize
            || x_layout.shape().elem_count() > u32::MAX as usize
        {
            bail!("{name}: tensor size out of range")
        }
        let [batch, channels, in_h, in_w, out_h, out_w, kernel_h, kernel_w] =
            params.map(|value| value as u32);
        let params = Params {
            batch,
            channels,
            in_h,
            in_w,
            out_h,
            out_w,
            kernel_h,
            kernel_w,
            stride: self.stride as u32,
            padding: self.padding as u32,
        };

        let device = x_storage.device().clone();
        let output = device.new_buffer(elem_count, DType::F32, name)?;
        let encoder = device.command_encoder()?;
        encoder.set_label(name);
        let pipeline = pipeline(device.metal_device(), self.kind)?;
        encoder.set_compute_pipeline_state(&pipeline);
        let bytes = DType::F32.size_in_bytes();
        encoder.set_input_buffer(0, Some(x_storage.buffer()), x_layout.start_offset() * bytes);
        encoder.set_input_buffer(1, Some(w_storage.buffer()), w_layout.start_offset() * bytes);
        encoder.set_input_buffer(2, Some(b_storage.buffer()), b_layout.start_offset() * bytes);
        encoder.set_output_buffer(3, Some(&output), 0);
        encoder.set_bytes(4, &params);
        encoder.dispatch_threads(
            MTLSize {
                width: elem_count,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: pipeline.max_total_threads_per_threadgroup().clamp(1, 256),
                height: 1,
                depth: 1,
            },
        );
        drop(encoder);

        Ok((
            MetalStorage::new(output, device, elem_count, DType::F32),
            shape,
        ))
    }
}

fn pipeline(device: &MetalDevice, kind: Kind) -> Result<ComputePipeline> {
    static PIPELINES: OnceLock<Mutex<HashMap<(u64, Kind), ComputePipeline>>> = OnceLock::new();
    let key = (device.registry_id(), kind);
    let pipelines = PIPELINES.get_or_init(|| Mutex::new(HashMap::new()));
    let lock = || {
        pipelines
            .lock()
            .map_err(|err| candle_core::Error::Msg(err.to_string()))
    };
    if let Some(pipeline) = lock()?.get(&key).cloned() {
        return Ok(pipeline);
    }
    // Metal compiles with fast math unless told otherwise, which lets the
    // compiler reorder the sums and fuse the multiply-adds. The depthwise
    // kernels promise their composition's arithmetic, so it is off.
    let options = MTLCompileOptions::new();
    #[allow(deprecated)] // `mathMode` needs macOS 15; this covers every release we run on.
    options.setFastMathEnabled(false);
    let library = device
        .new_library_with_source(SOURCE, Some(&options))
        .map_err(candle_core::Error::wrap)?;
    let function = library
        .get_function(kind.function(), None)
        .map_err(candle_core::Error::wrap)?;
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .map_err(candle_core::Error::wrap)?;
    lock()?.insert(key, pipeline.clone());
    Ok(pipeline)
}

/// Whether tensors on `device` take the kernels here.
fn enabled(device: &Device) -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(COHERE_TRANSCRIBE2_METAL_CONV_ENV, true));
    device.is_metal() && ENABLED.get()
}

fn run(
    kind: Kind,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    stride: usize,
    padding: usize,
) -> Result<Option<Tensor>> {
    if !enabled(x.device())
        || [x, weight, bias]
            .iter()
            .any(|tensor| tensor.dtype() != DType::F32 || !tensor.device().is_metal())
    {
        return Ok(None);
    }
    let op = ConvOp {
        kind,
        stride,
        padding,
    };
    Ok(Some(x.contiguous()?.apply_op3_no_bwd(
        &weight.contiguous()?,
        &bias.contiguous()?,
        &op,
    )?))
}

/// The depthwise 2-D convolution of `[B, C, H, W]` by `[C, 1, KH, KW]` plus
/// `bias`, or `None` where the composition should run.
pub(super) fn depthwise_conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    stride: usize,
    padding: usize,
) -> Result<Option<Tensor>> {
    run(Kind::Depthwise2d, x, weight, bias, stride, padding)
}

/// The stride-1 depthwise convolution of channels-last `[B, T, C]` by
/// `[C, 1, K]` with `padding` zeros either side, plus `bias`; `None` where
/// the composition should run.
pub(super) fn depthwise_conv1d_channels_last(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    padding: usize,
) -> Result<Option<Tensor>> {
    run(Kind::Depthwise1dChannelsLast, x, weight, bias, 1, padding)
}

/// The convolution of one-channel `[B, H, W]` by `[C, 1, KH, KW]` plus
/// `bias` (`[C]`), as `[B, C, OH, OW]`; `None` where Candle's should run.
pub(super) fn stem_conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    stride: usize,
    padding: usize,
) -> Result<Option<Tensor>> {
    run(Kind::Stem2d, x, weight, bias, stride, padding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::depthwise_conv::{
        depthwise_conv1d, depthwise_conv2d as composed_conv2d, ConvLayout, DepthwiseConv1dSpec,
        DepthwiseConv2dSpec,
    };
    use crate::kernels::numeric_check::{host_f32, max_abs_diff, xorshift_tensor};

    fn bits(tensor: &Tensor) -> Vec<u32> {
        host_f32(tensor)
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect()
    }

    #[test]
    fn the_depthwise_kernels_are_their_compositions_bit_for_bit() {
        let test = "the_depthwise_kernels_are_their_compositions_bit_for_bit";
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(test) else {
            return;
        };
        for (batch, channels, height, width) in [(1, 16, 37, 33), (3, 8, 64, 20), (2, 5, 2, 1)] {
            let x = xorshift_tensor(&[batch, channels, height, width], 11, 1.0, &device).unwrap();
            let weight = xorshift_tensor(&[channels, 1, 3, 3], 12, 1.0, &device).unwrap();
            let bias = xorshift_tensor(&[channels], 13, 1.0, &device).unwrap();
            let kernel = depthwise_conv2d(&x, &weight, &bias, 2, 1)
                .unwrap()
                .expect("the kernel runs on Metal");
            let composed = composed_conv2d(
                &x,
                &weight,
                Some(&bias),
                DepthwiseConv2dSpec {
                    padding: 1,
                    stride: 2,
                },
            )
            .unwrap();
            assert_eq!(kernel.dims(), composed.dims());
            assert_eq!(
                bits(&kernel),
                bits(&composed),
                "{batch}x{channels}x{height}x{width}"
            );
        }
        for (batch, time, channels, taps) in [(1, 40, 24, 9), (3, 5, 7, 9), (2, 1, 4, 3)] {
            let x = xorshift_tensor(&[batch, time, channels], 21, 1.0, &device).unwrap();
            let weight = xorshift_tensor(&[channels, 1, taps], 22, 1.0, &device).unwrap();
            let bias = xorshift_tensor(&[channels], 23, 1.0, &device).unwrap();
            let padding = (taps - 1) / 2;
            let kernel = depthwise_conv1d_channels_last(&x, &weight, &bias, padding)
                .unwrap()
                .expect("the kernel runs on Metal");
            let composed = depthwise_conv1d(
                &x,
                &weight,
                Some(&bias),
                DepthwiseConv1dSpec::symmetric(padding).with_layout(ConvLayout::ChannelsLast),
            )
            .unwrap();
            assert_eq!(kernel.dims(), composed.dims());
            assert_eq!(bits(&kernel), bits(&composed), "{batch}x{time}x{channels}");
        }
    }

    #[test]
    fn the_stem_kernel_matches_candles_convolution() {
        let test = "the_stem_kernel_matches_candles_convolution";
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(test) else {
            return;
        };
        for (batch, height, width, channels) in [(1, 61, 128, 16), (3, 40, 17, 5)] {
            let x = xorshift_tensor(&[batch, height, width], 31, 1.0, &device).unwrap();
            let weight = xorshift_tensor(&[channels, 1, 3, 3], 32, 1.0, &device).unwrap();
            let bias = xorshift_tensor(&[channels], 33, 1.0, &device).unwrap();
            let kernel = stem_conv2d(&x, &weight, &bias, 2, 1)
                .unwrap()
                .expect("the kernel runs on Metal");
            let reference = x
                .unsqueeze(1)
                .unwrap()
                .conv2d(&weight, 1, 2, 1, 1)
                .unwrap()
                .broadcast_add(&bias.reshape((1, channels, 1, 1)).unwrap())
                .unwrap();
            assert_eq!(kernel.dims(), reference.dims());
            assert!(
                max_abs_diff(&host_f32(&kernel).unwrap(), &host_f32(&reference).unwrap()) <= 1e-5
            );
        }
    }

    #[test]
    fn a_row_convolves_the_same_alone_and_in_a_batch() {
        let test = "a_row_convolves_the_same_alone_and_in_a_batch";
        let Some((device, _lease)) = crate::backends::metal_test_device_or_skip(test) else {
            return;
        };
        let x = xorshift_tensor(&[3, 50, 32], 41, 1.0, &device).unwrap();
        let weight = xorshift_tensor(&[12, 1, 3, 3], 42, 1.0, &device).unwrap();
        let bias = xorshift_tensor(&[12], 43, 1.0, &device).unwrap();
        let batch = stem_conv2d(&x, &weight, &bias, 2, 1).unwrap().unwrap();
        for row in 0..3 {
            let alone = stem_conv2d(&x.narrow(0, row, 1).unwrap(), &weight, &bias, 2, 1)
                .unwrap()
                .unwrap();
            assert_eq!(bits(&alone), bits(&batch.narrow(0, row, 1).unwrap()));
        }
    }

    #[test]
    fn nothing_runs_off_metal() {
        let x = Tensor::zeros((1, 4, 6, 6), DType::F32, &Device::Cpu).unwrap();
        let weight = Tensor::zeros((4, 1, 3, 3), DType::F32, &Device::Cpu).unwrap();
        let bias = Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap();
        assert!(depthwise_conv2d(&x, &weight, &bias, 2, 1)
            .unwrap()
            .is_none());
    }
}
