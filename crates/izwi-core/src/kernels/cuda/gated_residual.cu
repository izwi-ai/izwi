#include <cuda_bf16.h>
#include <cuda_fp16.h>

// A gated multi-stream residual, fused for decode steps
// (`kernels::cuda::gated_residual`). The residual of a row is `streams`
// streams of `hidden` values. A sublayer reads
//
//   normed = x * inv_rms(stream) * gain
//   y      = normed @ down^T                      [rank + inject]
//   low    = silu(y[..rank] / streams)
//   inject = 2 * sigmoid(y[rank..] / streams)     (when the layer injects)
//   input  = mean over streams of sigmoid(low @ up^T) * normed
//
// and writes `x_s + inject_s * out` back. Four launches replace the two
// dozen elementwise Candle kernels and the two tile GEMMs of the composed
// form. Every row's arithmetic is its own: no value depends on the number
// of rows in the call or on their order, so a row decodes to the same bits
// alone or in a batch. Each multiply-add is an explicit fmaf or a rounded
// multiply and add, so FP contraction cannot reorder anything.
//
// Contract (checked on the host): hidden and rank multiples of 8, streams at
// most IZWI_GRES_MAX_STREAMS, rows at most the kernel's ROWS, every buffer
// 16-byte aligned.

#define IZWI_GRES_MAX_STREAMS 8
#define IZWI_GRES_WARPS 8
#define IZWI_GRES_CHUNK 8
#define IZWI_GRES_NORM_THREADS 256

__device__ __forceinline__ void izwi_gres_load8(const float* source, float* out) {
  const uint4 low = *reinterpret_cast<const uint4*>(source);
  const uint4 high = *reinterpret_cast<const uint4*>(source + 4);
  out[0] = __uint_as_float(low.x);
  out[1] = __uint_as_float(low.y);
  out[2] = __uint_as_float(low.z);
  out[3] = __uint_as_float(low.w);
  out[4] = __uint_as_float(high.x);
  out[5] = __uint_as_float(high.y);
  out[6] = __uint_as_float(high.z);
  out[7] = __uint_as_float(high.w);
}

__device__ __forceinline__ float izwi_gres_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }

__device__ __forceinline__ float izwi_gres_float(float value) { return value; }
__device__ __forceinline__ float izwi_gres_float(__half value) { return __half2float(value); }
__device__ __forceinline__ float izwi_gres_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T izwi_gres_store(float value);
template <>
__device__ __forceinline__ float izwi_gres_store<float>(float value) {
  return value;
}
template <>
__device__ __forceinline__ __half izwi_gres_store<__half>(float value) {
  return __float2half_rn(value);
}
template <>
__device__ __forceinline__ __nv_bfloat16 izwi_gres_store<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

// inv[r, s] = 1 / sqrt(mean(x[r, s, :]^2) + eps). One block per (row,
// stream): thread t sums the squares of elements t, t + 256, ... in order,
// then the block folds its 256 partial sums pairwise (128, 64, ..., 1).
extern "C" __global__ void __launch_bounds__(IZWI_GRES_NORM_THREADS)
    izwi_gres_norm(const float* __restrict__ x, float* __restrict__ inv, int hidden, float eps) {
  __shared__ float partial[IZWI_GRES_NORM_THREADS];
  const float* group = x + static_cast<size_t>(blockIdx.x) * hidden;
  float acc = 0.0f;
  for (int k = threadIdx.x; k < hidden; k += IZWI_GRES_NORM_THREADS) {
    const float v = group[k];
    acc = fmaf(v, v, acc);
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  for (int offset = IZWI_GRES_NORM_THREADS / 2; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      partial[threadIdx.x] = __fadd_rn(partial[threadIdx.x], partial[threadIdx.x + offset]);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float mean = __fdiv_rn(partial[0], static_cast<float>(hidden));
    inv[blockIdx.x] = __fdiv_rn(1.0f, sqrtf(__fadd_rn(mean, eps)));
  }
}

// The down projection of the normed rows with its activations. One block owns
// one channel and splits its weight row into IZWI_GRES_WARPS contiguous
// segments, one warp each (a channel is a few thousand weights wide and there
// are only a few hundred channels: one warp a channel leaves the device
// idle). Each warp reads its segment once, folding each 8-weight chunk into
// every row's accumulator (the row GEMV's reduction: an fmaf chain per chunk,
// a sum of chunk parts per lane, the xor butterfly over the lanes); the block
// then sums a row's segments in order. Channels below `rank` go to `low` as
// silu(v / streams); the rest to `inject` as 2 * sigmoid(v / streams).
template <int ROWS>
__device__ void izwi_gres_down(const float* __restrict__ x,
                               const float* __restrict__ inv,
                               const float* __restrict__ gain,
                               const float* __restrict__ weights,
                               float* __restrict__ low,
                               float* __restrict__ inject,
                               int rows,
                               int streams,
                               int hidden,
                               int rank,
                               int channels) {
  __shared__ float parts[IZWI_GRES_WARPS * ROWS];
  const int lane = threadIdx.x & 31;
  const int segment = threadIdx.x >> 5;
  const int channel = blockIdx.x;
  if (channel >= channels || rows <= 0 || rows > ROWS) {
    return;
  }
  const int width = streams * hidden;
  const int chunks = width / IZWI_GRES_CHUNK;
  const int span = ((chunks + IZWI_GRES_WARPS - 1) / IZWI_GRES_WARPS) * IZWI_GRES_CHUNK;
  const int first = segment * span;
  const int end = min(first + span, width);
  const float* row = weights + static_cast<size_t>(channel) * width;
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    acc[r] = 0.0f;
  }
  for (int k0 = first + lane * IZWI_GRES_CHUNK; k0 < end; k0 += 32 * IZWI_GRES_CHUNK) {
    float w[IZWI_GRES_CHUNK];
    float g[IZWI_GRES_CHUNK];
    izwi_gres_load8(row + k0, w);
    izwi_gres_load8(gain + k0, g);
    const int stream = k0 / hidden;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (r < rows) {
        float a[IZWI_GRES_CHUNK];
        izwi_gres_load8(x + static_cast<size_t>(r) * width + k0, a);
        const float scale = inv[r * streams + stream];
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < IZWI_GRES_CHUNK; ++i) {
          const float normed = __fmul_rn(__fmul_rn(a[i], scale), g[i]);
          part = fmaf(normed, w[i], part);
        }
        acc[r] = __fadd_rn(acc[r], part);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (r < rows) {
      float total = acc[r];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        total = __fadd_rn(total, __shfl_xor_sync(0xffffffffu, total, offset));
      }
      if (lane == 0) {
        parts[segment * ROWS + r] = total;
      }
    }
  }
  __syncthreads();
  const int r = threadIdx.x;
  if (r < rows) {
    float total = parts[r];
#pragma unroll
    for (int s = 1; s < IZWI_GRES_WARPS; ++s) {
      total = __fadd_rn(total, parts[s * ROWS + r]);
    }
    const float v = __fmul_rn(total, __fdiv_rn(1.0f, static_cast<float>(streams)));
    if (channel < rank) {
      low[static_cast<size_t>(r) * rank + channel] = __fmul_rn(v, izwi_gres_sigmoid(v));
    } else {
      inject[static_cast<size_t>(r) * (channels - rank) + (channel - rank)] =
          __fmul_rn(2.0f, izwi_gres_sigmoid(v));
    }
  }
}

#define IZWI_DEFINE_GRES_DOWN(ROWS)                                                        \
  extern "C" __global__ void __launch_bounds__(IZWI_GRES_WARPS * 32)                       \
      izwi_gres_down_r##ROWS(const float* x, const float* inv, const float* gain,           \
                             const float* weights, float* low, float* inject, int rows,     \
                             int streams, int hidden, int rank, int channels) {             \
    izwi_gres_down<ROWS>(x, inv, gain, weights, low, inject, rows, streams, hidden, rank,   \
                         channels);                                                         \
  }

IZWI_DEFINE_GRES_DOWN(8)
IZWI_DEFINE_GRES_DOWN(32)

// The sublayer input. One block owns one hidden index, one warp per stream:
// warp s reads row s * hidden + h of `up` once, takes its dot with every
// row's `low` (the same reduction as above), gates the normed value with its
// sigmoid, and the block sums the streams in order and scales by 1 / streams.
template <typename TY, int ROWS>
__device__ void izwi_gres_upmix(const float* __restrict__ x,
                                const float* __restrict__ inv,
                                const float* __restrict__ gain,
                                const float* __restrict__ up,
                                const float* __restrict__ low,
                                TY* __restrict__ out,
                                int rows,
                                int streams,
                                int hidden,
                                int rank) {
  __shared__ float gated[IZWI_GRES_MAX_STREAMS * ROWS];
  const int lane = threadIdx.x & 31;
  const int stream = threadIdx.x >> 5;
  const int h = blockIdx.x;
  if (rows <= 0 || rows > ROWS) {
    return;
  }
  const int width = streams * hidden;
  const int channel = stream * hidden + h;
  const float* row = up + static_cast<size_t>(channel) * rank;
  float acc[ROWS];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    acc[r] = 0.0f;
  }
  for (int k0 = lane * IZWI_GRES_CHUNK; k0 < rank; k0 += 32 * IZWI_GRES_CHUNK) {
    float w[IZWI_GRES_CHUNK];
    izwi_gres_load8(row + k0, w);
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
      if (r < rows) {
        float a[IZWI_GRES_CHUNK];
        izwi_gres_load8(low + static_cast<size_t>(r) * rank + k0, a);
        float part = 0.0f;
#pragma unroll
        for (int i = 0; i < IZWI_GRES_CHUNK; ++i) {
          part = fmaf(a[i], w[i], part);
        }
        acc[r] = __fadd_rn(acc[r], part);
      }
    }
  }
  const float g = gain[channel];
#pragma unroll
  for (int r = 0; r < ROWS; ++r) {
    if (r < rows) {
      float total = acc[r];
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        total = __fadd_rn(total, __shfl_xor_sync(0xffffffffu, total, offset));
      }
      if (lane == 0) {
        const float normed = __fmul_rn(
            __fmul_rn(x[static_cast<size_t>(r) * width + channel], inv[r * streams + stream]), g);
        gated[stream * ROWS + r] = __fmul_rn(izwi_gres_sigmoid(total), normed);
      }
    }
  }
  __syncthreads();
  if (threadIdx.x < rows) {
    const int r = threadIdx.x;
    float sum = gated[r];
    for (int s = 1; s < streams; ++s) {
      sum = __fadd_rn(sum, gated[s * ROWS + r]);
    }
    const float inv_streams = __fdiv_rn(1.0f, static_cast<float>(streams));
    out[static_cast<size_t>(r) * hidden + h] = izwi_gres_store<TY>(__fmul_rn(sum, inv_streams));
  }
}

#define IZWI_DEFINE_GRES_UPMIX(YS, TY, ROWS)                                                \
  extern "C" __global__ void __launch_bounds__(IZWI_GRES_MAX_STREAMS * 32)                  \
      izwi_gres_upmix_##YS##_r##ROWS(const float* x, const float* inv, const float* gain,    \
                                     const float* up, const float* low, TY* out, int rows,   \
                                     int streams, int hidden, int rank) {                    \
    izwi_gres_upmix<TY, ROWS>(x, inv, gain, up, low, out, rows, streams, hidden, rank);      \
  }

#define IZWI_DEFINE_GRES_UPMIX_ROWS(YS, TY) \
  IZWI_DEFINE_GRES_UPMIX(YS, TY, 8)          \
  IZWI_DEFINE_GRES_UPMIX(YS, TY, 32)

IZWI_DEFINE_GRES_UPMIX_ROWS(f32, float)
IZWI_DEFINE_GRES_UPMIX_ROWS(f16, __half)
IZWI_DEFINE_GRES_UPMIX_ROWS(bf16, __nv_bfloat16)

// y[r, s, h] = x[r, s, h] + inject[r, s] * float(out[r, h]): the product
// rounded, then the sum, as the composed multiply and add.
template <typename TO>
__device__ void izwi_gres_combine(const float* __restrict__ x,
                                  const TO* __restrict__ out,
                                  const float* __restrict__ inject,
                                  float* __restrict__ y,
                                  long long rows,
                                  int streams,
                                  int hidden) {
  const long long width = static_cast<long long>(streams) * hidden;
  const long long total = rows * width;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(blockDim.x) * gridDim.x) {
    const long long r = i / width;
    const int c = static_cast<int>(i - r * width);
    const float delta =
        __fmul_rn(inject[r * streams + c / hidden], izwi_gres_float(out[r * hidden + c % hidden]));
    y[i] = __fadd_rn(x[i], delta);
  }
}

#define IZWI_DEFINE_GRES_COMBINE(OS, TO)                                                    \
  extern "C" __global__ void izwi_gres_combine_##OS(const float* x, const TO* out,           \
                                                    const float* inject, float* y,           \
                                                    long long rows, int streams,             \
                                                    int hidden) {                            \
    izwi_gres_combine<TO>(x, out, inject, y, rows, streams, hidden);                         \
  }

IZWI_DEFINE_GRES_COMBINE(f32, float)
IZWI_DEFINE_GRES_COMBINE(f16, __half)
IZWI_DEFINE_GRES_COMBINE(bf16, __nv_bfloat16)

// The span form (prefill): the same sublayer around two tile GEMMs, which
// take the projections of a long span. Three elementwise launches replace
// the operator chains between them.

// normed[r, s, h] = x * inv[r, s] * gain[s, h], rounded as the step kernels'.
extern "C" __global__ void izwi_gres_apply(const float* __restrict__ x,
                                           const float* __restrict__ inv,
                                           const float* __restrict__ gain,
                                           float* __restrict__ normed,
                                           long long rows,
                                           int streams,
                                           int hidden) {
  const long long width = static_cast<long long>(streams) * hidden;
  const long long total = rows * width;
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(blockDim.x) * gridDim.x) {
    const long long r = i / width;
    const int c = static_cast<int>(i - r * width);
    normed[i] = __fmul_rn(__fmul_rn(x[i], inv[r * streams + c / hidden]), gain[c]);
  }
}

// The down projection's activations: y [rows, channels] to low
// [rows, rank] = silu(y / streams) and inject [rows, channels - rank] =
// 2 * sigmoid(y / streams).
extern "C" __global__ void izwi_gres_act(const float* __restrict__ y,
                                         float* __restrict__ low,
                                         float* __restrict__ inject,
                                         long long rows,
                                         int rank,
                                         int channels,
                                         int streams) {
  const long long total = rows * channels;
  const float inv_streams = __fdiv_rn(1.0f, static_cast<float>(streams));
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(blockDim.x) * gridDim.x) {
    const long long r = i / channels;
    const int c = static_cast<int>(i - r * channels);
    const float v = __fmul_rn(y[i], inv_streams);
    if (c < rank) {
      low[r * rank + c] = __fmul_rn(v, izwi_gres_sigmoid(v));
    } else {
      inject[r * (channels - rank) + (c - rank)] = __fmul_rn(2.0f, izwi_gres_sigmoid(v));
    }
  }
}

// out[r, h] = (sum over streams, in order, of sigmoid(mix[r, s, h]) *
// normed[r, s, h]) / streams.
template <typename TY>
__device__ void izwi_gres_gate(const float* __restrict__ mix,
                               const float* __restrict__ normed,
                               TY* __restrict__ out,
                               long long rows,
                               int streams,
                               int hidden) {
  const long long total = rows * hidden;
  const long long width = static_cast<long long>(streams) * hidden;
  const float inv_streams = __fdiv_rn(1.0f, static_cast<float>(streams));
  for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<long long>(blockDim.x) * gridDim.x) {
    const long long r = i / hidden;
    const long long h = i - r * hidden;
    const long long base = r * width + h;
    float sum = __fmul_rn(izwi_gres_sigmoid(mix[base]), normed[base]);
    for (int s = 1; s < streams; ++s) {
      const long long at = base + static_cast<long long>(s) * hidden;
      sum = __fadd_rn(sum, __fmul_rn(izwi_gres_sigmoid(mix[at]), normed[at]));
    }
    out[i] = izwi_gres_store<TY>(__fmul_rn(sum, inv_streams));
  }
}

#define IZWI_DEFINE_GRES_GATE(YS, TY)                                                       \
  extern "C" __global__ void izwi_gres_gate_##YS(const float* mix, const float* normed,      \
                                                 TY* out, long long rows, int streams,       \
                                                 int hidden) {                               \
    izwi_gres_gate<TY>(mix, normed, out, rows, streams, hidden);                             \
  }

IZWI_DEFINE_GRES_GATE(f32, float)
IZWI_DEFINE_GRES_GATE(f16, __half)
IZWI_DEFINE_GRES_GATE(bf16, __nv_bfloat16)
