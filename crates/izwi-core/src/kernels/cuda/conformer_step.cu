#include <cuda_bf16.h>

// The steps between the GEMMs of a Conformer block whose residual stream is
// F32 and whose GEMMs take BF16 rows and write F32
// (`kernels::cuda::conformer_step`). Each kernel replaces a run of
// element-wise launches and rounds to BF16 once, on its last store, so its
// values are the separate launches' bit for bit:
//
//   add_norm     sum = stream + (delta + bias);
//                out = BF16(sum * rsqrt(mean(sum * sum) + eps) * gain)
//   bias_swiglu  g = packed[:w] + bias[:w], u = packed[w:] + bias[w:];
//                out = BF16(g / (1 + exp(-g)) * u)
//   glu_conv     a = packed[:w] + bias[:w], g = packed[w:] + bias[w:];
//                y = a * (1 / (1 + exp(-g))) * mask[row];
//                c = sum_k y[row + k - pad] * weight[k] + shift;
//                out = BF16(c / (1 + exp(-c)))
//
// Every kernel works on rows `[rows, width]`; no value depends on another
// row but in glu_conv, which reads the rows of its own recording. Below are
// the same for the subsampling stem in front of the blocks.

#define CF_THREADS 256

__device__ __forceinline__ float cf_silu(float v) { return v / (1.0f + expf(-v)); }

// One block per row. Each thread sums its strided columns in order and the
// block reduces in a fixed tree (residual_norm.cu's order). A null `delta`
// norms the stream itself and writes no sum; `bias` may be null.
extern "C" __global__ void izwi_cf_add_norm(
    const float* __restrict__ stream, const float* __restrict__ delta,
    const float* __restrict__ bias, const float* __restrict__ gain, float* __restrict__ sum,
    __nv_bfloat16* __restrict__ out, int width, float eps) {
  __shared__ float partial[CF_THREADS];
  const long long base = (long long)blockIdx.x * width;
  const float* row = stream + base;
  float acc = 0.0f;
  for (int i = threadIdx.x; i < width; i += CF_THREADS) {
    float s = row[i];
    if (delta != nullptr) {
      float d = delta[base + i];
      if (bias != nullptr) d = __fadd_rn(d, bias[i]);
      s = __fadd_rn(s, d);
      sum[base + i] = s;
    }
    acc += s * s;
  }
  partial[threadIdx.x] = acc;
  __syncthreads();
  for (int stride = CF_THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(partial[0] / (float)width + eps);
  // Each thread rereads the columns it wrote itself.
  const float* normed = delta != nullptr ? sum + base : row;
  for (int i = threadIdx.x; i < width; i += CF_THREADS) {
    out[base + i] = __float2bfloat16(normed[i] * scale * gain[i]);
  }
}

// Grid (ceil(width / 256), rows).
extern "C" __global__ void izwi_cf_bias_swiglu(const float* __restrict__ packed,
                                               const float* __restrict__ bias,
                                               __nv_bfloat16* __restrict__ out, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width) return;
  const long long row = blockIdx.y;
  const float g = __fadd_rn(packed[row * 2 * width + i], bias[i]);
  const float u = __fadd_rn(packed[row * 2 * width + width + i], bias[width + i]);
  out[row * width + i] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

// The taps run in order, every product and sum rounded on its own, the bias
// last (depthwise_conv.cu's order). `rows` are recordings of `frames` rows
// each, and a tap outside its own recording reads zero. `weight` is [width,
// taps]; `mask` holds one value a row, or is null. A block owns 32 columns of
// CF_FRAMES frames: it gates those and the frames around them once, then
// convolves. Grid (ceil(width / 32), ceil(frames / CF_FRAMES), recordings).
#define CF_FRAMES 32
#define CF_COLUMNS 32
#define CF_LANES 8
#define CF_MAX_TAPS 17

extern "C" __global__ void izwi_cf_glu_conv(
    const float* __restrict__ packed, const float* __restrict__ bias,
    const float* __restrict__ mask, const float* __restrict__ weight,
    const float* __restrict__ shift, __nv_bfloat16* __restrict__ out, int frames, int width,
    int taps, int pad) {
  __shared__ float gated[CF_FRAMES + CF_MAX_TAPS - 1][CF_COLUMNS];
  const int column = threadIdx.x % CF_COLUMNS, lane = threadIdx.x / CF_COLUMNS;
  const int i = blockIdx.x * CF_COLUMNS + column;
  const int start = blockIdx.y * CF_FRAMES;
  const long long recording = (long long)blockIdx.z * frames;
  if (i < width) {
    for (int n = lane; n < CF_FRAMES + taps - 1; n += CF_LANES) {
      const int frame = start + n - pad;
      float y = 0.0f;
      if (frame >= 0 && frame < frames) {
        const long long row = (recording + frame) * 2 * width;
        const float a = __fadd_rn(packed[row + i], bias[i]);
        const float g = __fadd_rn(packed[row + width + i], bias[width + i]);
        y = __fmul_rn(a, __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-g))));
        if (mask != nullptr) y = __fmul_rn(y, mask[recording + frame]);
      }
      gated[n][column] = y;
    }
  }
  __syncthreads();
  if (i >= width) return;
  const float* w = weight + (long long)i * taps;
  for (int n = lane; n < CF_FRAMES && start + n < frames; n += CF_LANES) {
    float acc = 0.0f;
    for (int k = 0; k < taps; ++k) {
      const float term = __fmul_rn(gated[n + k][column], w[k]);
      acc = k == 0 ? term : __fadd_rn(acc, term);
    }
    acc = __fadd_rn(acc, shift[i]);
    out[(recording + start + n) * width + i] = __float2bfloat16(cf_silu(acc));
  }
}

// The subsampling stem of a mel batch `[batch, frames, bins]`. Its
// convolutions are 3x3, stride 2, padding 1; a stage's output is channels
// last. Each kernel runs one block of `channels` threads per output (time,
// bin) and evaluates the SiLU inputs it needs where it needs them, so the
// stem's own output (sixty times the input's size) is never written.
//
//   stem     a = mask * (conv(mel) + bias0);  out = BF16(depthwise(silu(a)) + bias1)
//   stage    a = mask * (product + bias0);    out = BF16(depthwise(silu(a)) + bias1)
//   flatten  a = mask * (product + bias0);    out[t, c * bins + f] = BF16(silu(a))
//
// `mask` is one below the recording's length in `lengths` and zero from it.

struct CfPlace {
  int b, t, f;
};

__device__ __forceinline__ CfPlace cf_place(long long block, int times, int bins) {
  CfPlace p;
  p.f = (int)(block % bins);
  const long long bt = block / bins;
  p.t = (int)(bt % times);
  p.b = (int)(bt / times);
  return p;
}

extern "C" __global__ void izwi_cf_stem(
    const float* __restrict__ mel, const unsigned* __restrict__ lengths,
    const float* __restrict__ weight0, const float* __restrict__ bias0,
    const float* __restrict__ weight1, const float* __restrict__ bias1,
    __nv_bfloat16* __restrict__ out, int frames, int bins, int times0, int bins0, int times1,
    int bins1) {
  __shared__ float field[7][7];
  const long long block = blockIdx.x;
  const CfPlace p = cf_place(block, times1, bins1);
  // The mel values under this output: rows 4t - 3 ..= 4t + 3, bins alike.
  for (int n = threadIdx.x; n < 49; n += blockDim.x) {
    const int u = 4 * p.t - 3 + n / 7, v = 4 * p.f - 3 + n % 7;
    field[n / 7][n % 7] = (u >= 0 && u < frames && v >= 0 && v < bins)
                              ? mel[((long long)p.b * frames + u) * bins + v]
                              : 0.0f;
  }
  __syncthreads();
  const int c = threadIdx.x;
  const int length = (int)lengths[p.b];
  const float* w0 = weight0 + 9 * c;
  const float* w1 = weight1 + 9 * c;
  const float b0 = bias0[c];
  float acc = 0.0f;
  for (int i = 0; i < 3; ++i) {
    const int u = 2 * p.t + i - 1;
    for (int j = 0; j < 3; ++j) {
      const int v = 2 * p.f + j - 1;
      float a = 0.0f;
      if (u >= 0 && u < times0 && u < length && v >= 0 && v < bins0) {
        for (int k = 0; k < 9; ++k) a = fmaf(field[2 * i + k / 3][2 * j + k % 3], w0[k], a);
        a = cf_silu(a + b0);
      }
      acc = __fadd_rn(acc, __fmul_rn(a, w1[3 * i + j]));
    }
  }
  out[block * blockDim.x + c] = __float2bfloat16(__fadd_rn(acc, bias1[c]));
}

extern "C" __global__ void izwi_cf_stage(
    const float* __restrict__ product, const unsigned* __restrict__ lengths,
    const float* __restrict__ bias0, const float* __restrict__ weight1,
    const float* __restrict__ bias1, __nv_bfloat16* __restrict__ out, int times0, int bins0,
    int times1, int bins1) {
  const long long block = blockIdx.x;
  const CfPlace p = cf_place(block, times1, bins1);
  const int c = threadIdx.x, channels = blockDim.x;
  const int length = (int)lengths[p.b];
  const float* w1 = weight1 + 9 * c;
  const float b0 = bias0[c];
  float acc = 0.0f;
  for (int i = 0; i < 3; ++i) {
    const int u = 2 * p.t + i - 1;
    for (int j = 0; j < 3; ++j) {
      const int v = 2 * p.f + j - 1;
      float a = 0.0f;
      if (u >= 0 && u < times0 && u < length && v >= 0 && v < bins0) {
        a = cf_silu(product[(((long long)p.b * times0 + u) * bins0 + v) * channels + c] + b0);
      }
      const float term = __fmul_rn(a, w1[3 * i + j]);
      acc = (i == 0 && j == 0) ? term : __fadd_rn(acc, term);
    }
  }
  out[block * channels + c] = __float2bfloat16(__fadd_rn(acc, bias1[c]));
}

extern "C" __global__ void izwi_cf_flatten(const float* __restrict__ product,
                                           const unsigned* __restrict__ lengths,
                                           const float* __restrict__ bias0,
                                           __nv_bfloat16* __restrict__ out, int times,
                                           int bins) {
  const long long block = blockIdx.x;
  const CfPlace p = cf_place(block, times, bins);
  const int c = threadIdx.x, channels = blockDim.x;
  // The mask multiplies, so a padded value keeps its sign on zero.
  const float mask = p.t < (int)lengths[p.b] ? 1.0f : 0.0f;
  const float a = cf_silu(__fmul_rn(__fadd_rn(product[block * channels + c], bias0[c]), mask));
  out[((long long)p.b * times + p.t) * channels * bins + (long long)c * bins + p.f] =
      __float2bfloat16(a);
}
