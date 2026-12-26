#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Residual add fused with LayerNorm (`kernels::cuda::add_layer_norm`), one
// block per row, all operands in one dtype T:
//
//   sum = T(stream + T(delta + shift));  out = T((sum - mean) * inv_std * gain + bias)
//
// `shift` (the bias the delta's projection still owes) may be null. The norm
// sums its columns as Candle's `layernorm` kernel does (reduce.cu: strided
// threads, a butterfly over each warp, then one over the warps, in F32), so
// the values are those of the separate launches bit for bit.

__device__ __forceinline__ float al_load(const float* p, long long i) { return p[i]; }
__device__ __forceinline__ float al_load(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ float al_load(const __nv_bfloat16* p, long long i) {
  return __bfloat162float(p[i]);
}
__device__ __forceinline__ float al_store(float* p, long long i, float v) {
  p[i] = v;
  return v;
}
__device__ __forceinline__ float al_store(__half* p, long long i, float v) {
  p[i] = __float2half(v);
  return __half2float(p[i]);
}
__device__ __forceinline__ float al_store(__nv_bfloat16* p, long long i, float v) {
  p[i] = __float2bfloat16(v);
  return __bfloat162float(p[i]);
}
__device__ __forceinline__ float al_round(float v, const float*) { return v; }
__device__ __forceinline__ float al_round(float v, const __half*) {
  return __half2float(__float2half(v));
}
__device__ __forceinline__ float al_round(float v, const __nv_bfloat16*) {
  return __bfloat162float(__float2bfloat16(v));
}

__device__ __forceinline__ float2 al_warp_sum(float2 a) {
  for (int mask = 16; mask > 0; mask >>= 1) {
    a.x += __shfl_xor_sync(0xffffffff, a.x, mask, 32);
    a.y += __shfl_xor_sync(0xffffffff, a.y, mask, 32);
  }
  return a;
}

// Candle sums a row in `LANES` strided lanes, one a thread: 1,024 for the
// wide rows. Here a thread takes `LANES / blockDim.x` of them, each lane
// added up on its own, so the order and the sums stay Candle's while a block
// has a quarter of the threads (a wide row is 1.25 columns a lane).
template <class T, int LANES, int THREADS>
__device__ void al_row(const T* __restrict__ stream, const T* __restrict__ delta,
                       const T* __restrict__ shift, const T* __restrict__ gain,
                       const T* __restrict__ bias, T* __restrict__ sum, T* __restrict__ out,
                       int width, float eps) {
  constexpr int SHARE = LANES / THREADS;
  __shared__ float2 partial[32];
  const long long base = (long long)blockIdx.x * width;
  float2 acc[SHARE];
  for (int n = 0; n < SHARE; ++n) {
    acc[n] = make_float2(0.0f, 0.0f);
    for (int i = n * THREADS + threadIdx.x; i < width; i += LANES) {
      float d = al_load(delta, base + i);
      if (shift != nullptr) d = al_round(d + al_load(shift, i), delta);
      const float s = al_store(sum, base + i, al_load(stream, base + i) + d);
      acc[n].x += s;
      acc[n].y += s * s;
    }
    acc[n] = al_warp_sum(acc[n]);
  }
  float2 total = acc[0];
  if (LANES > 32) {
    if (threadIdx.x % 32 == 0) {
      for (int n = 0; n < SHARE; ++n) partial[(n * THREADS + threadIdx.x) / 32] = acc[n];
    }
    __syncthreads();
    total = al_warp_sum(partial[threadIdx.x % 32]);
  }
  const float mean = total.x / width;
  const float var = total.y / width - mean * mean;
  const float inv_std = rsqrtf(var + eps);
  // Each thread rereads the columns it wrote itself.
  for (int i = threadIdx.x; i < width; i += THREADS) {
    const float a = al_load(gain, i), b = al_load(bias, i);
    const float s = (al_load(sum, base + i) - mean) * inv_std;
    al_store(out, base + i, s * a + b);
  }
}

#define AL_EXPORT(NAME, T)                                                                   \
  extern "C" __global__ void izwi_add_layer_norm_##NAME(                                     \
      const T* stream, const T* delta, const T* shift, const T* gain, const T* bias, T* sum, \
      T* out, int width, float eps) {                                                        \
    if (width < 1024) {                                                                      \
      al_row<T, 32, 32>(stream, delta, shift, gain, bias, sum, out, width, eps);             \
    } else {                                                                                 \
      al_row<T, 1024, 256>(stream, delta, shift, gain, bias, sum, out, width, eps);          \
    }                                                                                        \
  }
AL_EXPORT(f32, float)
AL_EXPORT(f16, __half)
AL_EXPORT(bf16, __nv_bfloat16)
