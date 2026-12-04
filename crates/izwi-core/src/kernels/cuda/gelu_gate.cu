#include <cuda_bf16.h>
#include <cuda_fp16.h>

// The tanh-GELU gate over a packed [gate | up] projection
// (`kernels::gelu_gate`): out[r, i] = O(gelu_tanh(float(gate)) * float(up)),
// gelu_tanh(v) = 0.5 v (1 + tanh(sqrt(2 / pi) (v + 0.044715 v^3))), in F32.
// Grid (ceil(width / 256), rows).

__device__ __forceinline__ float gg_load(const float* p, long long i) { return p[i]; }
__device__ __forceinline__ float gg_load(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ float gg_load(const __nv_bfloat16* p, long long i) {
  return __bfloat162float(p[i]);
}
__device__ __forceinline__ void gg_store(float* p, long long i, float v) { p[i] = v; }
__device__ __forceinline__ void gg_store(__half* p, long long i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void gg_store(__nv_bfloat16* p, long long i, float v) {
  p[i] = __float2bfloat16(v);
}

template <class I, class O>
__device__ void gg_row(const I* __restrict__ packed, O* __restrict__ out, int width) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width) return;
  const long long row = blockIdx.y;
  const float g = gg_load(packed, row * 2 * width + i);
  const float u = gg_load(packed, row * 2 * width + width + i);
  const float t = tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g));
  gg_store(out, row * width + i, 0.5f * g * (1.0f + t) * u);
}

#define GG_EXPORT(NAME, I, O)                                                      \
  extern "C" __global__ void izwi_gelu_gate_##NAME(const I* packed, O* out, int width) { \
    gg_row<I, O>(packed, out, width);                                              \
  }

GG_EXPORT(f32_f32, float, float)
GG_EXPORT(f16_f16, __half, __half)
GG_EXPORT(bf16_bf16, __nv_bfloat16, __nv_bfloat16)
GG_EXPORT(f32_f16, float, __half)
GG_EXPORT(f32_bf16, float, __nv_bfloat16)
