// Sigmoid gates as one launch each.
//
// izwi_sgate_<a>_<t>:  y[i] = t(float(a[i]) * sigmoid(float(g[i]))), `g` and `y`
//                      in the 16-bit type t, `a` in t or F32.
// izwi_sgate_add_<t>:  y[r, h] = float(routed[r, h]) + shared[r, h] * sigmoid(gate[r]),
//                      `routed` in t, the rest F32.
//
// The arithmetic is the tensor operators' (a cast, 1 / (1 + expf(-g)), one
// product, one sum, a rounding cast), each step rounded on its own, so the
// values are theirs bit for bit.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ float izwi_sgate_float(float value) { return value; }
__device__ __forceinline__ float izwi_sgate_float(__half value) { return __half2float(value); }
__device__ __forceinline__ float izwi_sgate_float(__nv_bfloat16 value) {
  return __bfloat162float(value);
}
__device__ __forceinline__ void izwi_sgate_store(__half* out, float value) {
  *out = __float2half_rn(value);
}
__device__ __forceinline__ void izwi_sgate_store(__nv_bfloat16* out, float value) {
  *out = __float2bfloat16_rn(value);
}
__device__ __forceinline__ float izwi_sgate_sigmoid(float v) {
  return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-v)));
}

#define IZWI_DEFINE_SGATE(A, T, NAME)                                                     \
  extern "C" __global__ void NAME(const A* a, const T* g, T* y, long long n) {            \
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;    \
    if (i < n) {                                                                          \
      izwi_sgate_store(y + i, __fmul_rn(izwi_sgate_float(a[i]),                           \
                                        izwi_sgate_sigmoid(izwi_sgate_float(g[i]))));     \
    }                                                                                     \
  }

IZWI_DEFINE_SGATE(float, __nv_bfloat16, izwi_sgate_f32_bf16)
IZWI_DEFINE_SGATE(__nv_bfloat16, __nv_bfloat16, izwi_sgate_bf16_bf16)
IZWI_DEFINE_SGATE(float, __half, izwi_sgate_f32_f16)
IZWI_DEFINE_SGATE(__half, __half, izwi_sgate_f16_f16)

#define IZWI_DEFINE_SGATE_ADD(T, NAME)                                                    \
  extern "C" __global__ void NAME(const T* routed, const float* shared, const float* gate, \
                                  float* y, long long n, int hidden) {                    \
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;    \
    if (i < n) {                                                                          \
      const float s = izwi_sgate_sigmoid(gate[i / hidden]);                               \
      y[i] = __fadd_rn(izwi_sgate_float(routed[i]), __fmul_rn(shared[i], s));             \
    }                                                                                     \
  }

IZWI_DEFINE_SGATE_ADD(__nv_bfloat16, izwi_sgate_add_bf16)
IZWI_DEFINE_SGATE_ADD(__half, izwi_sgate_add_f16)
