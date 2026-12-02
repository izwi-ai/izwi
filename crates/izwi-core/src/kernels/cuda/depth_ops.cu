#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Kernels for a small per-frame depth decoder (`kernels::depth_ops`).

__device__ __forceinline__ float dp_load(const float* p, long long i) { return p[i]; }
__device__ __forceinline__ float dp_load(const __half* p, long long i) { return __half2float(p[i]); }
__device__ __forceinline__ float dp_load(const __nv_bfloat16* p, long long i) {
  return __bfloat162float(p[i]);
}
__device__ __forceinline__ void dp_store(float* p, long long i, float v) { p[i] = v; }
__device__ __forceinline__ void dp_store(__half* p, long long i, float v) { p[i] = __float2half(v); }
__device__ __forceinline__ void dp_store(__nv_bfloat16* p, long long i, float v) {
  p[i] = __float2bfloat16(v);
}

// packed [B, T, 3, H, d] -> q, k, v [B, H, T, d]; one thread per output
// element.
template <class T>
__device__ void dp_split(const T* __restrict__ packed, T* __restrict__ q, T* __restrict__ k,
                         T* __restrict__ v, int tokens, int heads, int d, long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int j = (int)(i % d);
  const int t = (int)((i / d) % tokens);
  const int h = (int)((i / ((long long)d * tokens)) % heads);
  const long long b = i / ((long long)d * tokens * heads);
  const long long hd = (long long)heads * d;
  const long long src = (b * tokens + t) * 3 * hd + (long long)h * d + j;
  q[i] = packed[src];
  k[i] = packed[src + hd];
  v[i] = packed[src + 2 * hd];
}

// Causal attention over [B * H, T, d], T <= 64, d <= 64: one block of 64
// per (query, batch * head). Thread u scores key u; thread j then writes
// output dim j. The arithmetic is F32 in a fixed order.
template <class T>
__device__ void dp_causal(const T* __restrict__ q, const T* __restrict__ k,
                          const T* __restrict__ v, T* __restrict__ out, int tokens, int d,
                          float scale) {
  __shared__ float scores[64];
  const int tid = threadIdx.x;
  const int query = blockIdx.x;
  const long long base = (long long)blockIdx.y * tokens * d;
  if (tid <= query) {
    float acc = 0.0f;
    for (int i = 0; i < d; i++) {
      acc = fmaf(dp_load(q, base + (long long)query * d + i),
                 dp_load(k, base + (long long)tid * d + i), acc);
    }
    scores[tid] = acc * scale;
  }
  __syncthreads();
  if (tid >= d) return;
  float top = scores[0];
  for (int u = 1; u <= query; u++) top = fmaxf(top, scores[u]);
  float total = 0.0f, acc = 0.0f;
  for (int u = 0; u <= query; u++) {
    const float w = expf(scores[u] - top);
    total += w;
    acc = fmaf(w, dp_load(v, base + (long long)u * d + tid), acc);
  }
  dp_store(out, base + (long long)query * d + tid, acc / total);
}

#define DP_EXPORT(NAME, T)                                                              \
  extern "C" __global__ void izwi_depth_split_##NAME(const T* packed, T* q, T* k, T* v, \
                                                     int tokens, int heads, int d,      \
                                                     long long total) {                 \
    dp_split<T>(packed, q, k, v, tokens, heads, d, total);                              \
  }                                                                                     \
  extern "C" __global__ void izwi_depth_causal_##NAME(const T* q, const T* k, const T* v, \
                                                      T* out, int tokens, int d,        \
                                                      float scale) {                    \
    dp_causal<T>(q, k, v, out, tokens, d, scale);                                       \
  }

DP_EXPORT(f32, float)
DP_EXPORT(f16, __half)
DP_EXPORT(bf16, __nv_bfloat16)

__device__ __forceinline__ unsigned int dp_order_key(float x) {
  const unsigned int bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// One block of 1024 per row of n <= 2048 logits: the k-th largest scaled
// logit bit by bit over an order-preserving integer key (32 counting
// passes), then Gumbel-max over the elements at or above it. Ties in the
// final score go to the lower index.
extern "C" __global__ void izwi_depth_topk_gumbel(const float* __restrict__ logits,
                                                  const float* __restrict__ gumbel,
                                                  unsigned int* __restrict__ out, int n,
                                                  int top_k, float inv_t) {
  __shared__ float best[1024];
  __shared__ unsigned int best_index[1024];
  __shared__ int counter;
  __shared__ unsigned int threshold;
  const int tid = threadIdx.x;
  const long long base = (long long)blockIdx.x * n;
  const int second = tid + 1024;
  const float x0 = tid < n ? logits[base + tid] * inv_t : 0.0f;
  const float x1 = second < n ? logits[base + second] * inv_t : 0.0f;
  const unsigned int key0 = dp_order_key(x0), key1 = dp_order_key(x1);
  if (tid == 0) {
    threshold = 0u;
    counter = 0;
  }
  __syncthreads();
  for (unsigned int bit = 0x80000000u; bit != 0u; bit >>= 1) {
    const unsigned int candidate = threshold | bit;
    const int mine = ((tid < n && key0 >= candidate) ? 1 : 0) +
                     ((second < n && key1 >= candidate) ? 1 : 0);
    if (mine != 0) atomicAdd(&counter, mine);
    __syncthreads();
    if (tid == 0) {
      if (counter >= top_k) threshold = candidate;
      counter = 0;
    }
    __syncthreads();
  }
  const unsigned int kth = threshold;
  float mine = -INFINITY;
  unsigned int mine_index = 0xffffffffu;
  if (tid < n && key0 >= kth) {
    mine = x0 + gumbel[base + tid];
    mine_index = (unsigned int)tid;
  }
  if (second < n && key1 >= kth) {
    const float score = x1 + gumbel[base + second];
    if (mine_index == 0xffffffffu || score > mine) {
      mine = score;
      mine_index = (unsigned int)second;
    }
  }
  best[tid] = mine;
  best_index[tid] = mine_index;
  __syncthreads();
  for (int stride = 512; stride > 0; stride >>= 1) {
    if (tid < stride) {
      const float other = best[tid + stride];
      const unsigned int other_index = best_index[tid + stride];
      const unsigned int own_index = best_index[tid];
      const bool take = other_index != 0xffffffffu &&
                        (own_index == 0xffffffffu || other > best[tid] ||
                         (other == best[tid] && other_index < own_index));
      if (take) {
        best[tid] = other;
        best_index[tid] = other_index;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out[blockIdx.x] = best_index[0] == 0xffffffffu ? 0u : best_index[0];
}
