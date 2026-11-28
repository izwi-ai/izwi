#include <math.h>
#include <stdint.h>

// Sigmoid-routed sparse experts whose weights stay in a packed quantized
// form (`kernels::moe_packed`):
//
//   NVFP4: 4-bit E2M1 codes, two per byte (even element in the low nibble),
//          one FP8 E4M3 scale per 16 values along a row, one F32 factor per
//          expert. value = code * scale * factor.
//   MXFP8: FP8 E4M3 values, one scale byte s per 32 values along a row.
//          value = e4m3 * 2^(s - 127).
//
// Routing is F32 [tokens, 2 * slots]: `slots` expert ids ascending (exact
// small integers), then their weights.
//
// A layer is five launches: the routing (one warp per token), the grouping
// of the routed (token, slot) pairs by expert, the gate/up and down
// projections, and the weighted combine. The projections give each output
// channel of an expert one warp. A row is read in chunks of 32 values (16
// bytes of NVFP4 codes or 32 of MXFP8 values): lane l reads chunks l, l + 32,
// ... with 16-byte loads, folds each chunk's block sums into one partial per
// pair in chunk order, and the warp adds the 32 partials with an xor
// butterfly. The pairs routed to an expert share its weight reads: a block
// of 8 warps (8 channels) stages the activations of up to 8 pairs in shared
// memory, one sweep of 32 chunks at a time, and each warp applies its chunk
// of the row to all of them.
//
// Activations and every sum are F32, and a pair's arithmetic depends only on
// its own activations and expert: the same in a decode step of one row, a
// batch of rows or a prefill span, whichever pairs share its tile.

#define MPK_MAX_EXPERTS 512
#define MPK_MAX_SLOTS 16
// Experts each lane of the routing warp scores.
#define MPK_ROUTE_PER_LANE (MPK_MAX_EXPERTS / 32)
// Output channels (warps) per block of the projection kernels.
#define MPK_WARPS 8
// Routed pairs per shared activation tile.
#define MPK_TILE 8
// Values a lane reads from a row at a time, and chunks per sweep (one a lane).
#define MPK_CHUNK 32
#define MPK_SWEEP 32
// Floats per chunk in shared memory: 32 values and 4 of padding, so the
// lanes' 16-byte reads of their chunks fall in different banks.
#define MPK_PADDED 36
#define MPK_TILE_ROW (MPK_SWEEP * MPK_PADDED)

__device__ __forceinline__ float mpk_e4m3(unsigned b) {
  const unsigned e = (b >> 3) & 15;
  const float m = (float)(b & 7u);
  const float v = e == 0u ? m * 0.001953125f : (1.0f + m * 0.125f) * scalbnf(1.0f, (int)e - 7);
  return (b & 128u) ? -v : v;
}

// The value of a 4-bit E2M1 code. Twice the magnitudes 0, 0.5, 1, 1.5, 2, 3,
// 4, 6 are the bytes of the constant, so the value is exact.
__device__ __forceinline__ float mpk_e2m1(unsigned c) {
  const float magnitude =
      (float)((0x0C08060403020100ull >> (8u * (c & 7u))) & 0xFFu) * 0.5f;
  return (c & 8u) ? -magnitude : magnitude;
}

__device__ __forceinline__ float mpk_softcap(float v, float cap) { return tanhf(v / cap) * cap; }

// The warp's sum, the same in every lane: each step adds a pair of lanes'
// values in either order, and addition commutes.
__device__ __forceinline__ float mpk_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// One warp per token: sigmoid scores; the `slots` experts with the highest
// score + bias (ties to the lower expert); their raw scores normalised to
// sum to one and multiplied by `route_scale`. Ids are written ascending.
// Lane l scores experts l, l + 32, ...; each pick is the warp's arg-max
// over the lanes' own best untaken experts. The arithmetic and the picks are
// those of one thread scanning every expert in order.
// Grid (ceil(tokens / 4)), 128 threads; experts <= 512, slots <= 16.
extern "C" __global__ void izwi_mpk_route(const float* __restrict__ logits,
                                          const float* __restrict__ bias,
                                          float* __restrict__ routing,
                                          int tokens, int experts, int slots, float route_scale) {
  const int lane = (int)(threadIdx.x & 31u);
  const int token = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const bool live = token < tokens;
  const float* row = logits + (int64_t)(live ? token : 0) * experts;
  float score[MPK_ROUTE_PER_LANE], key[MPK_ROUTE_PER_LANE];
#pragma unroll
  for (int j = 0; j < MPK_ROUTE_PER_LANE; ++j) {
    const int e = lane + 32 * j;
    score[j] = 0.0f;
    key[j] = 0.0f;
    if (live && e < experts) {
      score[j] = 1.0f / (1.0f + expf(-row[e]));
      key[j] = score[j] + bias[e];
    }
  }
  unsigned taken = 0;
  int ids[MPK_MAX_SLOTS];
  float picked[MPK_MAX_SLOTS];
  for (int s = 0; s < slots; ++s) {
    float best = 0.0f, best_score = 0.0f;
    int best_id = -1;
#pragma unroll
    for (int j = 0; j < MPK_ROUTE_PER_LANE; ++j) {
      const int e = lane + 32 * j;
      if (e < experts && !((taken >> j) & 1u) && (best_id < 0 || key[j] > best)) {
        best = key[j];
        best_id = e;
        best_score = score[j];
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float other = __shfl_xor_sync(0xffffffffu, best, o);
      const int other_id = __shfl_xor_sync(0xffffffffu, best_id, o);
      const float other_score = __shfl_xor_sync(0xffffffffu, best_score, o);
      if (other_id >= 0 &&
          (best_id < 0 || other > best || (other == best && other_id < best_id))) {
        best = other;
        best_id = other_id;
        best_score = other_score;
      }
    }
    if (best_id >= 0 && (best_id & 31) == lane) taken |= 1u << (best_id >> 5);
    // Insert ascending by expert id.
    int at = s;
    while (at > 0 && ids[at - 1] > best_id) {
      ids[at] = ids[at - 1];
      picked[at] = picked[at - 1];
      --at;
    }
    ids[at] = best_id;
    picked[at] = best_score;
  }
  if (!live || lane != 0) return;
  float total = 0.0f;
  for (int s = 0; s < slots; ++s) total += picked[s];
  total += 1e-20f;
  float* out = routing + (int64_t)token * 2 * slots;
  for (int s = 0; s < slots; ++s) {
    out[s] = (float)ids[s];
    out[slots + s] = picked[s] / total * route_scale;
  }
}

// The routed pairs grouped by expert. `groups` (I32) is
//   offsets[experts + 1] | order[tokens * slots] | active[experts + 1]:
// the pairs p = token * slots + slot routed to expert e are
// order[offsets[e] .. offsets[e + 1]] (in no particular order: a pair's
// arithmetic does not depend on the pairs beside it), active lists the
// experts with a pair ascending, and active[experts] is their count. A pair
// whose id is out of range is left out. One block of any width.
extern "C" __global__ void izwi_mpk_group(const float* __restrict__ routing,
                                          int* __restrict__ groups,
                                          int tokens, int slots, int experts) {
  __shared__ int count[MPK_MAX_EXPERTS];
  __shared__ int cursor[MPK_MAX_EXPERTS];
  const int pairs = tokens * slots;
  int* offsets = groups;
  int* order = groups + experts + 1;
  int* active = order + pairs;
  for (int e = (int)threadIdx.x; e < experts; e += (int)blockDim.x) count[e] = 0;
  __syncthreads();
  for (int p = (int)threadIdx.x; p < pairs; p += (int)blockDim.x) {
    const int id = (int)routing[(int64_t)(p / slots) * 2 * slots + p % slots];
    if (id >= 0 && id < experts) atomicAdd(&count[id], 1);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int run = 0, n = 0;
    for (int e = 0; e < experts; ++e) {
      offsets[e] = run;
      cursor[e] = run;
      if (count[e] > 0) active[n++] = e;
      run += count[e];
    }
    offsets[experts] = run;
    active[experts] = n;
  }
  __syncthreads();
  for (int p = (int)threadIdx.x; p < pairs; p += (int)blockDim.x) {
    const int id = (int)routing[(int64_t)(p / slots) * 2 * slots + p % slots];
    if (id >= 0 && id < experts) order[atomicAdd(&cursor[id], 1)] = p;
  }
}

// Stages sweep `sweep` (chunks sweep * 32 ..) of the activation rows of the
// `tile` pairs order[first ..] in shared memory: pair p's chunk c at
// tile[p * MPK_TILE_ROW + c * MPK_PADDED]. A pair's row is the token's
// (`by_token`, the input of the gate/up projection) or its own (the
// activations of the down projection).
__device__ __forceinline__ void mpk_stage(float* tile, const float* __restrict__ src,
                                          const int* __restrict__ order, int first, int pairs,
                                          int sweep, int chunks, int cols, int slots, bool by_token) {
  const int quads = MPK_SWEEP * (MPK_CHUNK / 4);
  for (int f = (int)threadIdx.x; f < pairs * quads; f += (int)blockDim.x) {
    const int p = f / quads, q = f % quads;
    const int c = q / (MPK_CHUNK / 4), w = (q % (MPK_CHUNK / 4)) * 4;
    if (sweep * MPK_SWEEP + c >= chunks) continue;
    const int pair = order[first + p];
    const int64_t row = by_token ? pair / slots : pair;
    const float4 v = *reinterpret_cast<const float4*>(
        src + row * cols + (int64_t)(sweep * MPK_SWEEP + c) * MPK_CHUNK + w);
    *reinterpret_cast<float4*>(tile + p * MPK_TILE_ROW + c * MPK_PADDED + w) = v;
  }
}

// A lane's staged chunk of pair p.
__device__ __forceinline__ void mpk_chunk_of(const float* tile, int p, int lane, float* x) {
  const float4* x4 = reinterpret_cast<const float4*>(tile + p * MPK_TILE_ROW + lane * MPK_PADDED);
#pragma unroll
  for (int k = 0; k < MPK_CHUNK / 4; ++k) {
    const float4 v = x4[k];
    x[4 * k] = v.x;
    x[4 * k + 1] = v.y;
    x[4 * k + 2] = v.z;
    x[4 * k + 3] = v.w;
  }
}

// Chunk c of NVFP4 row `row` (16 code bytes, two block scales) applied to
// the staged pairs: per 16-value block the code sum in element order, then
// acc = fma(block sum, block scale, acc).
__device__ __forceinline__ void mpk_nvfp4_chunk(const unsigned char* __restrict__ codes,
                                                const unsigned char* __restrict__ scales,
                                                int64_t row, int cols, int c, const float* tile,
                                                int lane, int pairs, float* acc) {
  const uint4 q = *reinterpret_cast<const uint4*>(codes + row * (cols / 2) + (int64_t)c * 16);
  const unsigned char* s = scales + row * (cols / 16) + 2 * c;
  const float s0 = mpk_e4m3(s[0]), s1 = mpk_e4m3(s[1]);
  const unsigned words[4] = {q.x, q.y, q.z, q.w};
  float w[MPK_CHUNK];
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const unsigned byte = (words[k >> 2] >> (8 * (k & 3))) & 0xFFu;
    w[2 * k] = mpk_e2m1(byte & 15u);
    w[2 * k + 1] = mpk_e2m1(byte >> 4);
  }
#pragma unroll
  for (int p = 0; p < MPK_TILE; ++p) {
    if (p < pairs) {
      float x[MPK_CHUNK];
      mpk_chunk_of(tile, p, lane, x);
      float d = 0.0f;
#pragma unroll
      for (int k = 0; k < 16; ++k) d = fmaf(w[k], x[k], d);
      const float a = fmaf(d, s0, acc[p]);
      d = 0.0f;
#pragma unroll
      for (int k = 16; k < 32; ++k) d = fmaf(w[k], x[k], d);
      acc[p] = fmaf(d, s1, a);
    }
  }
}

// Chunk c of MXFP8 row `row` (32 value bytes, one block scale): the block
// sum in element order, then acc = fma(block sum, 2^(s - 127), acc).
__device__ __forceinline__ void mpk_mxfp8_chunk(const unsigned char* __restrict__ codes,
                                                const unsigned char* __restrict__ scales,
                                                int64_t row, int cols, int c, const float* tile,
                                                int lane, int pairs, float* acc) {
  const unsigned char* base = codes + row * cols + (int64_t)c * 32;
  const uint4 q0 = *reinterpret_cast<const uint4*>(base);
  const uint4 q1 = *reinterpret_cast<const uint4*>(base + 16);
  const float scale = scalbnf(1.0f, (int)scales[row * (cols / 32) + c] - 127);
  const unsigned words[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float w[MPK_CHUNK];
#pragma unroll
  for (int k = 0; k < 32; ++k) w[k] = mpk_e4m3((words[k >> 2] >> (8 * (k & 3))) & 0xFFu);
#pragma unroll
  for (int p = 0; p < MPK_TILE; ++p) {
    if (p < pairs) {
      float x[MPK_CHUNK];
      mpk_chunk_of(tile, p, lane, x);
      float d = 0.0f;
#pragma unroll
      for (int k = 0; k < 32; ++k) d = fmaf(w[k], x[k], d);
      acc[p] = fmaf(d, scale, acc[p]);
    }
  }
}

// act[pair, i] = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)
// with gate = row 2i . x and up = row 2i + 1 . x of the pair's expert (stored
// rows interleave gate and up), each times the expert's factor.
// Grid (min(pairs, experts), ceil(inter / 8)), 256 threads; block b serves
// the b-th active expert.
#define MPK_UP(NAME, CHUNK)                                                                       \
  extern "C" __global__ void NAME(const float* __restrict__ x, const int* __restrict__ groups,    \
                                  const unsigned char* __restrict__ codes,                       \
                                  const unsigned char* __restrict__ scales,                      \
                                  const float* __restrict__ factors, float* __restrict__ act,    \
                                  int tokens, int slots, int hidden, int inter, int experts,     \
                                  float gate_cap, float up_cap) {                                \
    __shared__ float tile[MPK_TILE * MPK_TILE_ROW];                                              \
    const int* offsets = groups;                                                                 \
    const int* order = groups + experts + 1;                                                     \
    const int* active = order + tokens * slots;                                                  \
    if ((int)blockIdx.x >= active[experts]) return;                                              \
    const int expert = active[blockIdx.x];                                                       \
    const int lane = (int)(threadIdx.x & 31u);                                                   \
    const int i = (int)blockIdx.y * MPK_WARPS + (int)(threadIdx.x >> 5);                          \
    const bool live = i < inter;                                                                 \
    const int chunks = hidden / MPK_CHUNK;                                                       \
    const int64_t gate_row = (int64_t)expert * 2 * inter + 2 * (live ? i : 0);                   \
    const float factor = factors[expert];                                                        \
    const int first = offsets[expert], count = offsets[expert + 1] - first;                      \
    for (int base = 0; base < count; base += MPK_TILE) {                                         \
      const int pairs = min(MPK_TILE, count - base);                                             \
      float gate[MPK_TILE], up[MPK_TILE];                                                        \
      _Pragma("unroll") for (int p = 0; p < MPK_TILE; ++p) gate[p] = up[p] = 0.0f;               \
      for (int sweep = 0; sweep * MPK_SWEEP < chunks; ++sweep) {                                 \
        __syncthreads();                                                                         \
        mpk_stage(tile, x, order, first + base, pairs, sweep, chunks, hidden, slots, true);      \
        __syncthreads();                                                                         \
        const int c = sweep * MPK_SWEEP + lane;                                                  \
        if (live && c < chunks) {                                                                \
          CHUNK(codes, scales, gate_row, hidden, c, tile, lane, pairs, gate);                    \
          CHUNK(codes, scales, gate_row + 1, hidden, c, tile, lane, pairs, up);                  \
        }                                                                                        \
      }                                                                                          \
      _Pragma("unroll") for (int p = 0; p < MPK_TILE; ++p) {                                     \
        if (p < pairs) {                                                                         \
          const float g = mpk_warp_sum(gate[p]) * factor;                                        \
          const float u = mpk_warp_sum(up[p]) * factor;                                          \
          if (live && lane == 0) {                                                               \
            act[(int64_t)order[first + base + p] * inter + i] =                                  \
                mpk_softcap(g, gate_cap) * (1.0f / (1.0f + expf(-g))) * mpk_softcap(u, up_cap);  \
          }                                                                                      \
        }                                                                                        \
      }                                                                                          \
    }                                                                                            \
  }

MPK_UP(izwi_mpk_up_nvfp4, mpk_nvfp4_chunk)
MPK_UP(izwi_mpk_up_mxfp8, mpk_mxfp8_chunk)

// partial[pair, h] = (down row h of the pair's expert . act[pair]) * factor.
// Grid (min(pairs, experts), ceil(hidden / 8)), 256 threads.
#define MPK_DOWN(NAME, CHUNK)                                                                     \
  extern "C" __global__ void NAME(const float* __restrict__ act, const int* __restrict__ groups,  \
                                  const unsigned char* __restrict__ codes,                       \
                                  const unsigned char* __restrict__ scales,                      \
                                  const float* __restrict__ factors,                             \
                                  float* __restrict__ partial, int tokens, int slots, int hidden, \
                                  int inter, int experts) {                                      \
    __shared__ float tile[MPK_TILE * MPK_TILE_ROW];                                              \
    const int* offsets = groups;                                                                 \
    const int* order = groups + experts + 1;                                                     \
    const int* active = order + tokens * slots;                                                  \
    if ((int)blockIdx.x >= active[experts]) return;                                              \
    const int expert = active[blockIdx.x];                                                       \
    const int lane = (int)(threadIdx.x & 31u);                                                   \
    const int h = (int)blockIdx.y * MPK_WARPS + (int)(threadIdx.x >> 5);                          \
    const bool live = h < hidden;                                                                \
    const int chunks = inter / MPK_CHUNK;                                                        \
    const int64_t row = (int64_t)expert * hidden + (live ? h : 0);                               \
    const float factor = factors[expert];                                                        \
    const int first = offsets[expert], count = offsets[expert + 1] - first;                      \
    for (int base = 0; base < count; base += MPK_TILE) {                                         \
      const int pairs = min(MPK_TILE, count - base);                                             \
      float acc[MPK_TILE];                                                                       \
      _Pragma("unroll") for (int p = 0; p < MPK_TILE; ++p) acc[p] = 0.0f;                        \
      for (int sweep = 0; sweep * MPK_SWEEP < chunks; ++sweep) {                                 \
        __syncthreads();                                                                         \
        mpk_stage(tile, act, order, first + base, pairs, sweep, chunks, inter, slots, false);    \
        __syncthreads();                                                                         \
        const int c = sweep * MPK_SWEEP + lane;                                                  \
        if (live && c < chunks) CHUNK(codes, scales, row, inter, c, tile, lane, pairs, acc);     \
      }                                                                                          \
      _Pragma("unroll") for (int p = 0; p < MPK_TILE; ++p) {                                     \
        if (p < pairs) {                                                                         \
          const float total = mpk_warp_sum(acc[p]) * factor;                                     \
          if (live && lane == 0) partial[(int64_t)order[first + base + p] * hidden + h] = total; \
        }                                                                                        \
      }                                                                                          \
    }                                                                                            \
  }

MPK_DOWN(izwi_mpk_down_nvfp4, mpk_nvfp4_chunk)
MPK_DOWN(izwi_mpk_down_mxfp8, mpk_mxfp8_chunk)

// y[token, h] = sum over slots, in slot order, of weight * partial, over
// the slots whose expert id is in range.
// Grid (tokens, ceil(hidden / 128)), 128 threads.
extern "C" __global__ void izwi_mpk_combine(const float* __restrict__ partial,
                                            const float* __restrict__ routing,
                                            float* __restrict__ y, int slots, int hidden,
                                            int experts) {
  const int h = blockIdx.y * blockDim.x + threadIdx.x;
  if (h >= hidden) return;
  const int token = blockIdx.x;
  const float* route = routing + (int64_t)token * 2 * slots;
  float acc = 0.0f;
  for (int s = 0; s < slots; ++s) {
    const int id = (int)route[s];
    if (id >= 0 && id < experts) {
      acc = fmaf(route[slots + s], partial[((int64_t)token * slots + s) * hidden + h], acc);
    }
  }
  y[(int64_t)token * hidden + h] = acc;
}
