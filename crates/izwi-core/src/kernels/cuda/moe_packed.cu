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
// bytes of NVFP4 codes or 32 of MXFP8 values): lane l holds chunks l, l + 32,
// ... in registers, loaded with 16-byte loads before anything else, folds
// each chunk's block sums into one partial per pair in chunk order, and the
// warp adds the 32 partials with an xor butterfly. The pairs routed to an
// expert share its weight reads: a block of 8 warps (8 channels) stages the
// whole activation rows of a tile of pairs in shared memory at once, and
// each warp applies its held chunks to every pair of every tile, so a weight
// row is read once per block however many pairs the expert has.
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
// Most routed pairs per shared activation tile (the launcher sizes the tile
// to the shared memory a row takes).
#define MPK_TILE 8
// Values a lane reads from a row at a time, and most chunks a lane holds:
// rows of up to 32 * 32 * 4 = 4096 values.
#define MPK_CHUNK 32
#define MPK_LANE_CHUNKS 4
// Floats per chunk in shared memory: 32 values and 4 of padding, so the
// lanes' 16-byte reads of their chunks fall in different banks.
#define MPK_PADDED 36

// The routing histogram of the grouping kernel, and the dynamic shared
// memory of the projections: `tile` whole activation rows, chunk c of pair p
// at p * chunks * MPK_PADDED + c * MPK_PADDED.
__shared__ int mpk_count[MPK_MAX_EXPERTS];
__shared__ int mpk_cursor[MPK_MAX_EXPERTS];
extern __shared__ float mpk_tile[];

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
  int* count = mpk_count;
  int* cursor = mpk_cursor;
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

// Stages the whole activation rows of the `pairs` pairs order[first ..] in
// shared memory. A pair's row is the token's (`by_token`, the input of the
// gate/up projection) or its own (the activations of the down projection).
__device__ __forceinline__ void mpk_stage(const float* __restrict__ src,
                                          const int* __restrict__ order, int first, int pairs,
                                          int chunks, int cols, int slots, bool by_token) {
  const int quads = chunks * (MPK_CHUNK / 4);
  for (int f = (int)threadIdx.x; f < pairs * quads; f += (int)blockDim.x) {
    const int p = f / quads, q = f % quads;
    const int c = q / (MPK_CHUNK / 4), w = (q % (MPK_CHUNK / 4)) * 4;
    const int pair = order[first + p];
    const int64_t row = by_token ? pair / slots : pair;
    const float4 v = *reinterpret_cast<const float4*>(src + row * cols + (int64_t)c * MPK_CHUNK + w);
    *reinterpret_cast<float4*>(mpk_tile + (p * chunks + c) * MPK_PADDED + w) = v;
  }
}

// One lane's chunk of an NVFP4 row: 16 code bytes and its two block scales.
struct MpkNvfp4 {
  uint4 q;
  float s0, s1;
};

// One lane's chunk of an MXFP8 row: 32 value bytes and its block scale.
struct MpkMxfp8 {
  uint4 q0, q1;
  float s;
};

__device__ __forceinline__ void mpk_load(MpkNvfp4& w, const unsigned char* __restrict__ codes,
                                         const unsigned char* __restrict__ scales, int64_t row,
                                         int cols, int c) {
  w.q = *reinterpret_cast<const uint4*>(codes + row * (cols / 2) + (int64_t)c * 16);
  const unsigned char* s = scales + row * (cols / 16) + 2 * c;
  w.s0 = mpk_e4m3(s[0]);
  w.s1 = mpk_e4m3(s[1]);
}

__device__ __forceinline__ void mpk_load(MpkMxfp8& w, const unsigned char* __restrict__ codes,
                                         const unsigned char* __restrict__ scales, int64_t row,
                                         int cols, int c) {
  const unsigned char* base = codes + row * cols + (int64_t)c * 32;
  w.q0 = *reinterpret_cast<const uint4*>(base);
  w.q1 = *reinterpret_cast<const uint4*>(base + 16);
  w.s = scalbnf(1.0f, (int)scales[row * (cols / 32) + c] - 127);
}

__device__ __forceinline__ unsigned mpk_byte(unsigned word, int k) { return (word >> (8 * (k & 3))) & 0xFFu; }

// A held chunk decoded: its 32 weights and block scales (two blocks of 16
// for NVFP4, one of 32 for MXFP8).
struct MpkDecoded {
  float w[MPK_CHUNK];
  float s0, s1;
};

__device__ __forceinline__ void mpk_decode(const MpkNvfp4& c, MpkDecoded& d) {
  const unsigned words[4] = {c.q.x, c.q.y, c.q.z, c.q.w};
#pragma unroll
  for (int k = 0; k < 16; ++k) {
    const unsigned byte = mpk_byte(words[k >> 2], k);
    d.w[2 * k] = mpk_e2m1(byte & 15u);
    d.w[2 * k + 1] = mpk_e2m1(byte >> 4);
  }
  d.s0 = c.s0;
  d.s1 = c.s1;
}

__device__ __forceinline__ void mpk_decode(const MpkMxfp8& c, MpkDecoded& d) {
  const unsigned words[8] = {c.q0.x, c.q0.y, c.q0.z, c.q0.w, c.q1.x, c.q1.y, c.q1.z, c.q1.w};
#pragma unroll
  for (int k = 0; k < 32; ++k) d.w[k] = mpk_e4m3(mpk_byte(words[k >> 2], k));
  d.s0 = c.s;
  d.s1 = 0.0f;
}

// acc = fma(block sum, block scale, acc) over the chunk's blocks in order,
// each block summed in element order; x is the pair's staged chunk.
__device__ __forceinline__ float mpk_apply(const MpkDecoded& d, int blocks, const float* x, float acc) {
  const float4* x4 = reinterpret_cast<const float4*>(x);
  if (blocks == 2) {
#pragma unroll
    for (int block = 0; block < 2; ++block) {
      float sum = 0.0f;
#pragma unroll
      for (int f = 0; f < 4; ++f) {
        const float4 v = x4[block * 4 + f];
        const float* w = d.w + block * 16 + 4 * f;
        sum = fmaf(w[0], v.x, sum);
        sum = fmaf(w[1], v.y, sum);
        sum = fmaf(w[2], v.z, sum);
        sum = fmaf(w[3], v.w, sum);
      }
      acc = fmaf(sum, block == 0 ? d.s0 : d.s1, acc);
    }
    return acc;
  }
  float sum = 0.0f;
#pragma unroll
  for (int f = 0; f < 8; ++f) {
    const float4 v = x4[f];
    const float* w = d.w + 4 * f;
    sum = fmaf(w[0], v.x, sum);
    sum = fmaf(w[1], v.y, sum);
    sum = fmaf(w[2], v.z, sum);
    sum = fmaf(w[3], v.w, sum);
  }
  return fmaf(sum, d.s0, acc);
}

__device__ __forceinline__ int mpk_blocks(const MpkNvfp4&) { return 2; }
__device__ __forceinline__ int mpk_blocks(const MpkMxfp8&) { return 1; }

// act[pair, i] = softcap(gate, gate_cap) * sigmoid(gate) * softcap(up, up_cap)
// with gate = row 2i . x and up = row 2i + 1 . x of the pair's expert (stored
// rows interleave gate and up), each times the expert's factor. Each lane
// decodes its held chunks one at a time and applies each to every pair of
// the tile; a pair's partial still takes the chunks in order.
// Grid (min(pairs, experts), ceil(inter / 8)), 256 threads, `tile` *
// hidden / 32 * MPK_PADDED floats of dynamic shared memory; block b serves
// the b-th active expert. hidden <= 4096.
template <class Chunk>
__device__ __forceinline__ void mpk_up(const float* __restrict__ x, const int* __restrict__ groups,
                                       const unsigned char* __restrict__ codes,
                                       const unsigned char* __restrict__ scales,
                                       const float* __restrict__ factors, float* __restrict__ act,
                                       int tokens, int slots, int hidden, int inter, int experts,
                                       int tile, float gate_cap, float up_cap) {
  const int* offsets = groups;
  const int* order = groups + experts + 1;
  const int* active = order + tokens * slots;
  if ((int)blockIdx.x >= active[experts]) return;
  const int expert = active[blockIdx.x];
  const int lane = (int)(threadIdx.x & 31u);
  const int i = (int)blockIdx.y * MPK_WARPS + (int)(threadIdx.x >> 5);
  const bool live = i < inter;
  const int chunks = hidden / MPK_CHUNK;
  const int64_t gate_row = (int64_t)expert * 2 * inter + 2 * (live ? i : 0);
  Chunk gate_w[MPK_LANE_CHUNKS], up_w[MPK_LANE_CHUNKS];
#pragma unroll
  for (int k = 0; k < MPK_LANE_CHUNKS; ++k) {
    const int c = lane + 32 * k;
    if (live && c < chunks) {
      mpk_load(gate_w[k], codes, scales, gate_row, hidden, c);
      mpk_load(up_w[k], codes, scales, gate_row + 1, hidden, c);
    }
  }
  const float factor = factors[expert];
  const int first = offsets[expert], count = offsets[expert + 1] - first;
  for (int base = 0; base < count; base += tile) {
    const int pairs = min(tile, count - base);
    __syncthreads();
    mpk_stage(x, order, first + base, pairs, chunks, hidden, slots, true);
    __syncthreads();
    float gate[MPK_TILE], up[MPK_TILE];
#pragma unroll
    for (int p = 0; p < MPK_TILE; ++p) gate[p] = up[p] = 0.0f;
    // One decoded chunk live at a time (the held chunks are local memory).
#pragma unroll 1
    for (int k = 0; k < MPK_LANE_CHUNKS; ++k) {
      const int c = lane + 32 * k;
      if (live && c < chunks) {
        MpkDecoded g, u;
        mpk_decode(gate_w[k], g);
        mpk_decode(up_w[k], u);
#pragma unroll 1
        for (int p = 0; p < pairs; ++p) {
          const float* xc = mpk_tile + (p * chunks + c) * MPK_PADDED;
          gate[p] = mpk_apply(g, mpk_blocks(gate_w[k]), xc, gate[p]);
          up[p] = mpk_apply(u, mpk_blocks(up_w[k]), xc, up[p]);
        }
      }
    }
#pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
      const float g = mpk_warp_sum(gate[p]) * factor;
      const float u = mpk_warp_sum(up[p]) * factor;
      if (live && lane == 0) {
        act[(int64_t)order[first + base + p] * inter + i] =
            mpk_softcap(g, gate_cap) * (1.0f / (1.0f + expf(-g))) * mpk_softcap(u, up_cap);
      }
    }
  }
}

extern "C" __global__ void izwi_mpk_up_nvfp4(const float* __restrict__ x, const int* __restrict__ groups,
                                             const unsigned char* __restrict__ codes,
                                             const unsigned char* __restrict__ scales,
                                             const float* __restrict__ factors, float* __restrict__ act,
                                             int tokens, int slots, int hidden, int inter, int experts,
                                             int tile, float gate_cap, float up_cap) {
  mpk_up<MpkNvfp4>(x, groups, codes, scales, factors, act, tokens, slots, hidden, inter, experts,
                   tile, gate_cap, up_cap);
}

extern "C" __global__ void izwi_mpk_up_mxfp8(const float* __restrict__ x, const int* __restrict__ groups,
                                             const unsigned char* __restrict__ codes,
                                             const unsigned char* __restrict__ scales,
                                             const float* __restrict__ factors, float* __restrict__ act,
                                             int tokens, int slots, int hidden, int inter, int experts,
                                             int tile, float gate_cap, float up_cap) {
  mpk_up<MpkMxfp8>(x, groups, codes, scales, factors, act, tokens, slots, hidden, inter, experts,
                   tile, gate_cap, up_cap);
}

// partial[pair, h] = (down row h of the pair's expert . act[pair]) * factor.
// Grid (min(pairs, experts), ceil(hidden / 8)), 256 threads, `tile` * inter /
// 32 * MPK_PADDED floats of dynamic shared memory. inter <= 4096.
template <class Chunk>
__device__ __forceinline__ void mpk_down(const float* __restrict__ act, const int* __restrict__ groups,
                                         const unsigned char* __restrict__ codes,
                                         const unsigned char* __restrict__ scales,
                                         const float* __restrict__ factors,
                                         float* __restrict__ partial, int tokens, int slots,
                                         int hidden, int inter, int experts, int tile) {
  const int* offsets = groups;
  const int* order = groups + experts + 1;
  const int* active = order + tokens * slots;
  if ((int)blockIdx.x >= active[experts]) return;
  const int expert = active[blockIdx.x];
  const int lane = (int)(threadIdx.x & 31u);
  const int h = (int)blockIdx.y * MPK_WARPS + (int)(threadIdx.x >> 5);
  const bool live = h < hidden;
  const int chunks = inter / MPK_CHUNK;
  const int64_t row = (int64_t)expert * hidden + (live ? h : 0);
  Chunk held[MPK_LANE_CHUNKS];
#pragma unroll
  for (int k = 0; k < MPK_LANE_CHUNKS; ++k) {
    const int c = lane + 32 * k;
    if (live && c < chunks) mpk_load(held[k], codes, scales, row, inter, c);
  }
  const float factor = factors[expert];
  const int first = offsets[expert], count = offsets[expert + 1] - first;
  for (int base = 0; base < count; base += tile) {
    const int pairs = min(tile, count - base);
    __syncthreads();
    mpk_stage(act, order, first + base, pairs, chunks, inter, slots, false);
    __syncthreads();
    float acc[MPK_TILE];
#pragma unroll
    for (int p = 0; p < MPK_TILE; ++p) acc[p] = 0.0f;
#pragma unroll 1
    for (int k = 0; k < MPK_LANE_CHUNKS; ++k) {
      const int c = lane + 32 * k;
      if (live && c < chunks) {
        MpkDecoded w;
        mpk_decode(held[k], w);
#pragma unroll 1
        for (int p = 0; p < pairs; ++p) {
          acc[p] = mpk_apply(w, mpk_blocks(held[k]), mpk_tile + (p * chunks + c) * MPK_PADDED, acc[p]);
        }
      }
    }
#pragma unroll 1
    for (int p = 0; p < pairs; ++p) {
      const float total = mpk_warp_sum(acc[p]) * factor;
      if (live && lane == 0) partial[(int64_t)order[first + base + p] * hidden + h] = total;
    }
  }
}

extern "C" __global__ void izwi_mpk_down_nvfp4(const float* __restrict__ act, const int* __restrict__ groups,
                                               const unsigned char* __restrict__ codes,
                                               const unsigned char* __restrict__ scales,
                                               const float* __restrict__ factors,
                                               float* __restrict__ partial, int tokens, int slots,
                                               int hidden, int inter, int experts, int tile) {
  mpk_down<MpkNvfp4>(act, groups, codes, scales, factors, partial, tokens, slots, hidden, inter,
                     experts, tile);
}

extern "C" __global__ void izwi_mpk_down_mxfp8(const float* __restrict__ act, const int* __restrict__ groups,
                                               const unsigned char* __restrict__ codes,
                                               const unsigned char* __restrict__ scales,
                                               const float* __restrict__ factors,
                                               float* __restrict__ partial, int tokens, int slots,
                                               int hidden, int inter, int experts, int tile) {
  mpk_down<MpkMxfp8>(act, groups, codes, scales, factors, partial, tokens, slots, hidden, inter,
                     experts, tile);
}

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
