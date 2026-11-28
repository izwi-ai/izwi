#include <math.h>
#include <stdint.h>

// Row operations of Inkling 2's trunk (`kernels::inkling2_rows`), each one
// launch where the composed form takes several: RMS norms, L2 clips, the
// short convolutions, the depth-residual read, the loop's message gates and
// the relative-bias profiles. F32 in and out. Every row's arithmetic depends
// on that row alone (reductions run in a fixed order whatever the row
// count), so a row has the same bits in a decode step of one row, a batch of
// rows or a prefill span. Inputs whose rows are strided take the stride of a
// row in floats; the last dimension is contiguous.

#define IR_MAX_STATES 16
#define IR_MAX_QUERIES 4
#define IR_MAX_RANK 256

// The block's sum of `v`, the same in every thread: each warp's xor
// butterfly, then the warps' sums in warp order. `shared` holds 32 floats.
__device__ __forceinline__ float ir_block_sum(float v, float* shared) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  if ((threadIdx.x & 31u) == 0) shared[threadIdx.x >> 5] = v;
  __syncthreads();
  float total = 0.0f;
  const int warps = (int)((blockDim.x + 31u) >> 5);
  for (int w = 0; w < warps; ++w) total += shared[w];
  return total;
}

// The warp's sum, the same in every lane.
__device__ __forceinline__ float ir_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// out[r, i] = x[r, i] / sqrt(mean(x[r]^2) + eps) (* weight[i]).
// Grid (rows), 256 threads. `weight` may be null.
extern "C" __global__ void ink_rms_rows(const float* __restrict__ x, int x_stride,
                                        const float* __restrict__ weight,
                                        float* __restrict__ out, int width, float eps) {
  __shared__ float shared[32];
  const float* row = x + (int64_t)blockIdx.x * x_stride;
  float squares = 0.0f;
  for (int i = (int)threadIdx.x; i < width; i += (int)blockDim.x) squares = fmaf(row[i], row[i], squares);
  const float total = ir_block_sum(squares, shared);
  const float scale = 1.0f / sqrtf(total / (float)width + eps);
  float* o = out + (int64_t)blockIdx.x * width;
  for (int i = (int)threadIdx.x; i < width; i += (int)blockDim.x) {
    const float v = row[i] * scale;
    o[i] = weight ? v * weight[i] : v;
  }
}

// L2 clip of `groups` vectors of `width` per row r (row r of x at r *
// x_stride, vector g at g * width in it): y = x * pre[g, i] (when given);
// y *= min(threshold / (|y| + 1e-6), 1); y *= post[r] (when given). Output
// [rows, groups, width], or [groups, rows, width] with `groups_major`.
// One warp per vector: grid (ceil(rows * groups / 8)), 256 threads; width
// <= 256.
extern "C" __global__ void ink_l2_clip_rows(const float* __restrict__ x, int x_stride,
                                            const float* __restrict__ pre,
                                            const float* __restrict__ post,
                                            float* __restrict__ out, int rows, int groups,
                                            int width, float threshold, int groups_major) {
  const int vector = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31u);
  const bool live = vector < rows * groups;
  const int r = live ? vector / groups : 0, g = live ? vector % groups : 0;
  const float* src = x + (int64_t)r * x_stride + (int64_t)g * width;
  float y[8];
  float squares = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = lane + 32 * k;
    y[k] = 0.0f;
    if (live && i < width) {
      y[k] = pre ? src[i] * pre[g * width + i] : src[i];
      squares = fmaf(y[k], y[k], squares);
    }
  }
  const float norm = sqrtf(ir_warp_sum(squares));
  const float factor = fminf(1.0f / (norm + 1e-6f) * threshold, 1.0f);
  if (!live) return;
  const float tail = post ? post[r] : 1.0f;
  float* dst = out + (groups_major ? ((int64_t)g * rows + r) : (int64_t)vector) * width;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = lane + 32 * k;
    if (i < width) dst[i] = post ? y[k] * factor * tail : y[k] * factor;
  }
}

// Static short convolution over `seqs` sequences of `len` tokens: with
// ext = [history (kernel - 1 rows), x (len rows)] per sequence,
// out[t] = (x[t] + sum_tap ext[t + tap] * taps[tap]) * norm, and ext itself
// is written ([seqs, kernel - 1 + len, channels]). History is
// [seqs, kernel - 1, channels], x [seqs * len, channels], taps
// [kernel, channels]. Grid (seqs * (kernel - 1 + len), ceil(channels / 256)),
// 256 threads.
extern "C" __global__ void ink_short_conv(const float* __restrict__ x,
                                          const float* __restrict__ history,
                                          const float* __restrict__ taps,
                                          float* __restrict__ out, float* __restrict__ ext,
                                          int seqs, int len, int channels, int kernel,
                                          float norm) {
  const int c = (int)(blockIdx.y * blockDim.x + threadIdx.x);
  if (c >= channels) return;
  const int held = kernel - 1, span = held + len;
  const int s = (int)blockIdx.x / span, e = (int)blockIdx.x % span;
  const float* hist = history + (int64_t)s * held * channels;
  const float* xs = x + (int64_t)s * len * channels;
  const float v = e < held ? hist[(int64_t)e * channels + c] : xs[(int64_t)(e - held) * channels + c];
  ext[((int64_t)s * span + e) * channels + c] = v;
  if (e < held) return;
  const int t = e - held;
  float acc = xs[(int64_t)t * channels + c];
  for (int tap = 0; tap < kernel; ++tap) {
    const int j = t + tap;
    const float in = j < held ? hist[(int64_t)j * channels + c] : xs[(int64_t)(j - held) * channels + c];
    acc = fmaf(in, taps[tap * channels + c], acc);
  }
  out[((int64_t)s * len + t) * channels + c] = acc * norm;
}

// Dynamic short convolution (full-attention keys and values): as
// `ink_short_conv` with per-token taps shared inside each head,
// out[t] = (x[t] + sum_lag ext[t + kernel - 1 - lag] * (dynamic[t, head, lag]
// + taps[lag])) * norm, head = channel / head_dim. `dynamic` is
// [seqs * len, heads * kernel] with rows `dynamic_stride` apart.
extern "C" __global__ void ink_dynamic_conv(const float* __restrict__ x,
                                            const float* __restrict__ history,
                                            const float* __restrict__ taps,
                                            const float* __restrict__ dynamic, int dynamic_stride,
                                            float* __restrict__ out, float* __restrict__ ext,
                                            int seqs, int len, int channels, int kernel,
                                            int head_dim, float norm) {
  const int c = (int)(blockIdx.y * blockDim.x + threadIdx.x);
  if (c >= channels) return;
  const int held = kernel - 1, span = held + len;
  const int s = (int)blockIdx.x / span, e = (int)blockIdx.x % span;
  const float* hist = history + (int64_t)s * held * channels;
  const float* xs = x + (int64_t)s * len * channels;
  const float v = e < held ? hist[(int64_t)e * channels + c] : xs[(int64_t)(e - held) * channels + c];
  ext[((int64_t)s * span + e) * channels + c] = v;
  if (e < held) return;
  const int t = e - held;
  const float* d = dynamic + ((int64_t)s * len + t) * dynamic_stride + (c / head_dim) * kernel;
  float acc = xs[(int64_t)t * channels + c];
  for (int lag = 0; lag < kernel; ++lag) {
    const int j = t + held - lag;
    const float in = j < held ? hist[(int64_t)j * channels + c] : xs[(int64_t)(j - held) * channels + c];
    acc = fmaf(in, d[lag] + taps[lag * channels + c], acc);
  }
  out[((int64_t)s * len + t) * channels + c] = acc * norm;
}

struct IrStates {
  const float* rows[IR_MAX_STATES];
  int strides[IR_MAX_STATES];
};

// Depth-residual read of row r: each state's row RMS-normalised (eps), the
// scores of the `queries` rows against them times `scale`, a softmax over
// the states per query, and out[r, q] = sum_s weight[s, q] * normed_s. One
// pass over the states gathers every state's sum of squares and its dot
// products with the queries (each warp's xor butterfly, then the warps in
// order after one barrier); a score is the normalising factor times the dot
// product of the raw row. Grid (rows), 1024 threads; states <= 16, queries
// <= 4.
#define IR_DEPTH_SUMS (IR_MAX_STATES * (1 + IR_MAX_QUERIES))
extern "C" __global__ void ink_depth_read(IrStates states, int count,
                                          const float* __restrict__ queries, int n_queries,
                                          float* __restrict__ out, int hidden, float eps,
                                          float scale) {
  __shared__ float sums[32][IR_DEPTH_SUMS];
  __shared__ float inv[IR_MAX_STATES];
  __shared__ float weights[IR_MAX_STATES * IR_MAX_QUERIES];
  const int r = (int)blockIdx.x;
  const int lane = (int)(threadIdx.x & 31u), warp = (int)(threadIdx.x >> 5);
  const int per = 1 + n_queries;
  for (int s = 0; s < count; ++s) {
    const float* row = states.rows[s] + (int64_t)r * states.strides[s];
    float part[1 + IR_MAX_QUERIES] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
      const float v = row[i];
      part[0] = fmaf(v, v, part[0]);
#pragma unroll
      for (int q = 0; q < IR_MAX_QUERIES; ++q) {
        if (q < n_queries) part[1 + q] = fmaf(v, queries[(int64_t)q * hidden + i], part[1 + q]);
      }
    }
#pragma unroll
    for (int k = 0; k < 1 + IR_MAX_QUERIES; ++k) {
      if (k < per) {
        const float total = ir_warp_sum(part[k]);
        if (lane == 0) sums[warp][s * per + k] = total;
      }
    }
  }
  __syncthreads();
  const int warps = (int)((blockDim.x + 31u) >> 5);
  if ((int)threadIdx.x < count) {
    const int s = (int)threadIdx.x;
    float squares = 0.0f;
    for (int w = 0; w < warps; ++w) squares += sums[w][s * per];
    const float factor = 1.0f / sqrtf(squares / (float)hidden + eps);
    inv[s] = factor;
    for (int q = 0; q < n_queries; ++q) {
      float dot = 0.0f;
      for (int w = 0; w < warps; ++w) dot += sums[w][s * per + 1 + q];
      weights[s * IR_MAX_QUERIES + q] = dot * factor * scale;
    }
  }
  __syncthreads();
  if (threadIdx.x < (unsigned)n_queries) {
    const int q = (int)threadIdx.x;
    float top = -INFINITY;
    for (int s = 0; s < count; ++s) top = fmaxf(top, weights[s * IR_MAX_QUERIES + q]);
    float sum = 0.0f;
    for (int s = 0; s < count; ++s) {
      const float e = expf(weights[s * IR_MAX_QUERIES + q] - top);
      weights[s * IR_MAX_QUERIES + q] = e;
      sum += e;
    }
    for (int s = 0; s < count; ++s) weights[s * IR_MAX_QUERIES + q] /= sum;
  }
  __syncthreads();
  for (int i = (int)threadIdx.x; i < hidden; i += (int)blockDim.x) {
    float acc[IR_MAX_QUERIES] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < count; ++s) {
      const float normed = states.rows[s][(int64_t)r * states.strides[s] + i] * inv[s];
#pragma unroll
      for (int q = 0; q < IR_MAX_QUERIES; ++q) {
        if (q < n_queries) acc[q] = fmaf(weights[s * IR_MAX_QUERIES + q], normed, acc[q]);
      }
    }
#pragma unroll
    for (int q = 0; q < IR_MAX_QUERIES; ++q) {
      if (q < n_queries) out[((int64_t)r * n_queries + q) * hidden + i] = acc[q];
    }
  }
}

// A loop message gate of row r, in two launches so that the gate's weights
// are read by many blocks: g = down . [norm(hidden), norm(message)] (rank
// `rank`), out = (hidden - tanh(forget . g) * hidden) + tanh(gain . g) *
// message. `down` is [2 * hidden, rank], `forget` and `gain` [rank, hidden]
// (the composed form's transposed weights).
#define IR_GATE_SLICES 32

// Partial g of each of IR_GATE_SLICES slices of the joined input:
// partials[r, slice, j]. Block (r, slice), 256 threads; rank <= 256 divides
// 256. Each block takes both norms over the whole rows itself.
extern "C" __global__ void ink_message_gate_low(const float* __restrict__ hidden, int hidden_stride,
                                                const float* __restrict__ message, int message_stride,
                                                const float* __restrict__ down,
                                                float* __restrict__ partials, int width, int rank,
                                                float eps) {
  __shared__ float shared[32];
  __shared__ float parts[256];
  const int r = (int)blockIdx.x, slice = (int)blockIdx.y;
  const float* h = hidden + (int64_t)r * hidden_stride;
  const float* m = message + (int64_t)r * message_stride;
  float hs = 0.0f, ms = 0.0f;
  for (int i = (int)threadIdx.x; i < width; i += (int)blockDim.x) {
    hs = fmaf(h[i], h[i], hs);
    ms = fmaf(m[i], m[i], ms);
  }
  const float hn = 1.0f / sqrtf(ir_block_sum(hs, shared) / (float)width + eps);
  const float mn = 1.0f / sqrtf(ir_block_sum(ms, shared) / (float)width + eps);
  // The slice's inputs in `lanes_per_output` interleaved parts, summed in
  // part order.
  const int joined = 2 * width;
  const int span = (joined + IR_GATE_SLICES - 1) / IR_GATE_SLICES;
  const int begin = slice * span, end = min(begin + span, joined);
  const int lanes_per_output = (int)blockDim.x / rank;
  const int j = (int)threadIdx.x % rank, sub = (int)threadIdx.x / rank;
  float part = 0.0f;
  for (int k = begin + sub; k < end; k += lanes_per_output) {
    const float in = k < width ? h[k] * hn : m[k - width] * mn;
    part = fmaf(in, down[(int64_t)k * rank + j], part);
  }
  parts[threadIdx.x] = part;
  __syncthreads();
  if ((int)threadIdx.x < rank) {
    float sum = 0.0f;
    for (int p = 0; p < lanes_per_output; ++p) sum += parts[p * rank + threadIdx.x];
    partials[((int64_t)r * IR_GATE_SLICES + slice) * rank + threadIdx.x] = sum;
  }
}

// out for 64 channels of row r: g from the slices' partials in slice
// order, then the gate. Grid (rows, ceil(width / 64)), 64 threads; rank <=
// 64 (the threads that sum the partials).
extern "C" __global__ void ink_message_gate_out(const float* __restrict__ hidden, int hidden_stride,
                                                const float* __restrict__ message, int message_stride,
                                                const float* __restrict__ forget,
                                                const float* __restrict__ gain,
                                                const float* __restrict__ partials,
                                                float* __restrict__ out, int width, int rank) {
  __shared__ float low[IR_MAX_RANK];
  const int r = (int)blockIdx.x;
  if ((int)threadIdx.x < rank) {
    float sum = 0.0f;
    for (int slice = 0; slice < IR_GATE_SLICES; ++slice) {
      sum += partials[((int64_t)r * IR_GATE_SLICES + slice) * rank + threadIdx.x];
    }
    low[threadIdx.x] = sum;
  }
  __syncthreads();
  const int i = (int)(blockIdx.y * blockDim.x + threadIdx.x);
  if (i >= width) return;
  const float* h = hidden + (int64_t)r * hidden_stride;
  const float* m = message + (int64_t)r * message_stride;
  float f = 0.0f, g = 0.0f;
  for (int k = 0; k < rank; ++k) {
    f = fmaf(low[k], forget[(int64_t)k * width + i], f);
    g = fmaf(low[k], gain[(int64_t)k * width + i], g);
  }
  f = tanhf(f);
  g = tanhf(g);
  out[(int64_t)r * width + i] = (h[i] - f * h[i]) + g * m[i];
}

// Relative-bias profiles: per row r and head h, y = x[r, h] * scale[h]
// (`d_rel` values), clipped to L2 norm `threshold`, times post[r] (when
// given), then out[h, r, e] = sum_d y[d] * bank[d, e] for e < extent.
// Grid (rows * heads), 256 threads; d_rel <= 32.
extern "C" __global__ void ink_rel_profiles(const float* __restrict__ x, int x_stride,
                                            const float* __restrict__ scale,
                                            const float* __restrict__ post,
                                            const float* __restrict__ bank,
                                            float* __restrict__ out, int rows, int heads,
                                            int d_rel, int extent, float threshold) {
  __shared__ float y[32];
  const int r = (int)blockIdx.x / heads, h = (int)blockIdx.x % heads;
  if (threadIdx.x < 32u) {
    const int d = (int)threadIdx.x;
    const float v = d < d_rel ? x[(int64_t)r * x_stride + h * d_rel + d] * scale[h * d_rel + d] : 0.0f;
    const float norm = sqrtf(ir_warp_sum(v * v));
    const float factor = fminf(1.0f / (norm + 1e-6f) * threshold, 1.0f);
    y[d] = post ? v * factor * post[r] : v * factor;
  }
  __syncthreads();
  float* o = out + ((int64_t)h * rows + r) * extent;
  for (int e = (int)threadIdx.x; e < extent; e += (int)blockDim.x) {
    float acc = 0.0f;
    for (int d = 0; d < d_rel; ++d) acc = fmaf(y[d], bank[(int64_t)d * extent + e], acc);
    o[e] = acc;
  }
}
