// AdaIN1d, optionally followed by Snake, over the rows of a padded batch in
// one launch (`kernels::adain1d`). One block per (batch row, channel):
//
//   mean, var = over the row's first `len` steps (biased variance)
//   y[t] = (x[t] - mean) / sqrt(var + eps) * (1 + gamma) + beta
//   y[t] += sin(alpha * y[t])^2 / alpha            (when alpha is given)
//   out[t] = t < len ? y[t] : 0
//
// x and out are contiguous F32 [B, C, T]; h is [B, 2C] (gamma then beta);
// alpha is [C] or null; lengths is [B] (u32) or null for rows of T steps.
// The two sums are accumulated in double per thread and reduced in shared
// memory, so they do not depend on the batch a row is in.
// Grid: B * C blocks of 256 threads.

#define IZWI_ADAIN_THREADS 256

__device__ __forceinline__ double izwi_adain_reduce(double* red, double value) {
  red[threadIdx.x] = value;
  __syncthreads();
  for (int stride = IZWI_ADAIN_THREADS / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      red[threadIdx.x] += red[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const double total = red[0];
  __syncthreads();
  return total;
}

extern "C" __global__ void izwi_adain1d_f32(
    const float* x,
    const float* h,
    const float* alpha,
    const unsigned int* lengths,
    float* out,
    int channels,
    int time,
    float eps) {
  __shared__ double red[IZWI_ADAIN_THREADS];
  const long long row = blockIdx.x;
  const int b = (int)(row / channels);
  const int c = (int)(row % channels);
  const int len = lengths ? (int)lengths[b] : time;
  const float* xr = x + row * (long long)time;
  float* yr = out + row * (long long)time;

  double sum = 0.0;
  for (int t = threadIdx.x; t < len; t += IZWI_ADAIN_THREADS) {
    sum += (double)xr[t];
  }
  const float mean = (float)(izwi_adain_reduce(red, sum) / (double)len);

  double squares = 0.0;
  for (int t = threadIdx.x; t < len; t += IZWI_ADAIN_THREADS) {
    const float d = xr[t] - mean;
    squares += (double)d * (double)d;
  }
  const float var = (float)(izwi_adain_reduce(red, squares) / (double)len);

  const float inv_std = 1.0f / sqrtf(var + eps);
  const float scale = h[(long long)b * 2 * channels + c] + 1.0f;
  const float bias = h[(long long)b * 2 * channels + channels + c];
  const bool snake = alpha != nullptr;
  const float a = snake ? alpha[c] : 1.0f;
  for (int t = threadIdx.x; t < time; t += IZWI_ADAIN_THREADS) {
    if (t >= len) {
      yr[t] = 0.0f;
      continue;
    }
    float y = (xr[t] - mean) * inv_std * scale + bias;
    if (snake) {
      const float s = sinf(y * a);
      y += (s * s) / a;
    }
    yr[t] = y;
  }
}
