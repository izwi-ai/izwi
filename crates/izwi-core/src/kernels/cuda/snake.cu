// Snake over [rows, channels, time] F32 (`kernels::snake`):
// out = x + sin(alpha[c] * x)^2 * inv_alpha[c], one thread per element.

extern "C" __global__ void izwi_snake_f32(const float* __restrict__ x,
                                          const float* __restrict__ alpha,
                                          const float* __restrict__ inv_alpha,
                                          float* __restrict__ out, long long total,
                                          int channels, int time) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int c = (int)((i / time) % channels);
  const float v = x[i];
  const float s = sinf(alpha[c] * v);
  out[i] = v + s * s * inv_alpha[c];
}
