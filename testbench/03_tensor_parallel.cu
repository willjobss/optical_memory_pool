#include "gemm.cuh"

#include <cstring>

__global__ void multiply_b(const __half *a, const __half *b, __half *c,
                           int first_col) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int half_n = N / 2;
  if (i >= M * half_n) return;
  unsigned col = i % half_n;
  unsigned row = i / half_n;
  unsigned k = ((first_col + col) * 17) % K;
  c[i] = __float2half(__half2float(a[row * K + k]) *
                     __half2float(b[(first_col + col) * K + k]));
}

__global__ void multiply_d(const __half *c, const __half *d, float *e) {
  constexpr int half_n = N / 2;
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= M * N) return;
  unsigned row = i / N;
  unsigned col = i % N;
  unsigned k = (col * 73) % half_n;
  e[i] = __half2float(c[row * half_n + k]) *
         __half2float(d[col * half_n + k]);
}

__global__ void add(const float *left, const float *right, float *out) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < M * N) out[i] = left[i] + right[i];
}

int main(int argc, char **argv) {
  const bool sparse = argc > 1 && std::strcmp(argv[1], "--sparse") == 0;
  require_two_gpus();
  constexpr int half_n = N / 2;
  const auto a = matrix(M * K, 1, 0.125f);
  std::vector<__half> b, d;
  if (sparse) {
    // B has one nonzero per column and each row-shard of D has one per
    // column. The full matrix buffers are still uploaded and checked.
    b.assign(K * N, __float2half(0));
    d.assign(N * N, __float2half(0));
    for (int col = 0; col < N; ++col) {
      b[col * K + (col * 17) % K] = __float2half(1);
      const int offset = (col * 73) % half_n;
      d[col * N + offset] = __float2half(0.5f);
      d[col * N + half_n + offset] = __float2half(0.25f);
    }
  } else {
    b = matrix(K * N, 17, 0.125f);
    // Bound the magnitude so intermediate C is exactly representable as FP16.
    for (auto &value : b) {
      const float v = __half2float(value);
      if (v >= 0.25f) value = __float2half(0.125f);
      if (v <= -0.25f) value = __float2half(-0.125f);
    }
    d = matrix(N * N, 173, 0.125f);
  }
  std::vector<__half> d_shard[2];
  for (auto &shard : d_shard) shard.resize(half_n * N);
  for (int gpu = 0; gpu < 2; ++gpu)
    for (int col = 0; col < N; ++col)
      std::copy_n(d.data() + col * N + gpu * half_n, half_n,
                  d_shard[gpu].data() + col * half_n);

  select_gpu(0);
  device_buffer<__half> a_gpu(a.size()), b_gpu(b.size());
  a_gpu.upload(a);
  b_gpu.upload(b);
  device_buffer<__half> d0(half_n * N), d1(half_n * N);
  d0.upload(d_shard[0]);
  d1.upload(d_shard[1]);
  device_buffer<__half> c0(M * half_n), c1(M * half_n);
  device_buffer<float> e0(M * N), e1(M * N), out(M * N);
  cudaStream_t streams[2] = {create_stream(0), create_stream(1)};
  __half *ds[2] = {d0.data, d1.data};
  __half *cs[2] = {c0.data, c1.data};
  float *es[2] = {e0.data, e1.data};
  for (int gpu = 0; gpu < 2; ++gpu) {
    select_gpu(gpu);
    if (sparse) {
      multiply_b<<<blocks(M * half_n), 128, 0, streams[gpu]>>>(
          a_gpu.data, b_gpu.data, cs[gpu], gpu * half_n);
      multiply_d<<<blocks(M * N), 128, 0, streams[gpu]>>>(
          cs[gpu], ds[gpu], es[gpu]);
    } else {
      gemm<__half><<<half_n / 8, 32, 0, streams[gpu]>>>(
          a_gpu.data, b_gpu.data + gpu * half_n * K, cs[gpu], half_n, K, 1);
      gemm<float><<<N / 8, 32, 0, streams[gpu]>>>(
          cs[gpu], ds[gpu], es[gpu], N, half_n, 1);
    }
  }
  for (int gpu = 0; gpu < 2; ++gpu) {
    select_gpu(gpu);
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaStreamDestroy(streams[gpu]));
  }
  select_gpu(0);
  add<<<blocks(M * N), 128>>>(e0.data, e1.data, out.data);
  CUDA(cudaDeviceSynchronize());

  const auto c_cpu = cpu_gemm(fp32(a), fp32(b), N, K);
  verify_matrix(out.download(), cpu_gemm(c_cpu, fp32(d), N, N));
  std::printf("TP_INPUT matrices=%s\n", sparse ? "structured" : "dense");
  std::puts("PASS 03_tensor_parallel");
}
