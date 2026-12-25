#include "gemm.cuh"

int main() {
  const auto a = matrix(M * K, 1, 0.125f);
  const auto b = matrix(K * N, 17, 0.125f);
  device_buffer<__half> da(a.size()), db(b.size());
  device_buffer<float> dc(M * N);
  da.upload(a);
  db.upload(b);
  gemm<float><<<N / 8, 32>>>(da.data, db.data, dc.data, N, K, 1);
  CUDA(cudaDeviceSynchronize());
  verify_matrix(dc.download(), cpu_gemm(fp32(a), fp32(b), N, K));
  std::puts("PASS 01_gemm");
}
