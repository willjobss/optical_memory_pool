#include "common.cuh"

int main() {
  require_two_gpus();
  constexpr unsigned count = 1 << 16;
  device_buffer<uint32_t> input(count), out0(count), out1(count);
  std::vector<uint32_t> host(count);
  for (unsigned i = 0; i < count; ++i) host[i] = pattern(i, 79);
  input.upload(host);
  cudaStream_t s0 = create_stream(0), s1 = create_stream(1);
  select_gpu(0);
  copy_pattern<<<blocks(count), 128, 0, s0>>>(input.data, out0.data, count);
  select_gpu(1);
  copy_pattern<<<blocks(count), 128, 0, s1>>>(input.data, out1.data, count);
  CUDA(cudaDeviceSynchronize());
  select_gpu(0);
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaStreamDestroy(s0));
  CUDA(cudaStreamDestroy(s1));
  verify_pattern(out0.download(), 79);
  verify_pattern(out1.download(), 79);
  std::puts("PASS 09_backpressure");
}
