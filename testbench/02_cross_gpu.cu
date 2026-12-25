#include "common.cuh"

int main() {
  require_two_gpus();
  constexpr unsigned count = 1 << 16;
  select_gpu(0);
  device_buffer<uint32_t> shared(count);
  fill_pattern<<<blocks(count), 128>>>(shared.data, count, 0x10203040);
  CUDA(cudaDeviceSynchronize());

  select_gpu(1);
  device_buffer<uint32_t> output(count);
  require(output.data != shared.data, "shared heap allocations are disjoint");
  copy_pattern<<<blocks(count), 128>>>(shared.data, output.data, count);
  CUDA(cudaDeviceSynchronize());
  verify_pattern(output.download(), 0x10203040);
  std::puts("PASS 02_cross_gpu");
}
