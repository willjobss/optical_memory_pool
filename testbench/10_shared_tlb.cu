#include "common.cuh"

int main() {
  require_two_gpus();
  // Both GPUs read the same 256 pages in different epochs. Their private
  // L2 caches each miss, while the second GPU can reuse the page translations.
  constexpr unsigned count = 256 * 4096 / sizeof(uint32_t);
  device_buffer<uint32_t> input(count), out0(count), out1(count);
  std::vector<uint32_t> host(count);
  for (unsigned i = 0; i < count; ++i) host[i] = pattern(i, 123);
  input.upload(host);
  select_gpu(0);
  copy_pattern<<<blocks(count), 128>>>(input.data, out0.data, count);
  CUDA(cudaDeviceSynchronize());
  select_gpu(1);
  copy_pattern<<<blocks(count), 128>>>(input.data, out1.data, count);
  CUDA(cudaDeviceSynchronize());
  verify_pattern(out0.download(), 123);
  verify_pattern(out1.download(), 123);
  std::puts("PASS 10_shared_tlb");
}
