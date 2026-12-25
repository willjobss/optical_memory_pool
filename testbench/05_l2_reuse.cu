#include "common.cuh"

int main() {
  require_two_gpus();
  constexpr unsigned count = 1 << 15;
  select_gpu(1);
  device_buffer<uint32_t> input(count), output(count);
  std::vector<uint32_t> initial(count);
  for (unsigned i = 0; i < count; ++i) initial[i] = pattern(i, 17);
  input.upload(initial);
  for (unsigned round = 0; round < 2; ++round) {
    copy_pattern<<<blocks(count), 128>>>(input.data, output.data, count);
    CUDA(cudaDeviceSynchronize());
  }
  verify_pattern(output.download(), 17);
  std::puts("PASS 05_l2_reuse");
}
