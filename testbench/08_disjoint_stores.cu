#include "common.cuh"

int main() {
  require_two_gpus();
  constexpr unsigned count = 1 << 17;
  select_gpu(0);
  device_buffer<uint32_t> shared(count * 2);
  cudaStream_t s0 = create_stream(0), s1 = create_stream(1);
  select_gpu(0);
  fill_pattern<<<blocks(count), 128, 0, s0>>>(shared.data, count, 11);
  select_gpu(1);
  fill_pattern<<<blocks(count), 128, 0, s1>>>(shared.data + count, count, 23);
  CUDA(cudaStreamSynchronize(s0));
  CUDA(cudaStreamSynchronize(s1));
  CUDA(cudaStreamDestroy(s0));
  CUDA(cudaStreamDestroy(s1));
  const auto actual = shared.download();
  for (unsigned i = 0; i < count; ++i) {
    require(actual[i] == pattern(i, 11), "GPU 0 store");
    require(actual[i + count] == pattern(i, 23), "GPU 1 store");
  }
  std::puts("PASS 08_disjoint_stores");
}
