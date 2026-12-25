#include "common.cuh"

int main() {
  require_two_gpus();
  constexpr unsigned count = 1 << 17;
  select_gpu(0);
  device_buffer<uint32_t> in0(count), out0(count);
  select_gpu(1);
  device_buffer<uint32_t> in1(count), out1(count);
  std::vector<uint32_t> data(count);
  for (unsigned i = 0; i < count; ++i) data[i] = pattern(i, 0x1234);
  in0.upload(data);
  for (unsigned i = 0; i < count; ++i) data[i] = pattern(i, 0x9876);
  in1.upload(data);

  cudaStream_t s0 = create_stream(0), s1 = create_stream(1);
  select_gpu(0);
  copy_pattern<<<blocks(count), 128, 0, s0>>>(in1.data, out0.data, count);
  select_gpu(1);
  copy_pattern<<<blocks(count), 128, 0, s1>>>(in0.data, out1.data, count);
  CUDA(cudaStreamSynchronize(s0));
  CUDA(cudaStreamSynchronize(s1));
  CUDA(cudaStreamDestroy(s1));
  CUDA(cudaStreamDestroy(s0));
  verify_pattern(out0.download(), 0x9876);
  verify_pattern(out1.download(), 0x1234);
  std::puts("PASS 07_response_routing");
}
