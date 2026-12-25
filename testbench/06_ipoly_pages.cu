#include "common.cuh"

__global__ void read_pages(const uint32_t *in, uint32_t *out, unsigned count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = load_global(in + i * (65536 / sizeof(uint32_t)));
}

int main() {
  require_two_gpus();
  constexpr unsigned count = 512, stride = 65536 / sizeof(uint32_t);
  device_buffer<uint32_t> input(count * stride), output(count);
  std::vector<uint32_t> host(count * stride);
  for (unsigned i = 0; i < count; ++i) host[i * stride] = pattern(i, 51);
  input.upload(host);
  read_pages<<<blocks(count), 128>>>(input.data, output.data, count);
  CUDA(cudaDeviceSynchronize());
  verify_pattern(output.download(), 51);
  std::puts("PASS 06_ipoly_pages");
}
