#include "common.cuh"

__global__ void stream_read(const uint4 *in, uint32_t *out) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned threads = gridDim.x * blockDim.x;
  uint32_t sum[8] = {};
  // One pass over cold input lines. The checksum keeps the loads live.
#pragma unroll
  for (unsigned j = 0; j < 8; ++j) {
    uint4 value;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
                 : "l"(in + i + j * threads));
    sum[j] += value.x + value.y + value.z + value.w;
  }
  uint32_t total = 0;
  for (auto value : sum) total += value;
  out[i] = total;
}

int main() {
  require_two_gpus();
  constexpr unsigned grid = 256, threads = 128, workers = grid * threads;
  constexpr unsigned words = workers * 8 * 4;
  select_gpu(0);
  device_buffer<uint32_t> input0(words), checksum0(workers);
  select_gpu(1);
  device_buffer<uint32_t> input1(words), checksum1(workers);
  input0.upload(std::vector<uint32_t>(words, 3));
  input1.upload(std::vector<uint32_t>(words, 5));

  cudaStream_t s0 = create_stream(0);
  cudaStream_t s1 = create_stream(1);
  select_gpu(0);
  stream_read<<<grid, threads, 0, s0>>>(
      reinterpret_cast<const uint4 *>(input0.data), checksum0.data);
  select_gpu(1);
  stream_read<<<grid, threads, 0, s1>>>(
      reinterpret_cast<const uint4 *>(input1.data), checksum1.data);
  CUDA(cudaDeviceSynchronize());
  select_gpu(0);
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaStreamDestroy(s0));
  select_gpu(1);
  CUDA(cudaStreamDestroy(s1));
  for (auto value : checksum0.download()) require(value == 3 * 32, "GPU 0 checksum");
  for (auto value : checksum1.download()) require(value == 5 * 32, "GPU 1 checksum");
  std::printf("WORKLOAD_READ_BYTES %zu\n", std::size_t(words) * 2 * sizeof(uint32_t));
  std::puts("PASS 04_bandwidth");
}
