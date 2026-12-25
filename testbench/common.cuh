#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

inline void check_cuda(cudaError_t error, const char *expression, int line) {
  if (error == cudaSuccess) return;
  std::fprintf(stderr, "%s at line %d failed (%d)\n", expression, line, error);
  std::exit(1);
}
#define CUDA(expr) check_cuda((expr), #expr, __LINE__)

inline void require(bool condition, const char *description) {
  if (condition) return;
  std::fprintf(stderr, "FAIL %s\n", description);
  std::exit(1);
}

template <typename T>
class device_buffer {
 public:
  explicit device_buffer(std::size_t count) : count_(count) {
    CUDA(cudaMalloc(&data, count * sizeof(T)));
  }
  ~device_buffer() { cudaFree(data); }
  device_buffer(const device_buffer &) = delete;
  device_buffer &operator=(const device_buffer &) = delete;

  void upload(const std::vector<T> &input) {
    require(input.size() == count_, "upload size");
    CUDA(cudaMemcpy(data, input.data(), count_ * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> download() const {
    std::vector<T> output(count_);
    CUDA(cudaMemcpy(output.data(), data, count_ * sizeof(T), cudaMemcpyDeviceToHost));
    return output;
  }

  T *data = nullptr;

 private:
  std::size_t count_;
};

inline void select_gpu(int gpu) {
  CUDA(cudaSetDevice(gpu));
  int selected = -1;
  CUDA(cudaGetDevice(&selected));
  require(selected == gpu, "selected CUDA device");
}

inline void require_two_gpus() {
  int count = 0;
  CUDA(cudaGetDeviceCount(&count));
  require(count == 2, "two GPUs");
}

inline cudaStream_t create_stream(int gpu) {
  select_gpu(gpu);
  cudaStream_t stream;
  CUDA(cudaStreamCreate(&stream));
  return stream;
}

inline unsigned blocks(std::size_t count) { return (count + 127) / 128; }

__host__ __device__ inline uint32_t pattern(uint32_t i, uint32_t seed) {
  return (i * 2654435761u) ^ seed;
}

__global__ void fill_pattern(uint32_t *out, uint32_t count, uint32_t seed) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = pattern(i, seed);
}

__device__ inline uint32_t load_global(const uint32_t *address) {
  uint32_t result;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(result) : "l"(address));
  return result;
}

__global__ void copy_pattern(const uint32_t *in, uint32_t *out, uint32_t count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) out[i] = load_global(in + i);
}

inline void verify_pattern(const std::vector<uint32_t> &out, uint32_t seed) {
  for (std::size_t i = 0; i < out.size(); ++i)
    require(out[i] == pattern(i, seed), "pattern mismatch");
}
