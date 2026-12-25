#pragma once

#include "common.cuh"

#include <cuda_fp16.h>
#include <cblas.h>
#include <cmath>

constexpr int M = 16;
constexpr int N = 4096;
constexpr int K = 4096;

__device__ inline unsigned half_pair(const __half *address) {
  return *reinterpret_cast<const unsigned *>(address);
}

// A and the result are row-major. B is column-major, so each MMA fragment
// can load two consecutive K elements with a single 32-bit access.
template <typename Out, unsigned warps = 1, bool relu = false>
__global__ void gemm(const __half *a, const __half *b, Out *out,
                     int n, int k, float scale) {
  const int lane = warps == 1 ? threadIdx.x : threadIdx.x % 32;
  const int group = lane / 4;
  const int pair = (threadIdx.x % 4) * 2;
  const int col = (blockIdx.x * warps + (warps == 1 ? 0 : threadIdx.x / 32)) * 8;
  a += blockIdx.y * M * k;
  out += blockIdx.y * M * n;
  const __half *a0 = a + group * k + pair;
  const __half *a1 = a0 + 8 * k;
  const __half *b0 = b + (col + group) * k + pair;
  float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
  for (int offset = 0; offset < k; offset += 16) {
    unsigned a00 = half_pair(a0 + offset);
    unsigned a10 = half_pair(a1 + offset);
    unsigned a01 = half_pair(a0 + offset + 8);
    unsigned a11 = half_pair(a1 + offset + 8);
    unsigned b00 = half_pair(b0 + offset);
    unsigned b01 = half_pair(b0 + offset + 8);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a00), "r"(a10), "r"(a01), "r"(a11), "r"(b00), "r"(b01));
  }
  auto *row0 = out + group * n + col + pair;
  auto *row1 = row0 + 8 * n;
  if constexpr (relu) {
    c0 = fmaxf(c0, 0);
    c1 = fmaxf(c1, 0);
    c2 = fmaxf(c2, 0);
    c3 = fmaxf(c3, 0);
  }
  row0[0] = Out(c0 * scale);
  row0[1] = Out(c1 * scale);
  row1[0] = Out(c2 * scale);
  row1[1] = Out(c3 * scale);
}

inline std::vector<__half> matrix(std::size_t count, uint32_t seed,
                                  float scale) {
  std::vector<__half> out(count);
  uint32_t random = seed;
  for (auto &value : out) {
    random = random * 1664525u + 1013904223u;
    value = __float2half((int(random >> 28) - 8) * scale);
  }
  return out;
}

inline std::vector<float> fp32(const std::vector<__half> &half) {
  std::vector<float> result(half.size());
  std::transform(half.begin(), half.end(), result.begin(),
                 [](auto value) { return __half2float(value); });
  return result;
}

inline std::vector<float> cpu_gemm(const std::vector<float> &a,
                                    const std::vector<float> &b,
                                    int n, int k, float scale = 1) {
  std::vector<float> out(M * n);
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, n, k, scale,
              a.data(), k, b.data(), k, 0, out.data(), n);
  return out;
}

inline void verify_matrix(const std::vector<float> &actual,
                          const std::vector<float> &expected) {
  float max_error = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    float error = std::abs(actual[i] - expected[i]);
    require(std::isfinite(error) && error <= 1e-3f + 2e-5f * std::abs(expected[i]),
            "matrix mismatch");
    max_error = std::max(max_error, error);
  }
  std::printf("MATRIX max_abs_error=%.9g elements=%zu\n", max_error,
              expected.size());
}
