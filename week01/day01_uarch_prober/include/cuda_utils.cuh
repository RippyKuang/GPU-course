#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err__ = (call);                                                \
    if (err__ != cudaSuccess) {                                                \
      std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n", __FILE__,         \
                   __LINE__, #call, cudaGetErrorString(err__));                \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

// Modeled on CUTLASS profiler's L2 cache scrubbing strategy (cutlass/tools/profiler):
// Allocate a buffer significantly larger than the GPU's L2 capacity (>= 4x L2,
// floored at 128 MiB to defeat Ada's 24-32 MiB L2) and stream writes across it
// before cold-cache latency or DRAM bandwidth measurements.
class L2CacheFlusher {
 public:
  explicit L2CacheFlusher(int device = 0) : device_(device) {
    int l2_bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device_));
    const size_t min_bytes = 128ULL * 1024ULL * 1024ULL;
    const size_t four_x_l2 = 4ULL * static_cast<size_t>(l2_bytes > 0 ? l2_bytes : 0);
    flush_bytes_ = std::max(min_bytes, four_x_l2);
    CUDA_CHECK(cudaMalloc(&d_buf_, flush_bytes_));
  }

  ~L2CacheFlusher() {
    if (d_buf_ != nullptr) {
      cudaFree(d_buf_);
      d_buf_ = nullptr;
    }
  }

  L2CacheFlusher(const L2CacheFlusher&) = delete;
  L2CacheFlusher& operator=(const L2CacheFlusher&) = delete;

  void flush(cudaStream_t stream = 0) {
    ++pass_;
    CUDA_CHECK(cudaMemsetAsync(d_buf_, static_cast<int>(pass_ & 0xFFu), flush_bytes_, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  size_t bytes() const { return flush_bytes_; }

 private:
  int device_ = 0;
  size_t flush_bytes_ = 0;
  uint32_t pass_ = 0;
  void* d_buf_ = nullptr;
};
