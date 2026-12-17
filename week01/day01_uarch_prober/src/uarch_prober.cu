#include "cuda_utils.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Day 01 Core Mission (Completed + Dual-Chain MLP Variant Archived):
//   1. pchase_single_chain_kernel: 单线程单链指针追逐 (TLP=1, MLP=1)，精确测量
//      L1 / L2 / GDDR6(X) DRAM 与大步长 TLB Miss 的真实物理延迟（Cycles）。
//   2. pchase_dual_chain_kernel  : 单线程双链并发追逐 (TLP=1, MLP=2)，验证单个线程
//      在无数据依赖时重叠发射两条 LDG 指令，将单次读取有效等待周期砍半。
// ============================================================================

namespace {

__global__ void pchase_single_chain_kernel(const uint32_t* __restrict__ chase_buf,
                                           int warmup_iters,
                                           int measure_iters,
                                           uint32_t* __restrict__ out_sink,
                                           uint64_t* __restrict__ out_total_cycles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  uint32_t idx = 0;

#pragma unroll 1
  for (int i = 0; i < warmup_iters; ++i) {
    idx = chase_buf[idx];
  }

  // 0 开销编译器封条：禁止把起始秒表挪到预热循环之前
  asm volatile("" : "+r"(idx) :: "memory");
  uint64_t start = clock64();

#pragma unroll 1
  for (int i = 0; i < measure_iters; ++i) {
    idx = chase_buf[idx];
  }

  // 先把最终 idx 写回全局内存（防 -O3 删循环 + 逼硬件记分牌等待最后一次 LDG 返回），再按结束秒表
  *out_sink = idx;
  asm volatile("" : "+r"(idx) :: "memory");
  uint64_t stop = clock64();

  *out_total_cycles = stop - start;
}

__global__ void pchase_dual_chain_kernel(const uint32_t* __restrict__ chase_buf,
                                         int warmup_iters,
                                         int lead_steps,
                                         int measure_iters,
                                         uint32_t* __restrict__ out_sink,
                                         uint64_t* __restrict__ out_total_cycles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  uint32_t idx = 0;

#pragma unroll 1
  for (int i = 0; i < warmup_iters; ++i) {
    idx = chase_buf[idx];
  }

  // 左手 idx0 与右手 idx1 在单环上拉开 lead_steps（半圈），确保两条链访问完全不重叠的缓存行
  uint32_t idx0 = idx;
  uint32_t idx1 = idx;
#pragma unroll 1
  for (int i = 0; i < lead_steps; ++i) {
    idx1 = chase_buf[idx1];
  }

  asm volatile("" : "+r"(idx0), "+r"(idx1) :: "memory");
  uint64_t start = clock64();

#pragma unroll 1
  for (int i = 0; i < measure_iters; ++i) {
    idx0 = chase_buf[idx0];
    idx1 = chase_buf[idx1];
  }

  *out_sink = idx0 + idx1;
  asm volatile("" : "+r"(idx0), "+r"(idx1) :: "memory");
  uint64_t stop = clock64();

  *out_total_cycles = stop - start;
}

std::string format_bytes(size_t bytes) {
  char buf[64];
  if (bytes >= (1ULL << 20)) {
    std::snprintf(buf, sizeof(buf), "%zu MiB", bytes >> 20);
  } else if (bytes >= (1ULL << 10)) {
    std::snprintf(buf, sizeof(buf), "%zu KiB", bytes >> 10);
  } else {
    std::snprintf(buf, sizeof(buf), "%zu B", bytes);
  }
  return std::string(buf);
}

// Sattolo 单环随机洗牌：在 num_slots 个 128B 缓存行槽位上生成唯一随机哈密顿环，防止硬件顺序预取
std::vector<uint32_t> build_sattolo_ring(size_t working_set_bytes, size_t stride_bytes) {
  const size_t array_elems = working_set_bytes / sizeof(uint32_t);
  const size_t stride_elems = stride_bytes / sizeof(uint32_t);
  const size_t num_slots = working_set_bytes / stride_bytes;

  std::vector<uint32_t> perm(num_slots);
  for (size_t i = 0; i < num_slots; ++i) {
    perm[i] = static_cast<uint32_t>(i);
  }

  std::mt19937 rng(42);
  for (size_t i = num_slots - 1; i > 0; --i) {
    std::uniform_int_distribution<size_t> dist(0, i - 1);
    std::swap(perm[i], perm[dist(rng)]);
  }

  std::vector<uint32_t> ring(array_elems, 0u);
  for (size_t slot = 0; slot < num_slots; ++slot) {
    ring[slot * stride_elems] = static_cast<uint32_t>(perm[slot] * stride_elems);
  }
  return ring;
}

// 固定步长顺序环：用于暴露 32B Sector 命中、128B Cache Line 与大跨度页表 TLB 行为
std::vector<uint32_t> build_stride_ring(size_t working_set_bytes, size_t stride_bytes) {
  const size_t array_elems = working_set_bytes / sizeof(uint32_t);
  const size_t stride_elems = stride_bytes / sizeof(uint32_t);
  std::vector<uint32_t> ring(array_elems, 0u);
  for (size_t i = 0; i < array_elems; i += stride_elems) {
    ring[i] = static_cast<uint32_t>((i + stride_elems) % array_elems);
  }
  return ring;
}

double run_single_chain_probe(const std::vector<uint32_t>& h_ring,
                              int warmup_iters,
                              int measure_iters,
                              L2CacheFlusher& flusher,
                              uint32_t* d_sink,
                              uint64_t* d_cycles) {
  const size_t bytes = h_ring.size() * sizeof(uint32_t);
  uint32_t* d_buf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf, bytes));
  CUDA_CHECK(cudaMemcpy(d_buf, h_ring.data(), bytes, cudaMemcpyHostToDevice));

  flusher.flush();

  pchase_single_chain_kernel<<<1, 1>>>(d_buf, warmup_iters, measure_iters, d_sink, d_cycles);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  uint64_t total_cycles = 0;
  CUDA_CHECK(cudaMemcpy(&total_cycles, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_buf));

  return static_cast<double>(total_cycles) / static_cast<double>(measure_iters);
}

double run_dual_chain_probe(const std::vector<uint32_t>& h_ring,
                            int warmup_iters,
                            int lead_steps,
                            int measure_iters,
                            L2CacheFlusher& flusher,
                            uint32_t* d_sink,
                            uint64_t* d_cycles) {
  const size_t bytes = h_ring.size() * sizeof(uint32_t);
  uint32_t* d_buf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf, bytes));
  CUDA_CHECK(cudaMemcpy(d_buf, h_ring.data(), bytes, cudaMemcpyHostToDevice));

  flusher.flush();

  pchase_dual_chain_kernel<<<1, 1>>>(d_buf, warmup_iters, lead_steps, measure_iters, d_sink, d_cycles);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  uint64_t total_cycles = 0;
  CUDA_CHECK(cudaMemcpy(&total_cycles, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_buf));

  return static_cast<double>(total_cycles) / static_cast<double>(measure_iters);
}

}  // namespace

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  int core_clock_khz = 0;
  int l2_bytes = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));

  L2CacheFlusher flusher(dev);

  uint32_t* d_sink = nullptr;
  uint64_t* d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(uint64_t)));

  std::printf("==========================================================================\n");
  std::printf("  Day 01 Microarchitecture Latency Prober (clock64() Pointer Chasing)\n");
  std::printf("==========================================================================\n");
  std::printf("GPU           : %s (sm_%d%d, L2=%.2f MiB, Boost=%.1f MHz)\n",
              prop.name, prop.major, prop.minor, l2_bytes / (1024.0 * 1024.0), core_clock_khz / 1e3);
  std::printf("L2 Flusher    : %.1f MiB scrub buffer (CUTLASS profiler pattern)\n\n",
              flusher.bytes() / (1024.0 * 1024.0));

  // --------------------------------------------------------------------------
  // Experiment A: Working-Set Sweep (Single-Chain Pure Latency: L1 -> L2 -> DRAM)
  // --------------------------------------------------------------------------
  std::printf("### Experiment A: Working-Set Sweep (Single-Chain 128B Random Ring, MLP=1)\n");
  std::printf("| Working Set | Slots (128B) | Latency (Cycles) | Est. Latency (ns) | RTX 3090 Ref | Regime Hint |\n");
  std::printf("|------------:|-------------:|-----------------:|------------------:|-------------:|-------------|\n");

  const size_t ws_sizes[] = {
      8ULL << 10,    16ULL << 10,   32ULL << 10,   64ULL << 10,   128ULL << 10,
      256ULL << 10,  512ULL << 10,  1ULL << 20,    2ULL << 20,    4ULL << 20,
      8ULL << 20,    16ULL << 20,   24ULL << 20,   32ULL << 20,   48ULL << 20,
      64ULL << 20,   128ULL << 20,  256ULL << 20,
  };

  for (size_t ws : ws_sizes) {
    const size_t stride = 128ULL;
    const size_t num_slots = ws / stride;
    const int warmup_iters = static_cast<int>(std::min<size_t>(std::max<size_t>(num_slots * 2, 2048), 524288));
    const int measure_iters = (ws >= (64ULL << 20)) ? 32768 : 65536;

    auto ring = build_sattolo_ring(ws, stride);
    const double cycles = run_single_chain_probe(ring, warmup_iters, measure_iters, flusher, d_sink, d_cycles);
    const double ns = cycles / (static_cast<double>(core_clock_khz) * 1e-6);

    const char* regime = "DRAM (+ TLB)";
    if (cycles < 65.0) {
      regime = "L1D Cache Hit";
    } else if (cycles < 350.0) {
      regime = "L2 Cache Hit";
    }

    std::printf("| %11s | %12zu | %16.2f | %17.2f | %12s | %-13s |\n",
                format_bytes(ws).c_str(), num_slots, cycles, ns, "TBD (3090)", regime);
  }

  // --------------------------------------------------------------------------
  // Experiment B: Stride / TLB Sweep on Fixed 256 MiB Buffer (Single-Chain)
  // --------------------------------------------------------------------------
  const size_t tlb_ws = 256ULL << 20;
  std::printf("\n### Experiment B: Stride & TLB Sweep (Fixed %s Buffer, Sequential Stride Ring)\n",
              format_bytes(tlb_ws).c_str());
  std::printf("| Stride | Distinct Touched Lines | Latency (Cycles) | Est. Latency (ns) | Observation Target |\n");
  std::printf("|-------:|-----------------------:|-----------------:|------------------:|--------------------|\n");

  const size_t strides[] = {
      16ULL,       32ULL,       64ULL,       128ULL,      256ULL,
      1ULL << 10,  4ULL << 10,  16ULL << 10, 64ULL << 10, 2ULL << 20,
  };

  for (size_t stride : strides) {
    const size_t lines = tlb_ws / stride;
    const int warmup_iters = 4096;
    const int measure_iters = 32768;

    auto ring = build_stride_ring(tlb_ws, stride);
    const double cycles = run_single_chain_probe(ring, warmup_iters, measure_iters, flusher, d_sink, d_cycles);
    const double ns = cycles / (static_cast<double>(core_clock_khz) * 1e-6);

    const char* target = "DRAM + Page/TLB Walk";
    if (stride <= 32ULL) {
      target = "Same 32B L1 Sector";
    } else if (stride <= 128ULL) {
      target = "128B Cache Line / L2 Prefetch";
    } else if (stride < (4ULL << 10)) {
      target = "Sub-page Stride";
    } else if (stride == (4ULL << 10)) {
      target = "4 KiB OS/GPU Page Boundary";
    } else if (stride == (2ULL << 20)) {
      target = "2 MiB Large-Page Ring (128 stops)";
    }

    std::printf("| %6s | %22zu | %16.2f | %17.2f | %-33s |\n",
                format_bytes(stride).c_str(), lines, cycles, ns, target);
  }

  // --------------------------------------------------------------------------
  // Experiment C (Variant 1): Single-Thread MLP=1 vs MLP=2 (Dual-Chain Overlap)
  // --------------------------------------------------------------------------
  std::printf("\n### Experiment C (Variant 1): Single-Thread MLP=1 vs MLP=2 Overlap\n");
  std::printf("| Working Set | 1-Chain (Cycles/Load) | 2-Chain (Cycles/Iter, 2 Loads) | 2-Chain (Cycles/Load) | Throughput Gain |\n");
  std::printf("|------------:|----------------------:|-------------------------------:|----------------------:|----------------:|\n");

  const size_t mlp_ws_sizes[] = {32ULL << 10, 1ULL << 20, 128ULL << 20};
  for (size_t ws : mlp_ws_sizes) {
    const size_t stride = 128ULL;
    const size_t num_slots = ws / stride;
    const int warmup_iters = static_cast<int>(std::min<size_t>(std::max<size_t>(num_slots * 2, 2048), 262144));
    const int lead_steps = static_cast<int>(num_slots / 2);
    const int measure_iters = 32768;

    auto ring = build_sattolo_ring(ws, stride);
    const double cyc_1 = run_single_chain_probe(ring, warmup_iters, measure_iters, flusher, d_sink, d_cycles);
    const double cyc_2_iter =
        run_dual_chain_probe(ring, warmup_iters, lead_steps, measure_iters, flusher, d_sink, d_cycles);
    const double cyc_2_load = cyc_2_iter * 0.5;
    const double gain = cyc_1 / cyc_2_load;

    std::printf("| %11s | %21.2f | %30.2f | %21.2f | %14.2fx |\n",
                format_bytes(ws).c_str(), cyc_1, cyc_2_iter, cyc_2_load, gain);
  }

  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_cycles));
  return 0;
}
