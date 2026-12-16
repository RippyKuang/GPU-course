#include "cuda_utils.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

// ============================================================================
// Day 01 Core Mission: uarch_prober.cu
// Single-Thread Pointer-Chasing Latency Prober with clock64()
//
// Goal:
//   Measure exact GPU memory-hierarchy latency (in SM clock cycles) for:
//     * L1 Data Cache Hit  (~28-35 cycles)
//     * L2 Cache Hit       (~180-230 cycles)
//     * L2 Miss -> GDDR6/6X DRAM & TLB Miss (>400-600+ cycles)
//
// Why <<<1, 1>>> + Pointer Chasing?
//   GPUs hide latency via massive warp-level parallelism (TLP) and memory-level
//   parallelism (MLP). Launching a single thread with a strict data-dependency
//   chain (`idx = chase_buf[idx]`) forces MLP = 1 and TLP = 1 so every load must
//   physically return before the next load address is known.
// ============================================================================

namespace {

__global__ void pchase_latency_kernel(const uint32_t* __restrict__ chase_buf,
                                      int warmup_iters,
                                      int measure_iters,
                                      uint32_t* __restrict__ out_sink,
                                      uint64_t* __restrict__ out_total_cycles) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;

  // --------------------------------------------------------------------------
  // TODO(Day01-Ex2): Implement the single-thread pointer-chasing latency probe
  //
  // Step-by-step microarchitecture checklist (about 15 lines total):
  //   1. Initialize `uint32_t idx = 0;`
  //
  //   2. Warmup loop (populates L1/L2 cache lines for working sets that fit):
  //        #pragma unroll 1
  //        for (int i = 0; i < warmup_iters; ++i) {
  //          idx = chase_buf[idx];
  //        }
  //
  //   3. Barrier against compiler reordering before reading start timestamp:
  //      Force `idx` to settle before `clock64()` is issued (prevents nvcc from
  //      hoisting `CS2R SR_CLOCKLO` above the warmup loop):
  //        asm volatile("" : "+r"(idx) :: "memory");
  //        uint64_t start = clock64();
  //
  //   4. Measured strict-dependency pointer-chasing loop:
  //        #pragma unroll 1
  //        for (int i = 0; i < measure_iters; ++i) {
  //          idx = chase_buf[idx];
  //        }
  //
  //   5. CRITICAL SCOREBOARD TRAP before reading `stop = clock64()`:
  //      On NVIDIA GPUs, `LDG` sets a scoreboard dependency barrier, but `CS2R`
  //      (`clock64()`) does NOT wait for an in-flight `LDG` unless an instruction
  //      CONSUMES `idx` before `clock64()` executes!
  //      Ensure the final `idx` has actually arrived from L1/L2/DRAM before
  //      sampling `stop`, e.g.:
  //        *out_sink = idx;  // or a real arithmetic consumption of `idx`
  //        asm volatile("" : "+r"(idx) :: "memory");
  //        uint64_t stop = clock64();
  //      (Verify with `./scripts/dump_sass.sh` that the store/consumer waits on
  //      the LDG scoreboard barrier before the second `CS2R`!)
  //
  //   6. Anti-DCE writeback:
  //        *out_sink = idx;
  //        *out_total_cycles = stop - start;
  // --------------------------------------------------------------------------
  (void)chase_buf;
  (void)warmup_iters;
  (void)measure_iters;
  *out_sink = 0;
  *out_total_cycles = 0;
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

// Sattolo's algorithm constructs a single random Hamiltonian cycle over `num_slots`
// cache-line slots spaced by `stride_bytes`, defeating hardware L2 stream prefetchers
// while guaranteeing every slot in the working set is visited once per cycle.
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

// Regular stride ring over a fixed large working set: exposes cache-line sector
// reuse (32B / 128B) and L1/L2 TLB page-walk penalties (4 KiB -> 2 MiB strides).
std::vector<uint32_t> build_stride_ring(size_t working_set_bytes, size_t stride_bytes) {
  const size_t array_elems = working_set_bytes / sizeof(uint32_t);
  const size_t stride_elems = stride_bytes / sizeof(uint32_t);
  std::vector<uint32_t> ring(array_elems, 0u);
  for (size_t i = 0; i < array_elems; i += stride_elems) {
    ring[i] = static_cast<uint32_t>((i + stride_elems) % array_elems);
  }
  return ring;
}

double run_single_probe(const std::vector<uint32_t>& h_ring,
                        int warmup_iters,
                        int measure_iters,
                        L2CacheFlusher& flusher,
                        uint32_t* d_sink,
                        uint64_t* d_cycles) {
  const size_t bytes = h_ring.size() * sizeof(uint32_t);
  uint32_t* d_buf = nullptr;
  CUDA_CHECK(cudaMalloc(&d_buf, bytes));
  CUDA_CHECK(cudaMemcpy(d_buf, h_ring.data(), bytes, cudaMemcpyHostToDevice));

  // Scrub L2 before running so each working-set size starts from a clean state
  flusher.flush();

  pchase_latency_kernel<<<1, 1>>>(d_buf, warmup_iters, measure_iters, d_sink, d_cycles);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  uint64_t total_cycles = 0;
  CUDA_CHECK(cudaMemcpy(&total_cycles, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_buf));

  if (total_cycles == 0) return 0.0;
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

  // Quick check to detect whether the user has implemented pchase_latency_kernel yet
  {
    auto probe = build_sattolo_ring(16ULL * 1024ULL, 128ULL);
    double cyc = run_single_probe(probe, 256, 2048, flusher, d_sink, d_cycles);
    if (cyc <= 0.0) {
      std::printf("[TODO PENDING] pchase_latency_kernel returned 0 cycles.\n");
      std::printf("Please complete TODO(Day01-Ex2) in src/uarch_prober.cu,\n");
      std::printf("rebuild, rerun ./build/uarch_prober, and inspect SASS via ./scripts/dump_sass.sh.\n");
      CUDA_CHECK(cudaFree(d_sink));
      CUDA_CHECK(cudaFree(d_cycles));
      return 0;
    }
  }

  // --------------------------------------------------------------------------
  // Experiment A: Working-Set Sweep (Fixed 128B slot stride + Sattolo random ring)
  // Exposes L1 -> L2 -> GDDR6/GDDR6X DRAM latency staircase cleanly.
  // --------------------------------------------------------------------------
  std::printf("### Experiment A: Working-Set Sweep (128B Cache-Line Random Ring)\n");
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
    // Warm up every slot at least twice up to 32 MiB; cap for very large DRAM sweeps
    const int warmup_iters = static_cast<int>(std::min<size_t>(std::max<size_t>(num_slots * 2, 2048), 524288));
    const int measure_iters = (ws >= (64ULL << 20)) ? 32768 : 65536;

    auto ring = build_sattolo_ring(ws, stride);
    const double cycles = run_single_probe(ring, warmup_iters, measure_iters, flusher, d_sink, d_cycles);
    const double ns = cycles / (static_cast<double>(core_clock_khz) * 1e-6);

    const char* regime = "DRAM (+ TLB)";
    if (cycles < 65.0) {
      regime = "L1D Cache Hit";
    } else if (cycles < 320.0) {
      regime = "L2 Cache Hit";
    }

    std::printf("| %11s | %12zu | %16.2f | %17.2f | %12s | %-13s |\n",
                format_bytes(ws).c_str(), num_slots, cycles, ns, "TBD (3090)", regime);
  }

  // --------------------------------------------------------------------------
  // Experiment B: Stride / TLB Sweep on Fixed 256 MiB Buffer
  // Exposes 32B sector / 128B cache-line reuse and 4 KiB / 2 MiB TLB misses.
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
    const double cycles = run_single_probe(ring, warmup_iters, measure_iters, flusher, d_sink, d_cycles);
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
      target = "2 MiB Large-Page TLB Stress";
    }

    std::printf("| %6s | %22zu | %16.2f | %17.2f | %-28s |\n",
                format_bytes(stride).c_str(), lines, cycles, ns, target);
  }

  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_cycles));
  return 0;
}
