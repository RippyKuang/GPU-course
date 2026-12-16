#include "cuda_utils.cuh"

#include <cstdio>
#include <cstring>

namespace {

int cores_per_sm_for_cc(int major, int minor) {
  if (major == 7 && minor == 0) return 64;   // Volta
  if (major == 7 && minor == 5) return 64;   // Turing
  if (major == 8 && minor == 0) return 64;   // Ampere GA100
  if (major == 8 && minor == 6) return 128;  // Ampere GA10x (RTX 3090)
  if (major == 8 && minor == 9) return 128;  // Ada Lovelace (RTX 4060)
  if (major == 9 && minor == 0) return 128;  // Hopper (H100)
  if (major == 10 && minor == 0) return 128; // Blackwell
  return 128;
}

__global__ void low_reg_probe_kernel(float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = out[idx] * 1.0001f + 0.5f;
  }
}

// Intentionally creates live register pressure (~48-64 regs/thread) to expose
// the register-file Occupancy Performance Cliff discussed in PMPP 5th Ch. 4.7.
__global__ void high_reg_probe_kernel(float* out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  float v[36];
#pragma unroll
  for (int i = 0; i < 36; ++i) {
    v[i] = static_cast<float>(idx + i) * 0.01f;
  }
  for (int step = 0; step < 4; ++step) {
#pragma unroll
    for (int i = 0; i < 36; ++i) {
      v[i] = v[i] * 1.01f + v[(i + 7) % 36] * 0.99f + static_cast<float>(step);
    }
  }
  float acc = 0.0f;
#pragma unroll
  for (int i = 0; i < 36; ++i) {
    acc += v[i];
  }
  if (idx < n) {
    out[idx] = acc;
  }
}

void print_occupancy_table(const char* label, const void* kernel_ptr,
                           const cudaDeviceProp& prop, int max_blocks_per_sm) {
  cudaFuncAttributes attr{};
  CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel_ptr));

  const int max_threads_sm = prop.maxThreadsPerMultiProcessor;
  const int max_warps_sm = max_threads_sm / prop.warpSize;
  const int regs_per_sm = prop.regsPerMultiprocessor;

  std::printf("\n--- Occupancy Cliff Sweep: %s ---\n", label);
  std::printf("Kernel attributes: numRegs=%d regs/thread, staticSmem=%zu B, localMem=%zu B\n",
              attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes);
  std::printf("| BlockSize | Warps/Blk | ActiveBlks/SM | ActiveWarps/SM | Occupancy | Primary Limiter |\n");
  std::printf("|----------:|----------:|--------------:|---------------:|----------:|-----------------|\n");

  const int block_sizes[] = {32, 64, 128, 256, 512, 768, 1024};
  for (int bs : block_sizes) {
    int active_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, kernel_ptr, bs, 0));
    const int warps_per_blk = (bs + prop.warpSize - 1) / prop.warpSize;
    const int active_warps = active_blocks * warps_per_blk;
    const double occ_pct = 100.0 * static_cast<double>(active_warps) / static_cast<double>(max_warps_sm);

    const int blk_limit_by_threads = max_threads_sm / bs;
    const int regs_per_blk_est = bs * attr.numRegs;
    const int blk_limit_by_regs = (regs_per_blk_est > 0) ? (regs_per_sm / regs_per_blk_est) : max_blocks_per_sm;

    const char* limiter = "Max Threads/SM (Full)";
    if (active_warps < max_warps_sm) {
      if (active_blocks == max_blocks_per_sm && max_blocks_per_sm < blk_limit_by_threads &&
          max_blocks_per_sm <= blk_limit_by_regs) {
        limiter = "Block Slots/SM";
      } else if (blk_limit_by_regs <= active_blocks) {
        limiter = "Register File/SM (Cliff)";
      } else if (max_threads_sm % bs != 0 && active_blocks == blk_limit_by_threads) {
        limiter = "Thread-Slot Divisibility Cliff";
      } else {
        limiter = "Register Allocation Granularity / SM";
      }
    }

    std::printf("| %9d | %9d | %13d | %7d / %4d | %8.1f%% | %-32s |\n",
                bs, warps_per_blk, active_blocks, active_warps, max_warps_sm, occ_pct, limiter);
  }
}

}  // namespace

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));

  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

  int core_clock_khz = 0;
  int mem_clock_khz = 0;
  int mem_bus_bits = 0;
  int l2_bytes = 0;
  int max_blocks_sm = 0;
  int max_smem_optin = 0;

  CUDA_CHECK(cudaDeviceGetAttribute(&core_clock_khz, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&mem_bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_blocks_sm, cudaDevAttrMaxBlocksPerMultiprocessor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));

  const int cores_per_sm = cores_per_sm_for_cc(prop.major, prop.minor);
  const int total_cores = prop.multiProcessorCount * cores_per_sm;
  const int max_warps_sm = prop.maxThreadsPerMultiProcessor / prop.warpSize;
  const double peak_bw_gbs =
      2.0 * (static_cast<double>(mem_clock_khz) * 1e3) * (static_cast<double>(mem_bus_bits) / 8.0) / 1e9;

  std::printf("==================================================================\n");
  std::printf("  Day 01 GPU Microarchitecture Inspector (PMPP Ch.4.8)\n");
  std::printf("==================================================================\n");
  std::printf("Device Name                   : %s\n", prop.name);
  std::printf("Compute Capability            : sm_%d%d\n", prop.major, prop.minor);
  std::printf("SM Count                      : %d SMs (%d CUDA cores/SM, %d total)\n",
              prop.multiProcessorCount, cores_per_sm, total_cores);
  std::printf("SM Sub-partitions (4-way)     : 4 Processing Blocks/SM (~%d FP32 cores + 1 Warp Scheduler each)\n",
              cores_per_sm / 4);
  std::printf("Core Boost Clock              : %.2f MHz\n", core_clock_khz / 1e3);
  std::printf("Warp Size                     : %d threads\n", prop.warpSize);
  std::printf("Max Threads / SM              : %d threads (%d warps/SM)\n",
              prop.maxThreadsPerMultiProcessor, max_warps_sm);
  std::printf("Max Blocks / SM               : %d blocks\n", max_blocks_sm);
  std::printf("Max Threads / Block           : %d threads\n", prop.maxThreadsPerBlock);
  std::printf("Registers / SM                : %d (32-bit regs)\n", prop.regsPerMultiprocessor);
  std::printf("Registers / Block             : %d (32-bit regs)\n", prop.regsPerBlock);
  std::printf("Shared Memory / SM            : %.1f KiB\n", prop.sharedMemPerMultiprocessor / 1024.0);
  std::printf("Shared Memory / Block (optin) : %.1f KiB (default %.1f KiB)\n",
              max_smem_optin / 1024.0, prop.sharedMemPerBlock / 1024.0);
  std::printf("L2 Cache Size                 : %d bytes (%.2f MiB)\n",
              l2_bytes, l2_bytes / (1024.0 * 1024.0));
  std::printf("Global Memory (VRAM)          : %.2f GiB (%zu bytes)\n",
              prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0), prop.totalGlobalMem);
  std::printf("Memory Bus & Clock            : %d-bit @ %.1f MHz (DDR effective %.1f Gbps/pin)\n",
              mem_bus_bits, mem_clock_khz / 1e3, 2.0 * mem_clock_khz / 1e6);
  std::printf("Theoretical Peak DRAM BW      : %.2f GB/s\n", peak_bw_gbs);

  print_occupancy_table("Low-Register Kernel (Block-Slot & Divisibility Cliffs)",
                        reinterpret_cast<const void*>(low_reg_probe_kernel), prop, max_blocks_sm);
  print_occupancy_table("High-Register Kernel (Register-File Performance Cliff)",
                        reinterpret_cast<const void*>(high_reg_probe_kernel), prop, max_blocks_sm);

  // Wave Quantization calculation on this GPU for block_size = 256 (low-reg kernel)
  int active_blocks_256 = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &active_blocks_256, reinterpret_cast<const void*>(low_reg_probe_kernel), 256, 0));
  const int full_wave_blocks = prop.multiProcessorCount * active_blocks_256;
  std::printf("\n--- Wave Quantization Tail-Effect Snapshot (PMPP Ch.4.3) ---\n");
  std::printf("With blockSize=256 on %s (%d SMs x %d active blocks/SM):\n",
              prop.name, prop.multiProcessorCount, active_blocks_256);
  std::printf("  * 1 full wave  = %d blocks (100.0%% wave utilization)\n", full_wave_blocks);
  std::printf("  * %d blocks    = 1 full wave + 1 tail block -> 2 waves -> %.1f%% avg SM utilization!\n",
              full_wave_blocks + 1,
              100.0 * static_cast<double>(full_wave_blocks + 1) / static_cast<double>(2 * full_wave_blocks));

  return 0;
}
