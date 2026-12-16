#include "cuda_utils.cuh"

#include <cmath>
#include <cstdio>
#include <vector>

// ============================================================================
// Day 01 Scaffold Exercise 1: 3D Grid Linearization & CPU Oracle Discipline
// References:
//   * CUDA for LLMs (C4LLM) Ch. 2.6 (pp. 29-33) & Ch. 3.1 (pp. 34-40)
//   * PMPP 5th Ed. Ch. 4.4 (pp. 75-76): 3D block -> linear warp mapping (x fastest)
//
// Operation:
//   C[z, y, x] = alpha * A[z, y, x] + beta * B[z, y, x]
//   Row-major memory layout: index = z * (H * W) + y * W + x
// ============================================================================

namespace {

constexpr float kSentinel = -9999.0f;

// Ground-truth single-threaded CPU Oracle (C4LLM Ch. 3.1 mantra: CPU -> GPU -> Verify)
void tensor_affine_3d_cpu(const float* A, const float* B, float* C,
                          int D, int H, int W, float alpha, float beta) {
  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const int idx = z * (H * W) + y * W + x;
        C[idx] = alpha * A[idx] + beta * B[idx];
      }
    }
  }
}

__global__ void tensor_affine_3d_kernel(const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C,
                                        int D, int H, int W,
                                        float alpha, float beta) {
  // --------------------------------------------------------------------------
  // TODO(Day01-Ex1a): Implement 3D global indexing, boundary check, and affine op
  //
  // Hints:
  //   1. Map threadIdx.x / blockIdx.x to the contiguous innermost axis `x` (width W)
  //      so consecutive lanes within a 32-thread warp access adjacent memory addresses!
  //        int x = blockIdx.x * blockDim.x + threadIdx.x;
  //        int y = blockIdx.y * blockDim.y + threadIdx.y;
  //        int z = blockIdx.z * blockDim.z + threadIdx.z;
  //   2. Guard all three dimensions: if (x < W && y < H && z < D)
  //   3. Flatten row-major 3D coordinates: int idx = z * (H * W) + y * W + x;
  //   4. Compute: C[idx] = alpha * A[idx] + beta * B[idx];
  // --------------------------------------------------------------------------
  (void)A;
  (void)B;
  (void)C;
  (void)D;
  (void)H;
  (void)W;
  (void)alpha;
  (void)beta;
}

void launch_tensor_affine_3d(const float* d_A, const float* d_B, float* d_C,
                             int D, int H, int W, float alpha, float beta) {
  // --------------------------------------------------------------------------
  // TODO(Day01-Ex1b): Configure 3D block & ceiling-division 3D grid
  //
  // Hints:
  //   1. Choose a 3D block whose total threads = bx * by * bz is a multiple of 32
  //      and <= 1024 (and ideally divides SM thread slots cleanly, e.g., 256 threads):
  //        dim3 block(16, 8, 2);  // 16 * 8 * 2 = 256 threads/block
  //   2. Compute ceiling division along x=W, y=H, z=D:
  //        dim3 grid((W + block.x - 1) / block.x,
  //                  (H + block.y - 1) / block.y,
  //                  (D + block.z - 1) / block.z);
  //   3. Launch tensor_affine_3d_kernel<<<grid, block>>>(...);
  // --------------------------------------------------------------------------
  dim3 block(1, 1, 1);
  dim3 grid(1, 1, 1);
  tensor_affine_3d_kernel<<<grid, block>>>(d_A, d_B, d_C, D, H, W, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int main() {
  // Deliberately prime / non-power-of-two dimensions to test ceiling division
  // and 3D out-of-bounds guards along every axis.
  const int D = 19;
  const int H = 131;
  const int W = 259;
  const size_t N = static_cast<size_t>(D) * H * W;
  const size_t bytes = N * sizeof(float);
  const float alpha = 1.75f;
  const float beta = -0.35f;

  std::vector<float> h_A(N), h_B(N), h_C_oracle(N), h_C_gpu(N, kSentinel);
  for (size_t i = 0; i < N; ++i) {
    h_A[i] = static_cast<float>((i * 1315423911ULL) % 1000) * 0.01f - 5.0f;
    h_B[i] = static_cast<float>((i * 2654435761ULL) % 1000) * 0.01f - 5.0f;
  }

  // Step 1: Compute CPU Oracle ground truth
  tensor_affine_3d_cpu(h_A.data(), h_B.data(), h_C_oracle.data(), D, H, W, alpha, beta);

  // Step 2: Allocate GPU buffers and launch kernel
  float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
  CUDA_CHECK(cudaMalloc(&d_A, bytes));
  CUDA_CHECK(cudaMalloc(&d_B, bytes));
  CUDA_CHECK(cudaMalloc(&d_C, bytes));

  CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_C, h_C_gpu.data(), bytes, cudaMemcpyHostToDevice));

  launch_tensor_affine_3d(d_A, d_B, d_C, D, H, W, alpha, beta);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(h_C_gpu.data(), d_C, bytes, cudaMemcpyDeviceToHost));

  // Step 3: Verify GPU output element-by-element against CPU Oracle
  size_t untouched_count = 0;
  size_t mismatch_count = 0;
  float max_abs_err = 0.0f;
  int first_z = -1, first_y = -1, first_x = -1;
  float first_gpu = 0.0f, first_ref = 0.0f;

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t idx = static_cast<size_t>(z) * (H * W) + static_cast<size_t>(y) * W + x;
        if (h_C_gpu[idx] == kSentinel) {
          ++untouched_count;
        }
        const float err = std::fabs(h_C_gpu[idx] - h_C_oracle[idx]);
        if (err > max_abs_err) max_abs_err = err;
        if (err > 1e-5f) {
          if (mismatch_count == 0) {
            first_z = z;
            first_y = y;
            first_x = x;
            first_gpu = h_C_gpu[idx];
            first_ref = h_C_oracle[idx];
          }
          ++mismatch_count;
        }
      }
    }
  }

  std::printf("==================================================================\n");
  std::printf("  Day 01 Ex01: 3D Tensor Affine (D=%d, H=%d, W=%d, N=%zu)\n", D, H, W, N);
  std::printf("==================================================================\n");
  if (untouched_count == N) {
    std::printf("[TODO PENDING] Output buffer untouched.\n");
    std::printf("Please complete TODO(Day01-Ex1a) and TODO(Day01-Ex1b) in src/ex01_3d_oracle.cu,\n");
    std::printf("rebuild, and rerun ./build/ex01_3d_oracle.\n");
  } else if (mismatch_count > 0) {
    std::printf("[FAIL] %zu / %zu elements mismatched (max_abs_err=%.6g, untouched=%zu)\n",
                mismatch_count, N, max_abs_err, untouched_count);
    std::printf("  First mismatch at (z=%d, y=%d, x=%d): gpu=%.6f vs oracle=%.6f\n",
                first_z, first_y, first_x, first_gpu, first_ref);
  } else {
    std::printf("[PASS] All %zu elements match CPU Oracle! max_abs_err = %.3e\n", N, max_abs_err);
  }

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}
