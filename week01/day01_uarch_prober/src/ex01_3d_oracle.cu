#include "cuda_utils.cuh"

#include <cmath>
#include <cstdio>
#include <vector>

// ============================================================================
// Day 01 Exercise 1 (Completed): 3D Grid Linearization & CPU Oracle Discipline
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

// Ground-truth single-threaded CPU Oracle (C4LLM Ch. 3.1: CPU -> GPU -> Verify)
void tensor_affine_3d_cpu(const float* A, const float* B, float* C,
                          int D, int H, int W, float alpha, float beta) {
  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t idx = static_cast<size_t>(z) * (H * W) + static_cast<size_t>(y) * W + x;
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
  // x 绑定最内层连续维度 W，保证同 Warp 相邻 threadIdx.x 合并访存 (Memory Coalescing)
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int z = blockIdx.z * blockDim.z + threadIdx.z;

  if (x < W && y < H && z < D) {
    const size_t idx = static_cast<size_t>(z) * (H * W) + static_cast<size_t>(y) * W + x;
    C[idx] = alpha * A[idx] + beta * B[idx];
  }
}

void launch_tensor_affine_3d(const float* d_A, const float* d_B, float* d_C,
                             int D, int H, int W, float alpha, float beta) {
  // 16 * 8 * 2 = 256 线程/小队（8 个 Warp，喂满 SM 全部 4 个子分区，4060/3090 上座率 100%）
  dim3 block(16, 8, 2);
  dim3 grid((W + block.x - 1) / block.x,
            (H + block.y - 1) / block.y,
            (D + block.z - 1) / block.z);
  tensor_affine_3d_kernel<<<grid, block>>>(d_A, d_B, d_C, D, H, W, alpha, beta);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace

int main() {
  // 故意选用非 2 次幂素数/奇数尺寸，全面检验三个维度的向上取整与越界保护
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

  tensor_affine_3d_cpu(h_A.data(), h_B.data(), h_C_oracle.data(), D, H, W, alpha, beta);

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

  size_t mismatch_count = 0;
  float max_abs_err = 0.0f;
  int first_z = -1, first_y = -1, first_x = -1;
  float first_gpu = 0.0f, first_ref = 0.0f;

  for (int z = 0; z < D; ++z) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const size_t idx = static_cast<size_t>(z) * (H * W) + static_cast<size_t>(y) * W + x;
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
  if (mismatch_count > 0) {
    std::printf("[FAIL] %zu / %zu elements mismatched (max_abs_err=%.6g)\n",
                mismatch_count, N, max_abs_err);
    std::printf("  First mismatch at (z=%d, y=%d, x=%d): gpu=%.6f vs oracle=%.6f\n",
                first_z, first_y, first_x, first_gpu, first_ref);
    return 1;
  }
  std::printf("[PASS] All %zu elements match CPU Oracle! max_abs_err = %.3e\n", N, max_abs_err);

  CUDA_CHECK(cudaFree(d_A));
  CUDA_CHECK(cudaFree(d_B));
  CUDA_CHECK(cudaFree(d_C));
  return 0;
}
