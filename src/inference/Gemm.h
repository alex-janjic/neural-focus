#pragma once
// Allocation-free single-threaded SGEMM for the real-time inference path.
//
// Apple's Accelerate cblas_sgemm / vDSP_mmul perform one heap allocation per call for
// M > 1 (measured, see docs/PERFORMANCE.md), which is not acceptable on the audio thread.
// This kernel computes  C[M,N] = A[M,K] * B[K,N] (+ C if accumulate), all row-major,
// using a 4x16 NEON register tile. No allocation, no threads, no locks.
#include <cstddef>

namespace nf {

void gemm(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
          float* C, int ldc, bool accumulate) noexcept;

// y[N] = x[K] * B[K,N] (+ y if accumulate)
void gemvT(int N, int K, const float* x, const float* B, int ldb, float* y, bool accumulate) noexcept;

// y[M] = A[M,K] * x[K] (+ y if accumulate)
void gemv(int M, int K, const float* A, int lda, const float* x, float* y, bool accumulate) noexcept;

} // namespace nf
