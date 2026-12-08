#include "Gemm.h"

#include <arm_neon.h>

namespace nf {

namespace {

// 4 x 16 tile: rows i..i+3, cols j..j+15
inline void tile4x16(int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, bool acc) noexcept {
    float32x4_t c[4][4];
    for (int r = 0; r < 4; ++r)
        for (int v = 0; v < 4; ++v) c[r][v] = acc ? vld1q_f32(C + r * ldc + v * 4) : vdupq_n_f32(0.0f);
    const float* a0 = A; const float* a1 = A + lda; const float* a2 = A + 2 * lda; const float* a3 = A + 3 * lda;
    for (int k = 0; k < K; ++k) {
        const float* b = B + size_t(k) * size_t(ldb);
        const float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4), b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
        const float x0 = a0[k], x1 = a1[k], x2 = a2[k], x3 = a3[k];
        c[0][0] = vfmaq_n_f32(c[0][0], b0, x0); c[0][1] = vfmaq_n_f32(c[0][1], b1, x0); c[0][2] = vfmaq_n_f32(c[0][2], b2, x0); c[0][3] = vfmaq_n_f32(c[0][3], b3, x0);
        c[1][0] = vfmaq_n_f32(c[1][0], b0, x1); c[1][1] = vfmaq_n_f32(c[1][1], b1, x1); c[1][2] = vfmaq_n_f32(c[1][2], b2, x1); c[1][3] = vfmaq_n_f32(c[1][3], b3, x1);
        c[2][0] = vfmaq_n_f32(c[2][0], b0, x2); c[2][1] = vfmaq_n_f32(c[2][1], b1, x2); c[2][2] = vfmaq_n_f32(c[2][2], b2, x2); c[2][3] = vfmaq_n_f32(c[2][3], b3, x2);
        c[3][0] = vfmaq_n_f32(c[3][0], b0, x3); c[3][1] = vfmaq_n_f32(c[3][1], b1, x3); c[3][2] = vfmaq_n_f32(c[3][2], b2, x3); c[3][3] = vfmaq_n_f32(c[3][3], b3, x3);
    }
    for (int r = 0; r < 4; ++r)
        for (int v = 0; v < 4; ++v) vst1q_f32(C + r * ldc + v * 4, c[r][v]);
}

// 1 x 16 tile
inline void tile1x16(int K, const float* A, const float* B, int ldb, float* C, bool acc) noexcept {
    float32x4_t c0 = acc ? vld1q_f32(C) : vdupq_n_f32(0), c1 = acc ? vld1q_f32(C + 4) : vdupq_n_f32(0);
    float32x4_t c2 = acc ? vld1q_f32(C + 8) : vdupq_n_f32(0), c3 = acc ? vld1q_f32(C + 12) : vdupq_n_f32(0);
    for (int k = 0; k < K; ++k) {
        const float* b = B + size_t(k) * size_t(ldb);
        const float x = A[k];
        c0 = vfmaq_n_f32(c0, vld1q_f32(b), x); c1 = vfmaq_n_f32(c1, vld1q_f32(b + 4), x);
        c2 = vfmaq_n_f32(c2, vld1q_f32(b + 8), x); c3 = vfmaq_n_f32(c3, vld1q_f32(b + 12), x);
    }
    vst1q_f32(C, c0); vst1q_f32(C + 4, c1); vst1q_f32(C + 8, c2); vst1q_f32(C + 12, c3);
}

// 4 x 4 tile
inline void tile4x4(int K, const float* A, int lda, const float* B, int ldb, float* C, int ldc, bool acc) noexcept {
    float32x4_t c0 = acc ? vld1q_f32(C) : vdupq_n_f32(0), c1 = acc ? vld1q_f32(C + ldc) : vdupq_n_f32(0);
    float32x4_t c2 = acc ? vld1q_f32(C + 2 * ldc) : vdupq_n_f32(0), c3 = acc ? vld1q_f32(C + 3 * ldc) : vdupq_n_f32(0);
    for (int k = 0; k < K; ++k) {
        const float32x4_t b = vld1q_f32(B + size_t(k) * size_t(ldb));
        c0 = vfmaq_n_f32(c0, b, A[k]); c1 = vfmaq_n_f32(c1, b, A[lda + k]);
        c2 = vfmaq_n_f32(c2, b, A[2 * lda + k]); c3 = vfmaq_n_f32(c3, b, A[3 * lda + k]);
    }
    vst1q_f32(C, c0); vst1q_f32(C + ldc, c1); vst1q_f32(C + 2 * ldc, c2); vst1q_f32(C + 3 * ldc, c3);
}

inline void scalarCell(int K, const float* A, const float* B, int ldb, float* C, bool acc) noexcept {
    float s = acc ? *C : 0.0f;
    for (int k = 0; k < K; ++k) s += A[k] * B[size_t(k) * size_t(ldb)];
    *C = s;
}

// 1 x 64 tile: 16 independent accumulators keep all FMA pipes busy for M == 1 (GEMV-like) calls
inline void tile1x64(int K, const float* A, const float* B, int ldb, float* C, bool acc) noexcept {
    float32x4_t c[16];
    for (int v = 0; v < 16; ++v) c[v] = acc ? vld1q_f32(C + 4 * v) : vdupq_n_f32(0);
    for (int k = 0; k < K; ++k) {
        const float* b = B + size_t(k) * size_t(ldb);
        const float x = A[k];
        for (int v = 0; v < 16; ++v) c[v] = vfmaq_n_f32(c[v], vld1q_f32(b + 4 * v), x);
    }
    for (int v = 0; v < 16; ++v) vst1q_f32(C + 4 * v, c[v]);
}

} // namespace

void gemm(int M, int N, int K, const float* A, int lda, const float* B, int ldb,
          float* C, int ldc, bool accumulate) noexcept {
    // Process K in cache-friendly chunks so the active B panel stays in L1/L2.
    constexpr int KC = 256;
    for (int k0 = 0; k0 < K; k0 += KC) {
        const int kc = (K - k0) < KC ? (K - k0) : KC;
        const bool acc = accumulate || k0 > 0;
        const float* Ak = A + k0;
        const float* Bk = B + size_t(k0) * size_t(ldb);
        int j = 0;
        if (M == 1)
            for (; j + 64 <= N; j += 64) tile1x64(kc, Ak, Bk + j, ldb, C + j, acc);
        for (; j + 16 <= N; j += 16) {
            int i = 0;
            for (; i + 4 <= M; i += 4) tile4x16(kc, Ak + size_t(i) * lda, lda, Bk + j, ldb, C + size_t(i) * ldc + j, ldc, acc);
            for (; i < M; ++i) tile1x16(kc, Ak + size_t(i) * lda, Bk + j, ldb, C + size_t(i) * ldc + j, acc);
        }
        for (; j + 4 <= N; j += 4) {
            int i = 0;
            for (; i + 4 <= M; i += 4) tile4x4(kc, Ak + size_t(i) * lda, lda, Bk + j, ldb, C + size_t(i) * ldc + j, ldc, acc);
            for (; i < M; ++i)
                for (int jj = j; jj < j + 4; ++jj) scalarCell(kc, Ak + size_t(i) * lda, Bk + jj, ldb, C + size_t(i) * ldc + jj, acc);
        }
        for (; j < N; ++j)
            for (int i = 0; i < M; ++i) scalarCell(kc, Ak + size_t(i) * lda, Bk + j, ldb, C + size_t(i) * ldc + j, acc);
    }
}

void gemvT(int N, int K, const float* x, const float* B, int ldb, float* y, bool accumulate) noexcept {
    gemm(1, N, K, x, K, B, ldb, y, N, accumulate);
}

void gemv(int M, int K, const float* A, int lda, const float* x, float* y, bool accumulate) noexcept {
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        const float* a0 = A + size_t(i) * lda; const float* a1 = a0 + lda; const float* a2 = a1 + lda; const float* a3 = a2 + lda;
        float32x4_t s0 = vdupq_n_f32(0), s1 = vdupq_n_f32(0), s2 = vdupq_n_f32(0), s3 = vdupq_n_f32(0);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
            const float32x4_t xv = vld1q_f32(x + k);
            s0 = vfmaq_f32(s0, vld1q_f32(a0 + k), xv); s1 = vfmaq_f32(s1, vld1q_f32(a1 + k), xv);
            s2 = vfmaq_f32(s2, vld1q_f32(a2 + k), xv); s3 = vfmaq_f32(s3, vld1q_f32(a3 + k), xv);
        }
        float r0 = vaddvq_f32(s0), r1 = vaddvq_f32(s1), r2 = vaddvq_f32(s2), r3 = vaddvq_f32(s3);
        for (; k < K; ++k) { r0 += a0[k] * x[k]; r1 += a1[k] * x[k]; r2 += a2[k] * x[k]; r3 += a3[k] * x[k]; }
        if (accumulate) { y[i] += r0; y[i + 1] += r1; y[i + 2] += r2; y[i + 3] += r3; }
        else { y[i] = r0; y[i + 1] = r1; y[i + 2] = r2; y[i + 3] = r3; }
    }
    for (; i < M; ++i) {
        const float* a = A + size_t(i) * lda;
        float s = 0.0f;
        for (int k = 0; k < K; ++k) s += a[k] * x[k];
        y[i] = accumulate ? y[i] + s : s;
    }
}

} // namespace nf
