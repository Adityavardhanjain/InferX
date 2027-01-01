#include "inferx_kernels.h"
#include "thread_pool.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

#if defined(__x86_64__)

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) noexcept {
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    __m128 shuf = _mm_movehdup_ps(sum128);
    __m128 sums = _mm_add_ps(sum128, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

/* 4x4 register-tiled F32 NT micro-kernel (C = A * B^T):
 * Accumulates 4 rows of A against 4 rows of B simultaneously using 16 YMM registers
 * (all 16 YMM registers on x86_64!). Reuses every loaded A and B vector 4x in registers,
 * hiding FMA latency and cutting L1 cache loads by 4x on compute-bound prefill GEMM.
 */
__attribute__((target("avx2,fma")))
static void gemm_f32_nt_avx2_range(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t n_start,
    size_t n_end
) noexcept {
    // Fast path for memory-bound decode GEMV (M == 1): process 4 output rows at once so A[0, k]
    // is loaded once per 4 B rows, saturating DRAM read bandwidth.
    if (m == 1) {
        size_t j = n_start;
        for (; j + 4 <= n_end; j += 4) {
            const float* b0 = b + (j + 0) * k;
            const float* b1 = b + (j + 1) * k;
            const float* b2 = b + (j + 2) * k;
            const float* b3 = b + (j + 3) * k;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 av = _mm256_loadu_ps(a + p);
                acc0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b0 + p), acc0);
                acc1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b1 + p), acc1);
                acc2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b2 + p), acc2);
                acc3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b3 + p), acc3);
            }
            float s0 = hsum256_ps(acc0);
            float s1 = hsum256_ps(acc1);
            float s2 = hsum256_ps(acc2);
            float s3 = hsum256_ps(acc3);
            for (; p < k; ++p) {
                float av = a[p];
                s0 += av * b0[p];
                s1 += av * b1[p];
                s2 += av * b2[p];
                s3 += av * b3[p];
            }
            c[j + 0] = s0;
            c[j + 1] = s1;
            c[j + 2] = s2;
            c[j + 3] = s3;
        }
        for (; j < n_end; ++j) {
            const float* bj = b + j * k;
            __m256 acc = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + p), _mm256_loadu_ps(bj + p), acc);
            }
            float s = hsum256_ps(acc);
            for (; p < k; ++p) {
                s += a[p] * bj[p];
            }
            c[j] = s;
        }
        return;
    }

    // General prefill GEMM (M > 1): 4x2 register blocking (8 accumulators + 6 operand regs <= 16 YMM)
    // tiled along N in [n_start, n_end) so each thread owns disjoint columns of C.
    size_t i = 0;
    for (; i + 4 <= m; i += 4) {
        const float* a0 = a + (i + 0) * k;
        const float* a1 = a + (i + 1) * k;
        const float* a2 = a + (i + 2) * k;
        const float* a3 = a + (i + 3) * k;

        size_t j = n_start;
        for (; j + 2 <= n_end; j += 2) {
            const float* b0 = b + (j + 0) * k;
            const float* b1 = b + (j + 1) * k;

            __m256 c00 = _mm256_setzero_ps();
            __m256 c01 = _mm256_setzero_ps();
            __m256 c10 = _mm256_setzero_ps();
            __m256 c11 = _mm256_setzero_ps();
            __m256 c20 = _mm256_setzero_ps();
            __m256 c21 = _mm256_setzero_ps();
            __m256 c30 = _mm256_setzero_ps();
            __m256 c31 = _mm256_setzero_ps();

            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 bv0 = _mm256_loadu_ps(b0 + p);
                __m256 bv1 = _mm256_loadu_ps(b1 + p);

                __m256 av0 = _mm256_loadu_ps(a0 + p);
                c00 = _mm256_fmadd_ps(av0, bv0, c00);
                c01 = _mm256_fmadd_ps(av0, bv1, c01);

                __m256 av1 = _mm256_loadu_ps(a1 + p);
                c10 = _mm256_fmadd_ps(av1, bv0, c10);
                c11 = _mm256_fmadd_ps(av1, bv1, c11);

                __m256 av2 = _mm256_loadu_ps(a2 + p);
                c20 = _mm256_fmadd_ps(av2, bv0, c20);
                c21 = _mm256_fmadd_ps(av2, bv1, c21);

                __m256 av3 = _mm256_loadu_ps(a3 + p);
                c30 = _mm256_fmadd_ps(av3, bv0, c30);
                c31 = _mm256_fmadd_ps(av3, bv1, c31);
            }

            float s00 = hsum256_ps(c00), s01 = hsum256_ps(c01);
            float s10 = hsum256_ps(c10), s11 = hsum256_ps(c11);
            float s20 = hsum256_ps(c20), s21 = hsum256_ps(c21);
            float s30 = hsum256_ps(c30), s31 = hsum256_ps(c31);

            for (; p < k; ++p) {
                float bv0 = b0[p], bv1 = b1[p];
                s00 += a0[p] * bv0; s01 += a0[p] * bv1;
                s10 += a1[p] * bv0; s11 += a1[p] * bv1;
                s20 += a2[p] * bv0; s21 += a2[p] * bv1;
                s30 += a3[p] * bv0; s31 += a3[p] * bv1;
            }
            c[(i + 0) * n + (j + 0)] = s00; c[(i + 0) * n + (j + 1)] = s01;
            c[(i + 1) * n + (j + 0)] = s10; c[(i + 1) * n + (j + 1)] = s11;
            c[(i + 2) * n + (j + 0)] = s20; c[(i + 2) * n + (j + 1)] = s21;
            c[(i + 3) * n + (j + 0)] = s30; c[(i + 3) * n + (j + 1)] = s31;
        }
        for (; j < n_end; ++j) {
            const float* bj = b + j * k;
            __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
            __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 bv = _mm256_loadu_ps(bj + p);
                c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + p), bv, c0);
                c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + p), bv, c1);
                c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a2 + p), bv, c2);
                c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a3 + p), bv, c3);
            }
            float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1);
            float s2 = hsum256_ps(c2), s3 = hsum256_ps(c3);
            for (; p < k; ++p) {
                float bv = bj[p];
                s0 += a0[p] * bv; s1 += a1[p] * bv;
                s2 += a2[p] * bv; s3 += a3[p] * bv;
            }
            c[(i + 0) * n + j] = s0;
            c[(i + 1) * n + j] = s1;
            c[(i + 2) * n + j] = s2;
            c[(i + 3) * n + j] = s3;
        }
    }

    for (; i < m; ++i) {
        const float* ai = a + i * k;
        for (size_t j = n_start; j < n_end; ++j) {
            const float* bj = b + j * k;
            __m256 acc = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(ai + p), _mm256_loadu_ps(bj + p), acc);
            }
            float s = hsum256_ps(acc);
            for (; p < k; ++p) {
                s += ai[p] * bj[p];
            }
            c[i * n + j] = s;
        }
    }
}

__attribute__((target("avx2,fma")))
static void gemm_f32_nn_avx2_range(
    const float* a,
    const float* b,
    float* c,
    size_t n,
    size_t k,
    size_t m_start,
    size_t m_end
) noexcept {
    for (size_t i = m_start; i < m_end; ++i) {
        float* ci = c + i * n;
        for (size_t j = 0; j < n; ++j) {
            ci[j] = 0.0f;
        }
        const float* ai = a + i * k;
        for (size_t p = 0; p < k; ++p) {
            float av_s = ai[p];
            __m256 av = _mm256_set1_ps(av_s);
            const float* bp = b + p * n;
            size_t j = 0;
            for (; j + 8 <= n; j += 8) {
                __m256 cv = _mm256_loadu_ps(ci + j);
                __m256 bv = _mm256_loadu_ps(bp + j);
                _mm256_storeu_ps(ci + j, _mm256_fmadd_ps(av, bv, cv));
            }
            for (; j < n; ++j) {
                ci[j] += av_s * bp[j];
            }
        }
    }
}

__attribute__((target("avx2,fma,f16c")))
static inline uint16_t f32_to_f16_hw(float v) noexcept {
    __m128 vf = _mm_set_ss(v);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return static_cast<uint16_t>(_mm_extract_epi16(vh, 0));
}

__attribute__((target("avx2,fma,f16c")))
static inline float f16_to_f32_hw(uint16_t h) noexcept {
    __m128i vh = _mm_set1_epi16(static_cast<short>(h));
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

/* Hardware F16C + AVX2 + FMA NT GEMM/GEMV:
 * Loads 8 x F16 weights directly into 128-bit XMM, upcasts in 1 cycle via `_mm256_cvtph_ps`
 * into 256-bit F32 YMM registers, and accumulates with full F32 FMA precision.
 */
__attribute__((target("avx2,fma,f16c")))
static void gemm_f16_nt_f16c_range(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* c,
    size_t m,
    size_t n,
    size_t k,
    size_t n_start,
    size_t n_end
) noexcept {
    if (m == 1) {
        size_t j = n_start;
        for (; j + 4 <= n_end; j += 4) {
            const uint16_t* b0 = b + (j + 0) * k;
            const uint16_t* b1 = b + (j + 1) * k;
            const uint16_t* b2 = b + (j + 2) * k;
            const uint16_t* b3 = b + (j + 3) * k;

            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + p)));
                __m256 bv0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b0 + p)));
                __m256 bv1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b1 + p)));
                __m256 bv2 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b2 + p)));
                __m256 bv3 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b3 + p)));
                acc0 = _mm256_fmadd_ps(av, bv0, acc0);
                acc1 = _mm256_fmadd_ps(av, bv1, acc1);
                acc2 = _mm256_fmadd_ps(av, bv2, acc2);
                acc3 = _mm256_fmadd_ps(av, bv3, acc3);
            }
            float s0 = hsum256_ps(acc0);
            float s1 = hsum256_ps(acc1);
            float s2 = hsum256_ps(acc2);
            float s3 = hsum256_ps(acc3);
            for (; p < k; ++p) {
                float av = f16_to_f32_hw(a[p]);
                s0 += av * f16_to_f32_hw(b0[p]);
                s1 += av * f16_to_f32_hw(b1[p]);
                s2 += av * f16_to_f32_hw(b2[p]);
                s3 += av * f16_to_f32_hw(b3[p]);
            }
            c[j + 0] = f32_to_f16_hw(s0);
            c[j + 1] = f32_to_f16_hw(s1);
            c[j + 2] = f32_to_f16_hw(s2);
            c[j + 3] = f32_to_f16_hw(s3);
        }
        for (; j < n_end; ++j) {
            const uint16_t* bj = b + j * k;
            __m256 acc = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + p)));
                __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bj + p)));
                acc = _mm256_fmadd_ps(av, bv, acc);
            }
            float s = hsum256_ps(acc);
            for (; p < k; ++p) {
                s += f16_to_f32_hw(a[p]) * f16_to_f32_hw(bj[p]);
            }
            c[j] = f32_to_f16_hw(s);
        }
        return;
    }

    for (size_t i = 0; i < m; ++i) {
        const uint16_t* ai = a + i * k;
        for (size_t j = n_start; j < n_end; ++j) {
            const uint16_t* bj = b + j * k;
            __m256 acc = _mm256_setzero_ps();
            size_t p = 0;
            for (; p + 8 <= k; p += 8) {
                __m256 av = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ai + p)));
                __m256 bv = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bj + p)));
                acc = _mm256_fmadd_ps(av, bv, acc);
            }
            float s = hsum256_ps(acc);
            for (; p < k; ++p) {
                s += f16_to_f32_hw(ai[p]) * f16_to_f32_hw(bj[p]);
            }
            c[i * n + j] = f32_to_f16_hw(s);
        }
    }
}

#endif // __x86_64__

static void gemm_f32_nt_scalar_range(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t n_start,
    size_t n_end
) noexcept {
    for (size_t i = 0; i < m; ++i) {
        const float* ai = a + i * k;
        for (size_t j = n_start; j < n_end; ++j) {
            const float* bj = b + j * k;
            float s = 0.0f;
            for (size_t p = 0; p < k; ++p) {
                s += ai[p] * bj[p];
            }
            c[i * n + j] = s;
        }
    }
}

struct GemmF32NtCtx {
    const float* a;
    const float* b;
    float* c;
    size_t m;
    size_t n;
    size_t k;
    bool use_avx2;
};

struct GemmF32NnCtx {
    const float* a;
    const float* b;
    float* c;
    size_t n;
    size_t k;
    bool use_avx2;
};

struct GemmF16NtCtx {
    const uint16_t* a;
    const uint16_t* b;
    uint16_t* c;
    size_t m;
    size_t n;
    size_t k;
};

} // namespace

extern "C" {

inferx_cpu_caps_t inferx_cpu_detect_caps(void) {
    inferx_cpu_caps_t caps{};
    caps.hardware_threads = std::thread::hardware_concurrency();
#if defined(__x86_64__)
    __builtin_cpu_init();
    caps.has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
    caps.has_fma = __builtin_cpu_supports("fma") ? 1 : 0;
    caps.has_f16c = __builtin_cpu_supports("f16c") ? 1 : 0;
#if defined(__GNUC__) && (__GNUC__ >= 11 || defined(__clang__))
    caps.has_avx_vnni = __builtin_cpu_supports("avxvnni") ? 1 : 0;
#endif
#endif
    return caps;
}

int32_t inferx_gemm_f32_nt(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
) {
    if (!a || !b || !c) {
        return -1;
    }
    if (m == 0 || n == 0 || k == 0) {
        return 0;
    }

    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    GemmF32NtCtx ctx{a, b, c, m, n, k, caps.has_avx2 && caps.has_fma};

    // Choose small N-tile (32 rows) so P-cores steal dynamically from slower E-cores.
    size_t tile = (n >= 256) ? 32 : 16;
    inferx::DynamicThreadPool::instance().parallel_for(
        n,
        tile,
        num_threads,
        [](void* raw, size_t n_start, size_t n_end) {
            auto* p = static_cast<GemmF32NtCtx*>(raw);
#if defined(__x86_64__)
            if (p->use_avx2) {
                gemm_f32_nt_avx2_range(p->a, p->b, p->c, p->m, p->n, p->k, n_start, n_end);
                return;
            }
#endif
            gemm_f32_nt_scalar_range(p->a, p->b, p->c, p->m, p->n, p->k, n_start, n_end);
        },
        &ctx
    );
    return 0;
}

int32_t inferx_gemm_f32_nn(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
) {
    if (!a || !b || !c) {
        return -1;
    }
    if (m == 0 || n == 0 || k == 0) {
        return 0;
    }

    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    GemmF32NnCtx ctx{a, b, c, n, k, caps.has_avx2 && caps.has_fma};

    inferx::DynamicThreadPool::instance().parallel_for(
        m,
        4,
        num_threads,
        [](void* raw, size_t m_start, size_t m_end) {
            auto* p = static_cast<GemmF32NnCtx*>(raw);
#if defined(__x86_64__)
            if (p->use_avx2) {
                gemm_f32_nn_avx2_range(p->a, p->b, p->c, p->n, p->k, m_start, m_end);
                return;
            }
#endif
            for (size_t i = m_start; i < m_end; ++i) {
                float* ci = p->c + i * p->n;
                for (size_t j = 0; j < p->n; ++j) ci[j] = 0.0f;
                for (size_t r = 0; r < p->k; ++r) {
                    float av = p->a[i * p->k + r];
                    const float* br = p->b + r * p->n;
                    for (size_t j = 0; j < p->n; ++j) ci[j] += av * br[j];
                }
            }
        },
        &ctx
    );
    return 0;
}

int32_t inferx_gemm_f16_nt(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
) {
    if (!a || !b || !c) {
        return -1;
    }
    if (m == 0 || n == 0 || k == 0) {
        return 0;
    }

    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    if (!(caps.has_avx2 && caps.has_fma && caps.has_f16c)) {
        return -2; // Caller falls back cleanly to CpuRefBackend
    }

    GemmF16NtCtx ctx{a, b, c, m, n, k};
    size_t tile = (n >= 256) ? 32 : 16;
    inferx::DynamicThreadPool::instance().parallel_for(
        n,
        tile,
        num_threads,
        [](void* raw, size_t n_start, size_t n_end) {
            auto* p = static_cast<GemmF16NtCtx*>(raw);
#if defined(__x86_64__)
            gemm_f16_nt_f16c_range(p->a, p->b, p->c, p->m, p->n, p->k, n_start, n_end);
#else
            (void)p;
            (void)n_start;
            (void)n_end;
#endif
        },
        &ctx
    );
    return 0;
}

} // extern "C"
