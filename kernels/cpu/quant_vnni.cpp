#include "inferx_kernels.h"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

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

/* AVX-VNNI (Intel Alder Lake i7-1265U!) Q8_0 x Q8_0 dot product:
 * Uses `_mm256_abs_epi8(a)` + `_mm256_sign_epi8(b, a)` + `_mm256_dpbusd_epi32` (32 INT8 MACs
 * in 1 VNNI instruction!) per 32-element block, scaling by `a.scale * b.scale` in F32.
 */
__attribute__((target("avx2,fma,avxvnni")))
static float dot_q8_0_q8_0_vnni(
    const inferx_block_q8_0_t* a,
    const inferx_block_q8_0_t* b,
    size_t num_blocks
) noexcept {
    __m256 acc_f32 = _mm256_setzero_ps();
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[blk].qs));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[blk].qs));

        __m256i au = _mm256_abs_epi8(va);
        __m256i bs = _mm256_sign_epi8(vb, va);

        __m256i dot_i32 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), au, bs);
        __m256 dot_f32 = _mm256_cvtepi32_ps(dot_i32);
        __m256 scale = _mm256_set1_ps(a[blk].scale * b[blk].scale);
        acc_f32 = _mm256_fmadd_ps(dot_f32, scale, acc_f32);
    }
    return hsum256_ps(acc_f32);
}

/* Portable AVX2 fallback (no VNNI required, e.g. older Haswell/Skylake CI runners). */
__attribute__((target("avx2,fma")))
static float dot_q8_0_q8_0_avx2(
    const inferx_block_q8_0_t* a,
    const inferx_block_q8_0_t* b,
    size_t num_blocks
) noexcept {
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc_f32 = _mm256_setzero_ps();
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[blk].qs));
        __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b[blk].qs));

        __m256i au = _mm256_abs_epi8(va);
        __m256i bs = _mm256_sign_epi8(vb, va);

        __m256i p16 = _mm256_maddubs_epi16(au, bs);
        __m256i dot_i32 = _mm256_madd_epi16(p16, ones16);
        __m256 dot_f32 = _mm256_cvtepi32_ps(dot_i32);
        __m256 scale = _mm256_set1_ps(a[blk].scale * b[blk].scale);
        acc_f32 = _mm256_fmadd_ps(dot_f32, scale, acc_f32);
    }
    return hsum256_ps(acc_f32);
}

/* AVX-VNNI Q4_0 x Q8_0 dot product:
 * Unpacks 16 packed bytes -> 32 unsigned nibbles q in [0..15] representing (q - 8) in [-8..+7]:
 *   sum(a_i * (q_i - 8)) = dpbusd(q_u8, a_i8) - 8 * dpbusd(1_u8, a_i8)
 * Zero sign-flip overhead because `q_u8` is already unsigned!
 */
__attribute__((target("avx2,fma,avxvnni")))
static float dot_q4_0_q8_0_vnni(
    const inferx_block_q8_0_t* a,
    const inferx_block_q4_0_t* b,
    size_t num_blocks
) noexcept {
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i eights_u8 = _mm256_set1_epi8(8);
    __m256 acc_f32 = _mm256_setzero_ps();

    for (size_t blk = 0; blk < num_blocks; ++blk) {
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[blk].qs));
        __m128i hi_nib = _mm_srli_epi16(packed, 4);
        __m256i q_u8 = _mm256_and_si256(_mm256_set_m128i(hi_nib, packed), low_mask);

        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[blk].qs));

        __m256i qa = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q_u8, va);
        __m256i bias = _mm256_dpbusd_epi32(_mm256_setzero_si256(), eights_u8, va);
        __m256i dot_i32 = _mm256_sub_epi32(qa, bias);

        __m256 scale = _mm256_set1_ps(a[blk].scale * b[blk].scale);
        acc_f32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i32), scale, acc_f32);
    }
    return hsum256_ps(acc_f32);
}

__attribute__((target("avx2,fma")))
static float dot_q4_0_q8_0_avx2(
    const inferx_block_q8_0_t* a,
    const inferx_block_q4_0_t* b,
    size_t num_blocks
) noexcept {
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i eights_u8 = _mm256_set1_epi8(8);
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256 acc_f32 = _mm256_setzero_ps();

    for (size_t blk = 0; blk < num_blocks; ++blk) {
        __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b[blk].qs));
        __m128i hi_nib = _mm_srli_epi16(packed, 4);
        __m256i q_u8 = _mm256_and_si256(_mm256_set_m128i(hi_nib, packed), low_mask);

        __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[blk].qs));

        __m256i qa16 = _mm256_maddubs_epi16(q_u8, va);
        __m256i bias16 = _mm256_maddubs_epi16(eights_u8, va);
        __m256i dot_i32 = _mm256_sub_epi32(
            _mm256_madd_epi16(qa16, ones16),
            _mm256_madd_epi16(bias16, ones16)
        );

        __m256 scale = _mm256_set1_ps(a[blk].scale * b[blk].scale);
        acc_f32 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot_i32), scale, acc_f32);
    }
    return hsum256_ps(acc_f32);
}

#endif // __x86_64__

static float dot_q8_0_q8_0_scalar(
    const inferx_block_q8_0_t* a,
    const inferx_block_q8_0_t* b,
    size_t num_blocks
) noexcept {
    float acc = 0.0f;
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        int32_t sum = 0;
        for (size_t i = 0; i < INFERX_QUANT_BLOCK_SIZE; ++i) {
            sum += static_cast<int32_t>(a[blk].qs[i]) * static_cast<int32_t>(b[blk].qs[i]);
        }
        acc += static_cast<float>(sum) * (a[blk].scale * b[blk].scale);
    }
    return acc;
}

static float dot_q4_0_q8_0_scalar(
    const inferx_block_q8_0_t* a,
    const inferx_block_q4_0_t* b,
    size_t num_blocks
) noexcept {
    float acc = 0.0f;
    for (size_t blk = 0; blk < num_blocks; ++blk) {
        int32_t sum = 0;
        for (size_t i = 0; i < 16; ++i) {
            int32_t q_lo = static_cast<int32_t>(b[blk].qs[i] & 0x0F) - 8;
            int32_t q_hi = static_cast<int32_t>((b[blk].qs[i] >> 4) & 0x0F) - 8;
            sum += static_cast<int32_t>(a[blk].qs[i]) * q_lo;
            sum += static_cast<int32_t>(a[blk].qs[i + 16]) * q_hi;
        }
        acc += static_cast<float>(sum) * (a[blk].scale * b[blk].scale);
    }
    return acc;
}

struct GemvQ8Ctx {
    const inferx_block_q8_0_t* a;
    const inferx_block_q8_0_t* b;
    float* out;
    size_t num_blocks;
    uint8_t mode; // 2=vnni, 1=avx2, 0=scalar
};

struct GemvQ4Ctx {
    const inferx_block_q8_0_t* a;
    const inferx_block_q4_0_t* b;
    float* out;
    size_t num_blocks;
    uint8_t mode; // 2=vnni, 1=avx2, 0=scalar
};

} // namespace

extern "C" {

int32_t inferx_quantize_q8_0(const float* src, inferx_block_q8_0_t* dst, size_t num_elems) {
    if (!src || !dst || (num_elems % INFERX_QUANT_BLOCK_SIZE) != 0) {
        return -1;
    }
    size_t num_blocks = num_elems / INFERX_QUANT_BLOCK_SIZE;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float* x = src + b * INFERX_QUANT_BLOCK_SIZE;
        float amax = 0.0f;
        for (size_t i = 0; i < INFERX_QUANT_BLOCK_SIZE; ++i) {
            float ax = std::fabs(x[i]);
            if (ax > amax) amax = ax;
        }
        float scale = amax / 127.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (size_t i = 0; i < INFERX_QUANT_BLOCK_SIZE; ++i) {
            int32_t q = static_cast<int32_t>(std::lroundf(x[i] * inv_scale));
            q = std::clamp(q, -127, 127);
            dst[b].qs[i] = static_cast<int8_t>(q);
        }
    }
    return 0;
}

int32_t inferx_quantize_q4_0(const float* src, inferx_block_q4_0_t* dst, size_t num_elems) {
    if (!src || !dst || (num_elems % INFERX_QUANT_BLOCK_SIZE) != 0) {
        return -1;
    }
    size_t num_blocks = num_elems / INFERX_QUANT_BLOCK_SIZE;
    for (size_t b = 0; b < num_blocks; ++b) {
        const float* x = src + b * INFERX_QUANT_BLOCK_SIZE;
        float amax = 0.0f;
        for (size_t i = 0; i < INFERX_QUANT_BLOCK_SIZE; ++i) {
            float ax = std::fabs(x[i]);
            if (ax > amax) amax = ax;
        }
        float scale = amax / 7.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        dst[b].scale = scale;
        for (size_t i = 0; i < 16; ++i) {
            int32_t q0 = std::clamp(static_cast<int32_t>(std::lroundf(x[i] * inv_scale)), -8, 7);
            int32_t q1 = std::clamp(static_cast<int32_t>(std::lroundf(x[i + 16] * inv_scale)), -8, 7);
            uint8_t u0 = static_cast<uint8_t>(q0 + 8);
            uint8_t u1 = static_cast<uint8_t>(q1 + 8);
            dst[b].qs[i] = static_cast<uint8_t>(u0 | (u1 << 4));
        }
    }
    return 0;
}

int32_t inferx_gemv_q8_0_q8_0(
    const inferx_block_q8_0_t* a_q8,
    const inferx_block_q8_0_t* b_q8,
    float* out,
    size_t n,
    size_t k,
    size_t num_threads
) {
    if (!a_q8 || !b_q8 || !out || (k % INFERX_QUANT_BLOCK_SIZE) != 0) {
        return -1;
    }
    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    uint8_t mode = 0;
#if defined(__x86_64__)
    if (caps.has_avx2 && caps.has_fma && caps.has_avx_vnni) {
        mode = 2;
    } else if (caps.has_avx2 && caps.has_fma) {
        mode = 1;
    }
#endif
    GemvQ8Ctx ctx{a_q8, b_q8, out, k / INFERX_QUANT_BLOCK_SIZE, mode};
    size_t tile = (n >= 256) ? 64 : 16;
    inferx::DynamicThreadPool::instance().parallel_for(
        n,
        tile,
        num_threads,
        [](void* raw, size_t start, size_t end) {
            auto* p = static_cast<GemvQ8Ctx*>(raw);
            for (size_t row = start; row < end; ++row) {
                const inferx_block_q8_0_t* brow = p->b + row * p->num_blocks;
#if defined(__x86_64__)
                if (p->mode == 2) {
                    p->out[row] = dot_q8_0_q8_0_vnni(p->a, brow, p->num_blocks);
                } else if (p->mode == 1) {
                    p->out[row] = dot_q8_0_q8_0_avx2(p->a, brow, p->num_blocks);
                } else {
                    p->out[row] = dot_q8_0_q8_0_scalar(p->a, brow, p->num_blocks);
                }
#else
                p->out[row] = dot_q8_0_q8_0_scalar(p->a, brow, p->num_blocks);
#endif
            }
        },
        &ctx
    );
    return 0;
}

int32_t inferx_gemv_q4_0_q8_0(
    const inferx_block_q8_0_t* a_q8,
    const inferx_block_q4_0_t* b_q4,
    float* out,
    size_t n,
    size_t k,
    size_t num_threads
) {
    if (!a_q8 || !b_q4 || !out || (k % INFERX_QUANT_BLOCK_SIZE) != 0) {
        return -1;
    }
    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    uint8_t mode = 0;
#if defined(__x86_64__)
    if (caps.has_avx2 && caps.has_fma && caps.has_avx_vnni) {
        mode = 2;
    } else if (caps.has_avx2 && caps.has_fma) {
        mode = 1;
    }
#endif
    GemvQ4Ctx ctx{a_q8, b_q4, out, k / INFERX_QUANT_BLOCK_SIZE, mode};
    size_t tile = (n >= 256) ? 64 : 16;
    inferx::DynamicThreadPool::instance().parallel_for(
        n,
        tile,
        num_threads,
        [](void* raw, size_t start, size_t end) {
            auto* p = static_cast<GemvQ4Ctx*>(raw);
            for (size_t row = start; row < end; ++row) {
                const inferx_block_q4_0_t* brow = p->b + row * p->num_blocks;
#if defined(__x86_64__)
                if (p->mode == 2) {
                    p->out[row] = dot_q4_0_q8_0_vnni(p->a, brow, p->num_blocks);
                } else if (p->mode == 1) {
                    p->out[row] = dot_q4_0_q8_0_avx2(p->a, brow, p->num_blocks);
                } else {
                    p->out[row] = dot_q4_0_q8_0_scalar(p->a, brow, p->num_blocks);
                }
#else
                p->out[row] = dot_q4_0_q8_0_scalar(p->a, brow, p->num_blocks);
#endif
            }
        },
        &ctx
    );
    return 0;
}

} // extern "C"
