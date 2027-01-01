#include "inferx_kernels.h"
#include "thread_pool.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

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

__attribute__((target("avx2,fma")))
static void rmsnorm_f32_avx2(
    const float* x,
    const float* weight,
    float* out,
    size_t rows,
    size_t d,
    float eps
) noexcept {
    const float inv_d = 1.0f / static_cast<float>(d);
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * d;
        float* yr = out + r * d;

        __m256 vsum = _mm256_setzero_ps();
        size_t j = 0;
        for (; j + 8 <= d; j += 8) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            vsum = _mm256_fmadd_ps(vx, vx, vsum);
        }
        float sum_sq = hsum256_ps(vsum);
        for (; j < d; ++j) {
            sum_sq += xr[j] * xr[j];
        }

        const float inv_rms = 1.0f / std::sqrt(sum_sq * inv_d + eps);
        const __m256 vinv = _mm256_set1_ps(inv_rms);

        j = 0;
        for (; j + 8 <= d; j += 8) {
            __m256 vx = _mm256_loadu_ps(xr + j);
            __m256 vw = _mm256_loadu_ps(weight + j);
            _mm256_storeu_ps(yr + j, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; j < d; ++j) {
            yr[j] = (xr[j] * inv_rms) * weight[j];
        }
    }
}

__attribute__((target("avx2,fma")))
static inline float dot_f32_avx2(const float* a, const float* b, size_t d) noexcept {
    __m256 acc = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < d; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

__attribute__((target("avx2,fma")))
static inline void axpby_f32_avx2(float* acc, float alpha, const float* v, float beta, size_t d) noexcept {
    __m256 va = _mm256_set1_ps(alpha);
    __m256 vb = _mm256_set1_ps(beta);
    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        __m256 vo = _mm256_loadu_ps(acc + i);
        __m256 vv = _mm256_loadu_ps(v + i);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vb, vv, _mm256_mul_ps(va, vo)));
    }
    for (; i < d; ++i) {
        acc[i] = acc[i] * alpha + beta * v[i];
    }
}

#endif // __x86_64__

struct AttnCtx {
    const float* q;
    const float* k;
    const float* v;
    float* out;
    size_t seq_q;
    size_t seq_kv;
    size_t num_q_heads;
    size_t num_kv_heads;
    size_t head_dim;
    size_t start_pos;
    bool use_avx2;
};

static void attn_head_work(const AttnCtx* p, size_t job_start, size_t job_end) noexcept {
    const size_t group = p->num_q_heads / p->num_kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(p->head_dim));
    const size_t q_seq_stride = p->num_q_heads * p->head_dim;
    const size_t q_batch_stride = p->seq_q * q_seq_stride;
    const size_t kv_seq_stride = p->num_kv_heads * p->head_dim;
    const size_t kv_batch_stride = p->seq_kv * kv_seq_stride;

    // Zero heap allocations: stack accumulator covers head_dim <= 256.
    alignas(64) float acc[256];

    for (size_t job = job_start; job < job_end; ++job) {
        size_t h_q = job % p->num_q_heads;
        size_t rem = job / p->num_q_heads;
        size_t s_q = rem % p->seq_q;
        size_t b = rem / p->seq_q;

        size_t h_kv = h_q / group;
        size_t max_kv = p->start_pos + s_q;

        const float* q_ptr = p->q + b * q_batch_stride + s_q * q_seq_stride + h_q * p->head_dim;
        float* out_ptr = p->out + b * q_batch_stride + s_q * q_seq_stride + h_q * p->head_dim;
        const float* k_base = p->k + b * kv_batch_stride + h_kv * p->head_dim;
        const float* v_base = p->v + b * kv_batch_stride + h_kv * p->head_dim;

        for (size_t d = 0; d < p->head_dim; ++d) {
            acc[d] = 0.0f;
        }
        float running_max = -std::numeric_limits<float>::infinity();
        float running_sum = 0.0f;

        for (size_t s_k = 0; s_k <= max_kv; ++s_k) {
            const float* k_ptr = k_base + s_k * kv_seq_stride;
            const float* v_ptr = v_base + s_k * kv_seq_stride;
            float dot = 0.0f;
#if defined(__x86_64__)
            if (p->use_avx2) {
                dot = dot_f32_avx2(q_ptr, k_ptr, p->head_dim);
            } else
#endif
            {
                for (size_t d = 0; d < p->head_dim; ++d) dot += q_ptr[d] * k_ptr[d];
            }
            float score = dot * scale;

            if (score > running_max) {
                float alpha = std::exp(running_max - score);
                running_sum = running_sum * alpha + 1.0f;
#if defined(__x86_64__)
                if (p->use_avx2) {
                    axpby_f32_avx2(acc, alpha, v_ptr, 1.0f, p->head_dim);
                } else
#endif
                {
                    for (size_t d = 0; d < p->head_dim; ++d) acc[d] = acc[d] * alpha + v_ptr[d];
                }
                running_max = score;
            } else {
                float beta = std::exp(score - running_max);
                running_sum += beta;
#if defined(__x86_64__)
                if (p->use_avx2) {
                    axpby_f32_avx2(acc, 1.0f, v_ptr, beta, p->head_dim);
                } else
#endif
                {
                    for (size_t d = 0; d < p->head_dim; ++d) acc[d] += beta * v_ptr[d];
                }
            }
        }

        float inv_sum = 1.0f / running_sum;
        for (size_t d = 0; d < p->head_dim; ++d) {
            out_ptr[d] = acc[d] * inv_sum;
        }
    }
}

} // namespace

extern "C" {

int32_t inferx_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    size_t rows,
    size_t d,
    float eps
) {
    if (!x || !weight || !out || d == 0) {
        return -1;
    }
    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
#if defined(__x86_64__)
    if (caps.has_avx2 && caps.has_fma) {
        rmsnorm_f32_avx2(x, weight, out, rows, d, eps);
        return 0;
    }
#endif
    const float inv_d = 1.0f / static_cast<float>(d);
    for (size_t r = 0; r < rows; ++r) {
        const float* xr = x + r * d;
        float* yr = out + r * d;
        float sum_sq = 0.0f;
        for (size_t j = 0; j < d; ++j) sum_sq += xr[j] * xr[j];
        float inv_rms = 1.0f / std::sqrt(sum_sq * inv_d + eps);
        for (size_t j = 0; j < d; ++j) yr[j] = (xr[j] * inv_rms) * weight[j];
    }
    return 0;
}

int32_t inferx_silu_mul_f32(
    const float* gate,
    const float* up,
    float* out,
    size_t n
) {
    if (!gate || !up || !out) {
        return -1;
    }
    for (size_t i = 0; i < n; ++i) {
        float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
    return 0;
}

int32_t inferx_causal_attn_f32(
    const float* q,
    const float* k,
    const float* v,
    float* out,
    size_t batch,
    size_t seq_q,
    size_t seq_kv,
    size_t num_q_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t start_pos,
    size_t num_threads
) {
    if (!q || !k || !v || !out || head_dim == 0 || head_dim > 256 || num_kv_heads == 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return -1;
    }
    static const inferx_cpu_caps_t caps = inferx_cpu_detect_caps();
    AttnCtx ctx{
        q, k, v, out,
        seq_q, seq_kv, num_q_heads, num_kv_heads, head_dim, start_pos,
        static_cast<bool>(caps.has_avx2 && caps.has_fma)
    };
    size_t total_jobs = batch * seq_q * num_q_heads;
    inferx::DynamicThreadPool::instance().parallel_for(
        total_jobs,
        4,
        num_threads,
        [](void* raw, size_t start, size_t end) {
            attn_head_work(static_cast<const AttnCtx*>(raw), start, end);
        },
        &ctx
    );
    return 0;
}

} // extern "C"
