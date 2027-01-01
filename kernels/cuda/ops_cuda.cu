#include "inferx_cuda.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int WARP_SIZE = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

/* Warp-shuffle + shared-memory RMSNorm: 1 block (256 threads = 8 warps) per row. */
__global__ void rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    size_t d,
    float eps
) {
    __shared__ float warp_sums[8];
    const size_t row = blockIdx.x;
    const float* xr = x + row * d;
    float* yr = out + row * d;

    float local_sq = 0.0f;
    for (size_t j = threadIdx.x; j < d; j += blockDim.x) {
        float v = xr[j];
        local_sq += v * v;
    }

    float wsum = warp_reduce_sum(local_sq);
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        warp_sums[warp_id] = wsum;
    }
    __syncthreads();

    float total_sq = (threadIdx.x < 8) ? warp_sums[lane] : 0.0f;
    if (warp_id == 0) {
        total_sq = warp_reduce_sum(total_sq);
        if (lane == 0) {
            warp_sums[0] = rsqrtf(total_sq / static_cast<float>(d) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = warp_sums[0];
    for (size_t j = threadIdx.x; j < d; j += blockDim.x) {
        yr[j] = (xr[j] * inv_rms) * weight[j];
    }
}

/* Coalesced split-half RoPE kernel: 1 thread per (batch, seq, head, half_dim_idx). */
__global__ void rope_f32_kernel(
    float* __restrict__ x,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    size_t start_pos,
    float theta_base
) {
    const size_t half = head_dim >> 1;
    const size_t total = gridDim.x * blockDim.x;
    const size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    (void)total;

    const size_t i = gid % half;
    size_t rem = gid / half;
    const size_t h = rem % num_heads;
    rem /= num_heads;
    const size_t s = rem % seq_len;
    const size_t b = rem / seq_len;

    const float inv_freq = 1.0f / powf(theta_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
    const float angle = static_cast<float>(start_pos + s) * inv_freq;
    float sin_a, cos_a;
    sincosf(angle, &sin_a, &cos_a);

    const size_t base = ((b * seq_len + s) * num_heads + h) * head_dim;
    const float x0 = x[base + i];
    const float x1 = x[base + half + i];
    x[base + i] = x0 * cos_a - x1 * sin_a;
    x[base + half + i] = x1 * cos_a + x0 * sin_a;
}

__global__ void silu_mul_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n
) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

/* Warp-per-row Q8_0 x Q8_0 GEMV using hardware INT8 `__dp4a` (4 INT8 MACs / instruction). */
__global__ void gemv_q8_0_dp4a_kernel(
    const inferx_block_q8_0_t* __restrict__ a_q8,
    const inferx_block_q8_0_t* __restrict__ b_q8,
    float* __restrict__ out,
    size_t n,
    size_t num_blocks
) {
    const size_t row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const inferx_block_q8_0_t* brow = b_q8 + row * num_blocks;

    float sum = 0.0f;
    for (size_t blk = lane; blk < num_blocks; blk += WARP_SIZE) {
        const int32_t* a4 = reinterpret_cast<const int32_t*>(a_q8[blk].qs);
        const int32_t* b4 = reinterpret_cast<const int32_t*>(brow[blk].qs);
        int32_t acc = 0;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            acc = __dp4a(a4[g], b4[g], acc);
        }
        sum += static_cast<float>(acc) * (a_q8[blk].scale * brow[blk].scale);
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[row] = sum;
    }
}

/* Warp-per-row Q4_0 x Q8_0 GEMV unpacking nibbles in registers + hardware `__dp4a`. */
__global__ void gemv_q4_0_dp4a_kernel(
    const inferx_block_q8_0_t* __restrict__ a_q8,
    const inferx_block_q4_0_t* __restrict__ b_q4,
    float* __restrict__ out,
    size_t n,
    size_t num_blocks
) {
    const size_t row = blockIdx.x;
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const inferx_block_q4_0_t* brow = b_q4 + row * num_blocks;

    float sum = 0.0f;
    for (size_t blk = lane; blk < num_blocks; blk += WARP_SIZE) {
        const int8_t* aq = a_q8[blk].qs;
        const uint8_t* bq = brow[blk].qs;
        int32_t dot = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int32_t lo = static_cast<int32_t>(bq[i] & 0x0F) - 8;
            const int32_t hi = static_cast<int32_t>((bq[i] >> 4) & 0x0F) - 8;
            dot += static_cast<int32_t>(aq[i]) * lo + static_cast<int32_t>(aq[i + 16]) * hi;
        }
        sum += static_cast<float>(dot) * (a_q8[blk].scale * brow[blk].scale);
    }

    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        out[row] = sum;
    }
}

/* Streaming online-softmax FlashDecoding GQA Causal Attention: 1 warp per (batch, seq_q, h_q). */
__global__ void causal_attn_flash_decode_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    size_t seq_q,
    size_t seq_kv,
    size_t num_q_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t start_pos
) {
    const size_t job = blockIdx.x;
    const size_t h_q = job % num_q_heads;
    const size_t rem = job / num_q_heads;
    const size_t s_q = rem % seq_q;
    const size_t b = rem / seq_q;

    const size_t group = num_q_heads / num_kv_heads;
    const size_t h_kv = h_q / group;
    const size_t max_kv = start_pos + s_q;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const size_t q_off = ((b * seq_q + s_q) * num_q_heads + h_q) * head_dim;
    const size_t kv_seq_stride = num_kv_heads * head_dim;
    const size_t kv_base = (b * seq_kv * num_kv_heads + h_kv) * head_dim;

    const int lane = threadIdx.x & 31;
    // Supports head_dim up to 256 (<= 8 elements per warp lane) purely in registers!
    float q_reg[8];
    float o_reg[8];
    const int iters = (static_cast<int>(head_dim) + WARP_SIZE - 1) / WARP_SIZE;
    for (int it = 0; it < iters; ++it) {
        int d = lane + it * WARP_SIZE;
        q_reg[it] = (d < static_cast<int>(head_dim)) ? q[q_off + d] : 0.0f;
        o_reg[it] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (size_t s_k = 0; s_k <= max_kv; ++s_k) {
        const float* k_ptr = k + kv_base + s_k * kv_seq_stride;
        const float* v_ptr = v + kv_base + s_k * kv_seq_stride;

        float dot = 0.0f;
        for (int it = 0; it < iters; ++it) {
            int d = lane + it * WARP_SIZE;
            if (d < static_cast<int>(head_dim)) {
                dot += q_reg[it] * k_ptr[d];
            }
        }
        dot = warp_reduce_sum(dot);
        // Broadcast dot product from lane 0 to entire warp
        const float score = __shfl_sync(0xFFFFFFFFu, dot, 0) * scale;

        if (score > running_max) {
            const float alpha = expf(running_max - score);
            running_sum = running_sum * alpha + 1.0f;
            for (int it = 0; it < iters; ++it) {
                int d = lane + it * WARP_SIZE;
                if (d < static_cast<int>(head_dim)) {
                    o_reg[it] = o_reg[it] * alpha + v_ptr[d];
                }
            }
            running_max = score;
        } else {
            const float beta = expf(score - running_max);
            running_sum += beta;
            for (int it = 0; it < iters; ++it) {
                int d = lane + it * WARP_SIZE;
                if (d < static_cast<int>(head_dim)) {
                    o_reg[it] += beta * v_ptr[d];
                }
            }
        }
    }

    const float inv_sum = 1.0f / running_sum;
    for (int it = 0; it < iters; ++it) {
        int d = lane + it * WARP_SIZE;
        if (d < static_cast<int>(head_dim)) {
            out[q_off + d] = o_reg[it] * inv_sum;
        }
    }
}

} // namespace

extern "C" {

int32_t inferx_cuda_rmsnorm_f32(
    const float* d_x,
    const float* d_weight,
    float* d_out,
    size_t rows,
    size_t d,
    float eps
) {
    if (!d_x || !d_weight || !d_out || d == 0) return -1;
    if (rows == 0) return 0;
    rmsnorm_f32_kernel<<<static_cast<unsigned int>(rows), 256>>>(d_x, d_weight, d_out, d, eps);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_rope_f32(
    float* d_x,
    size_t batch,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    size_t start_pos,
    float theta_base
) {
    if (!d_x || (head_dim % 2) != 0) return -1;
    size_t total = batch * seq_len * num_heads * (head_dim / 2);
    if (total == 0) return 0;
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((total + threads - 1) / threads);
    rope_f32_kernel<<<blocks, threads>>>(d_x, seq_len, num_heads, head_dim, start_pos, theta_base);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_silu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    size_t n
) {
    if (!d_gate || !d_up || !d_out) return -1;
    if (n == 0) return 0;
    unsigned int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((n + threads - 1) / threads);
    silu_mul_f32_kernel<<<blocks, threads>>>(d_gate, d_up, d_out, n);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_gemv_q8_0_q8_0(
    const inferx_block_q8_0_t* d_a_q8,
    const inferx_block_q8_0_t* d_b_q8,
    float* d_out,
    size_t n,
    size_t k
) {
    if (!d_a_q8 || !d_b_q8 || !d_out || (k % INFERX_QUANT_BLOCK_SIZE) != 0) return -1;
    if (n == 0) return 0;
    gemv_q8_0_dp4a_kernel<<<static_cast<unsigned int>(n), WARP_SIZE>>>(
        d_a_q8, d_b_q8, d_out, n, k / INFERX_QUANT_BLOCK_SIZE
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_gemv_q4_0_q8_0(
    const inferx_block_q8_0_t* d_a_q8,
    const inferx_block_q4_0_t* d_b_q4,
    float* d_out,
    size_t n,
    size_t k
) {
    if (!d_a_q8 || !d_b_q4 || !d_out || (k % INFERX_QUANT_BLOCK_SIZE) != 0) return -1;
    if (n == 0) return 0;
    gemv_q4_0_dp4a_kernel<<<static_cast<unsigned int>(n), WARP_SIZE>>>(
        d_a_q8, d_b_q4, d_out, n, k / INFERX_QUANT_BLOCK_SIZE
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

int32_t inferx_cuda_causal_attn_f32(
    const float* d_q,
    const float* d_k,
    const float* d_v,
    float* d_out,
    size_t batch,
    size_t seq_q,
    size_t seq_kv,
    size_t num_q_heads,
    size_t num_kv_heads,
    size_t head_dim,
    size_t start_pos
) {
    if (!d_q || !d_k || !d_v || !d_out || head_dim == 0 || head_dim > 256 || num_kv_heads == 0) {
        return -1;
    }
    size_t jobs = batch * seq_q * num_q_heads;
    if (jobs == 0) return 0;
    causal_attn_flash_decode_kernel<<<static_cast<unsigned int>(jobs), WARP_SIZE>>>(
        d_q, d_k, d_v, d_out, seq_q, seq_kv, num_q_heads, num_kv_heads, head_dim, start_pos
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -2;
}

} // extern "C"
