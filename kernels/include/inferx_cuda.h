#ifndef INFERX_CUDA_H
#define INFERX_CUDA_H

#include "inferx_kernels.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t device_count;
    int32_t sm_major;
    int32_t sm_minor;
    int32_t multi_processor_count;
    uint64_t total_global_mem_bytes;
} inferx_cuda_device_info_t;

/* Query active CUDA device properties (`device_count == 0` if no GPU present). */
int32_t inferx_cuda_get_device_info(inferx_cuda_device_info_t* out_info);

/* Device memory lifecycle & synchronous/pinned transfers. */
int32_t inferx_cuda_malloc(void** dev_ptr, size_t bytes);
int32_t inferx_cuda_free(void* dev_ptr);
int32_t inferx_cuda_memcpy_h2d(void* dst_dev, const void* src_host, size_t bytes);
int32_t inferx_cuda_memcpy_d2h(void* dst_host, const void* src_dev, size_t bytes);
int32_t inferx_cuda_synchronize(void);

/* Core GPU kernels (all pointers must be device-resident). */
int32_t inferx_cuda_rmsnorm_f32(
    const float* d_x,
    const float* d_weight,
    float* d_out,
    size_t rows,
    size_t d,
    float eps
);

int32_t inferx_cuda_rope_f32(
    float* d_x,
    size_t batch,
    size_t seq_len,
    size_t num_heads,
    size_t head_dim,
    size_t start_pos,
    float theta_base
);

int32_t inferx_cuda_silu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    size_t n
);

int32_t inferx_cuda_gemv_q8_0_q8_0(
    const inferx_block_q8_0_t* d_a_q8,
    const inferx_block_q8_0_t* d_b_q8,
    float* d_out,
    size_t n,
    size_t k
);

int32_t inferx_cuda_gemv_q4_0_q8_0(
    const inferx_block_q8_0_t* d_a_q8,
    const inferx_block_q4_0_t* d_b_q4,
    float* d_out,
    size_t n,
    size_t k
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* INFERX_CUDA_H */
