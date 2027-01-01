#ifndef INFERX_KERNELS_H
#define INFERX_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Block quantization group size (32 elements per scale factor). */
#define INFERX_QUANT_BLOCK_SIZE 32

/* 36 bytes per 32 weights (1.125 bytes/weight, 3.56x compression vs F32). */
typedef struct {
    float scale;
    int8_t qs[INFERX_QUANT_BLOCK_SIZE];
} inferx_block_q8_0_t;

/* 20 bytes per 32 weights (0.625 bytes/weight, 6.40x compression vs F32).
 * Low nibble = elements 0..15, high nibble = elements 16..31 (stored as q + 8 in [0..15]). */
typedef struct {
    float scale;
    uint8_t qs[INFERX_QUANT_BLOCK_SIZE / 2];
} inferx_block_q4_0_t;

typedef struct {
    uint8_t has_avx2;
    uint8_t has_fma;
    uint8_t has_f16c;
    uint8_t has_avx_vnni;
    uint32_t hardware_threads;
} inferx_cpu_caps_t;

/* Query runtime CPUID SIMD capabilities and logical thread count. */
inferx_cpu_caps_t inferx_cpu_detect_caps(void);

/* C[M, N] = A[M, K] * B[N, K]^T (F32, AVX2+FMA register-tiled + dynamic work-stealing). */
int32_t inferx_gemm_f32_nt(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
);

/* C[M, N] = A[M, K] * B[K, N] (F32, AVX2+FMA). */
int32_t inferx_gemm_f32_nn(
    const float* a,
    const float* b,
    float* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
);

/* C[M, N] = A[M, K] * B[N, K]^T (IEEE-754 F16 storage, F16C+AVX2+FMA F32 accumulation). */
int32_t inferx_gemm_f16_nt(
    const uint16_t* a,
    const uint16_t* b,
    uint16_t* c,
    size_t m,
    size_t n,
    size_t k,
    size_t num_threads
);

/* Vectorized RMSNorm across trailing dimension `d` for `rows` contiguous rows (F32). */
int32_t inferx_rmsnorm_f32(
    const float* x,
    const float* weight,
    float* out,
    size_t rows,
    size_t d,
    float eps
);

/* Vectorized SwiGLU: out[i] = silu(gate[i]) * up[i] (F32). */
int32_t inferx_silu_mul_f32(
    const float* gate,
    const float* up,
    float* out,
    size_t n
);

/* Vectorized streaming online-softmax GQA causal attention (F32, [batch, seq, heads, head_dim]). */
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
);

/* Symmetric block quantization: `num_elems` must be a multiple of 32. */
int32_t inferx_quantize_q8_0(const float* src, inferx_block_q8_0_t* dst, size_t num_elems);
int32_t inferx_quantize_q4_0(const float* src, inferx_block_q4_0_t* dst, size_t num_elems);

/* Quantized decode GEMV: out[n] = dot(a_q8[0..k], b_q8[n, 0..k]) using AVX-VNNI / AVX2. */
int32_t inferx_gemv_q8_0_q8_0(
    const inferx_block_q8_0_t* a_q8,
    const inferx_block_q8_0_t* b_q8,
    float* out,
    size_t n,
    size_t k,
    size_t num_threads
);

/* Quantized decode GEMV: out[n] = dot(a_q8[0..k], b_q4[n, 0..k]) using AVX-VNNI / AVX2. */
int32_t inferx_gemv_q4_0_q8_0(
    const inferx_block_q8_0_t* a_q8,
    const inferx_block_q4_0_t* b_q4,
    float* out,
    size_t n,
    size_t k,
    size_t num_threads
);

#ifdef __cplusplus
}
#endif

#endif /* INFERX_KERNELS_H */
