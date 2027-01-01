// MLA over a 512-wide latent with 64 roped columns (Ling-3.1's 128-wide heads, GLM-5.3's 192), on common/mla.cuh.
#include <cuda_bf16.h>
#include <stdint.h>

#include "common/mla.cuh"
#include "common/mla_occ.cuh"
#include "common/qmm_frag.cuh"

// The 16-head chunk tiles over 576-wide q and keys (the latent, then 64 roped columns), in wide_smem<16, 64>() bytes.
extern "C" __global__ void __launch_bounds__(256)
    tf_mla_chunks_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt,
                      float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse,
                      const int* pt, int64_t pstep) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  glm_attn::chunks_wide<16, false, 64>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, pt, pstep);
}

// tf_mla_chunks_r16 with fp32 softmax weights (GLM-5.4's second cycle), where the others round each weight to bf16.
extern "C" __global__ void __launch_bounds__(256)
    tf_mla_chunks_r16_wp(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok,
                         const int* cnt, float* po, float* pm, float* pl, int64_t rows, int64_t heads, int64_t w,
                         float scale, int sparse, const int* pt, int64_t pstep) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  glm_attn::chunks_wide<16, false, 64, false, false, true>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale,
                                                           sparse, pt, pstep);
}

// tf_mla_chunks_r16 over a split cache: block z is chunk z * world + rank of the positions, page z of `lc`.
extern "C" __global__ void __launch_bounds__(256)
    tf_mla_chunks_split_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, float* po, float* pm,
                            float* pl, int64_t rows, int64_t heads, float scale, int world, int rank) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  glm_attn::chunks_wide<16, false, 64, true>(qa, lc, pos, nullptr, nullptr, po, pm, pl, rows, heads, 0, scale, 0,
                                             nullptr, 0, nullptr, world, rank);
}

// tf_mla_chunks_r16's partials in 16-key stages, two blocks an SM, a deep row on wider chunks (mla_occ.cuh).
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_mla_chunks_k16w(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, float* po, float* pm,
                       float* pl, int64_t rows, int64_t heads, float scale, int lg) {
  mla_occ::chunks<16, 2>(qa, lc, pos, po, pm, pl, rows, heads, scale, lg);
}

// tf_mla_chunks_k16w's partials merged over each row's own chunk count: block (row, head, 128 columns) of 32.
extern "C" __global__ void __launch_bounds__(32)
    tf_mla_merge_k16w(const float* po, const float* pm, const float* pl, __nv_bfloat16* out, int64_t rows,
                      int64_t heads, const int* pos, int lg) {
  mla_occ::merge<8>(po, pm, pl, out, rows, heads, pos, lg);
}

// One rank's chunks of a split cache merged into one (o, m, l in fp32), block (row, head) of 128.
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_merge_part(const float* po, const float* pm, const float* pl, float* qo, float* qm, float* ql, int64_t rows,
                      int64_t heads, int nch) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::merge_part(po, pm, pl, qo, qm, ql, rows, heads, nch);
}

// q_nope (the first 128 of each head's qs columns) absorbed into qa rows qaw wide (the latent, then the roped q).
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_absorb_q_128(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa, int64_t rows,
                        int64_t heads, int64_t rb, int64_t qs, int64_t qaw) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::absorb_q<128>(q, wk, qa, rows, heads, rb, qs, qaw);
}

// Full GLM-5.3's q_nope (the first 192 of each head's qs columns, 256 there) absorbed the same way.
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_absorb_q_192(const __nv_bfloat16* q, const __nv_bfloat16* wk, __nv_bfloat16* qa, int64_t rows,
                        int64_t heads, int64_t rb, int64_t qs, int64_t qaw) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::absorb_q<192>(q, wk, qa, rows, heads, rb, qs, qaw);
}

// The latent output expanded into 128-wide v heads.
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_expand_v_128(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out, int64_t rows,
                        int64_t heads, int64_t rb) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::expand_v<128>(ol, wv, out, rows, heads, rb);
}

// The latent output expanded into 256-wide v heads.
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_expand_v_256(const __nv_bfloat16* ol, const __nv_bfloat16* wv, __nv_bfloat16* out, int64_t rows,
                        int64_t heads, int64_t rb) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::expand_v<256>(ol, wv, out, rows, heads, rb);
}

// nch chunks' partials merged with each head's fp32 sink counted once into bf16 rows, block (row, head) of 128.
extern "C" __global__ void __launch_bounds__(128)
    tf_mla_merge_sink(const float* po, const float* pm, const float* pl, const float* sinks, __nv_bfloat16* out,
                      int64_t rows, int64_t heads, int nch) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::merge_sink(po, pm, pl, sinks, out, rows, heads, nch, threadIdx.x * 4);
}

// The 64 roped columns (GPT-J pairs) at pos + row, cos and sin times YaRN's attention factor.
extern "C" __global__ void __launch_bounds__(32)
    tf_mla_rope(const __nv_bfloat16* x, int64_t xs, int64_t xh, __nv_bfloat16* out, int64_t os, int64_t oh,
                const int* pos, const float* inv_freq, float scale) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::rope(x, xs, xh, out, os, oh, pos, inv_freq, scale);
}

// The head-wise output gate, block (row, head) of dv threads.
extern "C" __global__ void tf_mla_gate(__nv_bfloat16* o, int64_t heads, const __nv_bfloat16* g, int64_t gs) {
  qmm_frag::grid_launch();
  qmm_frag::grid_wait();
  tf_mla::gate(o, heads, g, gs);
}
