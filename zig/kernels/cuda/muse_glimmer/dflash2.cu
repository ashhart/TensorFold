// Muse Glimmer 1.5 DFlash-2 speculative drafter CUDA kernels (sm_80..sm_121, --fmad=false, 0-spill, Graph-safe).

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>

#include "common/glue_math.cuh"
#include "common/reduce.cuh"

namespace mg_df {

using tf_common::warp_sum;
using tf_glue::rbf;
using tf_glue::tf_exp;

constexpr int kHeadDim = 128;
constexpr int kHalfDim = 64;
constexpr float kSoftcapClamp = 15.0f;
constexpr int kMaxChunkElems = 4096;  // vocab <= 64 * 4096 = 262144
constexpr int kMaxMergeElems = 1024;  // 64 chunks * 16 = 1024

__device__ __forceinline__ float load_bf16(const uint16_t* p, int64_t idx) {
    return __bfloat162float(__ushort_as_bfloat16(p[idx]));
}

__device__ __forceinline__ uint16_t store_bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}

}  // namespace mg_df

// Per-head plain RMSNorm + NeoX RoPE + ring KV write (mode 0 = context rows, mode 1 = draft block).
extern "C" __global__ void __launch_bounds__(64)
tf_mg_df_qk_norm_rope_kv(uint16_t* __restrict__ q, const uint16_t* __restrict__ k_in,
                         const uint16_t* __restrict__ v_in, const uint16_t* __restrict__ qw,
                         const uint16_t* __restrict__ kw, uint16_t* __restrict__ k_cache,
                         uint16_t* __restrict__ v_cache, const int64_t* __restrict__ pos_dev,
                         int rows, int n_heads, int n_kv, int slot, int ring_size,
                         int mode, float eps, float theta) {
    __shared__ float part[2];
    const int tid = threadIdx.x;
    const int unit = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows || tid >= mg_df::kHalfDim) return;

    const bool is_q = (mode == 1) && (unit < n_heads);
    const int head = (mode == 0) ? unit : (is_q ? unit : (unit - n_heads));
    if (is_q && head >= n_heads) return;
    if (!is_q && head >= n_kv) return;

    const int64_t pos = (mode == 0) ? pos_dev[r] : (pos_dev[0] + static_cast<int64_t>(r));
    float x0, x1;
    if (is_q) {
        const int64_t qbase = (static_cast<int64_t>(r) * n_heads + head) * mg_df::kHeadDim;
        x0 = mg_df::load_bf16(q, qbase + tid);
        x1 = mg_df::load_bf16(q, qbase + tid + mg_df::kHalfDim);
    } else {
        const int64_t kbase = (static_cast<int64_t>(r) * n_kv + head) * mg_df::kHeadDim;
        x0 = mg_df::load_bf16(k_in, kbase + tid);
        x1 = mg_df::load_bf16(k_in, kbase + tid + mg_df::kHalfDim);
    }

    float ss = __fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1));
    ss = mg_df::warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    const float total_ss = __fadd_rn(part[0], part[1]);
    const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total_ss, 128.0f), eps)));

    const uint16_t* w = is_q ? qw : kw;
    const float w0 = mg_df::load_bf16(w, tid);
    const float w1 = mg_df::load_bf16(w, tid + mg_df::kHalfDim);
    const float y0 = mg_df::rbf(__fmul_rn(w0, mg_df::rbf(__fmul_rn(x0, inv))));
    const float y1 = mg_df::rbf(__fmul_rn(w1, mg_df::rbf(__fmul_rn(x1, inv))));

    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647692;
    const double inv_freq = exp((-static_cast<double>(2 * tid) / 128.0) * log(static_cast<double>(theta)));
    const double ang = static_cast<double>(pos) * inv_freq;
    const double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
    float s, c;
    __sincosf(static_cast<float>(red), &s, &c);
    const float ry0 = __fsub_rn(__fmul_rn(y0, c), __fmul_rn(y1, s));
    const float ry1 = __fadd_rn(__fmul_rn(y1, c), __fmul_rn(y0, s));

    if (is_q) {
        const int64_t qbase = (static_cast<int64_t>(r) * n_heads + head) * mg_df::kHeadDim;
        q[qbase + tid] = mg_df::store_bf16(ry0);
        q[qbase + tid + mg_df::kHalfDim] = mg_df::store_bf16(ry1);
    } else {
        const int64_t ring_mask = static_cast<int64_t>(ring_size - 1);
        const int64_t cpos = pos & ring_mask;
        const int64_t dst = ((static_cast<int64_t>(slot) * ring_size + cpos) * n_kv + head) * mg_df::kHeadDim;
        k_cache[dst + tid] = mg_df::store_bf16(ry0);
        k_cache[dst + tid + mg_df::kHalfDim] = mg_df::store_bf16(ry1);
        const int64_t vbase = (static_cast<int64_t>(r) * n_kv + head) * mg_df::kHeadDim;
        v_cache[dst + tid] = v_in[vbase + tid];
        v_cache[dst + tid + mg_df::kHalfDim] = v_in[vbase + tid + mg_df::kHalfDim];
    }
}

// Side-0 dynamic causal conv within block: y = conv0(x, dyn, base[0]).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_conv_prep(const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn,
                   const uint16_t* __restrict__ base, uint16_t* __restrict__ y,
                   int rows, int width, int block, int groups, int taps) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (ch >= width || r >= rows) return;
    const int gsize = width / groups;
    const int g = ch / gsize;
    const int64_t dyn_off = static_cast<int64_t>(r) * static_cast<int64_t>(2 * taps * groups);
    const int pos_in_blk = r % block;
    float acc = 0.0f;
    for (int t = 0; t < taps; ++t) {
        if (pos_in_blk < t) break;
        const float xv = mg_df::load_bf16(x, static_cast<int64_t>(r - t) * width + ch);
        const float bv = mg_df::load_bf16(base, static_cast<int64_t>(t) * width + ch);
        const float dv = mg_df::load_bf16(dyn, dyn_off + static_cast<int64_t>(t) * groups + g);
        acc = __fmaf_rn(__fadd_rn(bv, dv), xv, acc);
    }
    y[static_cast<int64_t>(r) * width + ch] = mg_df::store_bf16(acc);
}

// Side-1 dynamic causal conv within block + optional Split-K reduce + residual add (0-ULP exact).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_conv_finish_add(uint16_t* __restrict__ res, const uint16_t* __restrict__ upd,
                         const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
                         int rows, int width, int block, int groups, int taps,
                         const float* __restrict__ sk_part, int sk_splits) {
    const int ch = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (ch >= width || r >= rows) return;
    const int gsize = width / groups;
    const int g = ch / gsize;
    const int64_t dyn_off = static_cast<int64_t>(r) * static_cast<int64_t>(2 * taps * groups) +
                            static_cast<int64_t>(taps) * groups;
    const int64_t base_off = static_cast<int64_t>(taps) * width;
    const int pos_in_blk = r % block;
    const int64_t sk_stride = static_cast<int64_t>(rows) * width;
    float acc = 0.0f;
    for (int t = 0; t < taps; ++t) {
        if (pos_in_blk < t) break;
        const int64_t u_idx = static_cast<int64_t>(r - t) * width + ch;
        float uv;
        if (sk_splits > 1 && sk_part != nullptr) {
            float sum = __ldg(sk_part + u_idx);
            for (int sp = 1; sp < sk_splits; ++sp) sum = __fadd_rn(sum, __ldg(sk_part + static_cast<int64_t>(sp) * sk_stride + u_idx));
            uv = mg_df::rbf(sum);
        } else {
            uv = mg_df::load_bf16(upd, u_idx);
        }
        const float bv = mg_df::load_bf16(base, base_off + static_cast<int64_t>(t) * width + ch);
        const float dv = mg_df::load_bf16(dyn, dyn_off + static_cast<int64_t>(t) * groups + g);
        acc = __fmaf_rn(__fadd_rn(bv, dv), uv, acc);
    }
    const int64_t idx = static_cast<int64_t>(r) * width + ch;
    const float rv = mg_df::load_bf16(res, idx);
    res[idx] = mg_df::store_bf16(__fadd_rn(rv, mg_df::rbf(acc)));
}

// Non-causal sliding-window GQA attention over [max(0, pos0+r+1-window), pos0+rows). Graph-safe via pos0_dev.
extern "C" __global__ void __launch_bounds__(128)
tf_mg_df_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k_cache,
              const uint16_t* __restrict__ v_cache, uint16_t* __restrict__ out,
              const int64_t* __restrict__ pos0_dev, int rows, int n_heads, int n_kv,
              int slot, int window, int ring_size, float sm_scale) {
    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float so[4][128];

    const int h = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (h >= n_heads || r >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int kvh = h / (n_heads / n_kv);
    const int64_t pos0 = pos0_dev[0];
    const int64_t p = pos0 + r;
    const int64_t lo = (p + 1 > window) ? (p + 1 - window) : 0;
    const int64_t hi = pos0 + rows;
    const int64_t ring_mask = static_cast<int64_t>(ring_size - 1);

    const int64_t qbase = (static_cast<int64_t>(r) * n_heads + h) * mg_df::kHeadDim;
    float qv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        qv[j] = __fmul_rn(mg_df::load_bf16(q, qbase + lane * 4 + j), sm_scale);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float top = -INFINITY;
    float mass = 0.0f;

    const int64_t slot_base = static_cast<int64_t>(slot) * ring_size * n_kv * mg_df::kHeadDim;
    const int64_t step_stride = static_cast<int64_t>(n_kv) * mg_df::kHeadDim;
    const int64_t kvh_off = static_cast<int64_t>(kvh) * mg_df::kHeadDim;

    for (int64_t i = lo + warp; i < hi; i += 4) {
        const int64_t cpos = i & ring_mask;
        const int64_t kv_off = slot_base + cpos * step_stride + kvh_off + lane * 4;
        const uint2 k4 = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 v4 = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const float k0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(k4.x & 0xFFFFu)));
        const float k1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(k4.x >> 16)));
        const float k2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(k4.y & 0xFFFFu)));
        const float k3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(k4.y >> 16)));
        const float dot_local = __fmaf_rn(qv[0], k0, __fmaf_rn(qv[1], k1, __fmaf_rn(qv[2], k2, __fmul_rn(qv[3], k3))));
        float vv[4] = {
            __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v4.x & 0xFFFFu))),
            __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v4.x >> 16))),
            __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v4.y & 0xFFFFu))),
            __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(v4.y >> 16))),
        };
        const float dot = dot_local;
        const float sc = mg_df::warp_sum(dot);
        const float pk = fmaxf(top, sc);
        const float rs = (top == -INFINITY) ? 0.0f : mg_df::tf_exp(__fsub_rn(top, pk));
        const float w = mg_df::tf_exp(__fsub_rn(sc, pk));
        mass = __fmaf_rn(mass, rs, w);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = __fmaf_rn(acc[j], rs, __fmul_rn(vv[j], w));
        }
        top = pk;
    }

    if (lane == 0) {
        sm[warp] = top;
        sl[warp] = mass;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) so[warp][lane * 4 + j] = acc[j];
    __syncthreads();

    if (warp == 0) {
        float peak = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float denom = 0.0f;
        float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (isfinite(peak)) {
            for (int s = 0; s < 4; ++s) {
                if (!isfinite(sm[s]) || sl[s] <= 0.0f) continue;
                const float w = mg_df::tf_exp(__fsub_rn(sm[s], peak));
                denom = __fmaf_rn(w, sl[s], denom);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    tot[j] = __fmaf_rn(w, so[s][lane * 4 + j], tot[j]);
                }
            }
        }
        const float inv_d = (denom > 0.0f) ? __fdiv_rn(1.0f, denom) : 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out[qbase + lane * 4 + j] = mg_df::store_bf16(__fmul_rn(tot[j], inv_d));
        }
    }
}

// Pass 1: Optional scale/softcap + parallel chunk Top-16 over vocab logits in shared memory (0-spill).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_softcap_topk_p1(const float* __restrict__ logits, float* __restrict__ p1_v,
                         uint32_t* __restrict__ p1_i, int vocab, int rows, int chunks,
                         float out_mult, float softcap) {
    __shared__ float s_vals[mg_df::kMaxChunkElems];
    __shared__ float sg_v[8];
    __shared__ uint32_t sg_i[8];
    const int chunk = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (chunk >= chunks || r >= rows) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per = (vocab + chunks - 1) / chunks;
    const int v0 = chunk * per;
    const int v1 = min(vocab, v0 + per);
    const int len = min(v1 - v0, mg_df::kMaxChunkElems);
    const float* row = logits + static_cast<int64_t>(r) * vocab;
    const bool do_cap = (softcap > 0.0f);

    for (int off = tid; off < len; off += 256) {
        float v = __fmul_rn(row[v0 + off], out_mult);
        if (do_cap && !isnan(v)) {
            float u = __fdiv_rn(v, softcap);
            if (u > mg_df::kSoftcapClamp) u = mg_df::kSoftcapClamp;
            if (u < -mg_df::kSoftcapClamp) u = -mg_df::kSoftcapClamp;
            v = __fmul_rn(softcap, tanhf(u));
        }
        s_vals[off] = isfinite(v) ? v : -INFINITY;
    }
    __syncthreads();

    const int64_t out_base = (static_cast<int64_t>(r) * chunks + chunk) * 16;
    const unsigned mask = 0xffffffffu;
    for (int m = 0; m < 16; ++m) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        for (int off = tid; off < len; off += 256) {
            const float v = s_vals[off];
            const uint32_t id = static_cast<uint32_t>(v0 + off);
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor_sync(mask, bv, s);
            const uint32_t oi = __shfl_xor_sync(mask, bi, s);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sg_v[warp] = bv;
            sg_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gm = sg_v[0];
            uint32_t gi = sg_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sg_v[w] > gm || (sg_v[w] == gm && sg_i[w] < gi)) {
                    gm = sg_v[w];
                    gi = sg_i[w];
                }
            }
            p1_v[out_base + m] = gm;
            p1_i[out_base + m] = gi;
            if (gi >= static_cast<uint32_t>(v0) && gi < static_cast<uint32_t>(v0 + len)) {
                s_vals[gi - static_cast<uint32_t>(v0)] = -INFINITY;
            }
        }
        __syncthreads();
    }
}

// Pass 2: Merge chunk Top-16 winners into exact row Top-16 in shared memory (0-spill).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_topk_p2(const float* __restrict__ vin, const uint32_t* __restrict__ iin,
                 float* __restrict__ vout, uint32_t* __restrict__ iout,
                 int rows, int n, int k) {
    __shared__ float s_v[mg_df::kMaxMergeElems];
    __shared__ uint32_t s_i[mg_df::kMaxMergeElems];
    __shared__ float sg_v[8];
    __shared__ uint32_t sg_i[8];
    __shared__ int sg_p[8];
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int len = min(n, mg_df::kMaxMergeElems);
    const int64_t base = static_cast<int64_t>(r) * n;

    for (int idx = tid; idx < len; idx += 256) {
        s_v[idx] = vin[base + idx];
        s_i[idx] = iin[base + idx];
    }
    __syncthreads();

    const unsigned mask = 0xffffffffu;
    for (int m = 0; m < k; ++m) {
        float bv = -INFINITY;
        uint32_t bi = 0xffffffffu;
        int bp = -1;
        for (int idx = tid; idx < len; idx += 256) {
            const float v = s_v[idx];
            const uint32_t id = s_i[idx];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
                bp = idx;
            }
        }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor_sync(mask, bv, s);
            const uint32_t oi = __shfl_xor_sync(mask, bi, s);
            const int op = __shfl_xor_sync(mask, bp, s);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bp = op;
            }
        }
        if (lane == 0) {
            sg_v[warp] = bv;
            sg_i[warp] = bi;
            sg_p[warp] = bp;
        }
        __syncthreads();
        if (tid == 0) {
            float gm = sg_v[0];
            uint32_t gi = sg_i[0];
            int gp = sg_p[0];
            for (int w = 1; w < 8; ++w) {
                if (sg_v[w] > gm || (sg_v[w] == gm && sg_i[w] < gi)) {
                    gm = sg_v[w];
                    gi = sg_i[w];
                    gp = sg_p[w];
                }
            }
            vout[static_cast<int64_t>(r) * k + m] = gm;
            iout[static_cast<int64_t>(r) * k + m] = gi;
            if (gp >= 0 && gp < len) s_v[gp] = -INFINITY;
        }
        __syncthreads();
    }
}

// DFlash-2 CandidateSelector greedy walk (rank=256, top=16, slots=15). Graph-safe via anchor_dev.
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_walk(const float* __restrict__ uv, const uint32_t* __restrict__ ui,
              const uint16_t* __restrict__ sg_h, const uint16_t* __restrict__ pred_cb,
              const uint16_t* __restrict__ succ_cb, const uint32_t* __restrict__ anchor_dev,
              uint32_t* __restrict__ out_drafts, int slots, int rank, int top, int vocab) {
    __shared__ float ah_sm[256];
    __shared__ float scores[16];
    __shared__ uint32_t prev;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) prev = anchor_dev[0];
    __syncthreads();

    for (int e = 0; e < slots; ++e) {
        const uint32_t safe_prev = (prev < static_cast<uint32_t>(vocab)) ? prev : 0u;
        const float pv = mg_df::load_bf16(pred_cb, static_cast<int64_t>(safe_prev) * rank + tid);
        const float hv = mg_df::load_bf16(sg_h, static_cast<int64_t>(e) * rank + tid);
        ah_sm[tid] = mg_df::rbf(__fmul_rn(pv, hv));
        __syncthreads();

        const int64_t row_off = static_cast<int64_t>(e) * top;
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const int c = warp * 2 + ci;
            if (c < top) {
                const uint32_t raw_cand = ui[row_off + c];
                const uint32_t cand = (raw_cand < static_cast<uint32_t>(vocab)) ? raw_cand : 0u;
                const int64_t bbase = static_cast<int64_t>(cand) * rank + lane * 8;
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float bv = mg_df::load_bf16(succ_cb, bbase + j);
                    dot = __fmaf_rn(ah_sm[lane * 8 + j], bv, dot);
                }
                const float pair = mg_df::warp_sum(dot);
                if (lane == 0) scores[c] = __fadd_rn(uv[row_off + c], pair);
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best = -INFINITY;
            int bi = 0;
            for (int c = 0; c < top; ++c) {
                if (ui[row_off + c] < static_cast<uint32_t>(vocab) && scores[c] > best) {
                    best = scores[c];
                    bi = c;
                }
            }
            prev = ui[row_off + bi];
            out_drafts[e] = prev;
        }
        __syncthreads();
    }
}

// Raw BF16 block embedding for DFlash-2 when target embed_tokens is BF16 (row 0 = *anchor_dev, rest = mask_tok).
extern "C" __global__ void __launch_bounds__(256)
tf_mg_df_block_embed_bf16(const uint16_t* __restrict__ table, const uint32_t* __restrict__ anchor_dev,
                          uint16_t* __restrict__ out, int hidden, int vocab, int block, uint32_t mask_tok) {
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = static_cast<int>(blockIdx.y);
    if (d >= hidden || r >= block) return;
    const uint32_t tok = (r == 0) ? anchor_dev[0] : mask_tok;
    const int64_t dst = static_cast<int64_t>(r) * static_cast<int64_t>(hidden) + d;
    out[dst] = (tok < static_cast<uint32_t>(vocab))
        ? table[static_cast<int64_t>(tok) * static_cast<int64_t>(hidden) + d]
        : 0u;
}

// Prepare 16-row target verify inputs (ids & positions) directly on GPU for zero-sync CUDA Graph rounds.
extern "C" __global__ void __launch_bounds__(32)
tf_mg_df_prep_verify(const uint32_t* __restrict__ anchor_dev, const uint32_t* __restrict__ drafts_dev,
                     const int64_t* __restrict__ pos0_dev, uint32_t* __restrict__ verify_ids,
                     int64_t* __restrict__ verify_pos, int block) {
    const int tid = threadIdx.x;
    if (tid >= block) return;
    verify_ids[tid] = (tid == 0) ? anchor_dev[0] : drafts_dev[tid - 1];
    verify_pos[tid] = pos0_dev[0] + static_cast<int64_t>(tid);
}

#include "muse_glimmer/df2_tree.cuh"
