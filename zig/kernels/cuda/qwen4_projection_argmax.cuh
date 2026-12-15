// ---- Opt-in exact fused BF16 LM-head greedy argmax (matches tf_argmax_rows_i32_kernel) ----

struct TfWoArgmaxMeta {
    int cols_per_tg;
    int num_parts;
    int aligned16;
    int reserved;
};

__device__ __forceinline__ uint4 tf_wo_pack_cand(TFMaxCandidate c) {
    return make_uint4(c.key, c.nan, uint32_t(c.column), uint32_t(c.column >> 32));
}

__device__ __forceinline__ TFMaxCandidate tf_wo_unpack_cand(uint4 v) {
    TFMaxCandidate c;
    c.key = v.x;
    c.nan = v.y;
    c.column = (uint64_t(v.w) << 32) | uint64_t(v.z);
    return c;
}

__device__ __forceinline__ TFMaxCandidate tf_wo_argmax_warp(TFMaxCandidate c) {
    for (int offset = 16; offset != 0; offset >>= 1) {
        TFMaxCandidate other;
        other.key = __shfl_down_sync(0xffffffffu, c.key, offset);
        other.nan = __shfl_down_sync(0xffffffffu, c.nan, offset);
        const uint32_t lo = __shfl_down_sync(0xffffffffu, uint32_t(c.column), offset);
        const uint32_t hi = __shfl_down_sync(0xffffffffu, uint32_t(c.column >> 32), offset);
        other.column = (uint64_t(hi) << 32) | uint64_t(lo);
        c = tf_max_pick(c, other);
    }
    return c;
}

template<int RM>
__device__ __forceinline__ void tf_wo_c_bf16_argmax_part_run(
    const unsigned short* x, const unsigned char* w, uint4* parts,
    TfWeightOnly p, TfWoArgmaxMeta meta) {
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    const int part = int(blockIdx.x);
    const int row0 = int(blockIdx.y) * RM;
    if (part >= meta.num_parts || row0 >= p.rows) return;
    const int col_lo = part * meta.cols_per_tg;
    const int col_hi = (p.n - col_lo < meta.cols_per_tg) ? p.n : (col_lo + meta.cols_per_tg);
    const int g = lane >> 2, t = lane & 3;
    const TF_INDEX k_u4 = (TF_INDEX)(p.k >> 3);
    TFMaxCandidate best[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) best[r] = tf_max_empty();
    if (RM == 1 && meta.aligned16 != 0 && p.k >= 512) {
        const unsigned short* x_row = x + (TF_INDEX)row0 * (TF_INDEX)p.k;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        for (int col0 = col_lo + sg * 2; col0 < col_hi; col0 += 8) {
            const int col1 = col0 + 1;
            const bool has1 = col1 < col_hi;
            const int safe_col1 = has1 ? col1 : col0;
            const unsigned char* w_c0 = w + (TF_INDEX)col0 * (TF_INDEX)p.k * 2ull;
            const unsigned char* w_c1 = w + (TF_INDEX)safe_col1 * (TF_INDEX)p.k * 2ull;
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_c0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(w_c1);
            float t0 = 0.0f, t1 = 0.0f;
            int first = 0;
            for (; first + 512 <= p.k; first += 512) {
                const int idx0 = (first >> 3) + g * 8 + t;
                const int idx1 = idx0 + 4;
                const uint4 x0 = xv[idx0];
                const uint4 x1 = xv[idx1];
                const uint4 w0_0 = wv0[idx0];
                const uint4 w1_0 = wv0[idx1];
                const uint4 w0_1 = wv1[idx0];
                const uint4 w1_1 = wv1[idx1];
                t0 = tf_wo_c_gather8_add<0>(t0, tf_wo_c_bf16_group4t<0>(x0, x1, w0_0, w1_0), lane);
                t1 = tf_wo_c_gather8_add<0>(t1, tf_wo_c_bf16_group4t<0>(x0, x1, w0_1, w1_1), lane);
            }
            const unsigned short* wu0 = reinterpret_cast<const unsigned short*>(w_c0);
            const unsigned short* wu1 = reinterpret_cast<const unsigned short*>(w_c1);
            for (; first + 64 <= p.k; first += 64) {
                const float a0 = tf_wo_bf(x_row[first + lane]);
                const float a1 = tf_wo_bf(x_row[first + 32 + lane]);
                const float r0 = tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(a0, tf_wo_bf(wu0[first + lane]), a1, tf_wo_bf(wu0[first + 32 + lane])));
                const float r1 = tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(a0, tf_wo_bf(wu1[first + lane]), a1, tf_wo_bf(wu1[first + 32 + lane])));
                if (lane == 0) { t0 += r0; t1 += r1; }
            }
            for (; first < p.k; first += 64) {
                const float r0 = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(x_row, w_c0, p.k, first, lane, 0));
                const float r1 = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(x_row, w_c1, p.k, first, lane, 0));
                if (lane == 0) { t0 += r0; t1 += r1; }
            }
            if (lane == 0) {
                best[0] = tf_max_pick(best[0], tf_max_bits(uint32_t(tf_wo_round(t0)) << 16, uint64_t(col0)));
                if (has1) best[0] = tf_max_pick(best[0], tf_max_bits(uint32_t(tf_wo_round(t1)) << 16, uint64_t(col1)));
            }
        }
    } else if (RM > 1 && RM <= 4 && meta.aligned16 != 0) {
        // Two columns per warp share each row's activation loads; every column keeps its own unchanged sum order.
        const uint4* xv_base = reinterpret_cast<const uint4*>(x);
        for (int col0 = col_lo + sg * 2; col0 < col_hi; col0 += 8) {
            const int col1 = col0 + 1;
            const bool has1 = col1 < col_hi;
            const int safe_col1 = has1 ? col1 : col0;
            const unsigned char* w_c0 = w + (TF_INDEX)col0 * (TF_INDEX)p.k * 2ull;
            const unsigned char* w_c1 = w + (TF_INDEX)safe_col1 * (TF_INDEX)p.k * 2ull;
            const uint4* wv0 = reinterpret_cast<const uint4*>(w_c0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(w_c1);
            float t0[RM], t1[RM];
#pragma unroll
            for (int r = 0; r < RM; ++r) { t0[r] = 0.0f; t1[r] = 0.0f; }
            int first = 0;
            for (; first + 512 <= p.k; first += 512) {
                const int idx0 = (first >> 3) + g * 8 + t;
                const int idx1 = idx0 + 4;
                const uint4 w0_0 = wv0[idx0];
                const uint4 w1_0 = wv0[idx1];
                const uint4 w0_1 = wv1[idx0];
                const uint4 w1_1 = wv1[idx1];
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
                    const uint4 x0 = xv[idx0];
                    const uint4 x1 = xv[idx1];
                    t0[r] = tf_wo_c_gather8_add<0>(t0[r], tf_wo_c_bf16_group4t<0>(x0, x1, w0_0, w1_0), lane);
                    t1[r] = tf_wo_c_gather8_add<0>(t1[r], tf_wo_c_bf16_group4t<0>(x0, x1, w0_1, w1_1), lane);
                }
            }
            const unsigned short* wu0 = reinterpret_cast<const unsigned short*>(w_c0);
            const unsigned short* wu1 = reinterpret_cast<const unsigned short*>(w_c1);
            for (; first + 64 <= p.k; first += 64) {
                const float bw00 = tf_wo_bf(wu0[first + lane]);
                const float bw10 = tf_wo_bf(wu0[first + 32 + lane]);
                const float bw01 = tf_wo_bf(wu1[first + lane]);
                const float bw11 = tf_wo_bf(wu1[first + 32 + lane]);
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const unsigned short* xr = x + (TF_INDEX)rr * (TF_INDEX)p.k;
                    const float a0 = tf_wo_bf(xr[first + lane]);
                    const float a1 = tf_wo_bf(xr[first + 32 + lane]);
                    const float res0 = tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(a0, bw00, a1, bw10));
                    const float res1 = tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(a0, bw01, a1, bw11));
                    if (lane == 0) { t0[r] += res0; t1[r] += res1; }
                }
            }
            for (; first < p.k; first += 64) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const unsigned short* xr = x + (TF_INDEX)rr * (TF_INDEX)p.k;
                    const float res0 = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(xr, w_c0, p.k, first, lane, 0));
                    const float res1 = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(xr, w_c1, p.k, first, lane, 0));
                    if (lane == 0) { t0[r] += res0; t1[r] += res1; }
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (row0 + r >= p.rows) continue;
                    best[r] = tf_max_pick(best[r], tf_max_bits(uint32_t(tf_wo_round(t0[r])) << 16, uint64_t(col0)));
                    if (has1) best[r] = tf_max_pick(best[r], tf_max_bits(uint32_t(tf_wo_round(t1[r])) << 16, uint64_t(col1)));
                }
            }
        }
    } else if (meta.aligned16 != 0) {
        const uint4* xv_base = reinterpret_cast<const uint4*>(x);
        for (int col = col_lo + sg; col < col_hi; col += 4) {
            const unsigned char* w_col = w + (TF_INDEX)col * (TF_INDEX)p.k * 2ull;
            const uint4* wv = reinterpret_cast<const uint4*>(w_col);
            float total[RM];
#pragma unroll
            for (int r = 0; r < RM; ++r) total[r] = 0.0f;
            int first = 0;
            for (; first + 512 <= p.k; first += 512) {
                const int idx0 = (first >> 3) + g * 8 + t;
                const int idx1 = idx0 + 4;
                const uint4 w0 = wv[idx0];
                const uint4 w1 = wv[idx1];
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const uint4* xv = xv_base + (TF_INDEX)rr * k_u4;
                    total[r] = tf_wo_c_gather8_add<0>(total[r], tf_wo_c_bf16_group4t<0>(xv[idx0], xv[idx1], w0, w1), lane);
                }
            }
            const unsigned short* wu = reinterpret_cast<const unsigned short*>(w_col);
            for (; first + 64 <= p.k; first += 64) {
                const float bw0 = tf_wo_bf(wu[first + lane]);
                const float bw1 = tf_wo_bf(wu[first + 32 + lane]);
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const unsigned short* xr = x + (TF_INDEX)rr * (TF_INDEX)p.k;
                    const float res = tf_wo_c_reduce32<0>(tf_wo_c_pair_fma<0>(tf_wo_bf(xr[first + lane]), bw0, tf_wo_bf(xr[first + 32 + lane]), bw1));
                    if (lane == 0) total[r] += res;
                }
            }
            for (; first < p.k; first += 64) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const float res = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(x + (TF_INDEX)rr * (TF_INDEX)p.k, w_col, p.k, first, lane, 0));
                    if (lane == 0) total[r] += res;
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (row0 + r < p.rows) best[r] = tf_max_pick(best[r], tf_max_bits(uint32_t(tf_wo_round(total[r])) << 16, uint64_t(col)));
                }
            }
        }
    } else {
        for (int col = col_lo + sg; col < col_hi; col += 4) {
            const unsigned char* w_col = w + (TF_INDEX)col * (TF_INDEX)p.k * 2ull;
            float total[RM];
#pragma unroll
            for (int r = 0; r < RM; ++r) total[r] = 0.0f;
            for (int first = 0; first < p.k; first += 64) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                    const float res = tf_wo_c_reduce32<0>(tf_wo_bf16_tail_lane(x + (TF_INDEX)rr * (TF_INDEX)p.k, w_col, p.k, first, lane, 0));
                    if (lane == 0) total[r] += res;
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int r = 0; r < RM; ++r) {
                    if (row0 + r < p.rows) best[r] = tf_max_pick(best[r], tf_max_bits(uint32_t(tf_wo_round(total[r])) << 16, uint64_t(col)));
                }
            }
        }
    }
    __shared__ TFMaxCandidate sh[4 * RM];
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) sh[sg * RM + r] = best[r];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int r = 0; r < RM; ++r) {
            if (row0 + r < p.rows) {
                TFMaxCandidate win = sh[r];
                for (int s = 1; s < 4; ++s) win = tf_max_pick(win, sh[s * RM + r]);
                parts[(TF_INDEX)(row0 + r) * (TF_INDEX)meta.num_parts + (TF_INDEX)part] = tf_wo_pack_cand(win);
            }
        }
    }
}

#define TF_WO_CU_ARGMAX_PART(NAME, RM) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
uint4* parts, TfWeightOnly p, TfWoArgmaxMeta meta) { \
    tf_wo_c_bf16_argmax_part_run<RM>(x, w, parts, p, meta); \
}

TF_WO_CU_ARGMAX_PART(tf_qwen4_bf16_argmax_part_m1, 1)
TF_WO_CU_ARGMAX_PART(tf_qwen4_bf16_argmax_part_m2, 2)
TF_WO_CU_ARGMAX_PART(tf_qwen4_bf16_argmax_part_m4, 4)
TF_WO_CU_ARGMAX_PART(tf_qwen4_bf16_argmax_part_m8, 8)
TF_WO_CU_ARGMAX_PART(tf_qwen4_bf16_argmax_part_m16, 16)

extern "C" __global__ void __launch_bounds__(128) tf_qwen4_bf16_argmax_join(
    const uint4* parts, int32_t* out, int rows, int num_parts) {
    const int row = int(blockIdx.x);
    if (row >= rows) return;
    const int lane = int(threadIdx.x & 31u);
    const int sg = int(threadIdx.x >> 5);
    TFMaxCandidate best = tf_max_empty();
    const TF_INDEX base = (TF_INDEX)row * (TF_INDEX)num_parts;
    for (int i = int(threadIdx.x); i < num_parts; i += 128) {
        best = tf_max_pick(best, tf_wo_unpack_cand(parts[base + (TF_INDEX)i]));
    }
    best = tf_wo_argmax_warp(best);
    __shared__ TFMaxCandidate sh[4];
    if (lane == 0) sh[sg] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        TFMaxCandidate win = sh[0];
        for (int s = 1; s < 4; ++s) win = tf_max_pick(win, sh[s]);
        out[row] = int32_t(win.column);
    }
}
