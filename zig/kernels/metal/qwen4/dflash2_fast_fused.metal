
struct Q4D2TopkP {
    uint rows;
    uint vocab;
    uint k;
    uint stride;
};

struct Q4D2SpanCand {
    uint key;
    uint token;
    uint score_bits;
    uint pad;
};

struct Q4D2TopkEntry {
    uint token;
    uint score_bits;
};

struct Q4D2TopkRow {
    uint nonfinite;
    uint count;
    Q4D2TopkEntry entries[16];
};

inline uint q4d2_bf16_ord_key(ushort raw) {
    return (raw & 0x8000u)
        ? ((raw == 0x8000u) ? 0x8000u : (0xFFFFu - uint(raw)))
        : (uint(raw) | 0x8000u);
}

// Pass 1 of 64-span vectorized BF16 top-k; supports vocab <= 262144 and k <= 16.
[[max_total_threads_per_threadgroup(512)]]
[[kernel]] void tf_q4d2_topk_span64(
    device const ushort* logits [[buffer(0)]],
    device Q4D2SpanCand* cands [[buffer(1)]],
    device uint* span_nf [[buffer(2)]],
    constant Q4D2TopkP& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = gid.x;
    const uint row = gid.y;
    if (row >= p.rows || s >= 64u) return;

    const uint span_len = (p.vocab + 63u) >> 6;
    const uint start = s * span_len;
    const uint end = min(start + span_len, p.vocab);
    const uint cnt = (end > start) ? (end - start) : 0u;
    device const ushort* row_ptr = logits + size_t(row) * p.stride;

    ushort rw[8];
    uint pk[8];
    uint nf = 0u;

    const uint b0 = tid * 4u;
    if (b0 + 4u <= cnt && (((start + b0) & 3u) == 0u)) {
        const ushort4 v = *reinterpret_cast<device const ushort4*>(row_ptr + start + b0);
        rw[0] = v.x; rw[1] = v.y; rw[2] = v.z; rw[3] = v.w;
    } else {
        for (uint j = 0u; j < 4u; ++j) {
            rw[j] = (b0 + j < cnt) ? row_ptr[start + b0 + j] : ushort(0u);
        }
    }
    const uint b1 = 2048u + tid * 4u;
    if (b1 + 4u <= cnt && (((start + b1) & 3u) == 0u)) {
        const ushort4 v = *reinterpret_cast<device const ushort4*>(row_ptr + start + b1);
        rw[4] = v.x; rw[5] = v.y; rw[6] = v.z; rw[7] = v.w;
    } else {
        for (uint j = 0u; j < 4u; ++j) {
            rw[4u + j] = (b1 + j < cnt) ? row_ptr[start + b1 + j] : ushort(0u);
        }
    }

    uint best_pk = 0u;
    uint best_j = 0u;
    for (uint j = 0u; j < 8u; ++j) {
        const uint loc = (j < 4u) ? (b0 + j) : (b1 + (j - 4u));
        if (loc < cnt) {
            const ushort raw = rw[j];
            if ((raw & 0x7f80u) == 0x7f80u) {
                nf |= ((raw & 0x007fu) != 0u) ? 1u : (((raw & 0x8000u) == 0u) ? 2u : 4u);
                pk[j] = 0u;
            } else {
                const uint key = q4d2_bf16_ord_key(raw);
                const uint cur = (key << 12) | (4095u - loc);
                pk[j] = cur;
                if (cur > best_pk) {
                    best_pk = cur;
                    best_j = j;
                }
            }
        } else {
            pk[j] = 0u;
        }
    }

    threadgroup uint tg_smax[16];
    threadgroup uint tg_val[1];

    const uint sg_nf = simd_or(nf);
    if (lane == 0u) tg_smax[sg] = sg_nf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint tot = simd_or(lane < 16u ? tg_smax[lane] : 0u);
        if (lane == 0u) {
            tg_val[0] = tot;
            span_nf[row * 64u + s] = tot;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_val[0] != 0u) return;

    const uint out_base = (row * 64u + s) * 16u;
    for (uint iter = 0u; iter < p.k; ++iter) {
        const uint sm = simd_max(best_pk);
        if (lane == 0u) tg_smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint gm = simd_max(lane < 16u ? tg_smax[lane] : 0u);
            if (lane == 0u) tg_val[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint win = tg_val[0];
        if (win == 0u) {
            if (tid == 0u) cands[out_base + iter] = { 0u, 0xFFFFFFFFu, 0u, 0u };
        } else if (best_pk == win) {
            const uint win_loc = 4095u - (win & 4095u);
            cands[out_base + iter] = { win >> 12, start + win_loc, uint(rw[best_j]) << 16, 0u };
            pk[best_j] = 0u;
            best_pk = 0u;
            best_j = 0u;
            for (uint j = 0u; j < 8u; ++j) {
                if (pk[j] > best_pk) {
                    best_pk = pk[j];
                    best_j = j;
                }
            }
        }
    }
}

// Pass 2 of 64-span BF16 top-k: merges 64x16 span candidates into Top.contract.Row.
[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void tf_q4d2_topk_merge64(
    device const Q4D2SpanCand* cands [[buffer(0)]],
    device const uint* span_nf [[buffer(1)]],
    device Q4D2TopkRow* rows_out [[buffer(2)]],
    constant Q4D2TopkP& p [[buffer(3)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = gid;
    if (row >= p.rows) return;

    threadgroup uint tg_smax[32];
    threadgroup uint tg_val[1];

    const uint nf_in = (tid < 64u) ? span_nf[row * 64u + tid] : 0u;
    const uint nf_sg = simd_or(nf_in);
    if (lane == 0u) tg_smax[sg] = nf_sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint tot = simd_or(lane < 2u ? tg_smax[lane] : 0u);
        if (lane == 0u) tg_val[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device Q4D2TopkRow& out = rows_out[row];
    if (tg_val[0] != 0u) {
        if (tid < 16u) out.entries[tid] = { 0xFFFFFFFFu, 0u };
        if (tid == 0u) { out.nonfinite = tg_val[0]; out.count = 0u; }
        return;
    }

    const uint s = tid >> 4;
    const uint slot = tid & 15u;
    Q4D2SpanCand cand = { 0u, 0xFFFFFFFFu, 0u, 0u };
    uint packed = 0u;
    if (slot < p.k) {
        cand = cands[(row * 64u + s) * 16u + slot];
        if (cand.key != 0u) packed = (cand.key << 10) | (1023u - tid);
    }

    for (uint iter = 0u; iter < p.k; ++iter) {
        const uint sm = simd_max(packed);
        if (lane == 0u) tg_smax[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint gm = simd_max(tg_smax[lane]);
            if (lane == 0u) tg_val[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint win = tg_val[0];
        if (win != 0u && packed == win) {
            out.entries[iter] = { cand.token, cand.score_bits };
            packed = 0u;
        }
    }
    if (tid >= p.k && tid < 16u) out.entries[tid] = { 0xFFFFFFFFu, 0u };
    if (tid == 0u) { out.nonfinite = 0u; out.count = p.k; }
}

struct Q4D2AbsorbAll5 {
    uint rows;
    uint cap;
    uint kv_heads;
    uint dim;
    float eps;
};

// Fuses all 5 layers of k_norm, RoPE, and K/V ring scatter into one dispatch.
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void tf_q4d2_absorb_scatter_all5(
    device const bfloat* KV_ALL5 [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    constant Q4D2AbsorbAll5& a [[buffer(3)]],
    device const float* kw0 [[buffer(4)]],
    device const float* kw1 [[buffer(5)]],
    device const float* kw2 [[buffer(6)]],
    device const float* kw3 [[buffer(7)]],
    device const float* kw4 [[buffer(8)]],
    device bfloat* kr0 [[buffer(9)]],
    device bfloat* kr1 [[buffer(10)]],
    device bfloat* kr2 [[buffer(11)]],
    device bfloat* kr3 [[buffer(12)]],
    device bfloat* kr4 [[buffer(13)]],
    device bfloat* vr0 [[buffer(14)]],
    device bfloat* vr1 [[buffer(15)]],
    device bfloat* vr2 [[buffer(16)]],
    device bfloat* vr3 [[buffer(17)]],
    device bfloat* vr4 [[buffer(18)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kh = gid.x;
    const uint row = gid.y;
    const uint lyr = gid.z;
    if (kh >= a.kv_heads || row >= a.rows || lyr >= 5u) return;

    device const float* kw = (lyr == 0u) ? kw0 : (lyr == 1u) ? kw1 : (lyr == 2u) ? kw2 : (lyr == 3u) ? kw3 : kw4;
    device bfloat* kr = (lyr == 0u) ? kr0 : (lyr == 1u) ? kr1 : (lyr == 2u) ? kr2 : (lyr == 3u) ? kr3 : kr4;
    device bfloat* vr = (lyr == 0u) ? vr0 : (lyr == 1u) ? vr1 : (lyr == 2u) ? vr2 : (lyr == 3u) ? vr3 : vr4;

    const uint kv_w = a.kv_heads * a.dim;
    const uint row_stride = 5u * 2u * kv_w;
    device const bfloat* k_src = KV_ALL5 + size_t(row) * row_stride + size_t(lyr * 2u) * kv_w + size_t(kh) * a.dim;
    device const bfloat* v_src = k_src + kv_w;

    const uint d0 = lane * 4u;
    const float4 k4 = float4(*reinterpret_cast<device const bfloat4*>(k_src + d0));
    const float ss = simd_sum(fma(k4.x, k4.x, fma(k4.y, k4.y, fma(k4.z, k4.z, k4.w * k4.w))));
    const float inv = 1.0f / precise::sqrt(ss / float(a.dim) + a.eps);

    threadgroup bfloat nrm[128];
    const float4 w4 = *reinterpret_cast<device const float4*>(kw + d0);
    *reinterpret_cast<threadgroup bfloat4*>(nrm + d0) = bfloat4(k4 * inv * w4);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int pos_i = positions[row];
    const uint slot = uint(pos_i) % a.cap;
    const size_t dst_off = (size_t(slot) * a.kv_heads + kh) * a.dim;
    device bfloat* kd = kr + dst_off;
    device bfloat* vd = vr + dst_off;

    *reinterpret_cast<device bfloat4*>(vd + d0) = *reinterpret_cast<device const bfloat4*>(v_src + d0);

    const uint pairs = a.dim >> 1;
    for (uint c = lane; c < pairs; c += 32u) {
        const float angle = float(pos_i) * inv_freq[c];
        const float cs = precise::cos(angle), sn = precise::sin(angle);
        const float lo = float(nrm[c]), hi = float(nrm[c + pairs]);
        kd[c] = bfloat(lo * cs - hi * sn);
        kd[c + pairs] = bfloat(hi * cs + lo * sn);
    }
}

struct Q4D2QkvPrep {
    uint rows;
    uint heads;
    uint kv_heads;
    uint dim;
    float eps;
};

// Single-dispatch QK RMSNorm, RoPE, and V extraction from fused QKV.
[[max_total_threads_per_threadgroup(32)]]
[[kernel]] void tf_q4d2_qk_norm_rope(
    device const bfloat* QKV [[buffer(0)]],
    device const int* positions [[buffer(1)]],
    device const float* inv_freq [[buffer(2)]],
    device const float* qw [[buffer(3)]],
    device const float* kw [[buffer(4)]],
    device bfloat* Q_out [[buffer(5)]],
    device bfloat* K_out [[buffer(6)]],
    device bfloat* V_out [[buffer(7)]],
    constant Q4D2QkvPrep& a [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = gid.x;
    const uint row = gid.y;
    if (unit >= a.heads + a.kv_heads || row >= a.rows) return;
    const bool is_q = (unit < a.heads);
    const uint h = is_q ? unit : (unit - a.heads);
    const uint q_w = a.heads * a.dim;
    const uint kv_w = a.kv_heads * a.dim;
    const uint stride = q_w + 2u * kv_w;

    device const bfloat* src = QKV + size_t(row) * stride + (is_q ? 0u : q_w) + size_t(h) * a.dim;
    device const float* w = is_q ? qw : kw;

    const uint d0 = lane * 4u;
    const float4 x4 = float4(*reinterpret_cast<device const bfloat4*>(src + d0));
    const float ss = simd_sum(fma(x4.x, x4.x, fma(x4.y, x4.y, fma(x4.z, x4.z, x4.w * x4.w))));
    const float inv = 1.0f / precise::sqrt(ss / float(a.dim) + a.eps);

    threadgroup bfloat nrm[128];
    const float4 w4 = *reinterpret_cast<device const float4*>(w + d0);
    *reinterpret_cast<threadgroup bfloat4*>(nrm + d0) = bfloat4(x4 * inv * w4);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = (is_q ? Q_out : K_out) + (size_t(row) * (is_q ? a.heads : a.kv_heads) + h) * a.dim;
    const int pos_i = positions[row];
    const uint pairs = a.dim >> 1;
    for (uint c = lane; c < pairs; c += 32u) {
        const float angle = float(pos_i) * inv_freq[c];
        const float cs = precise::cos(angle), sn = precise::sin(angle);
        const float lo = float(nrm[c]), hi = float(nrm[c + pairs]);
        dst[c] = bfloat(lo * cs - hi * sn);
        dst[c + pairs] = bfloat(hi * cs + lo * sn);
    }

    if (!is_q) {
        device const bfloat* v_src = QKV + size_t(row) * stride + q_w + kv_w + size_t(h) * a.dim;
        device bfloat* v_dst = V_out + (size_t(row) * a.kv_heads + h) * a.dim;
        *reinterpret_cast<device bfloat4*>(v_dst + d0) = *reinterpret_cast<device const bfloat4*>(v_src + d0);
    }
}

struct Q4D2Conv1Norm {
    uint rows;
    uint width;
    uint group;
    uint block;
    uint branch;
    uint row_start;
    float eps;
};

// Single-dispatch fused dynamic conv (branch 1), residual add, and RMSNorm.
[[max_total_threads_per_threadgroup(1024)]]
[[kernel]] void tf_q4d2_conv1_res_norm(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* D [[buffer(1)]],
    device const bfloat* B [[buffer(2)]],
    device const bfloat* R [[buffer(3)]],
    device const float* NW [[buffer(4)]],
    device bfloat* HIDDEN [[buffer(5)]],
    device bfloat* NORM [[buffer(6)]],
    constant Q4D2Conv1Norm& a [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= a.rows) return;
    const uint width = a.width;
    const uint groups = width / a.group;
    const uint dyn_stride = 4u * groups;
    const bool has_lag1 = (row % a.block) != 0u;
    const bool emit_norm = (row >= a.row_start);

    float hv[2];
    float ss = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint col = lid + j * 1024u;
        if (col < width) {
            const uint g = col / a.group;
            float total = 0.0f;
            {
                const float x0 = float(X[size_t(row) * width + col]);
                const float b0 = float(B[(a.branch * 2u) * width + col]);
                const float d0 = float(D[size_t(row) * dyn_stride + (a.branch * 2u) * groups + g]);
                total = float(bfloat(total + float(bfloat(b0 * x0))));
                total = float(bfloat(total + float(bfloat(d0 * x0))));
            }
            {
                const float x1 = has_lag1 ? float(X[size_t(row - 1u) * width + col]) : 0.0f;
                const float b1 = float(B[(a.branch * 2u + 1u) * width + col]);
                const float d1 = float(D[size_t(row) * dyn_stride + (a.branch * 2u + 1u) * groups + g]);
                total = float(bfloat(total + float(bfloat(b1 * x1))));
                total = float(bfloat(total + float(bfloat(d1 * x1))));
            }
            const float conv = float(bfloat(total));
            const bfloat hb = bfloat(float(R[size_t(row) * width + col]) + conv);
            HIDDEN[size_t(row) * width + col] = hb;
            const float hf = float(hb);
            hv[j] = hf;
            ss = fma(hf, hf, ss);
        } else {
            hv[j] = 0.0f;
        }
    }

    if (!emit_norm) return;

    threadgroup float sm[32];
    threadgroup float inv_tg[1];
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = simd_sum(sm[lane]);
        if (lane == 0u) inv_tg[0] = 1.0f / precise::sqrt(tot / float(width) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = inv_tg[0];

    const uint out_row = row - a.row_start;
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
        const uint col = lid + j * 1024u;
        if (col < width) {
            NORM[size_t(out_row) * width + col] = bfloat(hv[j] * inv * NW[col]);
        }
    }
}
