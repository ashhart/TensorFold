// Clean-room zero-sync GPU-resident MTP7 chain kernels for Qwen4 (0 host syncs across draft steps).
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant constexpr uint Q4_MTP_FAULT_EXPERT_OOB = 1u << 0;
constant constexpr uint Q4_MTP_FAULT_NONFINITE = 1u << 1;
constant constexpr uint Q4_MTP_FAULT_TOKEN_OOB = 1u << 2;
constant constexpr uint Q4_MTP_FAULT_BAD_SHAPE = 1u << 3;
constant constexpr uint Q4_MTP_MAX_TOPK = 16u;
constant constexpr uint Q4_MTP_WO_GROUP = 64u;

struct Qwen4MtpChainExpert {
    const device bfloat* gate;
    const device bfloat* up;
    const device bfloat* down;
};

struct Qwen4MtpDownArgs {
    uint hidden;
    uint inter;
    uint num_experts;
    uint top_k;
    uint streams;
    uint fold_residual;
    uint use_injection;
    uint round_mid;
};

struct Qwen4MtpEmbedArgs {
    uint step;
    uint vocab;
    uint hidden;
    uint wide;
    uint norm_hidden;
    uint write_concat;
    float eps;
    uint pad0;
};

inline float q4_mtp_simd_sum32_wo(float v) {
    #pragma unroll
    for (ushort off = 16u; off > 0u; off >>= 1) {
        v = v + simd_shuffle_xor(v, off);
    }
    return v;
}

inline uint q4_mtp_simd_or32(uint v) {
    #pragma unroll
    for (ushort off = 1u; off < 32u; off <<= 1) {
        v = v | simd_shuffle_xor(v, off);
    }
    return v;
}

inline void q4_mtp_set_fault(device atomic_uint* status, uint bit) {
    atomic_fetch_or_explicit(status, bit, memory_order_relaxed);
}

inline bool q4_mtp_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// Grouped-64 FMA + XOR(16,8,4,2,1) BF16 dot matching weight_only.metal and weight_only_wide.metal bit-for-bit.
inline float q4_mtp_wo_dot64(
    const device bfloat* x,
    const device bfloat* w,
    uint k,
    uint lane,
    thread uint& nf_out
) {
    float total = 0.0f;
    uint nf = 0u;
    for (uint first = 0u; first < k; first += Q4_MTP_WO_GROUP) {
        const uint end = (first + Q4_MTP_WO_GROUP < k) ? (first + Q4_MTP_WO_GROUP) : k;
        float partial = 0.0f;
        for (uint i = first + lane; i < end; i += 32u) {
            const float xv = float(x[i]);
            const float wv = float(w[i]);
            if (!isfinite(xv) || !isfinite(wv)) nf = 1u;
            partial = fma(xv, wv, partial);
        }
        partial = q4_mtp_simd_sum32_wo(partial);
        if (!isfinite(partial)) nf = 1u;
        total = total + partial;
    }
    if (!isfinite(total)) nf = 1u;
    nf_out = q4_mtp_simd_or32(nf);
    return total;
}

// GPU top-k router for single-row MTP experts matching mtp_host.route with fail-closed atomic fault status.
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_mtp_chain_route(
    const device bfloat* logits [[buffer(0)]],
    device int* picks [[buffer(1)]],
    device float* weights [[buffer(2)]],
    device atomic_uint* status [[buffer(3)]],
    constant Qwen4MtpDownArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (a.top_k == 0u || a.top_k > Q4_MTP_MAX_TOPK || a.num_experts < a.top_k) {
        if (lane == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_BAD_SHAPE);
        return;
    }
    uint local_nf = 0u;
    for (uint idx = lane; idx < a.num_experts; idx += 32u) {
        if (!isfinite(float(logits[idx]))) local_nf = 1u;
    }
    if (q4_mtp_simd_or32(local_nf) != 0u) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            for (uint k = 0u; k < a.top_k; ++k) {
                picks[k] = -1;
                weights[k] = 0.0f;
            }
        }
        return;
    }
    int out_ids[Q4_MTP_MAX_TOPK];
    float out_vals[Q4_MTP_MAX_TOPK];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = -INFINITY;
        int best_id = -1;
        for (uint idx = lane; idx < a.num_experts; idx += 32u) {
            bool taken = false;
            for (uint prev = 0u; prev < k; ++prev) {
                if (out_ids[prev] == int(idx)) {
                    taken = true;
                    break;
                }
            }
            if (taken) continue;
            const float v = float(logits[idx]);
            if (q4_mtp_route_better(v, int(idx), best_v, best_id)) {
                best_v = v;
                best_id = int(idx);
            }
        }
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oid = simd_shuffle_xor(best_id, off);
            if (q4_mtp_route_better(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        out_ids[k] = best_id;
        out_vals[k] = best_v;
    }
    if (lane == 0u) {
        const float hi = out_vals[0];
        float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            out_vals[k] = metal::precise::exp(out_vals[k] - hi);
            sum = sum + out_vals[k];
        }
        if (!isfinite(sum) || sum <= 0.0f) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            for (uint k = 0u; k < a.top_k; ++k) {
                picks[k] = -1;
                weights[k] = 0.0f;
            }
            return;
        }
        for (uint k = 0u; k < a.top_k; ++k) {
            picks[k] = out_ids[k];
            weights[k] = out_vals[k] / sum;
        }
    }
}

// Indirect top-k expert gate+up+SwiGLU matching weight_only.metal + pf_act bit-for-bit (0 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_chain_gu_swiglu(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4MtpChainExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device bfloat* acts [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    constant Qwen4MtpDownArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = tg.y;
    const uint j = tg.x * 8u + sg;
    if (s >= a.top_k || j >= a.inter) return;
    if (a.top_k == 0u || a.top_k > Q4_MTP_MAX_TOPK || a.num_experts == 0u || a.hidden == 0u) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_BAD_SHAPE);
            acts[ulong(s) * a.inter + j] = bfloat(0.0f);
        }
        return;
    }
    const int e = picks[s];
    if (e < 0 || uint(e) >= a.num_experts) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_EXPERT_OOB);
            acts[ulong(s) * a.inter + j] = bfloat(0.0f);
        }
        return;
    }
    const device bfloat* wg = experts[uint(e)].gate + ulong(j) * a.hidden;
    const device bfloat* wu = experts[uint(e)].up + ulong(j) * a.hidden;
    uint nf_g = 0u;
    uint nf_u = 0u;
    const float sgv = q4_mtp_wo_dot64(x, wg, a.hidden, lane, nf_g);
    const float suv = q4_mtp_wo_dot64(x, wu, a.hidden, lane, nf_u);
    if (nf_g != 0u || nf_u != 0u) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            acts[ulong(s) * a.inter + j] = bfloat(0.0f);
        }
        return;
    }
    if (lane == 0u) {
        const float gv = float(bfloat(sgv));
        const float uv = float(bfloat(suv));
        const float ex = metal::precise::exp(-metal::abs(gv));
        const float silu = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
        const float res = silu * uv;
        if (!isfinite(res)) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            acts[ulong(s) * a.inter + j] = bfloat(0.0f);
        } else {
            acts[ulong(s) * a.inter + j] = bfloat(res);
        }
    }
}

// Indirect top-k expert down_proj + weighted combine + shared-expert add + optional HC residual fold (0 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_moe_down_combine(
    const device bfloat* acts [[buffer(0)]],
    const device Qwen4MtpChainExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device float* weights [[buffer(3)]],
    const device bfloat* shared [[buffer(4)]],
    const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* residual [[buffer(6)]],
    const device bfloat* injection [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    device atomic_uint* status [[buffer(9)]],
    constant Qwen4MtpDownArgs& a [[buffer(10)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg * 8u + sg;
    if (j >= a.hidden) return;
    if (a.top_k == 0u || a.top_k > Q4_MTP_MAX_TOPK || a.num_experts == 0u || a.inter == 0u ||
        (a.fold_residual != 0u && a.streams == 0u)) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_BAD_SHAPE);
            out[j] = bfloat(0.0f);
        }
        return;
    }
    const float sg_raw = float(shared_gate[0]);
    const float sh_raw = float(shared[j]);
    if (!isfinite(sg_raw) || !isfinite(sh_raw)) {
        if (lane == 0u) {
            q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            out[j] = bfloat(0.0f);
        }
        return;
    }
    const float gate_sig = 1.0f / (1.0f + metal::precise::exp(-sg_raw));
    float total = gate_sig * sh_raw;
    for (uint s = 0u; s < a.top_k; ++s) {
        const int e = picks[s];
        const float w = weights[s];
        if (e < 0 || uint(e) >= a.num_experts) {
            if (lane == 0u) {
                q4_mtp_set_fault(status, Q4_MTP_FAULT_EXPERT_OOB);
                out[j] = bfloat(0.0f);
            }
            return;
        }
        if (!isfinite(w)) {
            if (lane == 0u) {
                q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
                out[j] = bfloat(0.0f);
            }
            return;
        }
        const device bfloat* wd = experts[uint(e)].down + ulong(j) * a.inter;
        const device bfloat* ax = acts + ulong(s) * a.inter;
        uint any_nf = 0u;
        const float sum_v = q4_mtp_wo_dot64(ax, wd, a.inter, lane, any_nf);
        if (any_nf != 0u || !isfinite(sum_v)) {
            if (lane == 0u) {
                q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
                out[j] = bfloat(0.0f);
            }
            return;
        }
        if (lane == 0u) {
            const float ev = float(bfloat(sum_v));
            total = total + w * ev;
        }
    }
    if (lane != 0u) return;
    if (!isfinite(total)) {
        q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
        out[j] = bfloat(0.0f);
        return;
    }
    const bfloat branch_bf = bfloat(total);
    out[j] = branch_bf;
    if (a.fold_residual != 0u) {
        const float br = float(branch_bf);
        for (uint st = 0u; st < a.streams; ++st) {
            const ulong idx = ulong(st) * a.hidden + j;
            const float hv = float(residual[idx]);
            const float inj = a.use_injection != 0u ? float(injection[st]) : 1.0f;
            if (!isfinite(hv) || !isfinite(inj)) {
                q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
                residual[idx] = bfloat(0.0f);
                continue;
            }
            const float folded = (a.round_mid != 0u) ? (hv + float(bfloat(br * inj))) : fma(br, inj, hv);
            if (!isfinite(folded)) {
                q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
                residual[idx] = bfloat(0.0f);
            } else {
                residual[idx] = bfloat(folded);
            }
        }
    }
}

// Indirect GPU draft_tokens[step] BF16 embedding gather + exact serial host-order RMSNorm + concat (64 B TG).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_embed_indirect(
    const device uint* draft_tokens [[buffer(0)]],
    const device bfloat* embed_table [[buffer(1)]],
    const device float* embed_norm_w [[buffer(2)]],
    const device bfloat* prev_hidden [[buffer(3)]],
    const device float* hidden_norm_w [[buffer(4)]],
    device bfloat* out_embed [[buffer(5)]],
    device bfloat* out_concat [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant Qwen4MtpEmbedArgs& a [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float tg_sum[8];
    threadgroup uint tg_nf[8];
    if (a.hidden == 0u || a.vocab == 0u || !isfinite(a.eps) || a.eps < 0.0f) {
        if (tid == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_BAD_SHAPE);
        return;
    }
    const uint tok = draft_tokens[a.step];
    if (tok >= a.vocab) {
        if (tid == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_TOKEN_OOB);
        for (uint i = tid; i < a.hidden; i += 256u) {
            out_embed[i] = bfloat(0.0f);
            if (a.write_concat != 0u) out_concat[i] = bfloat(0.0f);
        }
        if (a.write_concat != 0u) {
            for (uint i = tid; i < a.wide; i += 256u) out_concat[a.hidden + i] = bfloat(0.0f);
        }
        return;
    }
    const device bfloat* row = embed_table + ulong(tok) * a.hidden;
    uint local_nf = 0u;
    for (uint i = tid; i < a.hidden; i += 256u) {
        if (!isfinite(float(row[i]))) local_nf = 1u;
    }
    const uint sg_nf = q4_mtp_simd_or32(local_nf);
    if (lane == 0u) tg_nf[sg] = sg_nf;
    if (tid == 0u) {
        float serial_ss = 0.0f;
        for (uint i = 0u; i < a.hidden; ++i) {
            const float v = float(row[i]);
            serial_ss = serial_ss + (v * v);
        }
        tg_sum[0] = serial_ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_ss = tg_sum[0];
    const uint any_nf = (tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3]) |
        (tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7]);
    const float mean_sq = (total_ss / float(a.hidden)) + a.eps;
    if (any_nf != 0u || !isfinite(mean_sq) || mean_sq <= 0.0f) {
        if (tid == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
        for (uint i = tid; i < a.hidden; i += 256u) {
            out_embed[i] = bfloat(0.0f);
            if (a.write_concat != 0u) out_concat[i] = bfloat(0.0f);
        }
        if (a.write_concat != 0u) {
            for (uint i = tid; i < a.wide; i += 256u) out_concat[a.hidden + i] = bfloat(0.0f);
        }
        return;
    }
    const float inv_rms = 1.0f / metal::precise::sqrt(mean_sq);
    uint out_nf = 0u;
    for (uint i = tid; i < a.hidden; i += 256u) {
        const float w = embed_norm_w[i];
        const float y = (float(row[i]) * inv_rms) * w;
        if (!isfinite(w) || !isfinite(y)) {
            out_nf = 1u;
            out_embed[i] = bfloat(0.0f);
            if (a.write_concat != 0u) out_concat[i] = bfloat(0.0f);
        } else {
            const bfloat yb = bfloat(y);
            out_embed[i] = yb;
            if (a.write_concat != 0u) out_concat[i] = yb;
        }
    }
    if (q4_mtp_simd_or32(out_nf) != 0u && lane == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
    if (a.write_concat == 0u || a.wide == 0u) return;
    if (a.norm_hidden != 0u) {
        uint h_nf = 0u;
        for (uint i = tid; i < a.wide; i += 256u) {
            if (!isfinite(float(prev_hidden[i]))) h_nf = 1u;
        }
        const uint h_sg_nf = q4_mtp_simd_or32(h_nf);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) tg_nf[sg] = h_sg_nf;
        if (tid == 0u) {
            float h_serial_ss = 0.0f;
            for (uint i = 0u; i < a.wide; ++i) {
                const float hv = float(prev_hidden[i]);
                h_serial_ss = h_serial_ss + (hv * hv);
            }
            tg_sum[0] = h_serial_ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float h_total = tg_sum[0];
        const uint h_any_nf = (tg_nf[0] | tg_nf[1] | tg_nf[2] | tg_nf[3]) |
            (tg_nf[4] | tg_nf[5] | tg_nf[6] | tg_nf[7]);
        const float h_mean = (h_total / float(a.wide)) + a.eps;
        if (h_any_nf != 0u || !isfinite(h_mean) || h_mean <= 0.0f) {
            if (tid == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
            for (uint i = tid; i < a.wide; i += 256u) out_concat[a.hidden + i] = bfloat(0.0f);
            return;
        }
        const float inv_h = 1.0f / metal::precise::sqrt(h_mean);
        uint hn_nf = 0u;
        for (uint i = tid; i < a.wide; i += 256u) {
            const float hw = hidden_norm_w[i];
            const float yh = (float(prev_hidden[i]) * inv_h) * hw;
            if (!isfinite(hw) || !isfinite(yh)) {
                hn_nf = 1u;
                out_concat[a.hidden + i] = bfloat(0.0f);
            } else {
                out_concat[a.hidden + i] = bfloat(yh);
            }
        }
        if (q4_mtp_simd_or32(hn_nf) != 0u && lane == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
    } else {
        uint cp_nf = 0u;
        for (uint i = tid; i < a.wide; i += 256u) {
            const bfloat hb = prev_hidden[i];
            if (!isfinite(float(hb))) {
                cp_nf = 1u;
                out_concat[a.hidden + i] = bfloat(0.0f);
            } else {
                out_concat[a.hidden + i] = hb;
            }
        }
        if (q4_mtp_simd_or32(cp_nf) != 0u && lane == 0u) q4_mtp_set_fault(status, Q4_MTP_FAULT_NONFINITE);
    }
}
