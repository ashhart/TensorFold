// Fused single-TG Qwen4 MoE router + bitonic Top-K + FP32 softmax + shared gate (zero logits DRAM round-trip).
#include <metal_stdlib>
using namespace metal;

struct Qwen4FusedRouterArgs {
    uint rows;
    uint hidden;
    uint num_experts;
    uint top_k;
    uint has_shared;
    uint pad0;
};

// Total order on (logit, expert_id): NaN first (lowest id), then larger logit, then lowest id on exact ties.
inline bool q4_fused_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// Keep the projection's two Metal dot primitives, including the compiler's arithmetic policy.
inline float q4_fused_router_dot8(uint4 xv, uint4 wv) {
    const float4 x0 = float4(as_type<bfloat4>(xv.xy));
    const float4 x1 = float4(as_type<bfloat4>(xv.zw));
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    return dot(w0, x0) + dot(w1, x1);
}

// 15-step 32-lane register bitonic sort in descending q4_fused_route_better order (best candidate at lane 0).
inline void q4_fused_router_bitonic32(thread float& val, thread int& id, uint lane) {
    #pragma unroll
    for (uint stage = 2u; stage <= 32u; stage <<= 1) {
        const bool want_best_low = ((lane & stage) == 0u);
        #pragma unroll
        for (uint stride = stage >> 1; stride > 0u; stride >>= 1) {
            const float pv = simd_shuffle_xor(val, ushort(stride));
            const int pid = simd_shuffle_xor(id, ushort(stride));
            const bool is_low = ((lane & stride) == 0u);
            const bool want_better = (is_low == want_best_low);
            const bool take = want_better
                ? q4_fused_route_better(pv, pid, val, id)
                : q4_fused_route_better(val, id, pv, pid);
            if (take) {
                val = pv;
                id = pid;
            }
        }
    }
}

// Stages x[row] once in 4 KiB TG SRAM, computes 256 expert logits + shared_gate, bitonic Top-K, and FP32 softmax.
template <bool SINGLE_ROW>
inline void q4_fused_router_topk_row(
    const device bfloat* x,
    const device bfloat* router_w,
    const device bfloat* shared_router_w,
    device int* picks,
    device bfloat* weights,
    device bfloat* shared_gate,
    constant Qwen4FusedRouterArgs& a,
    uint row,
    uint tid,
    uint sg,
    uint lane,
    threadgroup uint4* xs,
    threadgroup float* sg_v,
    threadgroup int* sg_id
) {
    if (!SINGLE_ROW && row >= a.rows) return;
    if (a.hidden == 0u || a.hidden > 2048u || (a.hidden & 7u) != 0u) return;
    if (a.num_experts == 0u || a.num_experts > 256u) return;
    if (a.top_k == 0u || a.top_k > 16u || a.top_k > a.num_experts) return;
    if (a.rows >= 32u && a.num_experts >= 32u) return;

    const uint n_vec = a.hidden >> 3;
    const device uint4* xv_row = reinterpret_cast<const device uint4*>(x + ulong(row) * a.hidden);
    if (tid < n_vec) xs[tid] = xv_row[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float logit = -INFINITY;
    int eid = -1;
    const uint groups = a.hidden >= 1024u ? 4u : 1u;
    const uint batch = 8u / groups;
    const uint local_sg = sg % groups;
    const uint local_tid = local_sg * 32u + lane;
    for (uint base = 0u; base < a.num_experts + a.has_shared; base += batch) {
        const uint proj = base + sg / groups;
        const bool active = proj < a.num_experts + a.has_shared;
        const device bfloat* w = proj < a.num_experts ? router_w + ulong(proj) * a.hidden : shared_router_w;
        const device uint4* wv = reinterpret_cast<const device uint4*>(w);
        float acc = 0.0f;
        if (active) {
            for (uint v = local_tid; v < n_vec; v += groups * 32u) {
                acc += q4_fused_router_dot8(xs[v], wv[v]);
            }
        }
        const float partial = simd_sum(acc);
        if (lane == 0u) sg_v[sg] = partial;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= base && tid < base + batch && tid < a.num_experts) {
            const uint g = (tid - base) * groups;
            const float total = groups == 4u ? sg_v[g] + sg_v[g + 1u] + sg_v[g + 2u] + sg_v[g + 3u] : sg_v[g];
            logit = float(bfloat(total));
            eid = int(tid);
        }
        if (tid == 0u && a.has_shared != 0u && base <= a.num_experts && base + batch > a.num_experts) {
            const uint g = (a.num_experts - base) * groups;
            const float total = groups == 4u ? sg_v[g] + sg_v[g + 1u] + sg_v[g + 2u] + sg_v[g + 3u] : sg_v[g];
            shared_gate[row] = bfloat(total);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    q4_fused_router_bitonic32(logit, eid, lane);
    if (lane < a.top_k) {
        sg_v[sg * 16u + lane] = logit;
        sg_id[sg * 16u + lane] = eid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg != 0u) return;
    const uint cand_count = 8u * a.top_k;
    float cv[4];
    int cid[4];
    bool alive[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint idx = lane + j * 32u;
        if (idx < cand_count) {
            const uint src_sg = idx / a.top_k;
            const uint rank = idx - src_sg * a.top_k;
            cv[j] = sg_v[src_sg * 16u + rank];
            cid[j] = sg_id[src_sg * 16u + rank];
            alive[j] = (cid[j] >= 0);
        } else {
            cv[j] = -INFINITY;
            cid[j] = -1;
            alive[j] = false;
        }
    }

    int out_ids[16];
    float out_vals[16];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = -INFINITY;
        int best_id = -1;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (!alive[j]) continue;
            if (q4_fused_route_better(cv[j], cid[j], best_v, best_id)) {
                best_v = cv[j];
                best_id = cid[j];
            }
        }
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) {
            const float ov = simd_shuffle_xor(best_v, off);
            const int oid = simd_shuffle_xor(best_id, off);
            if (q4_fused_route_better(ov, oid, best_v, best_id)) {
                best_v = ov;
                best_id = oid;
            }
        }
        out_ids[k] = best_id;
        out_vals[k] = best_v;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (alive[j] && cid[j] == best_id) alive[j] = false;
        }
    }

    if (lane == 0u) {
        const float hi = out_vals[0];
        float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) {
            out_vals[k] = precise::exp(out_vals[k] - hi);
            sum = sum + out_vals[k];
        }
        const ulong base = ulong(row) * a.top_k;
        for (uint k = 0u; k < a.top_k; ++k) {
            picks[base + k] = out_ids[k];
            weights[base + k] = bfloat(out_vals[k] / sum);
        }
    }
}

// Single-TG M=1 decode fused router + Top-K + shared gate (256 threads, 5120 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_fused_router_topk_r1(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* router_w [[buffer(1)]],
    const device bfloat* shared_router_w [[buffer(2)]],
    device int* picks [[buffer(3)]],
    device bfloat* weights [[buffer(4)]],
    device bfloat* shared_gate [[buffer(5)]],
    constant Qwen4FusedRouterArgs& a [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 xs[256];
    threadgroup float sg_v[128];
    threadgroup int sg_id[128];
    q4_fused_router_topk_row<true>(
        x, router_w, shared_router_w, picks, weights, shared_gate, a, 0u, tid, sg, lane, xs, sg_v, sg_id
    );
}

// Multi-row fused router + Top-K + shared gate (1 TG per row, 256 threads, 5120 B TG SRAM).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_fused_router_topk_m(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* router_w [[buffer(1)]],
    const device bfloat* shared_router_w [[buffer(2)]],
    device int* picks [[buffer(3)]],
    device bfloat* weights [[buffer(4)]],
    device bfloat* shared_gate [[buffer(5)]],
    constant Qwen4FusedRouterArgs& a [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint4 xs[256];
    threadgroup float sg_v[128];
    threadgroup int sg_id[128];
    q4_fused_router_topk_row<false>(
        x, router_w, shared_router_w, picks, weights, shared_gate, a, row, tid, sg, lane, xs, sg_v, sg_id
    );
}
