
// ============================================================================
// 5. Fused Ergo Sigmoid + Router-Bias Top-K Router
//    Computes FP32 logits from gate_kernel_T [E, H] (transposed on load),
//    probs = sigmoid(logits), sel_scores = probs + router_bias, top_k selection,
//    and renormalization * routed_scaling_factor (2.8284271247461903 = 2*sqrt(2)).
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoRouterParams {
    uint  rows;
    uint  hidden;
    uint  n_experts;             // <= ERGO_MAX_ROUTER_EXPERTS (256 for Ergo)
    uint  top_k;                 // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    uint  has_bias;              // 1 for Ergo router_bias
    float routed_scaling_factor; // 2.8284271247461903
};

kernel void ergo_sigmoid_topk_router(
    const device bfloat* X              [[buffer(0)]],
    const device bfloat* gate_kernel_T  [[buffer(1)]],
    const device float* router_bias     [[buffer(2)]],
    device uint* out_ids                [[buffer(3)]],
    device float* out_weights           [[buffer(4)]],
    constant ErgoRouterParams& p        [[buffer(5)]],
    uint2 gid                           [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort sg                           [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;

    threadgroup float probs_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float score_s[ERGO_MAX_ROUTER_EXPERTS];
    threadgroup float sg_v[8];
    threadgroup uint  sg_i[8];

    const device bfloat* x_row = X + ulong(row) * p.hidden;
    uint k4 = p.hidden >> 2;
    const device vec<bfloat, 4>* x4 = (const device vec<bfloat, 4>*)x_row;

    // 1. FP32 logits = X[row] @ gate_kernel_T^T -> sigmoid + bias
    for (uint e = uint(sg); e < p.n_experts; e += 8u) {
        const device vec<bfloat, 4>* w4 = (const device vec<bfloat, 4>*)(gate_kernel_T + ulong(e) * p.hidden);
        float4 acc = float4(0.0f);
        for (uint i = uint(lane); i < k4; i += 32u) {
            acc = fma(float4(x4[i]), float4(w4[i]), acc);
        }
        float logit = simd_sum((acc.x + acc.y) + (acc.z + acc.w));
        if (lane == 0u) {
            float prob = (logit >= 0.0f) ? (1.0f / (1.0f + exp(-logit)))
                                         : (exp(logit) / (1.0f + exp(logit)));
            probs_s[e] = prob;
            score_s[e] = router_score((p.has_bias != 0u) ? (prob + router_bias[e]) : prob);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Exact deterministic top-k selection by sel_scores (tie-break: lower expert id)
    threadgroup uint  sel_idx[ERGO_MAX_ROUTER_TOPK];
    threadgroup float sel_prob[ERGO_MAX_ROUTER_TOPK];

    for (uint k = 0u; k < p.top_k; ++k) {
        float best_v = -INFINITY;
        uint  best_i = 0xFFFFFFFFu;
        for (uint e = uint(tid); e < p.n_experts; e += 256u) {
            float v = score_s[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        // Simdgroup argmax reduction
        ERGO_UNROLL for (ushort off = 16u; off >= 1u; off >>= 1) {
            float ov = simd_shuffle_xor(best_v, off);
            uint  oi = simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_v[sg] = best_v;
            sg_i[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_v[0];
            uint  gi = sg_i[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_v[s] > gv || (sg_v[s] == gv && sg_i[s] < gi)) {
                    gv = sg_v[s];
                    gi = sg_i[s];
                }
            }
            gi = min(gi, p.n_experts - 1u);
            sel_idx[k]  = gi;
            sel_prob[k] = probs_s[gi];
            score_s[gi] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Renormalize selected probabilities & apply routed_scaling_factor (2*sqrt(2))
    if (tid == 0u) {
        float denom = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) denom += sel_prob[k];
        device uint*  id_dst = out_ids     + ulong(row) * p.top_k;
        device float* w_dst  = out_weights + ulong(row) * p.top_k;
        for (uint k = 0u; k < p.top_k; ++k) {
            id_dst[k] = sel_idx[k];
            w_dst[k]  = float(bfloat(sel_prob[k] / (denom + 1e-20f) * p.routed_scaling_factor)); // :404-405
        }
    }
}

// ============================================================================
// 6. Exact ReLU^2 Activation: bf16(relu(f32(x))^2) (Layer 0 dense & shared expert)
//    Grid: threads(count, 1, 1) of 256 threads. Supports in-place (in == out).
// ============================================================================
kernel void ergo_relu2_bf16(
    const device bfloat* in  [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    float v = float(in[tid]);
    float r = max(v, 0.0f);
    out[tid] = bfloat(r * r);
}

// ============================================================================
// 7. Standalone Per-Expert Output RMSNorm (eps=1e-12, BF16-rounded) + Weighted Sum
//    - ergo_expert_rmsnorm_weighted_sum     : for BF16 expert outputs [rows, top_k, H]
//    - ergo_expert_rmsnorm_weighted_sum_f32 : for FP32 expert outputs [rows, top_k, H]
//    Grid: threadgroups(1, rows, 1) of 256 threads (8 simdgroups).
// ============================================================================
struct ErgoExpertCombineParams {
    uint  rows;
    uint  hidden;
    uint  top_k;   // <= ERGO_MAX_ROUTER_TOPK (8 for Ergo)
    float eps;     // 1e-12
};

kernel void ergo_expert_rmsnorm_weighted_sum(
    const device bfloat* expert_out        [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    // Each simdgroup computes inv_rms for expert slots sg, sg+8, ... in parallel!
    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device bfloat* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = float(yk[c]);
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = float(expert_out[(ulong(row) * p.top_k + k) * H + c]);
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

kernel void ergo_expert_rmsnorm_weighted_sum_f32(
    const device float* expert_out         [[buffer(0)]],
    const device uint* expert_inds         [[buffer(1)]],
    const device float* expert_weights     [[buffer(2)]],
    const device bfloat* expert_norm_scale [[buffer(3)]],
    device bfloat* out                     [[buffer(4)]],
    constant ErgoExpertCombineParams& p    [[buffer(5)]],
    uint2 gid                              [[threadgroup_position_in_grid]],
    ushort tid                             [[thread_index_in_threadgroup]],
    ushort sg                              [[simdgroup_index_in_threadgroup]],
    ushort lane                            [[thread_index_in_simdgroup]]
) {
    uint row = gid.y;
    if (row >= p.rows) return;
    uint H = p.hidden;

    threadgroup float tg_inv_rms[ERGO_MAX_ROUTER_TOPK];
    threadgroup uint  tg_eids[ERGO_MAX_ROUTER_TOPK];
    threadgroup float tg_w[ERGO_MAX_ROUTER_TOPK];

    for (uint k = uint(sg); k < p.top_k; k += 8u) {
        const device float* yk = expert_out + (ulong(row) * p.top_k + k) * H;
        float sq = 0.0f;
        for (uint c = uint(lane); c < H; c += 32u) {
            float v = yk[c];
            sq = fma(v, v, sq);
        }
        float tot = simd_sum(sq);
        if (lane == 0u) {
            tg_inv_rms[k] = rsqrt(tot / float(H) + p.eps);
            tg_eids[k]    = expert_inds[ulong(row) * p.top_k + k];
            tg_w[k]       = expert_weights[ulong(row) * p.top_k + k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* dst = out + ulong(row) * H;
    for (uint c = uint(tid); c < H; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.top_k; ++k) {
            uint e = tg_eids[k];
            float yv = expert_out[(ulong(row) * p.top_k + k) * H + c];
            bfloat y_norm = bfloat(yv * tg_inv_rms[k] * float(expert_norm_scale[ulong(e) * H + c]));
            acc = fma(tg_w[k], float(y_norm), acc);
        }
        dst[c] = bfloat(acc);
    }
}

// ============================================================================
// 8. FP32 Residual -> BF16 Aux Hidden State Capture (for Ergo-dspark drafter)
// ============================================================================
kernel void ergo_f32_to_bf16(
    const device float* in   [[buffer(0)]],
    device bfloat* out       [[buffer(1)]],
    constant uint& count     [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]
) {
    if (tid >= count) return;
    out[tid] = bfloat(in[tid]);
}
