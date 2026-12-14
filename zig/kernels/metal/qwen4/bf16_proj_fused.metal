inline bool q4_argmax_better(float a, uint ia, float b, uint ib) {
    if (isnan(a)) return !isnan(b) || ia < ib;
    if (isnan(b)) return false;
    return a > b || (a == b && ia < ib);
}

// GPU argmax for MTP greedy draft readout: 1 TG of 1024 threads, returns single u32 token id.
[[kernel, max_total_threads_per_threadgroup(1024)]] void qwen4_bf16_argmax(
    const device bfloat* logits [[buffer(0)]], device uint* out_id [[buffer(1)]], constant uint& vocab [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float vals[32]; threadgroup uint idxs[32];
    float best = -INFINITY; uint at = 0xffffffffu;
    for (uint i = tid; i < vocab; i += 1024u) { const float v = float(logits[i]); if (q4_argmax_better(v, i, best, at)) { best = v; at = i; } }
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1) { const float ov = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(at, d); if (q4_argmax_better(ov, oi, best, at)) { best = ov; at = oi; } }
    if (lane == 0u) { vals[sg] = best; idxs[sg] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    best = vals[lane]; at = idxs[lane];
    #pragma unroll
    for (ushort d = 16u; d > 0u; d >>= 1) { const float ov = simd_shuffle_xor(best, d); const uint oi = simd_shuffle_xor(at, d); if (q4_argmax_better(ov, oi, best, at)) { best = ov; at = oi; } }
    if (lane == 0u) out_id[0] = at;
}

inline bool q4_mtp_route_better(float v, int id, float best_v, int best_id) {
    if (best_id < 0) return id >= 0;
    if (id < 0) return false;
    if (isnan(v)) return !isnan(best_v) || id < best_id;
    if (isnan(best_v)) return false;
    return v > best_v || (v == best_v && id < best_id);
}

// GPU top-k router for single-row MTP experts (matches mtp_host.route tie-breaking and FP32 softmax).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_mtp_route(
    const device bfloat* logits [[buffer(0)]], device int* picks [[buffer(1)]], device float* weights [[buffer(2)]],
    constant Qwen4MtpMoeArgs& a [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]
) {
    if (a.top_k == 0u || a.top_k > 16u || a.num_experts < a.top_k) return;
    float lv[16]; ushort alive = 0u;
    const bool cached = a.num_experts <= 512u;
    if (cached) {
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) { const uint idx = lane + j * 32u; if (idx < a.num_experts) { lv[j] = float(logits[idx]); alive |= ushort(1u << j); } else { lv[j] = -INFINITY; } }
    }
    int out_ids[16]; float out_vals[16];
    for (uint k = 0u; k < a.top_k; ++k) {
        float best_v = -INFINITY; int best_id = -1;
        if (cached) {
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) { if ((alive & ushort(1u << j)) == 0u) continue; const int id = int(lane + j * 32u); if (q4_mtp_route_better(lv[j], id, best_v, best_id)) { best_v = lv[j]; best_id = id; } }
        } else {
            for (uint idx = lane; idx < a.num_experts; idx += 32u) {
                bool taken = false; for (uint prev = 0u; prev < k; ++prev) if (out_ids[prev] == int(idx)) { taken = true; break; }
                if (taken) continue;
                const float v = float(logits[idx]); if (q4_mtp_route_better(v, int(idx), best_v, best_id)) { best_v = v; best_id = int(idx); }
            }
        }
        #pragma unroll
        for (ushort off = 16u; off > 0u; off >>= 1) { const float ov = simd_shuffle_xor(best_v, off); const int oid = simd_shuffle_xor(best_id, off); if (q4_mtp_route_better(ov, oid, best_v, best_id)) { best_v = ov; best_id = oid; } }
        out_ids[k] = best_id; out_vals[k] = best_v;
        if (cached && best_id >= 0 && (uint(best_id) & 31u) == lane) alive &= ushort(~(1u << (uint(best_id) >> 5)));
    }
    if (lane == 0u) {
        const float hi = out_vals[0]; float sum = 0.0f;
        for (uint k = 0u; k < a.top_k; ++k) { out_vals[k] = precise::exp(out_vals[k] - hi); sum += out_vals[k]; }
        for (uint k = 0u; k < a.top_k; ++k) { picks[k] = out_ids[k]; weights[k] = out_vals[k] / sum; }
    }
}

// GPU-resident MTP routed gate+up+SwiGLU for all top-k experts in one parallel dispatch.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_moe_gu_swiglu(
    const device bfloat* X [[buffer(0)]], const device Qwen4MtpExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]], device bfloat* acts [[buffer(3)]], constant Qwen4MtpMoeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint s = tg.y, j = tg.x * 8u + sg;
    if (s >= a.top_k || j >= a.inter) return;
    const int e = picks[s];
    if (e < 0 || uint(e) >= a.num_experts) { if (lane == 0u) acts[ulong(s) * a.inter + j] = bfloat(0.0f); return; }
    const device bfloat* wg = experts[uint(e)].gate + ulong(j) * a.hidden;
    const device bfloat* wu = experts[uint(e)].up + ulong(j) * a.hidden;
    float ag = 0.0f, au = 0.0f;
    for (uint i = 8u * lane; i < a.hidden; i += 256u) {
        const float4 x0 = float4(*(const device bfloat4*)(X + i)), x1 = float4(*(const device bfloat4*)(X + i + 4u));
        ag += dot(float4(*(const device bfloat4*)(wg + i)), x0) + dot(float4(*(const device bfloat4*)(wg + i + 4u)), x1);
        au += dot(float4(*(const device bfloat4*)(wu + i)), x0) + dot(float4(*(const device bfloat4*)(wu + i + 4u)), x1);
    }
    const float sgv = simd_sum(ag), suv = simd_sum(au);
    if (lane == 0u) {
        const float gv = float(bfloat(sgv)), uv = float(bfloat(suv)), ex = metal::precise::exp(-metal::abs(gv));
        acts[ulong(s) * a.inter + j] = bfloat(float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex))) * uv);
    }
}

// Fused K-split shared gate + up + SwiGLU (exact match to ksplit + pf_act, eliminates shared_g/u + swiglu barrier).
template <uint ROWS>
inline void q4_bf16_gu_swiglu_multi(
    const device bfloat* X, const device bfloat* Wg, const device bfloat* Wu, device bfloat* ACT,
    constant Qwen4Bf16Args& a, uint j, uint sg, uint lane, uint tid, threadgroup float (&pg)[4][ROWS], threadgroup float (&pu)[4][ROWS]
) {
    if (a.rows == 0u || j >= a.n) return;
    const device bfloat* wg = Wg + ulong(j) * a.k;
    const device bfloat* wu = Wu + ulong(j) * a.k;
    for (uint base = 0u; base < a.rows; base += ROWS) {
        if (base != 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint active = min(ROWS, a.rows - base);
        float ag[ROWS], au[ROWS];
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) { ag[r] = 0.0f; au[r] = 0.0f; }
        uint i = 8u * tid;
        if constexpr (ROWS == 1u) {
            for (; i + 1024u < a.k; i += 2048u) {
                const uint4 ga = *(const device uint4*)(wg + i), gb = *(const device uint4*)(wg + i + 1024u);
                const uint4 ua = *(const device uint4*)(wu + i), ub = *(const device uint4*)(wu + i + 1024u);
                const uint4 xa = *(const device uint4*)(X + ulong(base) * a.k + i);
                const uint4 xb = *(const device uint4*)(X + ulong(base) * a.k + i + 1024u);
                const float4 xa0 = float4(as_type<bfloat4>(xa.xy)), xa1 = float4(as_type<bfloat4>(xa.zw));
                const float4 xb0 = float4(as_type<bfloat4>(xb.xy)), xb1 = float4(as_type<bfloat4>(xb.zw));
                ag[0] += dot(float4(as_type<bfloat4>(ga.xy)), xa0) + dot(float4(as_type<bfloat4>(ga.zw)), xa1);
                ag[0] += dot(float4(as_type<bfloat4>(gb.xy)), xb0) + dot(float4(as_type<bfloat4>(gb.zw)), xb1);
                au[0] += dot(float4(as_type<bfloat4>(ua.xy)), xa0) + dot(float4(as_type<bfloat4>(ua.zw)), xa1);
                au[0] += dot(float4(as_type<bfloat4>(ub.xy)), xb0) + dot(float4(as_type<bfloat4>(ub.zw)), xb1);
            }
        }
        for (; i < a.k; i += 1024u) {
            const uint4 gv = *(const device uint4*)(wg + i), uv = *(const device uint4*)(wu + i);
            const float4 g0 = float4(as_type<bfloat4>(gv.xy)), g1 = float4(as_type<bfloat4>(gv.zw));
            const float4 u0 = float4(as_type<bfloat4>(uv.xy)), u1 = float4(as_type<bfloat4>(uv.zw));
            #pragma unroll
            for (uint r = 0u; r < ROWS; ++r) {
                const uint4 xv = *(const device uint4*)(X + ulong(base + min(r, active - 1u)) * a.k + i);
                const float4 x0 = float4(as_type<bfloat4>(xv.xy)), x1 = float4(as_type<bfloat4>(xv.zw));
                ag[r] += dot(g0, x0) + dot(g1, x1);
                au[r] += dot(u0, x0) + dot(u1, x1);
            }
        }
        #pragma unroll
        for (uint r = 0u; r < ROWS; ++r) { const float sgv = simd_sum(ag[r]), suv = simd_sum(au[r]); if (lane == 0u) { pg[sg][r] = sgv; pu[sg][r] = suv; } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < active) {
            const float g = float(bfloat(pg[0][lane] + pg[1][lane] + pg[2][lane] + pg[3][lane]));
            const float u = float(bfloat(pu[0][lane] + pu[1][lane] + pu[2][lane] + pu[3][lane]));
            const float e = metal::exp(-metal::abs(g));
            ACT[ulong(base + lane) * a.ldy + j] = bfloat(float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e))) * u);
        }
    }
}
#define Q4_BF16_GU_SWIGLU_KERNEL(NAME, ROWS) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device bfloat* X [[buffer(0)]], const device bfloat* Wg [[buffer(1)]], const device bfloat* Wu [[buffer(2)]], \
    device bfloat* ACT [[buffer(3)]], constant Qwen4Bf16Args& a [[buffer(4)]], uint tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup float pg[4][ROWS], pu[4][ROWS]; \
    q4_bf16_gu_swiglu_multi<ROWS>(X, Wg, Wu, ACT, a, tg, sg, lane, tid, pg, pu); \
}
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r1, 1u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r4, 4u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r8, 8u)
Q4_BF16_GU_SWIGLU_KERNEL(qwen4_bf16_gu_swiglu_r16, 16u)

// GPU-resident MTP routed down-proj + weighted top-k sum + sigmoid-gated shared expert add.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_mtp_moe_down_combine(
    const device bfloat* acts [[buffer(0)]], const device Qwen4MtpExpert* experts [[buffer(1)]],
    const device int* picks [[buffer(2)]], const device float* weights [[buffer(3)]],
    const device bfloat* shared [[buffer(4)]], const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]], constant Qwen4MtpMoeArgs& a [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint j = tg * 8u + sg;
    if (j >= a.hidden) return;
    float total = 0.0f;
    for (uint s = 0u; s < a.top_k; ++s) {
        const int e = picks[s];
        if (e < 0 || uint(e) >= a.num_experts) continue;
        const device bfloat* wd = experts[uint(e)].down + ulong(j) * a.inter, *ax = acts + ulong(s) * a.inter;
        float acc = 0.0f;
        for (uint i = 8u * lane; i < a.inter; i += 256u) {
            const float4 a0 = float4(*(const device bfloat4*)(ax + i)), a1 = float4(*(const device bfloat4*)(ax + i + 4u));
            acc += dot(float4(*(const device bfloat4*)(wd + i)), a0) + dot(float4(*(const device bfloat4*)(wd + i + 4u)), a1);
        }
        const float v = simd_sum(acc);
        if (lane == 0u) total += weights[s] * float(bfloat(v));
    }
    if (lane == 0u) out[j] = bfloat(total + (1.0f / (1.0f + metal::precise::exp(-float(shared_gate[0])))) * float(shared[j]));
}

// In-encoder QSA KV and index_k cache scatter: eliminates 3 blit encoder switches per QSA layer.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_cache_write(
    const device ushort* GP [[buffer(0)]], const device ushort* Kin [[buffer(1)]],
    device ushort* Kc [[buffer(2)]], device ushort* Vc [[buffer(3)]], device ushort* Ic [[buffer(4)]],
    constant Qwen4QsaCacheArgs& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tg.y;
    if (r >= a.rows) return;
    if (tg.x < a.kv) {
        const uint h = tg.x;
        const ulong dst = (ulong(a.start + r) * a.kv + h) * 256u + tid;
        if (a.write_k != 0u) Kc[dst] = Kin[(ulong(r) * a.kv + h) * 256u + tid];
        Vc[dst] = GP[ulong(r) * a.proj_w + a.v_off + h * 256u + tid];
    } else {
        const ulong src = ulong(r) * a.proj_w + a.ik_off, dst = ulong(a.start + r) * a.index_dim;
        for (uint d = tid; d < a.index_dim; d += 256u) Ic[dst + d] = GP[src + d];
    }
}

// Fused QSA part-merge + output gate: eliminates the separate hc_pointwise output_gate dispatch and barrier.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_qsa_merge_gated(
    const device float* PO [[buffer(0)]], const device float* PM [[buffer(1)]],
    const device bfloat* GP [[buffer(2)]], device bfloat* OUT [[buffer(3)]],
    constant Qwen4QsaMergeArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tg.x, r = tg.y;
    if (h >= a.heads || r >= a.rows) return;
    const ulong at = (ulong(r) * a.heads + h) * a.parts;
    float top = -INFINITY, total = 0.0f, acc = 0.0f;
    for (uint k = 0u; k < a.parts; ++k) top = metal::max(top, PM[(at + k) * 2u]);
    for (uint k = 0u; k < a.parts; ++k) {
        const float mk = PM[(at + k) * 2u], w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
        total = fma(PM[(at + k) * 2u + 1u], w, total);
        acc = fma(PO[(at + k) * 256u + tid], w, acc);
    }
    const float x = float(bfloat(acc / total)), g = float(GP[ulong(r) * a.proj_w + h * 512u + 256u + tid]);
    const float e = metal::precise::exp(a.round_mid != 0u ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
    const float res = (a.round_mid != 0u) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
        : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
    OUT[(ulong(r) * a.heads + h) * 256u + tid] = bfloat(res);
}

inline bfloat4 q4_hc_branch4(bfloat4 h, bfloat4 br, float g, uint round_mid) {
    const float4 hf = float4(h), bf = float4(br);
    return (round_mid != 0u) ? bfloat4(hf + float4(bfloat4(bf * g))) : bfloat4(fma(bf, float4(g), hf));
}

// Fused residual branch writeback + next boundary HC RMS norm: eliminates 1 barrier and 1 read of H per boundary.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_writeback_norm(
    device bfloat* H [[buffer(0)]], const device bfloat* BR [[buffer(1)]], const device bfloat* INJ [[buffer(2)]],
    const device float* NW [[buffer(3)]], device bfloat* NORMED [[buffer(4)]], constant Qwen4HcWbNormArgs& a [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x, r = tg.y;
    if (s >= a.streams || r >= a.rows) return;
    const ulong base = ulong(r * a.streams + s) * a.hidden, br_base = ulong(r) * a.hidden, wbase = ulong(s) * a.hidden;
    const float g = float(INJ[ulong(r) * a.streams + s]);
    threadgroup float tg_sum[8];
    if (a.hidden == 2048u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u;
        const bfloat4 h0 = q4_hc_branch4(*(const device bfloat4*)(H + base + i0), *(const device bfloat4*)(BR + br_base + i0), g, a.round_mid);
        const bfloat4 h1 = q4_hc_branch4(*(const device bfloat4*)(H + base + i1), *(const device bfloat4*)(BR + br_base + i1), g, a.round_mid);
        *(device bfloat4*)(H + base + i0) = h0; *(device bfloat4*)(H + base + i1) = h1;
        const float4 f0 = float4(h0), f1 = float4(h1);
        const float ssum = simd_sum(dot(f0, f0) + dot(f1, f1));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2048.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((f0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((f1 * rv) * *(const device float4*)(NW + wbase + i1));
        return;
    }
    if (a.hidden == 2560u) {
        const uint i0 = tid * 4u, i1 = i0 + 1024u, i2 = 2048u + tid * 4u;
        const bool has2 = tid < 128u;
        const bfloat4 h0 = q4_hc_branch4(*(const device bfloat4*)(H + base + i0), *(const device bfloat4*)(BR + br_base + i0), g, a.round_mid);
        const bfloat4 h1 = q4_hc_branch4(*(const device bfloat4*)(H + base + i1), *(const device bfloat4*)(BR + br_base + i1), g, a.round_mid);
        *(device bfloat4*)(H + base + i0) = h0; *(device bfloat4*)(H + base + i1) = h1;
        float4 f2 = float4(0.0f);
        if (has2) {
            const bfloat4 h2 = q4_hc_branch4(*(const device bfloat4*)(H + base + i2), *(const device bfloat4*)(BR + br_base + i2), g, a.round_mid);
            *(device bfloat4*)(H + base + i2) = h2;
            f2 = float4(h2);
        }
        const float4 f0 = float4(h0), f1 = float4(h1);
        const float ssum = simd_sum(dot(f0, f0) + dot(f1, f1) + dot(f2, f2));
        if (lane == 0u) tg_sum[sg] = ssum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) * (1.0f / 2560.0f) + a.eps);
        *(device bfloat4*)(NORMED + base + i0) = bfloat4((f0 * rv) * *(const device float4*)(NW + wbase + i0));
        *(device bfloat4*)(NORMED + base + i1) = bfloat4((f1 * rv) * *(const device float4*)(NW + wbase + i1));
        if (has2) *(device bfloat4*)(NORMED + base + i2) = bfloat4((f2 * rv) * *(const device float4*)(NW + wbase + i2));
        return;
    }
    float acc = 0.0f;
    for (uint i = tid * 4u; i < a.hidden; i += 1024u) {
        const bfloat4 h4 = q4_hc_branch4(*(const device bfloat4*)(H + base + i), *(const device bfloat4*)(BR + br_base + i), g, a.round_mid);
        *(device bfloat4*)(H + base + i) = h4; const float4 f4 = float4(h4); acc += dot(f4, f4);
    }
    const float ssum = simd_sum(acc); if (lane == 0u) tg_sum[sg] = ssum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rv = metal::rsqrt((tg_sum[0] + tg_sum[1] + tg_sum[2] + tg_sum[3] + tg_sum[4] + tg_sum[5] + tg_sum[6] + tg_sum[7]) / float(a.hidden) + a.eps);
    for (uint i = tid * 4u; i < a.hidden; i += 1024u)
        *(device bfloat4*)(NORMED + base + i) = bfloat4((float4(*(const device bfloat4*)(H + base + i)) * rv) * *(const device float4*)(NW + wbase + i));
}

// Broadcast 1-stream staged token embeddings into S identical HC streams on GPU (4x smaller host stage).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_embed_broadcast(
    const device uint4* SRC [[buffer(0)]], device uint4* DST [[buffer(1)]],
    constant uint4& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tg.y, h8 = a.x, streams = a.y, rows = a.z;
    if (r >= rows) return;
    const uint c = tg.x * 256u + tid;
    if (c >= h8) return;
    const uint4 v = SRC[ulong(r) * h8 + c];
    const ulong base = ulong(r) * streams * h8 + c;
    for (uint s = 0u; s < streams; ++s) DST[base + ulong(s) * h8] = v;
}

// Mean of S hyper-connection streams per row into [rows, hidden] BF16 for Flash-Next DFlash2 taps.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_stream_mean(
    const device bfloat* H [[buffer(0)]], device bfloat* DST [[buffer(1)]],
    constant uint4& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint r = tg.y, hidden = a.x, streams = a.y, rows = a.z;
    if (r >= rows) return;
    const uint c = tg.x * 256u + tid;
    if (c >= hidden) return;
    const ulong base = ulong(r) * streams * hidden + c;
    float sum = 0.0f;
    for (uint s = 0u; s < streams; ++s) sum += float(H[base + ulong(s) * hidden]);
    DST[ulong(r) * hidden + c] = bfloat(sum * (1.0f / float(streams)));
}
