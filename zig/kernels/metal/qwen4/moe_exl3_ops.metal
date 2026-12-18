// 2. Unified gate + up EXL3 matmul (tg.z = 0 gate, tg.z = 1 up), 8-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_gu_matmul(
    const device half* x_rot_g [[buffer(0)]],
    const device half* x_rot_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]],
    const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device int* picks [[buffer(4)]],
    device float* sums_g [[buffer(5)]],
    device float* sums_u [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[8][32];
    if (tg.z == 0u) {
        q4_exl3_matmul_ksplit<8u>(x_rot_g, desc_g, picks, sums_g, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
    } else {
        q4_exl3_matmul_ksplit<8u>(x_rot_u, desc_u, picks, sums_u, a.hidden, a.moe_inter, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
    }
}

// 3. Zero-barrier gate/up rotate_out + SwiGLU + down rotate_in (1 SG/TG on rows=1, 4 SGs/TG on prefill).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_swiglu_rot_in(
    const device float* sums_g [[buffer(0)]], const device float* sums_u [[buffer(1)]],
    const device Qwen4Exl3Expert* desc_g [[buffer(2)]], const device Qwen4Exl3Expert* desc_u [[buffer(3)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(4)]], const device int* picks [[buffer(5)]],
    device half* act_rot [[buffer(6)]], constant Qwen4Exl3Args& a [[buffer(7)]],
    const device uint* bucket_pairs [[buffer(8)]],
    uint sgs [[simdgroups_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint slot = tg.y, pairs = a.rows * a.top_k;
    const uint base = (tg.x * sgs + sg) * 128u;
    if (slot >= pairs || base >= a.moe_inter) return;
    const uint pair = ((a.has_shared & 2u) != 0u) ? bucket_pairs[slot] : slot;
    const int expert_i = picks[pair];
    if (expert_i < 0 || uint(expert_i) >= a.num_experts) return;
    const uint expert = uint(expert_i);
    const device Qwen4Exl3Expert* dg = desc_g + expert;
    const device Qwen4Exl3Expert* du = desc_u + expert;
    const device Qwen4Exl3Expert* dd = desc_d + expert;
    const device float* pg = sums_g + ulong(slot) * a.moe_inter;
    const device float* pu = sums_u + ulong(slot) * a.moe_inter;
    const uint k0 = base + lane * 4u;
    const float4 pg4 = *(const device float4*)(pg + k0);
    const float4 pu4 = *(const device float4*)(pu + k0);
    float vg[4] = { pg4.x, pg4.y, pg4.z, pg4.w };
    float vu[4] = { pu4.x, pu4.y, pu4.z, pu4.w };
    q4_exl3_hadamard(vg, lane);
    q4_exl3_hadamard(vu, lane);
    const float4 svg = q4_exl3_scale4(dg->sv, k0, dg->sv_signs);
    const float4 svu = q4_exl3_scale4(du->sv, k0, du->sv_signs);
    const float4 sud = q4_exl3_scale4(dd->su, k0, dd->su_signs);
    const float4 bg = dg->has_bias ? float4(*(const device half4*)(dg->bias + k0)) : float4(0.0f);
    const float4 bu = du->has_bias ? float4(*(const device half4*)(du->bias + k0)) : float4(0.0f);
    const float inv_s = 0.08838834764831845f;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const float og = (vg[j] * inv_s) * svg[j] + bg[j];
        const float ou = (vu[j] * inv_s) * svu[j] + bu[j];
        const float gv = float(bfloat(og)), uv = float(bfloat(ou));
        const float e = exp(-abs(gv));
        const float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
        vg[j] = float(bfloat(silu * uv)) * sud[j];
    }
    q4_exl3_hadamard(vg, lane);
    device half* dst = act_rot + ulong(slot) * a.moe_inter;
    *(device half4*)(dst + k0) = half4(half(vg[0] * inv_s), half(vg[1] * inv_s), half(vg[2] * inv_s), half(vg[3] * inv_s));
}

// 4. Down projection EXL3 matmul, 4-simdgroup K-split, zero-LUT decode.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_exl3_down_matmul(
    const device half* act_rot [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    device float* sums_d [[buffer(3)]],
    constant Qwen4Exl3Args& a [[buffer(4)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint pairs = a.rows * a.top_k;
    if (tg.y >= pairs) return;
    threadgroup float part[4][32];
    q4_exl3_matmul_ksplit<4u>(act_rot, desc_d, picks, sums_d, a.moe_inter, a.hidden, a.num_experts, tg.y, tg.x * 32u, sg, lane, part);
}

// 5. Parallel 8-SG down rotate_out + BF16 weighted top-k combine + sigmoid-gated shared expert add into final BF16 y.
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_exl3_rot_out_combine(
    const device float* sums_d [[buffer(0)]],
    const device Qwen4Exl3Expert* desc_d [[buffer(1)]],
    const device int* picks [[buffer(2)]],
    const device bfloat* weights [[buffer(3)]],
    const device bfloat* shared_out [[buffer(4)]],
    const device bfloat* shared_gate [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Qwen4Exl3Args& a [[buffer(7)]],
    const device uint* pair_to_slot [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    const uint row = tg.y;
    if (row >= a.rows) return;
    const uint base = tg.x * 128u;
    const ulong pair_base = ulong(row) * a.top_k;
    threadgroup float slot_vals[8][128];
    const uint chunks = (a.top_k + 7u) >> 3;
    float4 acc_hi = float4(0.0f);
    const uint k0 = base + lane * 4u;
    for (uint ch = 0u; ch < chunks; ++ch) {
        const uint s = ch * 8u + sg;
        if (s < a.top_k) {
            const ulong pair = pair_base + s;
            const int expert_i = picks[pair];
            if (expert_i >= 0 && uint(expert_i) < a.num_experts) {
                const device Qwen4Exl3Expert* dd = desc_d + uint(expert_i);
                const ulong src_slot = ((a.has_shared & 2u) != 0u) ? ulong(pair_to_slot[pair]) : pair;
                const device float* sr = sums_d + src_slot * a.hidden;
                const float4 sr4 = *(const device float4*)(sr + k0);
                float v[4] = { sr4.x, sr4.y, sr4.z, sr4.w };
                q4_exl3_hadamard(v, lane);
                const float w = float(weights[pair]);
                const float4 sv4 = q4_exl3_scale4(dd->sv, k0, dd->sv_signs);
                const float4 bd4 = dd->has_bias ? float4(*(const device half4*)(dd->bias + k0)) : float4(0.0f);
                const float inv_s = 0.08838834764831845f;
                float4 out4;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const float val = (v[j] * inv_s) * sv4[j] + bd4[j];
                    out4[j] = float(bfloat(float(bfloat(val)) * w));
                }
                *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = out4;
            } else {
                *(threadgroup float4*)(&slot_vals[sg][lane * 4u]) = float4(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            const uint take = min(8u, a.top_k - ch * 8u);
            float4 acc = (ch == 0u) ? float4(0.0f) : acc_hi;
            for (uint i = 0u; i < take; ++i) acc += *(const threadgroup float4*)(&slot_vals[i][tid * 4u]);
            acc_hi = acc;
        }
        if (ch + 1u < chunks) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 32u) {
        device bfloat* yr = out + ulong(row) * a.hidden + base + tid * 4u;
        if ((a.has_shared & 1u) != 0u) {
            const float g = float(bfloat(1.0f / (1.0f + precise::exp(-float(shared_gate[row])))));
            const bfloat4 sh4 = *(const device bfloat4*)(shared_out + ulong(row) * a.hidden + base + tid * 4u);
            bfloat4 res;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const bfloat gated = bfloat(float(sh4[j]) * g);
                res[j] = bfloat(float(bfloat(acc_hi[j])) + float(gated));
            }
            *(device bfloat4*)yr = res;
        } else {
            *(device bfloat4*)yr = bfloat4(bfloat(acc_hi.x), bfloat(acc_hi.y), bfloat(acc_hi.z), bfloat(acc_hi.w));
        }
    }
}
