// Block-FP8 [128,128] fused gate+up+SwiGLU for 1-pair decode tiles over zero-copy mmap experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_fp8_gu_decode(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_tokens [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device uint* plan_counts [[buffer(5)]],
    device bfloat* act [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant Qwen4SfExpertArgs& a [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.moe_inter) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count != 1u || (a.hidden & 127u) != 0u ||
        (a.moe_inter & 127u) != 0u || ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const uint tok = bucket_tokens[t.bucket_begin];
    const uint pair_idx = bucket_pairs[t.bucket_begin];
    if (tok >= a.num_tokens || ulong(pair_idx) >= total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const bool gate_bf16 = (desc.scale_flags & 1u) != 0u;
    const bool up_bf16 = (desc.scale_flags & 2u) != 0u;
    const device uchar* gw = desc.gate_w + ulong(col) * a.hidden;
    const device uchar* uw = desc.up_w + ulong(col) * a.hidden;
    const device bfloat* xr = x + ulong(tok) * a.hidden;
    const uint block_cols = a.hidden >> 7u;
    const ulong s_row_base = ulong(col >> 7u) * block_cols;
    float ga = 0.0f;
    float ua = 0.0f;
    uint nf = 0u;
    for (uint bc = 0u; bc < block_cols; ++bc) {
        const float gbs = q4_sf_read_fp8_scale(desc.gate_s, s_row_base + bc, gate_bf16);
        const float ubs = q4_sf_read_fp8_scale(desc.up_s, s_row_base + bc, up_bf16);
        if (!isfinite(gbs) || !isfinite(ubs)) nf = 1u;
        const uint k0 = bc << 7u;
        for (uint sub = 0u; sub < 128u; sub += 32u) {
            const uint k = k0 + sub + lane;
            const uchar gwc = gw[k];
            const uchar uwc = uw[k];
            if (!q4_sf_e4m3_finite(gwc) || !q4_sf_e4m3_finite(uwc)) nf = 1u;
            const float xv = float(xr[k]);
            if (!isfinite(xv)) nf = 1u;
            const float g_val = q4_sf_decode_e4m3(gwc) * gbs;
            const float u_val = q4_sf_decode_e4m3(uwc) * ubs;
            if (!isfinite(g_val) || !isfinite(u_val)) nf = 1u;
            ga = ga + (g_val * xv);
            ua = ua + (u_val * xv);
        }
    }
    const float gsum = q4_sf_simd_sum32(ga);
    const float usum = q4_sf_simd_sum32(ua);
    uint any_nf = q4_sf_simd_or32(nf);
    if (lane == 0u) {
        act[ulong(pair_idx) * a.moe_inter + col] = q4_sf_swiglu_bf16(gsum, usum, any_nf);
        if (any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
    }
}

// Block-FP8 [128,128] down_proj for 1-pair decode tiles over zero-copy mmap experts.
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_fp8_down_decode(
    const device bfloat* act [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device uint* plan_counts [[buffer(4)]],
    device float* pair_out [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]],
    constant Qwen4SfExpertArgs& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.hidden) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count != 1u || (a.hidden & 127u) != 0u ||
        (a.moe_inter & 127u) != 0u || ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const uint pair_idx = bucket_pairs[t.bucket_begin];
    if (ulong(pair_idx) >= total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const bool down_bf16 = (desc.scale_flags & 4u) != 0u;
    const device uchar* dw = desc.down_w + ulong(col) * a.moe_inter;
    const device bfloat* ar = act + ulong(pair_idx) * a.moe_inter;
    const uint block_cols = a.moe_inter >> 7u;
    const ulong s_row_base = ulong(col >> 7u) * block_cols;
    float acc = 0.0f;
    uint nf = 0u;
    for (uint bc = 0u; bc < block_cols; ++bc) {
        const float dbs = q4_sf_read_fp8_scale(desc.down_s, s_row_base + bc, down_bf16);
        if (!isfinite(dbs)) nf = 1u;
        const uint k0 = bc << 7u;
        for (uint sub = 0u; sub < 128u; sub += 32u) {
            const uint k = k0 + sub + lane;
            const uchar dwc = dw[k];
            if (!q4_sf_e4m3_finite(dwc)) nf = 1u;
            const float av = float(ar[k]);
            if (!isfinite(av)) nf = 1u;
            const float d_val = q4_sf_decode_e4m3(dwc) * dbs;
            if (!isfinite(d_val)) nf = 1u;
            acc = acc + (d_val * av);
        }
    }
    const float sum = q4_sf_simd_sum32(acc);
    uint any_nf = q4_sf_simd_or32(nf);
    if (lane == 0u) {
        if (!isfinite(sum)) any_nf = 1u;
        pair_out[ulong(pair_idx) * a.hidden + col] = sum;
        if (any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
    }
}

// Block-FP8 [128,128] 4-pair grouped prefill gate+up+SwiGLU (0-ULP identical to decode).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_fp8_gu_prefill(
    const device bfloat* x [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_tokens [[buffer(3)]],
    const device uint* bucket_pairs [[buffer(4)]],
    const device uint* plan_counts [[buffer(5)]],
    device bfloat* act [[buffer(6)]],
    device atomic_uint* status [[buffer(7)]],
    constant Qwen4SfExpertArgs& a [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.moe_inter) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count == 0u || t.pair_count > Q4_SF_PREFILL_PAIRS ||
        (a.hidden & 127u) != 0u || (a.moe_inter & 127u) != 0u ||
        ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    uint toks[Q4_SF_PREFILL_PAIRS];
    uint pairs[Q4_SF_PREFILL_PAIRS];
    for (uint p = 0u; p < t.pair_count; ++p) {
        toks[p] = bucket_tokens[t.bucket_begin + p];
        pairs[p] = bucket_pairs[t.bucket_begin + p];
        if (toks[p] >= a.num_tokens || ulong(pairs[p]) >= total_pairs) {
            if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
            return;
        }
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const bool gate_bf16 = (desc.scale_flags & 1u) != 0u;
    const bool up_bf16 = (desc.scale_flags & 2u) != 0u;
    const device uchar* gw = desc.gate_w + ulong(col) * a.hidden;
    const device uchar* uw = desc.up_w + ulong(col) * a.hidden;
    const uint block_cols = a.hidden >> 7u;
    const ulong s_row_base = ulong(col >> 7u) * block_cols;
    float ga[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float ua[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint nf = 0u;
    for (uint bc = 0u; bc < block_cols; ++bc) {
        const float gbs = q4_sf_read_fp8_scale(desc.gate_s, s_row_base + bc, gate_bf16);
        const float ubs = q4_sf_read_fp8_scale(desc.up_s, s_row_base + bc, up_bf16);
        if (!isfinite(gbs) || !isfinite(ubs)) nf = 1u;
        const uint k0 = bc << 7u;
        for (uint sub = 0u; sub < 128u; sub += 32u) {
            const uint k = k0 + sub + lane;
            const uchar gwc = gw[k];
            const uchar uwc = uw[k];
            if (!q4_sf_e4m3_finite(gwc) || !q4_sf_e4m3_finite(uwc)) nf = 1u;
            const float g_val = q4_sf_decode_e4m3(gwc) * gbs;
            const float u_val = q4_sf_decode_e4m3(uwc) * ubs;
            if (!isfinite(g_val) || !isfinite(u_val)) nf = 1u;
            for (uint p = 0u; p < t.pair_count; ++p) {
                const float xv = float(x[ulong(toks[p]) * a.hidden + k]);
                if (!isfinite(xv)) nf = 1u;
                ga[p] = ga[p] + (g_val * xv);
                ua[p] = ua[p] + (u_val * xv);
            }
        }
    }
    uint any_nf = q4_sf_simd_or32(nf);
    for (uint p = 0u; p < t.pair_count; ++p) {
        const float gsum = q4_sf_simd_sum32(ga[p]);
        const float usum = q4_sf_simd_sum32(ua[p]);
        if (lane == 0u) {
            act[ulong(pairs[p]) * a.moe_inter + col] = q4_sf_swiglu_bf16(gsum, usum, any_nf);
        }
    }
    if (lane == 0u && any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
}
// Block-FP8 [128,128] 4-pair grouped prefill down_proj (0-ULP identical to decode).
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sf_fp8_down_prefill(
    const device bfloat* act [[buffer(0)]],
    const device Qwen4SfExpertDesc* experts [[buffer(1)]],
    const device Qwen4SfTile* tiles [[buffer(2)]],
    const device uint* bucket_pairs [[buffer(3)]],
    const device uint* plan_counts [[buffer(4)]],
    device float* pair_out [[buffer(5)]],
    device atomic_uint* status [[buffer(6)]],
    constant Qwen4SfExpertArgs& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint tile_idx = gid.y;
    const uint col = gid.x * 4u + sg;
    if (tile_idx >= min(plan_counts[1], a.max_tiles) || col >= a.hidden) return;
    const Qwen4SfTile t = tiles[tile_idx];
    const ulong total_pairs = ulong(a.num_tokens) * a.top_k;
    if (t.expert_id >= a.num_experts || t.pair_count == 0u || t.pair_count > Q4_SF_PREFILL_PAIRS ||
        (a.hidden & 127u) != 0u || (a.moe_inter & 127u) != 0u ||
        ulong(t.bucket_begin) + t.pair_count > total_pairs) {
        if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
        return;
    }
    uint pairs[Q4_SF_PREFILL_PAIRS];
    for (uint p = 0u; p < t.pair_count; ++p) {
        pairs[p] = bucket_pairs[t.bucket_begin + p];
        if (ulong(pairs[p]) >= total_pairs) {
            if (lane == 0u) q4_sf_set_fault(status, Q4_SF_FAULT_BAD_SHAPE);
            return;
        }
    }
    const Qwen4SfExpertDesc desc = experts[t.expert_id];
    const bool down_bf16 = (desc.scale_flags & 4u) != 0u;
    const device uchar* dw = desc.down_w + ulong(col) * a.moe_inter;
    const uint block_cols = a.moe_inter >> 7u;
    const ulong s_row_base = ulong(col >> 7u) * block_cols;
    float acc[Q4_SF_PREFILL_PAIRS] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint nf = 0u;
    for (uint bc = 0u; bc < block_cols; ++bc) {
        const float dbs = q4_sf_read_fp8_scale(desc.down_s, s_row_base + bc, down_bf16);
        if (!isfinite(dbs)) nf = 1u;
        const uint k0 = bc << 7u;
        for (uint sub = 0u; sub < 128u; sub += 32u) {
            const uint k = k0 + sub + lane;
            const uchar dwc = dw[k];
            if (!q4_sf_e4m3_finite(dwc)) nf = 1u;
            const float d_val = q4_sf_decode_e4m3(dwc) * dbs;
            if (!isfinite(d_val)) nf = 1u;
            for (uint p = 0u; p < t.pair_count; ++p) {
                const float av = float(act[ulong(pairs[p]) * a.moe_inter + k]);
                if (!isfinite(av)) nf = 1u;
                acc[p] = acc[p] + (d_val * av);
            }
        }
    }
    uint any_nf = q4_sf_simd_or32(nf);
    for (uint p = 0u; p < t.pair_count; ++p) {
        const float sum = q4_sf_simd_sum32(acc[p]);
        if (lane == 0u) {
            if (!isfinite(sum)) any_nf = 1u;
            pair_out[ulong(pairs[p]) * a.hidden + col] = sum;
        }
    }
    if (lane == 0u && any_nf != 0u) q4_sf_set_fault(status, Q4_SF_FAULT_NONFINITE);
}
