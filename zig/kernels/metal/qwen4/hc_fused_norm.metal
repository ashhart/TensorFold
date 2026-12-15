// HC RMSNorm, in-place writeback plus next norm, and the MoE-combine form; one threadgroup per (stream, row).

// Grid (streams, rows) with 256 threads; hidden 2048 takes the four-wide path with the same single barrier.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_hc_norm_fused(
    device const ushort* h [[buffer(0)]], device const float* nw [[buffer(1)]],
    device ushort* out [[buffer(2)]], constant TfHcNormP& p [[buffer(3)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint s = group.x, r = group.y;
    if (s >= p.streams || r >= p.rows) return;
    const uint D = p.hidden, W = p.streams * D;
    const uint lane = lid & 31u, sg = lid >> 5;
    const ulong base = ulong(r) * W + ulong(s) * D;
    const ulong nw_base = ulong(s) * D;
    threadgroup float smem[8];
    if (D == 2048u) {
        device const ushort4* h4 = reinterpret_cast<device const ushort4*>(h + base);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw + nw_base);
        device ushort4* o4 = reinterpret_cast<device ushort4*>(out + base);
        const uint i0 = lid, i1 = lid + 256u;
        const float4 v0 = tf_wo_bf4(h4[i0]);
        const float4 v1 = tf_wo_bf4(h4[i1]);
        const float ss = TF_FMA(v0.x, v0.x, TF_FMA(v0.y, v0.y, TF_FMA(v0.z, v0.z, v0.w * v0.w)))
                       + TF_FMA(v1.x, v1.x, TF_FMA(v1.y, v1.y, TF_FMA(v1.z, v1.z, v1.w * v1.w)));
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) smem[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        const float rv = metal::rsqrt(tot / 2048.0f + p.eps);
        const float4 w0 = nw4[i0], w1 = nw4[i1];
        o4[i0] = ushort4(tf_wo_round((v0.x * rv) * w0.x), tf_wo_round((v0.y * rv) * w0.y), tf_wo_round((v0.z * rv) * w0.z), tf_wo_round((v0.w * rv) * w0.w));
        o4[i1] = ushort4(tf_wo_round((v1.x * rv) * w1.x), tf_wo_round((v1.y * rv) * w1.y), tf_wo_round((v1.z * rv) * w1.z), tf_wo_round((v1.w * rv) * w1.w));
        return;
    }
    float ss = 0.0f;
    for (uint d = lid; d < D; d += 256u) {
        const float hv = tf_wo_bf(h[base + d]);
        ss = TF_FMA(hv, hv, ss);
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) smem[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    const float rv = metal::rsqrt(tot / float(D) + p.eps);
    for (uint d = lid; d < D; d += 256u) {
        const float hv = tf_wo_bf(h[base + d]);
        out[base + d] = tf_wo_round((hv * rv) * nw[nw_base + d]);
    }
}

// Grid (streams, rows); 512 threads for hidden 2048 and 256 otherwise; writes the residual before its norm.
[[max_total_threads_per_threadgroup(512)]] [[kernel]] void tf_hc_wb_norm_fused(
    device ushort* h [[buffer(0)]], device const ushort* branch [[buffer(1)]],
    device const ushort* inj [[buffer(2)]], device const float* nw [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfHcWbNormP& p [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]],
    uint2 tpg [[threads_per_threadgroup]]) {
    const uint s = group.x, r = group.y;
    if (s >= p.streams || r >= p.rows) return;
    const uint D = p.hidden, W = p.streams * D;
    const uint lane = lid & 31u, sg = lid >> 5, nsg = tpg.x >> 5;
    const ulong base = ulong(r) * W + ulong(s) * D;
    const ulong br_base = ulong(r) * D;
    const ulong nw_base = ulong(s) * D;
    const float iv = float(reinterpret_cast<device const bfloat*>(inj)[ulong(r) * p.streams + s]);
    const bool round_mid = (p.round_mid != 0u);
    threadgroup float smem[16];
    if (D == 2048u && tpg.x == 512u) {
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + base);
        device const bfloat4* br4 = reinterpret_cast<device const bfloat4*>(branch + br_base);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw + nw_base);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + base);
        const float4 r0 = float4(h4[lid]), b0 = float4(br4[lid]);
        const bfloat4 nh0 = round_mid ? bfloat4(r0 + float4(bfloat4(b0 * iv))) : bfloat4(TF_FMA(b0, iv, r0));
        h4[lid] = nh0;
        const float4 v0 = float4(nh0);
        const float ss = TF_FMA(v0.x, v0.x, TF_FMA(v0.y, v0.y, TF_FMA(v0.z, v0.z, v0.w * v0.w)));
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) smem[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (smem[0] + smem[1] + smem[2] + smem[3]) + (smem[4] + smem[5] + smem[6] + smem[7])
                        + (smem[8] + smem[9] + smem[10] + smem[11]) + (smem[12] + smem[13] + smem[14] + smem[15]);
        const float rv = metal::rsqrt(tot / 2048.0f + p.eps);
        o4[lid] = bfloat4((v0 * rv) * nw4[lid]);
        return;
    }
    float ss = 0.0f;
    for (uint d = lid; d < D; d += tpg.x) {
        const float res = tf_wo_bf(h[base + d]);
        const float bv = tf_wo_bf(branch[br_base + d]);
        const bfloat nh = bfloat(round_mid ? (res + float(bfloat(bv * iv))) : TF_FMA(bv, iv, res));
        reinterpret_cast<device bfloat*>(h)[base + d] = nh;
        const float hv = float(nh);
        ss = TF_FMA(hv, hv, ss);
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) smem[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0u; k < nsg; ++k) tot += smem[k];
    const float rv = metal::rsqrt(tot / float(D) + p.eps);
    for (uint d = lid; d < D; d += tpg.x) {
        const float hv = tf_wo_bf(h[base + d]);
        reinterpret_cast<device bfloat*>(out)[base + d] = bfloat((hv * rv) * nw[nw_base + d]);
    }
}

// Same geometry as the writeback norm; the branch is the gated shared expert plus the weighted routed experts.
[[max_total_threads_per_threadgroup(512)]] [[kernel]] void tf_hc_moe_mix_wb_norm_fused(
    device ushort* h [[buffer(0)]], device const ushort* experts [[buffer(1)]],
    device const ushort* weights [[buffer(2)]], device const ushort* shared [[buffer(3)]],
    device const ushort* gate [[buffer(4)]], device const ushort* inj [[buffer(5)]],
    device const float* nw [[buffer(6)]], device ushort* out [[buffer(7)]],
    constant TfHcMoeMixWbNormP& p [[buffer(8)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]],
    uint2 tpg [[threads_per_threadgroup]]) {
    const uint s = group.x, r = group.y;
    if (s >= p.streams || r >= p.rows) return;
    const uint D = p.hidden, W = p.streams * D, top = p.top;
    const uint lane = lid & 31u, sg = lid >> 5, nsg = tpg.x >> 5;
    const ulong base = ulong(r) * W + ulong(s) * D;
    const ulong nw_base = ulong(s) * D;
    const float iv = float(reinterpret_cast<device const bfloat*>(inj)[ulong(r) * p.streams + s]);
    const float gv = float(reinterpret_cast<device const bfloat*>(gate)[r]);
    const float g = 1.0f / (1.0f + metal::exp(-gv));
    const bool round_mid = (p.round_mid != 0u);
    threadgroup float smem[16];
    if (D == 2048u && tpg.x == 512u && top == 8u) {
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(weights + ulong(r) * 8u);
        const float4 w03 = float4(w4[0]), w47 = float4(w4[1]);
        device bfloat4* h4 = reinterpret_cast<device bfloat4*>(h + base);
        device const bfloat4* sh4 = reinterpret_cast<device const bfloat4*>(shared + ulong(r) * D);
        device const float4* nw4 = reinterpret_cast<device const float4*>(nw + nw_base);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + base);
        const ulong er_base = (ulong(r) * 8u) * 512u + lid;
        device const bfloat4* ex4 = reinterpret_cast<device const bfloat4*>(experts) + er_base;
        float4 acc = float4(sh4[lid]) * g;
        acc = TF_FMA(float4(ex4[0u]),     w03.x, acc);
        acc = TF_FMA(float4(ex4[512u]),   w03.y, acc);
        acc = TF_FMA(float4(ex4[1024u]),  w03.z, acc);
        acc = TF_FMA(float4(ex4[1536u]),  w03.w, acc);
        acc = TF_FMA(float4(ex4[2048u]),  w47.x, acc);
        acc = TF_FMA(float4(ex4[2560u]),  w47.y, acc);
        acc = TF_FMA(float4(ex4[3072u]),  w47.z, acc);
        acc = TF_FMA(float4(ex4[3584u]),  w47.w, acc);
        const float4 br0 = float4(bfloat4(acc));
        const float4 r0 = float4(h4[lid]);
        const bfloat4 nh0 = round_mid ? bfloat4(r0 + float4(bfloat4(br0 * iv))) : bfloat4(TF_FMA(br0, iv, r0));
        h4[lid] = nh0;
        const float4 v0 = float4(nh0);
        const float ss = TF_FMA(v0.x, v0.x, TF_FMA(v0.y, v0.y, TF_FMA(v0.z, v0.z, v0.w * v0.w)));
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) smem[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = (smem[0] + smem[1] + smem[2] + smem[3]) + (smem[4] + smem[5] + smem[6] + smem[7])
                        + (smem[8] + smem[9] + smem[10] + smem[11]) + (smem[12] + smem[13] + smem[14] + smem[15]);
        const float rv = metal::rsqrt(tot / 2048.0f + p.eps);
        o4[lid] = bfloat4((v0 * rv) * nw4[lid]);
        return;
    }
    float ss = 0.0f;
    for (uint d = lid; d < D; d += tpg.x) {
        float acc = g * float(reinterpret_cast<device const bfloat*>(shared)[ulong(r) * D + d]);
        for (uint k = 0u; k < top; ++k) {
            const float wk = float(reinterpret_cast<device const bfloat*>(weights)[ulong(r) * top + k]);
            acc = TF_FMA(float(reinterpret_cast<device const bfloat*>(experts)[(ulong(r) * top + k) * D + d]), wk, acc);
        }
        const float bv = float(bfloat(acc));
        const float res = tf_wo_bf(h[base + d]);
        const bfloat nh = bfloat(round_mid ? (res + float(bfloat(bv * iv))) : TF_FMA(bv, iv, res));
        reinterpret_cast<device bfloat*>(h)[base + d] = nh;
        const float hv = float(nh);
        ss = TF_FMA(hv, hv, ss);
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) smem[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (uint k = 0u; k < nsg; ++k) tot += smem[k];
    const float rv = metal::rsqrt(tot / float(D) + p.eps);
    for (uint d = lid; d < D; d += tpg.x) {
        const float hv = tf_wo_bf(h[base + d]);
        reinterpret_cast<device bfloat*>(out)[base + d] = bfloat((hv * rv) * nw[nw_base + d]);
    }
}
