// Device-resident MTP draft step: expert route, BF16 SwiGLU, down plus mix, embedding lookups and a compute copy.

TF_INLINE uint tf_mtp_ord_key(ushort bits, uint idx) {
    if ((bits & 0x7fffu) > 0x7f80u) return (0x10000u << 8) | (255u - idx);
    if (bits == 0x8000u) bits = 0u;
    const uint ord = (bits & 0x8000u) ? (~bits & 0xffffu) : (bits ^ 0x8000u);
    return (ord << 8) | (255u - idx);
}

// One simdgroup ranks up to 256 router logits; ties keep the lower expert and NaN ranks above every number.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_mtp_route_f32(
    device const ushort* logits [[buffer(0)]], device int* picks [[buffer(1)]],
    device float* weights [[buffer(2)]], constant TfMtpRouteP& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]]) {
    if (p.width > 256u || p.top_k > 16u) return;
    uint k0 = (lane < p.width) ? tf_mtp_ord_key(logits[lane], lane) : 0u;
    uint k1 = (lane + 32u < p.width) ? tf_mtp_ord_key(logits[lane + 32u], lane + 32u) : 0u;
    uint k2 = (lane + 64u < p.width) ? tf_mtp_ord_key(logits[lane + 64u], lane + 64u) : 0u;
    uint k3 = (lane + 96u < p.width) ? tf_mtp_ord_key(logits[lane + 96u], lane + 96u) : 0u;
    uint k4 = (lane + 128u < p.width) ? tf_mtp_ord_key(logits[lane + 128u], lane + 128u) : 0u;
    uint k5 = (lane + 160u < p.width) ? tf_mtp_ord_key(logits[lane + 160u], lane + 160u) : 0u;
    uint k6 = (lane + 192u < p.width) ? tf_mtp_ord_key(logits[lane + 192u], lane + 192u) : 0u;
    uint k7 = (lane + 224u < p.width) ? tf_mtp_ord_key(logits[lane + 224u], lane + 224u) : 0u;
    int my_pick = 0;
    float my_val = 0.0f;
    float hi = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        const uint lk = max(max(max(k0, k1), max(k2, k3)), max(max(k4, k5), max(k6, k7)));
        const uint best = simd_max(lk);
        const uint bid = 255u - (best & 0xffu);
        if (lane == k) {
            my_pick = int(bid);
            my_val = tf_wo_bf(logits[bid]);
        }
        if (k == 0u) hi = tf_wo_bf(logits[bid]);
        if ((bid & 31u) == lane) {
            const uint blk = bid >> 5;
            if (blk == 0u) k0 = 0u; else if (blk == 1u) k1 = 0u; else if (blk == 2u) k2 = 0u; else if (blk == 3u) k3 = 0u;
            else if (blk == 4u) k4 = 0u; else if (blk == 5u) k5 = 0u; else if (blk == 6u) k6 = 0u; else k7 = 0u;
        }
    }
    const float ev = (lane < p.top_k) ? metal::precise::exp(my_val - hi) : 0.0f;
    const float sum = simd_sum(ev);
    if (lane < p.top_k) {
        picks[lane] = my_pick;
        weights[lane] = ev / sum;
    }
}

// Grid (inter / 4, top_k) with 128 threads; each simdgroup owns one gate/up column pair of one picked expert.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_mtp_bf16_gu_swiglu(
    device const ushort* x [[buffer(0)]], device const ushort* w_gu [[buffer(1)]],
    device const int* picks [[buffer(2)]], device ushort* acts [[buffer(3)]],
    constant TfMtpMoeP& p [[buffer(4)]],
    uint lid [[thread_index_in_threadgroup]], uint2 group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint n = group.x * 4u + sg;
    const uint slot = group.y;
    if (n >= p.inter || slot >= p.top_k) return;
    const uint e = uint(picks[slot]);
    const ulong base_e = ulong(e) * (2u * p.inter) * p.k;
    device const ushort* wg = w_gu + base_e + ulong(n) * p.k;
    device const ushort* wu = w_gu + base_e + ulong(p.inter + n) * p.k;
    float ga = 0.0f, ua = 0.0f;
    for (uint k0 = lane * 8u; k0 < p.k; k0 += 256u) {
        const float4 x0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[0]);
        const float4 x1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(x + k0)[1]);
        const float4 g0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wg + k0)[0]);
        const float4 g1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wg + k0)[1]);
        const float4 u0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wu + k0)[0]);
        const float4 u1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wu + k0)[1]);
        ga = TF_FMA(x0.x, g0.x, ga); ga = TF_FMA(x0.y, g0.y, ga); ga = TF_FMA(x0.z, g0.z, ga); ga = TF_FMA(x0.w, g0.w, ga);
        ga = TF_FMA(x1.x, g1.x, ga); ga = TF_FMA(x1.y, g1.y, ga); ga = TF_FMA(x1.z, g1.z, ga); ga = TF_FMA(x1.w, g1.w, ga);
        ua = TF_FMA(x0.x, u0.x, ua); ua = TF_FMA(x0.y, u0.y, ua); ua = TF_FMA(x0.z, u0.z, ua); ua = TF_FMA(x0.w, u0.w, ua);
        ua = TF_FMA(x1.x, u1.x, ua); ua = TF_FMA(x1.y, u1.y, ua); ua = TF_FMA(x1.z, u1.z, ua); ua = TF_FMA(x1.w, u1.w, ua);
    }
    ga = simd_sum(ga);
    ua = simd_sum(ua);
    if (lane == 0u) {
        const float gv = tf_wo_bf(tf_wo_round(ga));
        const float uv = tf_wo_bf(tf_wo_round(ua));
        const float ev = metal::precise::exp(-metal::abs(gv));
        const float silu = (gv < 0.0f ? gv * ev : gv) / (1.0f + ev);
        acts[ulong(slot) * p.inter + n] = tf_wo_round(tf_wo_bf(tf_wo_round(silu)) * uv);
    }
}

// Grid (hidden / 4) with 128 threads; adds the gated shared expert first and the routed experts in pick order.
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_mtp_bf16_down_mix(
    device const ushort* acts [[buffer(0)]], device const ushort* w_dn [[buffer(1)]],
    device const int* picks [[buffer(2)]], device const float* weights [[buffer(3)]],
    device const ushort* shared [[buffer(4)]], device const ushort* gate [[buffer(5)]],
    device ushort* out [[buffer(6)]], constant TfMtpMoeP& p [[buffer(7)]],
    uint lid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    const uint lane = lid & 31u, sg = lid >> 5;
    const uint d = group * 4u + sg;
    if (d >= p.hidden) return;
    float total = 0.0f;
    if (lane == 0u) {
        const float gv = tf_wo_bf(gate[0]);
        const float g = 1.0f / (1.0f + metal::precise::exp(-gv));
        total = g * tf_wo_bf(shared[d]);
    }
    for (uint slot = 0u; slot < p.top_k; ++slot) {
        const uint e = uint(picks[slot]);
        device const ushort* a = acts + ulong(slot) * p.inter;
        device const ushort* wd = w_dn + (ulong(e) * p.hidden + d) * p.inter;
        float acc = 0.0f;
        for (uint k0 = lane * 8u; k0 < p.inter; k0 += 256u) {
            const float4 a0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(a + k0)[0]);
            const float4 a1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(a + k0)[1]);
            const float4 w0 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wd + k0)[0]);
            const float4 w1 = tf_wo_bf4(reinterpret_cast<device const ushort4*>(wd + k0)[1]);
            acc = TF_FMA(a0.x, w0.x, acc); acc = TF_FMA(a0.y, w0.y, acc); acc = TF_FMA(a0.z, w0.z, acc); acc = TF_FMA(a0.w, w0.w, acc);
            acc = TF_FMA(a1.x, w1.x, acc); acc = TF_FMA(a1.y, w1.y, acc); acc = TF_FMA(a1.z, w1.z, acc); acc = TF_FMA(a1.w, w1.w, acc);
        }
        acc = simd_sum(acc);
        if (lane == 0u) total += weights[slot] * tf_wo_bf(tf_wo_round(acc));
    }
    if (lane == 0u) out[d] = tf_wo_round(total);
}

// Word copy that stays in the compute encoder instead of switching to a blit pass.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_buf_copy_u4(
    device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
    constant uint& count_u32 [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    if (gid < count_u32) dst[gid] = src[gid];
}

// Grid (rows) with 256 threads; reads token_ids[tok_offset + row] from a device buffer, Q8 g64 or BF16 rows.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_mtp_embed_norm(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]], device const bfloat* s [[buffer(2)]], device const bfloat* b [[buffer(3)]],
    device const float* nw [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant TfMtpEmbedNormP& p [[buffer(6)]],
    uint lid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    const uint r = group;
    if (r >= p.rows) return;
    const uint tok = token_ids[p.tok_offset + r];
    const uint D = p.hidden;
    const uint lane = lid & 31u, sg = lid >> 5;
    threadgroup float smem[8];
    threadgroup float vals[2048];
    if (D <= 2048u) {
        float ss = 0.0f;
        if (p.format == 2u) {
            const uint kgroups = D / p.group;
            device const uchar* wr = w + (TF_INDEX)tok * D;
            device const bfloat* sr = s + (TF_INDEX)tok * kgroups;
            device const bfloat* br = b + (TF_INDEX)tok * kgroups;
            for (uint d = lid; d < D; d += 256u) {
                const uint gi = d / p.group;
                const float raw = float(bfloat(TF_FMA(float(wr[d]), float(sr[gi]), float(br[gi]))));
                vals[d] = raw;
                ss = TF_FMA(raw, raw, ss);
            }
        } else {
            device const bfloat* wr = reinterpret_cast<device const bfloat*>(w) + (TF_INDEX)tok * D;
            for (uint d = lid; d < D; d += 256u) {
                const float raw = float(wr[d]);
                vals[d] = raw;
                ss = TF_FMA(raw, raw, ss);
            }
        }
        const float sg_ss = simd_sum(ss);
        if (lane == 0u) smem[sg] = sg_ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        const float inv = metal::rsqrt(tot / float(D) + p.eps);
        device bfloat* orow = out + (TF_INDEX)r * D;
        for (uint d = lid; d < D; d += 256u) {
            orow[d] = bfloat((vals[d] * inv) * nw[d]);
        }
        return;
    }
    // Wider rows recompute each element in a second pass instead of staging it in threadgroup memory.
    float ss = 0.0f;
    for (uint d = lid; d < D; d += 256u) {
        float raw;
        if (p.format == 2u) {
            const uint kgroups = D / p.group;
            const uint gi = d / p.group;
            raw = float(bfloat(TF_FMA(float(w[(TF_INDEX)tok * D + d]), float(s[(TF_INDEX)tok * kgroups + gi]), float(b[(TF_INDEX)tok * kgroups + gi]))));
        } else {
            raw = float(reinterpret_cast<device const bfloat*>(w)[(TF_INDEX)tok * D + d]);
        }
        ss = TF_FMA(raw, raw, ss);
    }
    const float sg_ss = simd_sum(ss);
    if (lane == 0u) smem[sg] = sg_ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    const float inv = metal::rsqrt(tot / float(D) + p.eps);
    device bfloat* orow = out + (TF_INDEX)r * D;
    for (uint d = lid; d < D; d += 256u) {
        float raw;
        if (p.format == 2u) {
            const uint kgroups = D / p.group;
            const uint gi = d / p.group;
            raw = float(bfloat(TF_FMA(float(w[(TF_INDEX)tok * D + d]), float(s[(TF_INDEX)tok * kgroups + gi]), float(b[(TF_INDEX)tok * kgroups + gi]))));
        } else {
            raw = float(reinterpret_cast<device const bfloat*>(w)[(TF_INDEX)tok * D + d]);
        }
        orow[d] = bfloat((raw * inv) * nw[d]);
    }
}

// Grid (rows) with 256 threads; copies one embedding row into every stream, tokens inline or from a device buffer.
[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_embed_streams(
    device const uint* token_ids [[buffer(0)]],
    device const uchar* w [[buffer(1)]], device const ushort* s [[buffer(2)]], device const ushort* b [[buffer(3)]],
    device ushort* out [[buffer(4)]], constant TfEmbedStreamsP& p [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]], uint group [[threadgroup_position_in_grid]]) {
    const uint r = group;
    if (r >= p.rows) return;
    uint tok = (p.use_buf != 0u) ? token_ids[p.tok_offset + r] : p.tokens[r];
    if (tok >= p.vocab) tok = 0u;
    const uint D = p.hidden;
    const uint S = p.streams;
    const TF_INDEX row_base = (TF_INDEX)r * S * D;
    if (p.format == 2u) {
        const uint kgroups = D / p.group;
        device const uchar* wr = w + (TF_INDEX)tok * D;
        device const ushort* sr = s + (TF_INDEX)tok * kgroups;
        device const ushort* br = b + (TF_INDEX)tok * kgroups;
        for (uint d = lid; d < D; d += 256u) {
            const uint gi = d / p.group;
            const ushort val = tf_wo_round(TF_FMA(float(wr[d]), tf_wo_bf(sr[gi]), tf_wo_bf(br[gi])));
            for (uint st = 0u; st < S; ++st) out[row_base + (TF_INDEX)st * D + d] = val;
        }
    } else {
        device const ushort* wr = reinterpret_cast<device const ushort*>(w) + (TF_INDEX)tok * D;
        for (uint d = lid; d < D; d += 256u) {
            const ushort val = wr[d];
            for (uint st = 0u; st < S; ++st) out[row_base + (TF_INDEX)st * D + d] = val;
        }
    }
}
