// Slice 2 reference kernels; enabled only by TF_QWEN4_GODMODE_S2.
struct Tfq6MoeWbArgs {
    uint rows;
    uint top;
    uint experts;
    uint shared;
    uint hidden;
    uint inter;
    uint stage;
    uint round_mid;
};
[[max_total_threads_per_threadgroup(288)]]
kernel void tfq6_mr_down_reduce_mix_wb_norm_k4(
    const device half* scales               [[buffer(0)]],
    const device half* su_sv                [[buffer(1)]],
    const device Tfq6ExpertDesc* down_descs [[buffer(2)]],
    const device int* picks                 [[buffer(3)]],
    const device float* DOT_DN              [[buffer(4)]],
    const device float* ACT_SXS             [[buffer(5)]],
    const device bfloat* W_ROUTE            [[buffer(6)]],
    const device bfloat* SH_GATE            [[buffer(7)]],
    device bfloat* H                        [[buffer(8)]],
    const device bfloat* INJ                [[buffer(9)]],
    const device float* NW                  [[buffer(10)]],
    device bfloat* OUT_NORM                 [[buffer(11)]],
    device atomic_int* HC_SS                [[buffer(12)]],
    device int* HC_SS_NEXT                  [[buffer(13)]],
    constant Tfq6MoeWbArgs& P               [[buffer(14)]],
    uint2 gid                               [[threadgroup_position_in_grid]],
    ushort sgi                              [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]]
) {
    const uint rb = gid.x, r = gid.y, r0 = rb * 128u, n = P.hidden, routed = P.rows * P.top;
    const uint unit = (uint(sgi) < P.top) ? (r * P.top + uint(sgi)) : (routed + r);
    const uint expert = (uint(sgi) < P.top) ? uint(picks[unit]) : P.shared;
    float4 v = float4(0.0f);
    if (expert < P.experts || uint(sgi) == P.top) {
        const Tfq6ExpertDesc desc = down_descs[expert];
        const device half* sc_row = scales + ulong(desc.sc_off) + ulong(rb) * 4ul;
        const float unit_sc = tfq6_unit_f32(desc.rate_x2);
        const device float* asx = ACT_SXS + ulong(unit) * 4ul;
        const device float* dp = DOT_DN + ulong(unit) * 4ul * n + r0 + lane;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float sc_k = (float(sc_row[k]) * unit_sc) * asx[k];
            const ulong off = ulong(k) * n;
            v.x = fma(dp[off],       sc_k, v.x);
            v.y = fma(dp[off + 32u], sc_k, v.y);
            v.z = fma(dp[off + 64u], sc_k, v.z);
            v.w = fma(dp[off + 96u], sc_k, v.w);
        }
        tfq6_fwht128_simd4(v, lane);
        if (((desc.flags & TFQ6_FLAG_HAS_SV) != 0u) && (desc.sv_off != TFQ6_NO_VEC)) {
            const device half* svp = su_sv + desc.sv_off + r0;
            v *= float4(float(svp[lane]), float(svp[lane + 32u]), float(svp[lane + 64u]), float(svp[lane + 96u]));
        }
    }
    const float4 vb = float4(bfloat4(v));
    const float wt = (uint(sgi) < P.top)
        ? float(W_ROUTE[r * P.top + uint(sgi)])
        : (1.0f / (1.0f + metal::exp(-float(SH_GATE[r]))));
    threadgroup float sm[9][128];
    sm[sgi][lane]       = vb.x * wt;
    sm[sgi][lane + 32u] = vb.y * wt;
    sm[sgi][lane + 64u] = vb.z * wt;
    sm[sgi][lane + 96u] = vb.w * wt;
    if (rb == 0u && r == 0u && sgi == 4u) HC_SS_NEXT[lane] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi < 4u) {
        const uint s = uint(sgi);
        float4 br = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 9u; ++k) {
            br.x += sm[k][lane];
            br.y += sm[k][lane + 32u];
            br.z += sm[k][lane + 64u];
            br.w += sm[k][lane + 96u];
        }
        br = float4(bfloat4(br));
        const float iv = float(INJ[r * 4u + s]);
        const bool round_mid = (P.round_mid != 0u);
        const ulong off = ulong(r) * (4ul * n) + ulong(s) * n + r0 + lane;
        const ulong nw_off = ulong(s) * n + r0 + lane;
        const float h0 = float(H[off]), h1 = float(H[off + 32u]), h2 = float(H[off + 64u]), h3 = float(H[off + 96u]);
        const bfloat nh0 = round_mid ? bfloat(h0 + float(bfloat(br.x * iv))) : bfloat(fma(br.x, iv, h0));
        const bfloat nh1 = round_mid ? bfloat(h1 + float(bfloat(br.y * iv))) : bfloat(fma(br.y, iv, h1));
        const bfloat nh2 = round_mid ? bfloat(h2 + float(bfloat(br.z * iv))) : bfloat(fma(br.z, iv, h2));
        const bfloat nh3 = round_mid ? bfloat(h3 + float(bfloat(br.w * iv))) : bfloat(fma(br.w, iv, h3));
        H[off] = nh0; H[off + 32u] = nh1; H[off + 64u] = nh2; H[off + 96u] = nh3;
        const float4 hv = float4(float(nh0), float(nh1), float(nh2), float(nh3));
        OUT_NORM[off]       = bfloat(hv.x * NW[nw_off]);
        OUT_NORM[off + 32u] = bfloat(hv.y * NW[nw_off + 32u]);
        OUT_NORM[off + 64u] = bfloat(hv.z * NW[nw_off + 64u]);
        OUT_NORM[off + 96u] = bfloat(hv.w * NW[nw_off + 96u]);
        const float ss = simd_sum(fma(hv.x, hv.x, fma(hv.y, hv.y, fma(hv.z, hv.z, hv.w * hv.w))));
        if (lane == 0u) {
            atomic_fetch_add_explicit(HC_SS + r * 4u + s, int(rint(clamp(ss * 1024.0f, 0.0f, 1.0e8f))), memory_order_relaxed);
        }
    }
}
#endif
