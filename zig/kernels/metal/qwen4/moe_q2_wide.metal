// TF_QWEN4_Q2_WIDE (metal_moe.zig).
#ifdef TF_QWEN4_Q2
[[max_total_threads_per_threadgroup(128)]] [[kernel]] void qwen4_q2_experts_wide(
    device const ushort* x [[buffer(0)]], device const uchar* w0 [[buffer(1)]], device const uchar* s0 [[buffer(2)]],
    device const float* gs0 [[buffer(3)]], device const uint* ids [[buffer(4)]],
    device const uint* slot_map [[buffer(5)]], device ushort* out0 [[buffer(6)]],
    constant Qwen4Nvfp4Experts& p [[buffer(7)]],
    device const uchar* w1 [[buffer(8)]], device const uchar* s1 [[buffer(9)]], device const float* gs1 [[buffer(10)]],
    device ushort* out1 [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    threadgroup float xs[32 * 65];
    const uint N = uint(p.n), K = uint(p.k), G = K / 64u;
    const uint slot = group.y;
    const bool second = group.z != 0u;
    device const uchar* w = second ? w1 : w0;
    device const uchar* s = second ? s1 : s0;
    device const float* gsb = second ? gs1 : gs0;
    device ushort* out = second ? out1 : out0;
    const uint lane = tid & 31u, sub = lane & 7u;
    const uint col = group.x * 16u + (tid >> 5) * 4u + (lane >> 3);
    const uint eid = ids[slot];
    const uint pslot = p.use_map ? slot_map[eid] : eid;
    if (pslot == 0xffffffffu) {
        if (p.keep == 0 && sub == 0u) out[ulong(slot) * ulong(N) + ulong(col)] = 0;
        return;
    }
    const device ushort* xr = x + ulong(slot / uint(p.repeat)) * ulong(K);
    for (uint i = tid; i < K; i += 128u) xs[(i >> 6) * 65u + (i & 63u)] = tf_wo_bf(xr[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint4* wc = (const device uint4*)(w + ulong(pslot) * p.w_stride_bytes + ulong(col) * ulong(K >> 2));
    const device uint* es = (const device uint*)(s + ulong(pslot) * p.s_stride_bytes + ulong(col) * ulong(K >> 4));
    const float gs = p.use_gs_buf ? gsb[pslot] : p.global_scale;
    float total = 0.0f;
    for (uint base = 0; base < G; base += 8u) {
        const uint g = base + sub;
        const uint4 cw = wc[g];
        const uint sc = es[g];
        const float sa0 = tf_fast_fp8(uchar(sc)), sa1 = tf_fast_fp8(uchar(sc >> 8));
        const float sb0 = tf_fast_fp8(uchar(sc >> 16)), sb1 = tf_fast_fp8(uchar(sc >> 24));
        threadgroup const float* xg = xs + g * 65u;
        float m[32];
        for (uint i = 0; i < 16u; ++i) {
            const float wa = (TF_Q2_LUT[(cw.x >> (2u * i)) & 3u] * sa0) * gs;
            const float wb = (TF_Q2_LUT[(cw.z >> (2u * i)) & 3u] * sb0) * gs;
            m[i] = fma(xg[32u + i], wb, fma(xg[i], wa, 0.0f));
        }
        for (uint i = 0; i < 16u; ++i) {
            const float wa = (TF_Q2_LUT[(cw.y >> (2u * i)) & 3u] * sa1) * gs;
            const float wb = (TF_Q2_LUT[(cw.w >> (2u * i)) & 3u] * sb1) * gs;
            m[16u + i] = fma(xg[48u + i], wb, fma(xg[16u + i], wa, 0.0f));
        }
        for (uint i = 0; i < 16u; ++i) m[i] = m[i] + m[i ^ 16u];
        for (uint i = 0; i < 8u; ++i) m[i] = m[i] + m[i ^ 8u];
        for (uint i = 0; i < 4u; ++i) m[i] = m[i] + m[i ^ 4u];
        for (uint i = 0; i < 2u; ++i) m[i] = m[i] + m[i ^ 2u];
        const float v = m[0] + m[1];
        const uint first = lane & ~7u;
        for (uint j = 0; j < 8u; ++j) total += simd_shuffle(v, ushort(first + j));
    }
    if (sub == 0u) out[ulong(slot) * ulong(N) + ulong(col)] = tf_wo_round(total);
}
#endif
