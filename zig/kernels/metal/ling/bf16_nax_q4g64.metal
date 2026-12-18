// Metal 4 NAX Q4_g64 and BF16 F32 ks4/ks8 kernels concatenated into ling_sources.bf16_nax.
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Low-register tile-coalesced packed Q4_g64 NAX BM=16, BN=16, K=32 decode/verify GEMM (NSG=4 or 8, bit-exact).
template <uint NSG>
static inline void ling_q4g64_nax_ks_tpl(
    const device bfloat* X,
    const device uint4* Wp,
    const device half2* Sp,
    device bfloat* Y,
    constant LingQuantNaxArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&part)[NSG][16][16]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint groups = a.k >> 6;
    const uint g_per = groups / NSG;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint nib_shift = (hx & 4u) << 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const device uint4* wp = Wp + (ulong(tg.x) * groups + g0) * 32u + uint(lane);
    const device half2* sp = Sp + (ulong(tg.x) * groups + g0) * 16u;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
        const uint p = word >> nib_shift;
        return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
    };
    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    const bool odd = (lane & 1u) != 0u;
    for (uint g = g0; g < g1; ++g) {
        const float2 sm0 = float2(sp[hy]), sm1 = float2(sp[hy + 8u]);
        sp += 16u;
        const uint4 w_my = *wp; wp += 32u;
        const uint kb = g << 6;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k0 = kb + (sub << 5);
            const uint4 ws = ((sub == 0u) == !odd) ? w_my : simd_shuffle_xor(w_my, 1u);
            const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k0) : z4;
            const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k0) : z4;
            const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k0 + 16u) : z4;
            const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k0 + 16u) : z4;
            left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
            left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
            left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
            left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
            const bfloat4 rw0a = dec4(ws.x, sm0), rw0b = dec4(ws.y, sm0);
            const bfloat4 rw1a = dec4(ws.z, sm1), rw1b = dec4(ws.w, sm1);
            right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
            right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
            right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
            right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc);
            else op.run(left, right, acc);
        }
    }
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e];
        part[sg][hy + 8u][hx + e] = acc[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += NSG * 2u) {
        float v = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSG; ++i) v += part[i][r][cc];
        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = bfloat(v);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_nax_ks4(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wp [[buffer(1)]],
    const device half2* Sp [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[4][16][16];
    ling_q4g64_nax_ks_tpl<4u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_q4g64_nax_ks8(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wp [[buffer(1)]],
    const device half2* Sp [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant LingQuantNaxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float part[8][16][16];
    ling_q4g64_nax_ks_tpl<8u>(X, Wp, Sp, Y, a, tg, sg, lane, part);
}

// K-split=4 Metal 4 NAX BM=16, BN=16, K=32 BF16 -> FP32 decode/verify GEMM (MoE router logits, N >= 256, K % 256 == 0).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_bf16_nax_ks4_f32(
    const device bfloat* X [[buffer(0)]],
    const device bfloat* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant LingQuantNaxArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint k_per = a.k >> 2;
    const uint k0_s = uint(sg) * k_per, k1_s = k0_s + k_per;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const device bfloat* w0 = W + ulong(n0 + hy) * a.k + hx;
    const device bfloat* w1 = W + ulong(n0 + hy + 8u) * a.k + hx;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc   = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = k0_s; k < k1_s; k += 32u) {
        const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k) : z4;
        const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k) : z4;
        const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k + 16u) : z4;
        const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k + 16u) : z4;
        left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
        left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
        left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
        left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
        const bfloat4 rw0a = *(const device bfloat4*)(w0 + k);
        const bfloat4 rw1a = *(const device bfloat4*)(w1 + k);
        const bfloat4 rw0b = *(const device bfloat4*)(w0 + k + 16u);
        const bfloat4 rw1b = *(const device bfloat4*)(w1 + k + 16u);
        right[0] = rw0a[0]; right[1] = rw0a[1]; right[2] = rw0a[2]; right[3] = rw0a[3];
        right[4] = rw1a[0]; right[5] = rw1a[1]; right[6] = rw1a[2]; right[7] = rw1a[3];
        right[8] = rw0b[0]; right[9] = rw0b[1]; right[10] = rw0b[2]; right[11] = rw0b[3];
        right[12] = rw1b[0]; right[13] = rw1b[1]; right[14] = rw1b[2]; right[15] = rw1b[3];
        if (k == k0_s) op0.run(left, right, acc);
        else op.run(left, right, acc);
    }
    threadgroup float part[4][16][16];
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        part[sg][hy][hx + e] = acc[e];
        part[sg][hy + 8u][hx + e] = acc[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += 8u) {
        const float v = part[0][r][cc] + part[1][r][cc] + part[2][r][cc] + part[3][r][cc];
        Y[ulong(m0 + r) * a.ldy + a.col_off + n0 + cc] = v;
    }
}

// Low-register fused tile-coalesced packed Q4_g64 Gate+Up+Ling-clamped-SwiGLU (NSG=4 or 8).
template <uint NSG>
static inline void ling_q4g64_nax_gu_tpl(
    const device bfloat* X,
    const device uint4* Wpg,
    const device half2* Spg,
    const device uint4* Wpu,
    const device half2* Spu,
    device bfloat* ACT,
    constant LingQuantNaxArgs& a,
    uint2 tg,
    ushort sg,
    ushort lane,
    threadgroup float (&pg)[NSG][16][16],
    threadgroup float (&pu)[NSG][16][16]
) {
    const uint n0 = tg.x * 16u;
    const uint m0 = tg.y * 16u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint m_rem = min(16u, a.rows - m0);
    const short2 hm = ling_ks4_frag_home(lane);
    const uint hx = uint(hm.x), hy = uint(hm.y);
    const uint r0 = m0 + hy, r1 = m0 + hy + 8u;
    const bool ok0 = hy < m_rem, ok1 = (hy + 8u) < m_rem;
    const uint groups = a.k >> 6;
    const uint g_per = groups / NSG;
    const uint g0 = uint(sg) * g_per, g1 = g0 + g_per;
    const uint nib_shift = (hx & 4u) << 2;
    const device bfloat* x0 = X + ulong(ok0 ? r0 : m0) * a.ldx + hx;
    const device bfloat* x1 = X + ulong(ok1 ? r1 : m0) * a.ldx + hx;
    const ulong base_w = (ulong(tg.x) * groups + g0) * 32u + uint(lane);
    const ulong base_s = (ulong(tg.x) * groups + g0) * 16u;
    const device uint4* wpg = Wpg + base_w;
    const device half2* spg = Spg + base_s;
    const device uint4* wpu = Wpu + base_w;
    const device half2* spu = Spu + base_s;

    using namespace mpp::tensor_ops;
    constexpr auto d0 = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
    constexpr auto da = matmul2d_descriptor(16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d0, execution_simdgroup> op0;
    matmul2d<da, execution_simdgroup> op;
    auto left  = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc_g = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc_u = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();

    auto dec4 = [&](uint word, float2 sm) -> bfloat4 {
        const uint p = word >> nib_shift;
        return bfloat4(float4(float(p & 15u), float((p >> 4) & 15u), float((p >> 8) & 15u), float((p >> 12) & 15u)) * sm.x + sm.y);
    };
    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    const bool odd = (lane & 1u) != 0u;
    for (uint g = g0; g < g1; ++g) {
        const float2 smg0 = float2(spg[hy]), smg1 = float2(spg[hy + 8u]); spg += 16u;
        const float2 smu0 = float2(spu[hy]), smu1 = float2(spu[hy + 8u]); spu += 16u;
        const uint4 wg_my = *wpg; wpg += 32u;
        const uint4 wu_my = *wpu; wpu += 32u;
        const uint kb = g << 6;
        #pragma unroll
        for (uint sub = 0u; sub < 2u; ++sub) {
            const uint k0 = kb + (sub << 5);
            const bfloat4 lx0a = ok0 ? *(const device bfloat4*)(x0 + k0) : z4;
            const bfloat4 lx1a = ok1 ? *(const device bfloat4*)(x1 + k0) : z4;
            const bfloat4 lx0b = ok0 ? *(const device bfloat4*)(x0 + k0 + 16u) : z4;
            const bfloat4 lx1b = ok1 ? *(const device bfloat4*)(x1 + k0 + 16u) : z4;
            left[0] = lx0a[0]; left[1] = lx0a[1]; left[2] = lx0a[2]; left[3] = lx0a[3];
            left[4] = lx1a[0]; left[5] = lx1a[1]; left[6] = lx1a[2]; left[7] = lx1a[3];
            left[8] = lx0b[0]; left[9] = lx0b[1]; left[10] = lx0b[2]; left[11] = lx0b[3];
            left[12] = lx1b[0]; left[13] = lx1b[1]; left[14] = lx1b[2]; left[15] = lx1b[3];
            const uint4 wgs = ((sub == 0u) == !odd) ? wg_my : simd_shuffle_xor(wg_my, 1u);
            const bfloat4 rg0a = dec4(wgs.x, smg0), rg0b = dec4(wgs.y, smg0);
            const bfloat4 rg1a = dec4(wgs.z, smg1), rg1b = dec4(wgs.w, smg1);
            right[0] = rg0a[0]; right[1] = rg0a[1]; right[2] = rg0a[2]; right[3] = rg0a[3];
            right[4] = rg1a[0]; right[5] = rg1a[1]; right[6] = rg1a[2]; right[7] = rg1a[3];
            right[8] = rg0b[0]; right[9] = rg0b[1]; right[10] = rg0b[2]; right[11] = rg0b[3];
            right[12] = rg1b[0]; right[13] = rg1b[1]; right[14] = rg1b[2]; right[15] = rg1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc_g);
            else op.run(left, right, acc_g);
            const uint4 wus = ((sub == 0u) == !odd) ? wu_my : simd_shuffle_xor(wu_my, 1u);
            const bfloat4 ru0a = dec4(wus.x, smu0), ru0b = dec4(wus.y, smu0);
            const bfloat4 ru1a = dec4(wus.z, smu1), ru1b = dec4(wus.w, smu1);
            right[0] = ru0a[0]; right[1] = ru0a[1]; right[2] = ru0a[2]; right[3] = ru0a[3];
            right[4] = ru1a[0]; right[5] = ru1a[1]; right[6] = ru1a[2]; right[7] = ru1a[3];
            right[8] = ru0b[0]; right[9] = ru0b[1]; right[10] = ru0b[2]; right[11] = ru0b[3];
            right[12] = ru1b[0]; right[13] = ru1b[1]; right[14] = ru1b[2]; right[15] = ru1b[3];
            if (g == g0 && sub == 0u) op0.run(left, right, acc_u);
            else op.run(left, right, acc_u);
        }
    }
    #pragma unroll
    for (short e = 0; e < 4; ++e) {
        pg[sg][hy][hx + e] = acc_g[e];
        pg[sg][hy + 8u][hx + e] = acc_g[4 + e];
        pu[sg][hy][hx + e] = acc_u[e];
        pu[sg][hy + 8u][hx + e] = acc_u[4 + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint rr = uint(sg) * 2u + (lane >> 4), cc = lane & 15u;
    for (uint r = rr; r < m_rem; r += NSG * 2u) {
        float sgv = 0.0f, suv = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < NSG; ++i) { sgv += pg[i][r][cc]; suv += pu[i][r][cc]; }
        const float gv = float(bfloat(sgv));
        float uv = float(bfloat(suv));
        const float e = precise::exp(-abs(gv));
        float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
        if (a.limit > 0.0f) {
            silu = min(silu, a.limit);
            uv = clamp(uv, -a.limit, a.limit);
        }
        ACT[ulong(m0 + r) * a.ldy + n0 + cc] = bfloat(silu * uv);
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_q4g64_nax_ks4_gu_swiglu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wpg [[buffer(1)]],
    const device half2* Spg [[buffer(2)]],
    const device uint4* Wpu [[buffer(3)]],
    const device half2* Spu [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant LingQuantNaxArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float pg[4][16][16];
    threadgroup float pu[4][16][16];
    ling_q4g64_nax_gu_tpl<4u>(X, Wpg, Spg, Wpu, Spu, ACT, a, tg, sg, lane, pg, pu);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_q4g64_nax_ks8_gu_swiglu(
    const device bfloat* X [[buffer(0)]],
    const device uint4* Wpg [[buffer(1)]],
    const device half2* Spg [[buffer(2)]],
    const device uint4* Wpu [[buffer(3)]],
    const device half2* Spu [[buffer(4)]],
    device bfloat* ACT [[buffer(5)]],
    constant LingQuantNaxArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup float pg[8][16][16];
    threadgroup float pu[8][16][16];
    ling_q4g64_nax_gu_tpl<8u>(X, Wpg, Spg, Wpu, Spu, ACT, a, tg, sg, lane, pg, pu);
}

#endif
