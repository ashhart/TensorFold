// Lossless Metal 4 NAX MLA qlat projection kernel for Ling (BF16 x BF16 -> FP32, LAT=512, NOPE=128).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingMlaNaxArgs {
    device bfloat* cache;
    uint slot_keys;
    uint heads;
    uint head0;
    uint rows;
    uint q_stride;
    uint kv_stride;
    uint gate_stride;
    uint out_stride;
    float eps;
    float scale;
};

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

inline short2 ling_mla_nax_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

// Row-invariant Metal 4 NAX MLA qlat: qlat[r, h, 0..511] = q_nope[r, h] @ W_uk[h] (BF16 x BF16 -> FP32).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_mla_qlat_nax(
    const device bfloat* q [[buffer(0)]],
    const device bfloat* kvb [[buffer(1)]],
    device float* qlat [[buffer(2)]],
    constant LingMlaNaxArgs& a [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint LAT = 512u, NOPE = 128u, VD = 128u, QD = 192u;
    const uint hl = tg.x;
    const uint r_base = tg.y * 32u;
    const uint c_base = tg.z * 128u + sg * 32u;
    if (hl >= a.heads || r_base >= a.rows) return;

    const short2 hm = ling_mla_nax_home(ushort(lane));
    const uint hy = uint(hm.y), hx = uint(hm.x);
    const uint r0 = r_base + hy, r1 = r0 + 8u, r2 = r0 + 16u, r3 = r0 + 24u;
    const bool ok0 = r0 < a.rows, ok1 = r1 < a.rows, ok2 = r2 < a.rows, ok3 = r3 < a.rows;

    const device bfloat* q0 = q + ulong(ok0 ? r0 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q1 = q + ulong(ok1 ? r1 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q2 = q + ulong(ok2 ? r2 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* q3 = q + ulong(ok3 ? r3 : 0u) * a.q_stride + hl * QD + hx;
    const device bfloat* wk = kvb + ulong(a.head0 + hl) * (NOPE + VD) * LAT + c_base + hx;

    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto l = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto r = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(l)>, metal::remove_addrspace_t<decltype(r)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

    const bfloat4 z4 = bfloat4(bfloat(0.0f));
    for (uint k = 0u; k < NOPE; k += 16u) {
        const device bfloat* wp0 = wk + ulong(k + hy) * LAT;
        const device bfloat* wp1 = wp0 + 8u * LAT;
        const bfloat4 w0 = *(const device bfloat4*)wp0;
        const bfloat4 w1 = *(const device bfloat4*)wp1;
        const bfloat4 w2 = *(const device bfloat4*)(wp0 + 16u);
        const bfloat4 w3 = *(const device bfloat4*)(wp1 + 16u);
        r[0] = w0[0]; r[1] = w0[1]; r[2] = w0[2]; r[3] = w0[3];
        r[4] = w1[0]; r[5] = w1[1]; r[6] = w1[2]; r[7] = w1[3];
        r[8] = w2[0]; r[9] = w2[1]; r[10] = w2[2]; r[11] = w2[3];
        r[12] = w3[0]; r[13] = w3[1]; r[14] = w3[2]; r[15] = w3[3];

        const bfloat4 a0 = ok0 ? *(const device bfloat4*)(q0 + k) : z4;
        const bfloat4 a1 = ok1 ? *(const device bfloat4*)(q1 + k) : z4;
        l[0] = a0[0]; l[1] = a0[1]; l[2] = a0[2]; l[3] = a0[3];
        l[4] = a1[0]; l[5] = a1[1]; l[6] = a1[2]; l[7] = a1[3];
        op.run(l, r, acc0);

        if (r_base + 16u < a.rows) {
            const bfloat4 a2 = ok2 ? *(const device bfloat4*)(q2 + k) : z4;
            const bfloat4 a3 = ok3 ? *(const device bfloat4*)(q3 + k) : z4;
            l[0] = a2[0]; l[1] = a2[1]; l[2] = a2[2]; l[3] = a2[3];
            l[4] = a3[0]; l[5] = a3[1]; l[6] = a3[2]; l[7] = a3[3];
            op.run(l, r, acc1);
        }
    }

    auto store_tile = [&](const thread decltype(acc0)& cc, uint ra, bool oka, uint rb, bool okb) {
        const uint c_lo = c_base + hx, c_hi = c_lo + 16u;
        if (oka) {
            device float* dst = qlat + (ulong(ra) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) { dst[c_lo + uint(e)] = cc[e]; dst[c_hi + uint(e)] = cc[8 + e]; }
        }
        if (okb) {
            device float* dst = qlat + (ulong(rb) * a.heads + hl) * LAT;
            #pragma unroll
            for (short e = 0; e < 4; ++e) { dst[c_lo + uint(e)] = cc[4 + e]; dst[c_hi + uint(e)] = cc[12 + e]; }
        }
    };
    store_tile(acc0, r0, ok0, r1, ok1);
    if (r_base + 16u < a.rows) store_tile(acc1, r2, ok2, r3, ok3);
}

#endif
