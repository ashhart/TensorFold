// Lossless FP8 E4M3FN block-128 MoE for Ling-3.3-flash (Metal 3 + Metal 4 NAX, bit-exact EP=2 FP32 merge).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingFp8ExpertDesc {
    ulong gate_w;
    ulong gate_s;
    ulong up_w;
    ulong up_s;
    ulong down_w;
    ulong down_s;
};

struct LingFp8MoeArgs {
    uint rows;
    uint hidden;
    uint inter;
    uint num_experts;
    uint expert_lo;
    uint expert_hi;
    uint top_k;
    uint has_shared;
    float limit;
    uint ep_mid;
};

struct LingFp8Tile {
    uint expert;
    uint first;
    uint count;
    uint pad;
};

// Exact IEEE E4M3FN -> float decode (every finite E4M3FN value is also exact in bfloat16).
inline float ling_e4m3(uint code) {
    const float v = float(as_type<half>(ushort((code & 0x7Fu) << 7u))) * 256.0f;
    if ((code & 0x7Fu) == 0x7Fu) return NAN;
    return (code & 0x80u) ? -v : v;
}

inline float4 ling_e4m3x4(uint packed) {
    return float4(
        ling_e4m3(packed & 0xFFu),
        ling_e4m3((packed >> 8u) & 0xFFu),
        ling_e4m3((packed >> 16u) & 0xFFu),
        ling_e4m3((packed >> 24u) & 0xFFu)
    );
}

inline float4 ling_bf16x4(uint2 packed) {
    const ushort4 h = as_type<ushort4>(packed);
    return float4(
        float(as_type<bfloat>(h.x)),
        float(as_type<bfloat>(h.y)),
        float(as_type<bfloat>(h.z)),
        float(as_type<bfloat>(h.w))
    );
}

// Metal 3 FP8 block-128 gate + up + clamped SwiGLU. Grid = ((inter + 7) / 8, rows * top_k, 1), TG = (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_gu(
    const device bfloat* x [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    device bfloat* act [[buffer(3)]],
    constant LingFp8MoeArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint slot = tg.y;
    const uint n = tg.x * 8u + sg;
    if (slot >= a.rows * a.top_k || n >= a.inter) return;
    const uint ex = tids[slot];
    if (ex < a.expert_lo || ex >= a.expert_hi) return;

    const LingFp8ExpertDesc d = descs[ex - a.expert_lo];
    const uint row = slot / a.top_k;
    const uint kb = a.hidden >> 7u;
    const uint nb = n >> 7u;
    const device uchar* gw_row = (const device uchar*)d.gate_w + ulong(n) * a.hidden;
    const device uchar* uw_row = (const device uchar*)d.up_w + ulong(n) * a.hidden;
    const device float* gs_row = (const device float*)d.gate_s + ulong(nb) * kb;
    const device float* us_row = (const device float*)d.up_s + ulong(nb) * kb;
    const device bfloat* xr = x + ulong(row) * a.hidden;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (uint b = 0u; b < kb; ++b) {
        const uint c = b * 128u + lane * 4u;
        const float4 xv = ling_bf16x4(*(const device uint2*)(xr + c));
        const float4 gv = ling_e4m3x4(*(const device uint*)(gw_row + c));
        const float4 uv = ling_e4m3x4(*(const device uint*)(uw_row + c));
        float gp = xv.x * gv.x;
        gp = fma(xv.y, gv.y, gp);
        gp = fma(xv.z, gv.z, gp);
        gp = fma(xv.w, gv.w, gp);
        float up = xv.x * uv.x;
        up = fma(xv.y, uv.y, up);
        up = fma(xv.z, uv.z, up);
        up = fma(xv.w, uv.w, up);
        g_acc = fma(simd_sum(gp), gs_row[b], g_acc);
        u_acc = fma(simd_sum(up), us_row[b], u_acc);
    }

    if (lane == 0u) {
        const float g = float(bfloat(g_acc));
        float u = float(bfloat(u_acc));
        const float e = precise::exp(-abs(g));
        float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
        if (a.limit > 0.0f) {
            silu = min(silu, a.limit);
            u = clamp(u, -a.limit, a.limit);
        }
        act[ulong(slot) * a.inter + n] = bfloat(silu * u);
    }
}

template <typename OutT>
inline void ling_fp8_moe_down_impl(
    const device bfloat* act,
    const device LingFp8ExpertDesc* descs,
    const device uint* tids,
    const device float* tw,
    const device bfloat* sh,
    device OutT* delta,
    constant LingFp8MoeArgs& a,
    uint2 tg,
    uint sg,
    uint lane
) {
    const uint row = tg.y;
    const uint n = tg.x * 8u + sg;
    if (row >= a.rows || n >= a.hidden) return;

    const uint kb = a.inter >> 7u;
    const uint nb = n >> 7u;
    const uint mid = (a.ep_mid != 0u) ? a.ep_mid : (a.num_experts >> 1u);
    float lo_sum = 0.0f;
    float hi_sum = 0.0f;

    for (uint tk = 0u; tk < a.top_k; ++tk) {
        const uint slot = row * a.top_k + tk;
        const uint ex = tids[slot];
        if (ex < a.expert_lo || ex >= a.expert_hi) continue;
        const LingFp8ExpertDesc d = descs[ex - a.expert_lo];
        const device uchar* dw_row = (const device uchar*)d.down_w + ulong(n) * a.inter;
        const device float* ds_row = (const device float*)d.down_s + ulong(nb) * kb;
        const device bfloat* ar = act + ulong(slot) * a.inter;
        float acc = 0.0f;
        for (uint b = 0u; b < kb; ++b) {
            const uint c = b * 128u + lane * 4u;
            const float4 av = ling_bf16x4(*(const device uint2*)(ar + c));
            const float4 dv = ling_e4m3x4(*(const device uint*)(dw_row + c));
            float p = av.x * dv.x;
            p = fma(av.y, dv.y, p);
            p = fma(av.z, dv.z, p);
            p = fma(av.w, dv.w, p);
            acc = fma(simd_sum(p), ds_row[b], acc);
        }
        if (lane == 0u) {
            const float term = float(bfloat(acc)) * tw[slot];
            if (ex < mid) lo_sum += term;
            else hi_sum += term;
        }
    }

    if (lane == 0u) {
        const float routed = lo_sum + hi_sum;
        const float total = (a.has_shared != 0u) ? (float(sh[ulong(row) * a.hidden + n]) + routed) : routed;
        delta[ulong(row) * a.hidden + n] = OutT(total);
    }
}

// Metal 3 FP8 block-128 down projection + split-invariant FP32 reduction -> BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_down(
    const device bfloat* act [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device float* tw [[buffer(3)]],
    const device bfloat* sh [[buffer(4)]],
    device bfloat* delta [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ling_fp8_moe_down_impl<bfloat>(act, descs, tids, tw, sh, delta, a, tg, sg, lane);
}

// Metal 3 FP8 block-128 down projection -> FP32 partial sum for single-round EP=2 RDMA merge.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_down_f32(
    const device bfloat* act [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device uint* tids [[buffer(2)]],
    const device float* tw [[buffer(3)]],
    const device bfloat* sh [[buffer(4)]],
    device float* delta [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    ling_fp8_moe_down_impl<float>(act, descs, tids, tw, sh, delta, a, tg, sg, lane);
}

// Single-round EP=2 merge: out[i] = bfloat(shared[i] + (local_f32[i] + remote_f32[i])).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_ep_merge(
    const device float* local_f32 [[buffer(0)]],
    const device float* remote_f32 [[buffer(1)]],
    const device bfloat* shared [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant uint2& args [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= args.x) return;
    const float routed = local_f32[gid] + remote_f32[gid];
    const float total = (args.y != 0u) ? (float(shared[gid]) + routed) : routed;
    out[gid] = bfloat(total);
}

// Group local expert slots [expert_lo, expert_hi) into 16-row tiles for Metal 4 NAX MoE.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_plan(
    const device uint* tids [[buffer(0)]],
    device LingFp8Tile* tiles [[buffer(1)]],
    device uint* members [[buffer(2)]],
    device uint* tile_count [[buffer(3)]],
    constant LingFp8MoeArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint counts[512];
    threadgroup uint offsets[512];
    threadgroup uint cursors[512];

    const uint local_n = a.expert_hi - a.expert_lo;
    const uint total_slots = a.rows * a.top_k;
    for (uint e = tid; e < local_n; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < total_slots; s += 256u) {
        const uint ex = tids[s];
        if (ex >= a.expert_lo && ex < a.expert_hi) {
            atomic_fetch_add_explicit(&counts[ex - a.expert_lo], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint off = 0u;
        uint nt = 0u;
        for (uint e = 0u; e < local_n; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = off;
            cursors[e] = off;
            off += c;
            for (uint t0 = 0u; t0 < c; t0 += 16u) {
                tiles[nt++] = LingFp8Tile{ a.expert_lo + e, offsets[e] + t0, min(16u, c - t0), 0u };
            }
        }
        tile_count[0] = nt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint s = 0u; s < total_slots; ++s) {
            const uint ex = tids[s];
            if (ex >= a.expert_lo && ex < a.expert_hi) {
                const uint le = ex - a.expert_lo;
                members[cursors[le]++] = s;
            }
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Metal 4 NAX FP8 block-128 gate+up+SwiGLU with lossless E4M3->BF16 and exact FP32 per-128-block scaling.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fp8_moe_gu_nax(
    const device bfloat* x [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device LingFp8Tile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* act [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg.y >= tile_count[0]) return;
    const LingFp8Tile tl = tiles[tg.y];
    const uint n_base = tg.x * 64u;
    if (n_base >= a.inter) return;
    const LingFp8ExpertDesc d = descs[tl.expert - a.expert_lo];

    threadgroup bfloat x_tile[16u * 32u];
    threadgroup bfloat g_tile[64u * 32u];
    threadgroup bfloat u_tile[64u * 32u];
    threadgroup uint slot_ids[16];

    const uint tid = sg * 32u + lane;
    if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tA(x_tile, extents<int32_t, 32, 16>());
    tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tBg(g_tile + sg * 16u * 32u, extents<int32_t, 32, 16>());
    tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tBu(u_tile + sg * 16u * 32u, extents<int32_t, 32, 16>());
    auto cG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    auto bG = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
    auto bU = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cG.get_capacity(); ++e) { cG[e] = 0.0f; cU[e] = 0.0f; }

    const uint kb = a.hidden >> 7u;
    const uint nb = n_base >> 7u;
    const device uchar* gw_base = (const device uchar*)d.gate_w + ulong(n_base) * a.hidden;
    const device uchar* uw_base = (const device uchar*)d.up_w + ulong(n_base) * a.hidden;
    const device float* gs_row = (const device float*)d.gate_s + ulong(nb) * kb;
    const device float* us_row = (const device float*)d.up_s + ulong(nb) * kb;

    for (uint bk = 0u; bk < kb; ++bk) {
        const float gs = gs_row[bk];
        const float us = us_row[bk];
        #pragma clang loop unroll(full)
        for (ushort e = 0u; e < bG.get_capacity(); ++e) { bG[e] = 0.0f; bU[e] = 0.0f; }

        for (uint sk = 0u; sk < 128u; sk += 32u) {
            const uint k0 = bk * 128u + sk;
            const uint xr_i = tid >> 3u;
            const uint xc_i = (tid & 7u) * 4u;
            if (xr_i < tl.count) {
                const uint row = slot_ids[xr_i] / a.top_k;
                *(threadgroup uint2*)(x_tile + xr_i * 32u + xc_i) = *(const device uint2*)(x + ulong(row) * a.hidden + k0 + xc_i);
            } else {
                *(threadgroup uint2*)(x_tile + xr_i * 32u + xc_i) = uint2(0u, 0u);
            }

            for (uint p = 0u; p < 4u; ++p) {
                const uint idx4 = p * 128u + tid;
                const uint nr = idx4 >> 3u;
                const uint nc = (idx4 & 7u) * 4u;
                const float4 gv = ling_e4m3x4(*(const device uint*)(gw_base + ulong(nr) * a.hidden + k0 + nc));
                const float4 uv = ling_e4m3x4(*(const device uint*)(uw_base + ulong(nr) * a.hidden + k0 + nc));
                threadgroup bfloat* gd = g_tile + nr * 32u + nc;
                threadgroup bfloat* ud = u_tile + nr * 32u + nc;
                gd[0] = bfloat(gv.x); gd[1] = bfloat(gv.y); gd[2] = bfloat(gv.z); gd[3] = bfloat(gv.w);
                ud[0] = bfloat(uv.x); ud[1] = bfloat(uv.y); ud[2] = bfloat(uv.z); ud[3] = bfloat(uv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tA, tBg, bG);
            op.run(tA, tBu, bU);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (ushort e = 0u; e < cG.get_capacity(); ++e) {
            cG[e] = fma(bG[e], gs, cG[e]);
            cU[e] = fma(bU[e], us, cU[e]);
        }
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            const auto idx = cG.get_multidimensional_index(i);
            const uint r = uint(idx[1]);
            const uint c = sg * 16u + uint(idx[0]);
            if (r < tl.count) {
                const float g = float(bfloat(cG[i]));
                float u = float(bfloat(cU[i]));
                const float e = precise::exp(-abs(g));
                float silu = float(bfloat((g < 0.0f ? g * e : g) / (1.0f + e)));
                if (a.limit > 0.0f) {
                    silu = min(silu, a.limit);
                    u = clamp(u, -a.limit, a.limit);
                }
                act[ulong(slot_ids[r]) * a.inter + n_base + c] = bfloat(silu * u);
            }
        }
    }
}

// Metal 4 NAX FP8 block-128 down projection with lossless E4M3->BF16 and exact FP32 per-128-block scaling.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fp8_moe_down_nax(
    const device bfloat* act [[buffer(0)]],
    const device LingFp8ExpertDesc* descs [[buffer(1)]],
    const device LingFp8Tile* tiles [[buffer(2)]],
    const device uint* members [[buffer(3)]],
    const device uint* tile_count [[buffer(4)]],
    device bfloat* slot_out [[buffer(5)]],
    constant LingFp8MoeArgs& a [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg.y >= tile_count[0]) return;
    const LingFp8Tile tl = tiles[tg.y];
    const uint n_base = tg.x * 64u;
    if (n_base >= a.hidden) return;
    const LingFp8ExpertDesc d = descs[tl.expert - a.expert_lo];

    threadgroup bfloat a_tile[16u * 32u];
    threadgroup bfloat w_tile[64u * 32u];
    threadgroup uint slot_ids[16];

    const uint tid = sg * 32u + lane;
    if (tid < tl.count) slot_ids[tid] = members[tl.first + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tA(a_tile, extents<int32_t, 32, 16>());
    tensor<threadgroup bfloat, extents<int32_t, 32, 16>, tensor_inline> tB(w_tile + sg * 16u * 32u, extents<int32_t, 32, 16>());
    auto cY = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto bY = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = 0.0f;

    const uint kb = a.inter >> 7u;
    const uint nb = n_base >> 7u;
    const device uchar* dw_base = (const device uchar*)d.down_w + ulong(n_base) * a.inter;
    const device float* ds_row = (const device float*)d.down_s + ulong(nb) * kb;

    for (uint bk = 0u; bk < kb; ++bk) {
        const float ds = ds_row[bk];
        #pragma clang loop unroll(full)
        for (ushort e = 0u; e < bY.get_capacity(); ++e) bY[e] = 0.0f;

        for (uint sk = 0u; sk < 128u; sk += 32u) {
            const uint k0 = bk * 128u + sk;
            const uint ar_i = tid >> 3u;
            const uint ac_i = (tid & 7u) * 4u;
            if (ar_i < tl.count) {
                *(threadgroup uint2*)(a_tile + ar_i * 32u + ac_i) = *(const device uint2*)(act + ulong(slot_ids[ar_i]) * a.inter + k0 + ac_i);
            } else {
                *(threadgroup uint2*)(a_tile + ar_i * 32u + ac_i) = uint2(0u, 0u);
            }

            for (uint p = 0u; p < 4u; ++p) {
                const uint idx4 = p * 128u + tid;
                const uint nr = idx4 >> 3u;
                const uint nc = (idx4 & 7u) * 4u;
                const float4 dv = ling_e4m3x4(*(const device uint*)(dw_base + ulong(nr) * a.inter + k0 + nc));
                threadgroup bfloat* wd = w_tile + nr * 32u + nc;
                wd[0] = bfloat(dv.x); wd[1] = bfloat(dv.y); wd[2] = bfloat(dv.z); wd[3] = bfloat(dv.w);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            op.run(tA, tB, bY);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma clang loop unroll(full)
        for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = fma(bY[e], ds, cY[e]);
    }

    #pragma clang loop unroll(full)
    for (ushort i = 0u; i < cY.get_capacity(); ++i) {
        if (cY.is_valid_element(i)) {
            const auto idx = cY.get_multidimensional_index(i);
            const uint r = uint(idx[1]);
            const uint c = sg * 16u + uint(idx[0]);
            if (r < tl.count) {
                slot_out[ulong(slot_ids[r]) * a.hidden + n_base + c] = bfloat(cY[i]);
            }
        }
    }
}

#endif

template <typename OutT>
inline void ling_fp8_moe_reduce_impl(
    const device bfloat* slot_out,
    const device uint* tids,
    const device float* tw,
    const device bfloat* sh,
    device OutT* delta,
    constant LingFp8MoeArgs& a,
    uint2 gid
) {
    const uint n = gid.x, row = gid.y;
    if (n >= a.hidden || row >= a.rows) return;
    const uint mid = (a.ep_mid != 0u) ? a.ep_mid : (a.num_experts >> 1u);
    float lo_sum = 0.0f;
    float hi_sum = 0.0f;
    for (uint tk = 0u; tk < a.top_k; ++tk) {
        const uint slot = row * a.top_k + tk;
        const uint ex = tids[slot];
        if (ex < a.expert_lo || ex >= a.expert_hi) continue;
        const float term = float(slot_out[ulong(slot) * a.hidden + n]) * tw[slot];
        if (ex < mid) lo_sum += term;
        else hi_sum += term;
    }
    const float routed = lo_sum + hi_sum;
    const float total = (a.has_shared != 0u) ? (float(sh[ulong(row) * a.hidden + n]) + routed) : routed;
    delta[ulong(row) * a.hidden + n] = OutT(total);
}

// Weighted split-invariant FP32 reduction of slot_out -> BF16.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_reduce(
    const device bfloat* slot_out [[buffer(0)]],
    const device uint* tids [[buffer(1)]],
    const device float* tw [[buffer(2)]],
    const device bfloat* sh [[buffer(3)]],
    device bfloat* delta [[buffer(4)]],
    constant LingFp8MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    ling_fp8_moe_reduce_impl<bfloat>(slot_out, tids, tw, sh, delta, a, gid);
}

// Weighted split-invariant FP32 reduction of slot_out -> FP32 partial sum for single-round EP=2 RDMA merge.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_reduce_f32(
    const device bfloat* slot_out [[buffer(0)]],
    const device uint* tids [[buffer(1)]],
    const device float* tw [[buffer(2)]],
    const device bfloat* sh [[buffer(3)]],
    device float* delta [[buffer(4)]],
    constant LingFp8MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    ling_fp8_moe_reduce_impl<float>(slot_out, tids, tw, sh, delta, a, gid);
}
