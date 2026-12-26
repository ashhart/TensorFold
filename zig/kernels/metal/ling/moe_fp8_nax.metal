// Native Official Lossless FP8 (E4M3FN, 128x128 block scale_inv) Routed MoE for Ling-3.3-flash. Supports EP=...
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
    uint hidden;       // 4096 (multiple of 128)
    uint inter;        // 1280 (multiple of 128)
    uint num_experts;  // 512
    uint expert_lo;    // 0 (or 256 on Rank 1)
    uint expert_hi;    // 512 (or 256 on Rank 0)
    uint top_k;        // 8
    uint has_shared;   // 1 on Rank 0, 0 on Rank 1
    float limit;       // SwiGLU clamp (0 = none, 10.0 on L64..L71)
};

struct LingFp8Tile {
    uint expert;
    uint first;
    uint count;
    uint pad;
};

// Exact IEEE E4M3FN -> float decode (matches block_rows.metal and PyTorch float8_e4m3fn).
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

// Decode FP8 block-128 fused gate + up + SwiGLU(limit) for rows * top_k slots. Grid = (inter / 8, rows * top...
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

// Decode FP8 block-128 down projection + weighted sum over local active experts + optional shared. Grid = (h...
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
    const uint row = tg.y;
    const uint n = tg.x * 8u + sg;
    if (row >= a.rows || n >= a.hidden) return;

    const uint kb = a.inter >> 7u;
    const uint nb = n >> 7u;
    float out_sum = 0.0f;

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
            out_sum = fma(float(bfloat(acc)), tw[slot], out_sum);
        }
    }

    if (lane == 0u) {
        if (a.has_shared != 0u) out_sum += float(sh[ulong(row) * a.hidden + n]);
        delta[ulong(row) * a.hidden + n] = bfloat(out_sum);
    }
}

// Elementwise BF16 add: dst[i] = bfloat(float(dst[i]) + float(src[i])) for EP=2 RDMA merge.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_add_bf16(
    device bfloat* dst [[buffer(0)]],
    const device bfloat* src [[buffer(1)]],
    constant uint& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
}

// Group local expert slots [expert_lo, expert_hi) into 16-row tiles for Metal 4 NAX prefill MoE. Grid = (1,...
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

    // Deterministic order by slot index so members are ascending per expert.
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

// Metal 4 NAX FP8 block-128 prefill gate+up+SwiGLU over 16-row expert tiles. Grid = (inter / 64, max_tiles,...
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

    threadgroup bfloat x_tile[16u * 32u];     // [16, 32]
    threadgroup bfloat g_tile[64u * 32u];     // [64, 32]
    threadgroup bfloat u_tile[64u * 32u];     // [64, 32]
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
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cG.get_capacity(); ++e) { cG[e] = 0.0f; cU[e] = 0.0f; }

    const uint kb = a.hidden >> 7u;
    const uint nb = n_base >> 7u;
    const device uchar* gw_base = (const device uchar*)d.gate_w + ulong(n_base) * a.hidden;
    const device uchar* uw_base = (const device uchar*)d.up_w + ulong(n_base) * a.hidden;
    const device float* gs_row = (const device float*)d.gate_s + ulong(nb) * kb;
    const device float* us_row = (const device float*)d.up_s + ulong(nb) * kb;

    for (uint k0 = 0u; k0 < a.hidden; k0 += 32u) {
        const uint blk_k = k0 >> 7u;
        const float gs = gs_row[blk_k];
        const float us = us_row[blk_k];

        // Load x_tile [16, 32]: 128 threads x 4 bf16 = 512 elems.
        const uint xr_i = tid >> 3u;
        const uint xc_i = (tid & 7u) * 4u;
        if (xr_i < tl.count) {
            const uint row = slot_ids[xr_i] / a.top_k;
            *(threadgroup uint2*)(x_tile + xr_i * 32u + xc_i) = *(const device uint2*)(x + ulong(row) * a.hidden + k0 + xc_i);
        } else {
            *(threadgroup uint2*)(x_tile + xr_i * 32u + xc_i) = uint2(0u, 0u);
        }

        // Unpack g_tile and u_tile [64, 32]: 128 threads x 16 elems (4 passes of 4 elems).
        for (uint p = 0u; p < 4u; ++p) {
            const uint idx4 = p * 128u + tid;
            const uint nr = idx4 >> 3u;
            const uint nc = (idx4 & 7u) * 4u;
            const float4 gv = ling_e4m3x4(*(const device uint*)(gw_base + ulong(nr) * a.hidden + k0 + nc)) * gs;
            const float4 uv = ling_e4m3x4(*(const device uint*)(uw_base + ulong(nr) * a.hidden + k0 + nc)) * us;
            threadgroup bfloat* gd = g_tile + nr * 32u + nc;
            threadgroup bfloat* ud = u_tile + nr * 32u + nc;
            gd[0] = bfloat(gv.x); gd[1] = bfloat(gv.y); gd[2] = bfloat(gv.z); gd[3] = bfloat(gv.w);
            ud[0] = bfloat(uv.x); ud[1] = bfloat(uv.y); ud[2] = bfloat(uv.z); ud[3] = bfloat(uv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tBg, cG);
        op.run(tA, tBu, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Apply clamped SwiGLU directly from cooperative accumulators and scatter to act.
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

// Metal 4 NAX FP8 block-128 prefill down projection over 16-row expert tiles into slot_out [rows*topk, hidde...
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
    #pragma clang loop unroll(full)
    for (ushort e = 0u; e < cY.get_capacity(); ++e) cY[e] = 0.0f;

    const uint kb = a.inter >> 7u;
    const uint nb = n_base >> 7u;
    const device uchar* dw_base = (const device uchar*)d.down_w + ulong(n_base) * a.inter;
    const device float* ds_row = (const device float*)d.down_s + ulong(nb) * kb;

    for (uint k0 = 0u; k0 < a.inter; k0 += 32u) {
        const float ds = ds_row[k0 >> 7u];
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
            const float4 dv = ling_e4m3x4(*(const device uint*)(dw_base + ulong(nr) * a.inter + k0 + nc)) * ds;
            threadgroup bfloat* wd = w_tile + nr * 32u + nc;
            wd[0] = bfloat(dv.x); wd[1] = bfloat(dv.y); wd[2] = bfloat(dv.z); wd[3] = bfloat(dv.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cY);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

// Weighted reduction of slot_out [rows*topk, hidden] for local experts [expert_lo, expert_hi) + optional sha...
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fp8_moe_reduce(
    const device bfloat* slot_out [[buffer(0)]],
    const device uint* tids [[buffer(1)]],
    const device float* tw [[buffer(2)]],
    const device bfloat* sh [[buffer(3)]],
    device bfloat* delta [[buffer(4)]],
    constant LingFp8MoeArgs& a [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint n = gid.x, row = gid.y;
    if (n >= a.hidden || row >= a.rows) return;
    float sum = (a.has_shared != 0u) ? float(sh[ulong(row) * a.hidden + n]) : 0.0f;
    for (uint tk = 0u; tk < a.top_k; ++tk) {
        const uint slot = row * a.top_k + tk;
        const uint ex = tids[slot];
        if (ex < a.expert_lo || ex >= a.expert_hi) continue;
        sum = fma(float(slot_out[ulong(slot) * a.hidden + n]), tw[slot], sum);
    }
    delta[ulong(row) * a.hidden + n] = bfloat(sum);
}
