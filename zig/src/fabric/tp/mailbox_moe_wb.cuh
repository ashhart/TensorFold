// Fused masked MoE slot sum + 2-rank all-reduce + HC writeback kernel.
#pragma once
using namespace tftp;

// PCIe bursts) and produces bit-identical H and PSS to fn_moe_sum_masked + tp_mailbox + fn_hc_writeback_slices.
extern "C" __global__ void __launch_bounds__(512) tp_mailbox_moe_wb(MailMoeWbArgs a) {
    __shared__ uint32_t s_head[2];
    __shared__ uint32_t s_bad;
    __shared__ float s_red[2][8][8];  // [grp][warp][stream] (streams <= 8)
    alignas(16) __shared__ uint8_t s_pkt[kEp32MaxTileBytes];
    __shared__ uint16_t s_esc_off[17];
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint32_t grp = tid >> 8;     // 0 or 1
    const uint32_t lt = tid & 255u;    // 0..255 column within 256-col slice
    const uint32_t warp = lt >> 5;     // 0..7
    const uint32_t lane = lt & 31u;    // 0..31

    if (tid == 0) {
        s_head[0] = ld_relaxed_gpu(a.state + 2);
        s_head[1] = ld_relaxed_gpu(a.state) + 1u;
        s_bad = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) {
        return;
    }
    const uint32_t seq = s_head[1];
    const uint64_t slot = seq & 1u;
    const uint64_t flag_at = (slot * kMaxBlocks + blockIdx.x) * kFlagStride;

    const int nc = a.dims >> 8;  // 256-col slices per row (10 for D=2560)
    const uint64_t total_slices = static_cast<uint64_t>(a.rows) * static_cast<uint64_t>(nc);
    const int routed = a.slots - 1;
    const int S = a.streams;
    const int wire = a.wire_mode;
    const bool do_wb = a.h != nullptr;
    uint8_t *peer_base = a.peer_slots + slot * a.slot_bytes;
    const uint64_t ep_total_tiles = (total_slices + 1u) >> 1;
    const uint64_t ep_cta_cap = ((ep_total_tiles + gdim - 1u) / gdim) * kEp32MaxTileBytes;
    uint8_t *ep_peer_cta = peer_base + static_cast<uint64_t>(blockIdx.x) * ep_cta_cap;
    uint32_t ep_w_off = 0u;
    // Scalar register slots (0-byte local stack frame!): reg0..reg4 cover 100% of 1..16u decode without touching a.out!
    float reg0 = 0.0f, reg1 = 0.0f, reg2 = 0.0f, reg3 = 0.0f, reg4 = 0.0f;
    // Preloaded H BF16 values for slice 0 and slice 1 (covers M=1..8 decode during PCIe wait, 0-byte stack frame!)
    float h0_0 = 0.0f, h0_1 = 0.0f, h0_2 = 0.0f, h0_3 = 0.0f;
    float h1_0 = 0.0f, h1_1 = 0.0f, h1_2 = 0.0f, h1_3 = 0.0f;

    // 1. Compute masked MoE sum directly into peer inbox (1024 B f32, 528 B q16, 512 B bf16, or ~368 B/slice bf16_ep32)
    int it = 0;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 2u; base < total_slices;
         base += static_cast<uint64_t>(gdim) * 2u, ++it) {
        const uint64_t sc = base + grp;
        const bool active = sc < total_slices;
        float acc = 0.0f;
        uint64_t idx = 0;
        if (active) {
            const int r = static_cast<int>(sc / static_cast<uint64_t>(nc));
            const int c = static_cast<int>(sc - static_cast<uint64_t>(r) * static_cast<uint64_t>(nc));
            const int d = (c << 8) + static_cast<int>(lt);
            for (int k = 0; k < routed; ++k) {
                const int at = r * a.slots + k;
                if (a.picks_ep[at] < a.skip) {
                    acc = __fmaf_rn(a.y[static_cast<long long>(at) * a.dims + d], a.wts[at], acc);
                }
            }
            if (a.has_shared) {
                const int at = r * a.slots + routed;
                const float sv = a.shared_bf16 != nullptr
                                     ? __bfloat162float(a.shared_bf16[static_cast<long long>(r) * a.dims + d])
                                     : a.y[static_cast<long long>(at) * a.dims + d];
                acc = __fmaf_rn(sv, a.wts[at], acc);
            }
            idx = (sc << 8) + lt;
        }
        float local_keep = acc;
        if (wire == 0) {
            if (active) reinterpret_cast<float *>(peer_base)[idx] = acc;
        } else if (wire == 1) {
            // Per-256-col block-scaled int16 (15-bit mantissa, 528 B/slice = 48.4% fewer PCIe bytes). Both ranks kee...
            float amax = active ? fabsf(acc) : 0.0f;
            const int bad_lane = active && !isfinite(acc);
            if (__any_sync(0xffffffffu, bad_lane)) amax = __uint_as_float(0x7f800000u);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, amax, o);
                amax = (other > amax || other != other) ? other : amax;
            }
            if (lane == 0u) s_red[grp][warp][0] = amax;
            bar_grp(grp);
            if (lt == 0u) {
                float bm = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    const float v = s_red[grp][w][0];
                    bm = (v > bm || v != v) ? v : bm;
                }
                // bm >= 1e-33 guarantees scale > FLT_MIN (strictly normal) and inv < FLT_MAX (strictly finite).
                const bool ok_scale = (bm >= 1.0e-33f) && isfinite(bm);
                const float scale = ok_scale ? __fmul_rn(bm, 1.0f / 32767.0f)
                                             : (isfinite(bm) ? 0.0f : __uint_as_float(0x7fc00000u));
                const float inv = ok_scale ? __fdiv_rn(32767.0f, bm) : 0.0f;
                s_red[grp][0][1] = bm;
                s_red[grp][0][2] = scale;
                s_red[grp][0][3] = inv;
                uint32_t *hdr = reinterpret_cast<uint32_t *>(s_pkt + grp * 528u + 512u);
                hdr[0] = __float_as_uint(scale);
                hdr[1] = 0u;
                hdr[2] = 0u;
                hdr[3] = 0u;
            }
            bar_grp(grp);
            if (active) {
                const float bm = s_red[grp][0][1];
                const float scale = s_red[grp][0][2];
                const float inv = s_red[grp][0][3];
                const bool ok_scale = (bm >= 1.0e-33f) && isfinite(bm);
                int qi = ok_scale ? __float2int_rn(__fmul_rn(acc, inv)) : 0;
                qi = qi > 32767 ? 32767 : (qi < -32767 ? -32767 : qi);
                const int16_t q = static_cast<int16_t>(qi);
                reinterpret_cast<int16_t *>(s_pkt + grp * 528u)[lt] = q;
                local_keep = ok_scale ? __fmul_rn(static_cast<float>(q), scale) : (isfinite(bm) ? 0.0f : scale);
            }
            bar_grp(grp);
            if (active && lt < 33u) {
                reinterpret_cast<uint4 *>(peer_base + sc * 528u)[lt] =
                    reinterpret_cast<const uint4 *>(s_pkt + grp * 528u)[lt];
            }
        } else if (wire == 3) {
            // Lossless BF16-EP32 warp exponent packer (512 BF16 = 2 slices per tile, ~736 B instead of 1,024 B)
            const __nv_bfloat16 b = active ? __float2bfloat16_rn(acc) : __ushort_as_bfloat16(0u);
            local_keep = __bfloat162float(b);
            ep_w_off += ep32_pack_tile(__bfloat16_as_ushort(b), ep_peer_cta + ep_w_off, s_pkt, s_esc_off);
        } else {
            if (active) {
                const __nv_bfloat16 b = __float2bfloat16_rn(acc);
                reinterpret_cast<uint16_t *>(peer_base)[idx] = __bfloat16_as_ushort(b);
                local_keep = __bfloat162float(b);
            }
        }
        if (active) {
            if (it == 0) reg0 = local_keep;
            else if (it == 1) reg1 = local_keep;
            else if (it == 2) reg2 = local_keep;
            else if (it == 3) reg3 = local_keep;
            else if (it == 4) reg4 = local_keep;
            else a.out[idx] = local_keep;
        }
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys(a.peer_flags + flag_at, seq);
    }

    // 1b. Preload H for our first two slices while the peer's PCIe writes travel (zero-cost overlap, pure registers!)
    if (do_wb && S == 4) {
        const uint64_t sc0 = static_cast<uint64_t>(blockIdx.x) * 2u + grp;
        if (sc0 < total_slices) {
            const int r = static_cast<int>(sc0 / static_cast<uint64_t>(nc));
            const int c = static_cast<int>(sc0 - static_cast<uint64_t>(r) * static_cast<uint64_t>(nc));
            const int d = (c << 8) + static_cast<int>(lt);
            const long long row_base = static_cast<long long>(r) * 4 * a.dims + d;
            h0_0 = __bfloat162float(a.h[row_base]);
            h0_1 = __bfloat162float(a.h[row_base + a.dims]);
            h0_2 = __bfloat162float(a.h[row_base + 2 * a.dims]);
            h0_3 = __bfloat162float(a.h[row_base + 3 * a.dims]);
        }
        const uint64_t sc1 = sc0 + static_cast<uint64_t>(gdim) * 2u;
        if (sc1 < total_slices) {
            const int r = static_cast<int>(sc1 / static_cast<uint64_t>(nc));
            const int c = static_cast<int>(sc1 - static_cast<uint64_t>(r) * static_cast<uint64_t>(nc));
            const int d = (c << 8) + static_cast<int>(lt);
            const long long row_base = static_cast<long long>(r) * 4 * a.dims + d;
            h1_0 = __bfloat162float(a.h[row_base]);
            h1_1 = __bfloat162float(a.h[row_base + a.dims]);
            h1_2 = __bfloat162float(a.h[row_base + 2 * a.dims]);
            h1_3 = __bfloat162float(a.h[row_base + 3 * a.dims]);
        }
    }

    // 2. Wait for the peer's block of the same index
    if (tid == 0) {
        uint32_t seen = 0u, why = 0u, waited = 0u;
        if (!wait_flag(a.my_flags + flag_at, seq, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
            s_bad = 1u;
            fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, seen, blockIdx.x, why, waited);
        }
    }
    __syncthreads();

    // 3. Sum rank 0 + rank 1, then either update H + PSS (do_wb) or write FP32 sum into a.out (M >= 64 verify)
    if (s_bad == 0u) {
        const uint8_t *inbox_base = a.my_slots + slot * a.slot_bytes;
        const uint32_t *inbox_u32 = reinterpret_cast<const uint32_t *>(inbox_base);
        const uint8_t *ep_my_cta = inbox_base + static_cast<uint64_t>(blockIdx.x) * ep_cta_cap;
        uint32_t ep_r_off = 0u;
        int it2 = 0;
        for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 2u; base < total_slices;
             base += static_cast<uint64_t>(gdim) * 2u, ++it2) {
            const uint16_t ep_pb = (wire == 3) ? ep32_unpack_tile(ep_my_cta, &ep_r_off, s_pkt, s_esc_off) : 0u;
            const uint64_t sc = base + grp;
            const bool active = sc < total_slices;
            if (active && wire == 1) {
                if (lt < 33u) {
                    reinterpret_cast<uint4 *>(s_pkt + grp * 528u)[lt] = ld_relaxed_sys_v4(inbox_base + sc * 528u + (lt << 4));
                }
                bar_grp(grp);
            } else if (active && wire == 2) {
                if (lt < 32u) {
                    reinterpret_cast<uint4 *>(s_pkt + grp * 512u)[lt] = ld_relaxed_sys_v4(inbox_base + (sc << 9) + (lt << 4));
                }
                bar_grp(grp);
            }
            int r = 0, c = 0;
            if (active) {
                r = static_cast<int>(sc / static_cast<uint64_t>(nc));
                c = static_cast<int>(sc - static_cast<uint64_t>(r) * static_cast<uint64_t>(nc));
                const int d = (c << 8) + static_cast<int>(lt);
                const uint64_t idx = (sc << 8) + lt;
                const float m = it2 == 0 ? reg0
                              : (it2 == 1 ? reg1
                              : (it2 == 2 ? reg2
                              : (it2 == 3 ? reg3
                              : (it2 == 4 ? reg4 : a.out[idx]))));
                float p = 0.0f;
                if (wire == 0) {
                    p = __uint_as_float(ld_relaxed_sys(inbox_u32 + idx));
                } else if (wire == 1) {
                    const uint8_t *sp = s_pkt + grp * 528u;
                    const float p_scale = *reinterpret_cast<const float *>(sp + 512u);
                    const int16_t pq = reinterpret_cast<const int16_t *>(sp)[lt];
                    p = (p_scale == 0.0f) ? 0.0f : (isfinite(p_scale) ? __fmul_rn(static_cast<float>(pq), p_scale) : p_scale);
                } else if (wire == 3) {
                    p = __bfloat162float(__ushort_as_bfloat16(ep_pb));
                } else {
                    const uint16_t pb = reinterpret_cast<const uint16_t *>(s_pkt + grp * 512u)[lt];
                    p = __bfloat162float(__ushort_as_bfloat16(pb));
                }
                const float sum = a.rank == 0u ? __fadd_rn(m, p) : __fadd_rn(p, m);
                if (!do_wb) {
                    a.out[idx] = sum;
                } else {
                    const float branch = __bfloat162float(__float2bfloat16_rn(sum));
                    if (S == 4) {
                        const long long row_base = static_cast<long long>(r) * 4 * a.dims + d;
                        const float hs[4] = {
                            it2 == 0 ? h0_0 : (it2 == 1 ? h1_0 : __bfloat162float(a.h[row_base])),
                            it2 == 0 ? h0_1 : (it2 == 1 ? h1_1 : __bfloat162float(a.h[row_base + a.dims])),
                            it2 == 0 ? h0_2 : (it2 == 1 ? h1_2 : __bfloat162float(a.h[row_base + 2 * a.dims])),
                            it2 == 0 ? h0_3 : (it2 == 1 ? h1_3 : __bfloat162float(a.h[row_base + 3 * a.dims])),
                        };
#pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const long long at = row_base + static_cast<long long>(s) * a.dims;
                            const float inj_v = __bfloat162float(a.inj[r * 4 + s]);
                            const __nv_bfloat16 hv_bf = __float2bfloat16_rn(__fmaf_rn(branch, inj_v, hs[s]));
                            a.h[at] = hv_bf;
                            const float hv = __bfloat162float(hv_bf);
                            float ss = __fmul_rn(hv, hv);
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
                            }
                            if (lane == 0u) {
                                s_red[grp][warp][s] = ss;
                            }
                        }
                    } else {
                        for (int s = 0; s < S; ++s) {
                            const long long at = static_cast<long long>(r) * S * a.dims + static_cast<long long>(s) * a.dims + d;
                            const float hv0 = __bfloat162float(a.h[at]);
                            const float inj_v = __bfloat162float(a.inj[r * S + s]);
                            const __nv_bfloat16 hv_bf = __float2bfloat16_rn(__fmaf_rn(branch, inj_v, hv0));
                            a.h[at] = hv_bf;
                            const float hv = __bfloat162float(hv_bf);
                            float ss = __fmul_rn(hv, hv);
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) {
                                ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, o));
                            }
                            if (lane == 0u) {
                                s_red[grp][warp][s] = ss;
                            }
                        }
                    }
                }
            }
            if (do_wb) {
                bar_grp(grp);
                if (active && static_cast<int>(lt) < S) {
                    float total = 0.0f;
                    for (int w = 0; w < 8; ++w) {
                        total = __fadd_rn(total, s_red[grp][w][lt]);
                    }
                    a.pss[(static_cast<long long>(r) * nc + c) * S + lt] = total;
                }
                if (base + static_cast<uint64_t>(gdim) * 2u < total_slices) bar_grp(grp);
            } else if (active && (wire == 1 || wire == 2) && base + static_cast<uint64_t>(gdim) * 2u < total_slices) {
                bar_grp(grp);
            }
        }
    }

    // 4. Publish epoch from the last completing block
    __syncthreads();
    if (tid == 0) {
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? s_bad == 0u : ld_relaxed_gpu(a.state + 2) == 0u;
        if (last && gdim > 1u) {
            st_release_gpu(a.state + 1, 0u);
        }
        if (last && ok) {
            st_release_gpu(a.state, seq);
        }
    }
}

namespace tftp {

struct MailCeMoePackArgs {
    const float *y;
    const float *wts;
    const int *picks_ep;
    const __nv_bfloat16 *shared_bf16;
    uint8_t *out_q16;
    int rows;
    int dims;
    int slots;
    int skip;
    int has_shared;
};

__device__ __forceinline__ void copy_rows_ce(uint8_t *dst_mine, uint8_t *dst_peer, uint64_t pitch,
                                             const uint8_t *src_mine, const uint8_t *src_peer,
                                             uint64_t row_bytes, uint64_t n) {
    const uint64_t al = reinterpret_cast<uint64_t>(dst_mine) | reinterpret_cast<uint64_t>(dst_peer) |
                        reinterpret_cast<uint64_t>(src_mine) | reinterpret_cast<uint64_t>(src_peer) |
                        pitch | row_bytes | n;
    if ((al & 15u) == 0u) {
        const uint64_t per = row_bytes >> 4;
        const uint64_t nrows = n / row_bytes;
        const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        const uint64_t nwarps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        for (uint64_t r = warp_id; r < nrows; r += nwarps) {
            const uint4 *sm = reinterpret_cast<const uint4 *>(src_mine + r * row_bytes);
            const uint8_t *sp = src_peer + r * row_bytes;
            uint4 *dm = reinterpret_cast<uint4 *>(dst_mine + r * pitch);
            uint4 *dp = reinterpret_cast<uint4 *>(dst_peer + r * pitch);
            for (uint64_t c = lane; c < per; c += 32u) {
                dm[c] = sm[c];
                dp[c] = ld_relaxed_sys_v4(sp + (c << 4));
            }
        }
    } else {
        const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
        copy_rows<false>(dst_mine, pitch, src_mine, row_bytes, n, index, stride);
        copy_rows<true>(dst_peer, pitch, src_peer, row_bytes, n, index, stride);
    }
}

__device__ __forceinline__ void sum_q16_ce(uint8_t *out, const uint8_t *mine, const uint8_t *peer,
                                           uint64_t n, uint32_t rank) {
    const uint64_t n_slices = n / 528u;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint64_t nwarps = (static_cast<uint64_t>(gridDim.x) * blockDim.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    float *out_f = reinterpret_cast<float *>(out);
    for (uint64_t sc = warp_id; sc < n_slices; sc += nwarps) {
        const uint8_t *ms = mine + sc * 528u;
        const uint8_t *ps = peer + sc * 528u;
        float m_scale = 0.0f, p_scale = 0.0f;
        if (lane == 0u) {
            m_scale = *reinterpret_cast<const float *>(ms + 512u);
            p_scale = __uint_as_float(ld_relaxed_sys(reinterpret_cast<const uint32_t *>(ps + 512u)));
        }
        m_scale = __shfl_sync(0xffffffffu, m_scale, 0);
        p_scale = __shfl_sync(0xffffffffu, p_scale, 0);
        const bool m_ok = (m_scale != 0.0f) && isfinite(m_scale);
        const bool p_ok = (p_scale != 0.0f) && isfinite(p_scale);
        const uint4 mv = reinterpret_cast<const uint4 *>(ms)[lane];
        const uint4 pv = ld_relaxed_sys_v4(ps + (lane << 4));
        const uint32_t mw[4] = {mv.x, mv.y, mv.z, mv.w};
        const uint32_t pw[4] = {pv.x, pv.y, pv.z, pv.w};
        float o[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int16_t mq0 = static_cast<int16_t>(mw[k] & 0xffffu);
            const int16_t mq1 = static_cast<int16_t>(mw[k] >> 16);
            const int16_t pq0 = static_cast<int16_t>(pw[k] & 0xffffu);
            const int16_t pq1 = static_cast<int16_t>(pw[k] >> 16);
            const float m0 = m_ok ? __fmul_rn(static_cast<float>(mq0), m_scale) : (m_scale == 0.0f ? 0.0f : m_scale);
            const float p0 = p_ok ? __fmul_rn(static_cast<float>(pq0), p_scale) : (p_scale == 0.0f ? 0.0f : p_scale);
            const float m1 = m_ok ? __fmul_rn(static_cast<float>(mq1), m_scale) : (m_scale == 0.0f ? 0.0f : m_scale);
            const float p1 = p_ok ? __fmul_rn(static_cast<float>(pq1), p_scale) : (p_scale == 0.0f ? 0.0f : p_scale);
            o[2 * k]     = rank == 0u ? __fadd_rn(m0, p0) : __fadd_rn(p0, m0);
            o[2 * k + 1] = rank == 0u ? __fadd_rn(m1, p1) : __fadd_rn(p1, m1);
        }
        float4 *dst4 = reinterpret_cast<float4 *>(out_f + (sc << 8) + (lane << 3));
        dst4[0] = make_float4(o[0], o[1], o[2], o[3]);
        dst4[1] = make_float4(o[4], o[5], o[6], o[7]);
    }
}

}  // namespace tftp

// Fast full-SM CE consume: zero-div warp-per-row gatherRows and zero-smem warp-per-slice uint4 sumQ16.
extern "C" __global__ void __launch_bounds__(512) tp_ce_consume_fast(MailArgs a) {
    if (ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint8_t *inbox = a.my_slots;
    switch (a.mode) {
        case kGather:
            copy_bytes<false>(a.out + static_cast<uint64_t>(a.rank) * a.nbytes, a.in, a.nbytes, index, stride);
            copy_bytes<true>(a.out + static_cast<uint64_t>(1u - a.rank) * a.nbytes, inbox, a.nbytes, index, stride);
            break;
        case kExchange:
            copy_bytes<true>(a.out, inbox, a.nbytes, index, stride);
            break;
        case kSumF32:
            sum_bytes<false>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
        case kGatherRows:
            copy_rows_ce(a.out + a.rank * a.rank_stride, a.out + (1u - a.rank) * a.rank_stride, a.out_pitch,
                         a.in, inbox, a.row_bytes, a.nbytes);
            break;
        case kPick:
            pick_pairs(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
        case kSumQ16:
            sum_q16_ce(a.out, a.in, inbox, a.nbytes, a.rank);
            break;
        default:
            sum_bytes<true>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
    }
}

// Vectorized float4 MoE slot sum + per-256-col Q16 pack: 64 threads/slice (2 warps), 4 slices/CTA (bit-exact).
extern "C" __global__ void __launch_bounds__(256) tp_ce_moe_pack_q16_fast(MailCeMoePackArgs a) {
    __shared__ float s_w[4][2];
    const uint32_t grp = threadIdx.x >> 6;
    const uint32_t lt = threadIdx.x & 63u;
    const uint32_t w = lt >> 5;
    const uint32_t lane = lt & 31u;
    const int nc = a.dims >> 8;
    const uint64_t n_slices = static_cast<uint64_t>(a.rows) * static_cast<uint64_t>(nc);
    const uint64_t sc = static_cast<uint64_t>(blockIdx.x) * 4u + grp;
    if (sc >= n_slices) return;

    const int r = static_cast<int>(sc / static_cast<uint64_t>(nc));
    const int c = static_cast<int>(sc - static_cast<uint64_t>(r) * static_cast<uint64_t>(nc));
    const int d4 = (c << 6) + static_cast<int>(lt);
    const int dims4 = a.dims >> 2;
    const float4 *y4 = reinterpret_cast<const float4 *>(a.y);
    const int routed = a.slots - 1;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < routed; ++k) {
        const int at = r * a.slots + k;
        if (a.picks_ep[at] < a.skip) {
            const float wt = a.wts[at];
            const float4 v = y4[static_cast<long long>(at) * dims4 + d4];
            acc.x = __fmaf_rn(v.x, wt, acc.x);
            acc.y = __fmaf_rn(v.y, wt, acc.y);
            acc.z = __fmaf_rn(v.z, wt, acc.z);
            acc.w = __fmaf_rn(v.w, wt, acc.w);
        }
    }
    if (a.has_shared) {
        const int at = r * a.slots + routed;
        const float wt = a.wts[at];
        float4 sv;
        if (a.shared_bf16 != nullptr) {
            const uint2 raw = reinterpret_cast<const uint2 *>(a.shared_bf16)[static_cast<long long>(r) * dims4 + d4];
            const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
            const float2 f0 = __bfloat1622float2(bp[0]), f1 = __bfloat1622float2(bp[1]);
            sv = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            sv = y4[static_cast<long long>(at) * dims4 + d4];
        }
        acc.x = __fmaf_rn(sv.x, wt, acc.x);
        acc.y = __fmaf_rn(sv.y, wt, acc.y);
        acc.z = __fmaf_rn(sv.z, wt, acc.z);
        acc.w = __fmaf_rn(sv.w, wt, acc.w);
    }

    const bool bad = !(isfinite(acc.x) && isfinite(acc.y) && isfinite(acc.z) && isfinite(acc.w));
    float amax = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
    if (__any_sync(0xffffffffu, bad)) amax = __uint_as_float(0x7f800000u);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, amax, o);
        amax = (other > amax || other != other) ? other : amax;
    }
    if (lane == 0u) s_w[grp][w] = amax;
    asm volatile("bar.sync %0, 64;" :: "r"(grp + 1u) : "memory");
    const float w0 = s_w[grp][0], w1 = s_w[grp][1];
    const float bm = (w1 > w0 || w1 != w1) ? w1 : w0;
    const bool ok_scale = (bm >= 1.0e-33f) && isfinite(bm);
    const float scale = ok_scale ? __fmul_rn(bm, 1.0f / 32767.0f)
                                 : (isfinite(bm) ? 0.0f : __uint_as_float(0x7fc00000u));
    const float inv = ok_scale ? __fdiv_rn(32767.0f, bm) : 0.0f;
    auto q1 = [&](float x) -> int16_t {
        int qi = ok_scale ? __float2int_rn(__fmul_rn(x, inv)) : 0;
        qi = qi > 32767 ? 32767 : (qi < -32767 ? -32767 : qi);
        return static_cast<int16_t>(qi);
    };
    int16_t qv[4] = {q1(acc.x), q1(acc.y), q1(acc.z), q1(acc.w)};
    int16_t *dst_q = reinterpret_cast<int16_t *>(a.out_q16 + sc * 528u);
    reinterpret_cast<uint2 *>(dst_q)[lt] = *reinterpret_cast<const uint2 *>(qv);
    if (lt == 0u) {
        uint32_t *hdr = reinterpret_cast<uint32_t *>(dst_q + 256);
        hdr[0] = __float_as_uint(scale);
        hdr[1] = 0u;
        hdr[2] = 0u;
        hdr[3] = 0u;
    }
}
