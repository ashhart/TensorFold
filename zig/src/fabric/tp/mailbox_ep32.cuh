// Fused masked MoE slot sum and lossless BF16-EP32 packed gather kernels.
#pragma once
using namespace tftp;

// Fused masked MoE slot sum + 2-rank FP32 mailbox all-reduce (100% IEEE-754 bit-identical to fn_moe_sum_masked + tp_...
extern "C" __global__ void __launch_bounds__(512) tp_mailbox_moe_sum(MailMoeArgs a) {
    __shared__ uint32_t s_head[2];
    __shared__ uint32_t s_bad;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;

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

    const uint64_t vecs_per_row = static_cast<uint64_t>(a.dims >> 2);
    const uint64_t nvec = static_cast<uint64_t>(a.rows) * vecs_per_row;
    const int routed = a.slots - 1;
    float4 *peer_f4 = reinterpret_cast<float4 *>(a.peer_slots + slot * a.slot_bytes);
    float4 *out_f4 = reinterpret_cast<float4 *>(a.out);
    // Scalar register slots (no runtime-indexed array -> 0-byte local stack frame!)
    float4 reg0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 reg1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // 1. Compute masked MoE sum directly into peer inbox (16-byte stores) and register cache
    int it = 0;
    for (uint64_t v = index; v < nvec; v += stride, ++it) {
        const int r = static_cast<int>(v / vecs_per_row);
        const int c4 = static_cast<int>(v - static_cast<uint64_t>(r) * vecs_per_row);
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int k = 0; k < routed; ++k) {
            const int at = r * a.slots + k;
            if (a.picks_ep[at] < a.skip) {
                const float w = a.wts[at];
                const float4 yv = reinterpret_cast<const float4 *>(a.y + static_cast<long long>(at) * a.dims)[c4];
                acc.x = __fmaf_rn(yv.x, w, acc.x);
                acc.y = __fmaf_rn(yv.y, w, acc.y);
                acc.z = __fmaf_rn(yv.z, w, acc.z);
                acc.w = __fmaf_rn(yv.w, w, acc.w);
            }
        }
        if (a.has_shared) {
            const int at = r * a.slots + routed;
            const float w = a.wts[at];
            if (a.shared_bf16 != nullptr) {
                const uint2 raw =
                    reinterpret_cast<const uint2 *>(a.shared_bf16 + static_cast<long long>(r) * a.dims)[c4];
                const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
                const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
                acc.x = __fmaf_rn(s01.x, w, acc.x);
                acc.y = __fmaf_rn(s01.y, w, acc.y);
                acc.z = __fmaf_rn(s23.x, w, acc.z);
                acc.w = __fmaf_rn(s23.y, w, acc.w);
            } else {
                const float4 sv = reinterpret_cast<const float4 *>(a.y + static_cast<long long>(at) * a.dims)[c4];
                acc.x = __fmaf_rn(sv.x, w, acc.x);
                acc.y = __fmaf_rn(sv.y, w, acc.y);
                acc.z = __fmaf_rn(sv.z, w, acc.z);
                acc.w = __fmaf_rn(sv.w, w, acc.w);
            }
        }
        peer_f4[v] = acc;
        if (it == 0) {
            reg0 = acc;
        } else if (it == 1) {
            reg1 = acc;
        } else {
            out_f4[v] = acc;
        }
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys(a.peer_flags + flag_at, seq);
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

    // 3. Add rank 0 + rank 1 in rank order and store directly into a.out
    if (s_bad == 0u) {
        const uint8_t *inbox = a.my_slots + slot * a.slot_bytes;
        int it2 = 0;
        for (uint64_t v = index; v < nvec; v += stride, ++it2) {
            const float4 m = it2 == 0 ? reg0 : (it2 == 1 ? reg1 : out_f4[v]);
            const uint4 pu = ld_relaxed_sys_v4(inbox + (v << 4));
            const float4 p = *reinterpret_cast<const float4 *>(&pu);
            const float4 lo = a.rank == 0u ? m : p;
            const float4 hi = a.rank == 0u ? p : m;
            out_f4[v] = make_float4(__fadd_rn(lo.x, hi.x), __fadd_rn(lo.y, hi.y), __fadd_rn(lo.z, hi.z),
                                    __fadd_rn(lo.w, hi.w));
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

// Lossless BF16 warp-level exponent packer (BF16-EP32): packs 512 BF16 elements (16 warps = 1,024 raw bytes) into a...
constexpr uint32_t kEp32MaxTileBytes = 1232u;  // 720 + 512 (worst-case 100% escapes, 16-byte aligned)

template <bool SyncAfter = true>
__device__ __forceinline__ uint32_t ep32_pack_tile(uint16_t u, uint8_t *dst, uint8_t *s_pkt, uint16_t *s_esc_off) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t sm = ((static_cast<uint32_t>(u) >> 8) & 0x80u) | (static_cast<uint32_t>(u) & 0x7fu);
    const uint32_t exp = (static_cast<uint32_t>(u) >> 7) & 0xffu;
    uint32_t eb = (exp == 255u) ? 0u : exp;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint32_t other = __shfl_xor_sync(0xffffffffu, eb, o);
        eb = other > eb ? other : eb;
    }
    uint32_t code;
    if (exp == 0u) {
        code = 6u;
    } else if (exp <= eb && (eb - exp) <= 5u) {
        code = eb - exp;
    } else {
        code = 7u;
    }
    const uint32_t b0 = __ballot_sync(0xffffffffu, (code & 1u) != 0u);
    const uint32_t b1 = __ballot_sync(0xffffffffu, (code & 2u) != 0u);
    const uint32_t b2 = __ballot_sync(0xffffffffu, (code & 4u) != 0u);
    const uint32_t esc_mask = b0 & b1 & b2;
    if (lane == 0u) {
        s_pkt[warp] = static_cast<uint8_t>(eb);
        reinterpret_cast<uint32_t *>(s_pkt + 16)[warp] = b0;
        reinterpret_cast<uint32_t *>(s_pkt + 80)[warp] = b1;
        reinterpret_cast<uint32_t *>(s_pkt + 144)[warp] = b2;
        s_esc_off[warp] = static_cast<uint16_t>(__popc(esc_mask));
    }
    s_pkt[208u + tid] = static_cast<uint8_t>(sm);
    __syncthreads();
    if (warp == 0u) {
        const uint32_t c = lane < 16u ? static_cast<uint32_t>(s_esc_off[lane]) : 0u;
        uint32_t ps = c;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ps, d);
            if (lane >= static_cast<uint32_t>(d)) ps += up;
        }
        if (lane < 16u) s_esc_off[lane] = static_cast<uint16_t>(ps - c);
        if (lane == 15u) s_esc_off[16] = static_cast<uint16_t>(ps);
    }
    __syncthreads();
    if (code == 7u) {
        const uint32_t rank_in_warp = __popc(esc_mask & ((1u << lane) - 1u));
        s_pkt[720u + static_cast<uint32_t>(s_esc_off[warp]) + rank_in_warp] = static_cast<uint8_t>(exp);
    }
    const uint32_t total_esc = static_cast<uint32_t>(s_esc_off[16]);
    const uint32_t esc_padded = (total_esc + 15u) & ~15u;
    if (tid < (esc_padded - total_esc)) {
        s_pkt[720u + total_esc + tid] = 0u;
    }
    __syncthreads();
    const uint32_t total_bytes = 720u + esc_padded;
    const uint32_t nvec = total_bytes >> 4;
    if (tid < nvec) {
        reinterpret_cast<uint4 *>(dst)[tid] = reinterpret_cast<const uint4 *>(s_pkt)[tid];
    }
    if constexpr (SyncAfter) __syncthreads();
    return total_bytes;
}

template <bool SyncAfter = true>
__device__ __forceinline__ uint16_t ep32_unpack_tile(const uint8_t *src, uint32_t *off, uint8_t *s_pkt,
                                                     uint16_t *s_esc_off) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint8_t *p = src + *off;
    // Speculatively load 48 uint4s (720 B fixed + first 48 B of escapes; always < kEp32MaxTileBytes).
    if (tid < 48u) {
        reinterpret_cast<uint4 *>(s_pkt)[tid] = ld_relaxed_sys_v4(p + (tid << 4));
    }
    __syncthreads();
    if (warp == 0u) {
        uint32_t c = 0u;
        if (lane < 16u) {
            const uint32_t b0 = reinterpret_cast<const uint32_t *>(s_pkt + 16)[lane];
            const uint32_t b1 = reinterpret_cast<const uint32_t *>(s_pkt + 80)[lane];
            const uint32_t b2 = reinterpret_cast<const uint32_t *>(s_pkt + 144)[lane];
            c = static_cast<uint32_t>(__popc(b0 & b1 & b2));
        }
        uint32_t ps = c;
#pragma unroll
        for (int d = 1; d < 16; d <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, ps, d);
            if (lane >= static_cast<uint32_t>(d)) ps += up;
        }
        if (lane < 16u) s_esc_off[lane] = static_cast<uint16_t>(ps - c);
        if (lane == 15u) s_esc_off[16] = static_cast<uint16_t>(ps);
    }
    __syncthreads();
    const uint32_t total_esc = static_cast<uint32_t>(s_esc_off[16]);
    const uint32_t esc_padded = (total_esc + 15u) & ~15u;
    if (esc_padded > 48u) {
        const uint32_t extra_vecs = (esc_padded - 48u) >> 4;
        if (tid < extra_vecs) {
            reinterpret_cast<uint4 *>(s_pkt + 768)[tid] = ld_relaxed_sys_v4(p + 768u + (tid << 4));
        }
        __syncthreads();
    }
    const uint32_t eb = static_cast<uint32_t>(s_pkt[warp]);
    const uint32_t b0 = reinterpret_cast<const uint32_t *>(s_pkt + 16)[warp];
    const uint32_t b1 = reinterpret_cast<const uint32_t *>(s_pkt + 80)[warp];
    const uint32_t b2 = reinterpret_cast<const uint32_t *>(s_pkt + 144)[warp];
    const uint32_t code = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    uint32_t exp;
    if (code < 6u) {
        exp = eb - code;
    } else if (code == 6u) {
        exp = 0u;
    } else {
        const uint32_t esc_mask = b0 & b1 & b2;
        const uint32_t rank_in_warp = __popc(esc_mask & ((1u << lane) - 1u));
        exp = static_cast<uint32_t>(s_pkt[720u + static_cast<uint32_t>(s_esc_off[warp]) + rank_in_warp]);
    }
    const uint32_t sm = static_cast<uint32_t>(s_pkt[208u + tid]);
    const uint16_t out_u = static_cast<uint16_t>(((sm & 0x80u) << 8) | (exp << 7) | (sm & 0x7fu));
    if constexpr (SyncAfter) __syncthreads();
    *off += 720u + esc_padded;
    return out_u;
}

// Lossless BF16 packed kGatherRows (2 ranks): compresses 1,024-byte (512-BF16) row tiles over PCIe with BF16-EP32.
extern "C" __global__ void __launch_bounds__(512) tp_mailbox_gather_ep32(MailArgs a) {
    __shared__ uint32_t s_head[2];
    __shared__ uint32_t s_bad;
    alignas(16) __shared__ uint8_t s_pkt[2][kEp32MaxTileBytes];
    __shared__ uint16_t s_esc_off[2][17];
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;

    if (tid == 0) {
        s_head[0] = ld_relaxed_gpu(a.state + 2);
        s_head[1] = ld_relaxed_gpu(a.state) + 1u;
        s_bad = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) return;
    const uint32_t seq = s_head[1];
    const uint64_t slot = seq & 1u;
    const uint64_t flag_at = (slot * kMaxBlocks + blockIdx.x) * kFlagStride;

    const uint64_t total_tiles = a.nbytes >> 10;  // 1024 B = 512 BF16 elements per tile
    const uint64_t tiles_per_row = a.row_bytes >> 10;
    const uint64_t max_tiles_cta = (total_tiles + gdim - 1u) / gdim;
    const uint64_t cta_cap = max_tiles_cta * kEp32MaxTileBytes;
    uint8_t *peer_cta = a.peer_slots + slot * a.slot_bytes + static_cast<uint64_t>(blockIdx.x) * cta_cap;

    // 1. Pack this CTA's tiles contiguously into peer_cta (double-buffered smem), then release peer flag
    uint32_t w_off = 0u;
    uint32_t buf = 0u;
    for (uint64_t t = blockIdx.x; t < total_tiles; t += gdim, buf ^= 1u) {
        const uint16_t u = reinterpret_cast<const uint16_t *>(a.in + (t << 10))[tid];
        w_off += ep32_pack_tile<false>(u, peer_cta + w_off, s_pkt[buf], s_esc_off[buf]);
    }
    __syncthreads();
    if (tid == 0) {
        st_release_sys(a.peer_flags + flag_at, seq);
    }

    // 1b. Copy local shard into a.out while peer's PCIe writes travel (zero-div warp-per-row uint4)
    {
        const uint64_t per = a.row_bytes >> 4;
        const uint64_t nrows = a.nbytes / a.row_bytes;
        const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid) >> 5;
        const uint64_t nwarps = (static_cast<uint64_t>(gdim) * blockDim.x) >> 5;
        const uint32_t lane = tid & 31u;
        uint8_t *dst_mine = a.out + a.rank * a.rank_stride;
        for (uint64_t r = warp_id; r < nrows; r += nwarps) {
            const uint4 *sm = reinterpret_cast<const uint4 *>(a.in + r * a.row_bytes);
            uint4 *dm = reinterpret_cast<uint4 *>(dst_mine + r * a.out_pitch);
            for (uint64_t c = lane; c < per; c += 32u) dm[c] = sm[c];
        }
    }

    // 2. Wait for peer's CTA of the same index
    if (tid == 0) {
        uint32_t seen = 0u, why = 0u, waited = 0u;
        if (!wait_flag(a.my_flags + flag_at, seq, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
            s_bad = 1u;
            fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, seen, blockIdx.x, why, waited);
        }
    }
    __syncthreads();

    // 3. Unpack peer's tiles directly into peer's column half of a.out (double-buffered smem)
    if (s_bad == 0u) {
        const uint8_t *my_cta = a.my_slots + slot * a.slot_bytes + static_cast<uint64_t>(blockIdx.x) * cta_cap;
        uint8_t *dst_peer = a.out + (1u - a.rank) * a.rank_stride;
        uint32_t r_off = 0u;
        uint32_t rbuf = 0u;
        for (uint64_t t = blockIdx.x; t < total_tiles; t += gdim, rbuf ^= 1u) {
            const uint16_t pu = ep32_unpack_tile<false>(my_cta, &r_off, s_pkt[rbuf], s_esc_off[rbuf]);
            const uint64_t row = t / tiles_per_row;
            const uint64_t col_b = (t - row * tiles_per_row) << 10;
            reinterpret_cast<uint16_t *>(dst_peer + row * a.out_pitch + col_b)[tid] = pu;
        }
    }

    // 4. Publish epoch from the last completing block
    __syncthreads();
    if (tid == 0) {
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? s_bad == 0u : ld_relaxed_gpu(a.state + 2) == 0u;
        if (last && gdim > 1u) st_release_gpu(a.state + 1, 0u);
        if (last && ok) st_release_gpu(a.state, seq);
    }
}

// Fused masked MoE slot sum + 2-rank all-reduce + optional HC writeback (H update + 256-col PSS reduction). Each 512...
