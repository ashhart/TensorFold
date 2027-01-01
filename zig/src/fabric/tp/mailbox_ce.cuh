// Low-latency (LL), copy-engine (CE), and RoCE mailbox kernels.
#pragma once

namespace tftp {

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t *p, uint64_t v) {
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t *p) {
    uint64_t v;
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

// One LL word: wait until its high half is `seq`, false on abort or timeout (`why` 1 or 2).
__device__ __forceinline__ bool ll_word(const uint64_t *p, uint32_t seq, const uint32_t *ctrl, uint64_t timeout_ns,
                                        uint32_t *out, uint32_t *why) {
    uint64_t v = ld_relaxed_sys_u64(p);
    if (static_cast<uint32_t>(v >> 32) == seq) {
        *out = static_cast<uint32_t>(v);
        return true;
    }
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0;
    while (true) {
        v = ld_relaxed_sys_u64(p);
        if (static_cast<uint32_t>(v >> 32) == seq) {
            *out = static_cast<uint32_t>(v);
            return true;
        }
        if ((++polls & 63u) == 0u) {
            const uint64_t now = globaltimer();
            const bool aborted = ld_relaxed_sys(ctrl + kCtrlAbort) != 0u;
            if (aborted || (now > t0 && now - t0 > timeout_ns)) {
                *why = aborted ? 1u : 2u;
                return false;
            }
        }
    }
}

}  // namespace tftp

// Present in images with tp_mailbox_ll (mailbox.zig sends small two-rank calls to it); never launched.
extern "C" __global__ void tp_mailbox_ll_abi() {}

// Two ranks, small calls (LL, after NCCL's low-latency protocol): every 4-byte word of the shard travels with the la...
extern "C" __global__ void __launch_bounds__(512) tp_mailbox_ll(MailArgs a) {
    __shared__ uint32_t s_head[2];  // poison, seq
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
    const uint64_t units = a.nbytes >> 3;
    const uint64_t tag = static_cast<uint64_t>(seq) << 32;
    const uint2 *in = reinterpret_cast<const uint2 *>(a.in);
    uint64_t *peer = reinterpret_cast<uint64_t *>(a.peer_slots + slot * a.slot_bytes);
    const uint64_t *mine = reinterpret_cast<const uint64_t *>(a.my_slots + slot * a.slot_bytes);

    // 1. every unit of this thread into the peer's LL slot (and this rank's own part of a gather)
    for (uint64_t u = index; u < units; u += stride) {
        const uint2 v = in[u];
        st_relaxed_sys_u64(peer + 2 * u, tag | v.x);
        st_relaxed_sys_u64(peer + 2 * u + 1, tag | v.y);
        if (a.mode == kGather) {
            reinterpret_cast<uint2 *>(a.out + static_cast<uint64_t>(a.rank) * a.nbytes)[u] = v;
        } else if (a.mode == kGatherRows) {
            const uint64_t b = u << 3, row = b / a.row_bytes;
            *reinterpret_cast<uint2 *>(a.out + a.rank * a.rank_stride + row * a.out_pitch + (b - row * a.row_bytes)) = v;
        }
    }

    // 2. the same units from the peer, each word checked by its seq
    uint32_t why = 0u;
    for (uint64_t u = index; u < units; u += stride) {
        uint2 p;
        if (!ll_word(mine + 2 * u, seq, a.ctrl, a.timeout_ns, &p.x, &why) ||
            !ll_word(mine + 2 * u + 1, seq, a.ctrl, a.timeout_ns, &p.y, &why)) {
            s_bad = 1u;
            fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, 0u, blockIdx.x, why, 0u);
            break;
        }
        const uint2 m = in[u];
        const uint2 lo = a.rank == 0 ? m : p;  // rank 0's
        const uint2 hi = a.rank == 0 ? p : m;  // rank 1's
        uint2 r;
        switch (a.mode) {
            case kGather:
                reinterpret_cast<uint2 *>(a.out + static_cast<uint64_t>(1u - a.rank) * a.nbytes)[u] = p;
                continue;
            case kGatherRows: {
                const uint64_t b = u << 3, row = b / a.row_bytes;
                *reinterpret_cast<uint2 *>(a.out + (1u - a.rank) * a.rank_stride + row * a.out_pitch + (b - row * a.row_bytes)) = p;
                continue;
            }
            case kExchange:
                r = p;
                break;
            case kSumF32:
                r = make_uint2(add_f32(lo.x, hi.x), add_f32(lo.y, hi.y));
                break;
            case kPick:
                r = __uint_as_float(hi.x) > __uint_as_float(lo.x) ? hi : lo;
                break;
            default:
                r = make_uint2(add_bf16x2(lo.x, hi.x), add_bf16x2(lo.y, hi.y));
                break;
        }
        reinterpret_cast<uint2 *>(a.out)[u] = r;
    }

    // 3. the epoch, as tp_mailbox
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

// ---- Copy-engine exchange (two ranks, large calls: prompt chunks). The SMs' system-scope stores and loads of the f...
namespace tftp {

constexpr int kCeAck = kFlagStride;  // words: the ack line after the data line
constexpr int kCeLast = 3;           // state word: seq of this rank's last completed CE call (sub-slot 0)
constexpr int kCeLast1 = 4;          // state word: seq of this rank's last completed CE call (sub-slot 1)

}  // namespace tftp

// Present in images with the tp_ce_* kernels (mailbox.zig sends large two-rank calls through them); never launched.
extern "C" __global__ void tp_mailbox_ce_abi() {}

// Pack FP32 [n_slices * 256] into per-256-col block-scaled int16 (528 B/slice = 256 int16 + float scale + 12 B pad)...
extern "C" __global__ void __launch_bounds__(512) tp_ce_pack_q16(const float *in, uint8_t *out, uint64_t n_slices) {
    __shared__ float s_red[2][8];
    const uint32_t grp = threadIdx.x >> 8;
    const uint32_t lt = threadIdx.x & 255u;
    const uint32_t warp = lt >> 5;
    const uint32_t lane = lt & 31u;
    for (uint64_t base = static_cast<uint64_t>(blockIdx.x) * 2u; base < n_slices;
         base += static_cast<uint64_t>(gridDim.x) * 2u) {
        const uint64_t sc = base + grp;
        const bool active = sc < n_slices;
        const float acc = active ? in[(sc << 8) + lt] : 0.0f;
        float amax = active ? fabsf(acc) : 0.0f;
        const int bad_lane = active && !isfinite(acc);
        if (__any_sync(0xffffffffu, bad_lane)) amax = __uint_as_float(0x7f800000u);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, amax, o);
            amax = (other > amax || other != other) ? other : amax;
        }
        if (lane == 0u) s_red[grp][warp] = amax;
        __syncthreads();
        if (lt == 0u) {
            float bm = 0.0f;
            for (int w = 0; w < 8; ++w) {
                const float v = s_red[grp][w];
                bm = (v > bm || v != v) ? v : bm;
            }
            s_red[grp][0] = bm;
        }
        __syncthreads();
        if (active) {
            const float bm = s_red[grp][0];
            // bm >= 1e-33 guarantees scale > FLT_MIN (strictly normal) and inv < FLT_MAX (strictly finite).
            const bool ok_scale = (bm >= 1.0e-33f) && isfinite(bm);
            const float scale = ok_scale ? __fmul_rn(bm, 1.0f / 32767.0f)
                                         : (isfinite(bm) ? 0.0f : __uint_as_float(0x7fc00000u));
            const float inv = ok_scale ? __fdiv_rn(32767.0f, bm) : 0.0f;
            int qi = ok_scale ? __float2int_rn(__fmul_rn(acc, inv)) : 0;
            qi = qi > 32767 ? 32767 : (qi < -32767 ? -32767 : qi);
            int16_t *dst_q = reinterpret_cast<int16_t *>(out + sc * 528u);
            dst_q[lt] = static_cast<int16_t>(qi);
            if (lt == 0u) {
                uint32_t *hdr = reinterpret_cast<uint32_t *>(dst_q + 256);
                hdr[0] = __float_as_uint(scale);
                hdr[1] = 0u;
                hdr[2] = 0u;
                hdr[3] = 0u;
            }
        }
        __syncthreads();
    }
}

// 1. wait until the peer has acked previous CE calls on both sub-slots: the whole CE slot is free for the memcpy.
extern "C" __global__ void tp_ce_begin(MailArgs a) {
    if (threadIdx.x != 0 || ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint32_t last0 = ld_relaxed_gpu(a.state + kCeLast);
    uint32_t seen = 0u, why = 0u, waited = 0u;
    if (!wait_flag(a.my_flags + kCeAck, last0, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
        fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, ld_relaxed_gpu(a.state) + 1u, seen, 0u, why, waited);
        return;
    }
    const uint32_t last1 = ld_relaxed_gpu(a.state + kCeLast1);
    if (last1 != 0u && !wait_flag(a.my_flags + 2 * kFlagStride + kCeAck, last1, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
        fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, ld_relaxed_gpu(a.state) + 1u, seen, 1u, why, waited);
    }
}

// 1-pp. 2-slot ping-pong begin: wait only for sub-slot `sub = a.slot_bytes & 1` (my_flags already offset by sub).
extern "C" __global__ void tp_ce_begin_pp(MailArgs a) {
    if (threadIdx.x != 0 || ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint32_t sub = static_cast<uint32_t>(a.slot_bytes & 1u);
    const uint32_t last = ld_relaxed_gpu(a.state + kCeLast + sub);
    uint32_t seen = 0u, why = 0u, waited = 0u;
    if (!wait_flag(a.my_flags + kCeAck, last, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
        fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, ld_relaxed_gpu(a.state) + 1u, seen, sub, why, waited);
    }
}

// 2. (the memcpy), then: the shard is in the peer's slot (stream order), say so, and wait for the peer's
extern "C" __global__ void tp_ce_flag(MailArgs a) {
    if (threadIdx.x != 0 || ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(a.state) + 1u;
    fence_sc_sys();
    st_release_sys(a.peer_flags, seq);
    uint32_t seen = 0u, why = 0u, waited = 0u;
    if (!wait_flag(a.my_flags, seq, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
        fail_record(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, seen, 0u, why, waited);
    }
}

// 3. the copy-out or the sum from this rank's own CE slot (local memory in card inboxes), as tp_mailbox's step 3
extern "C" __global__ void __launch_bounds__(512) tp_ce_consume(MailArgs a) {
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
            copy_rows<false>(a.out + a.rank * a.rank_stride, a.out_pitch, a.in, a.row_bytes, a.nbytes, index, stride);
            copy_rows<true>(a.out + (1u - a.rank) * a.rank_stride, a.out_pitch, inbox, a.row_bytes, a.nbytes, index, stride);
            break;
        case kPick:
            pick_pairs(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
        case kSumQ16:
            sum_q16_bytes(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
        default:
            sum_bytes<true>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
            break;
    }
}

// 4. the whole CE slot is free again (ack both sub-slots), and the call is over: the epoch moves.
extern "C" __global__ void tp_ce_end(MailArgs a) {
    if (threadIdx.x != 0 || ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint32_t seq = ld_relaxed_gpu(a.state) + 1u;
    st_release_sys(a.peer_flags + kCeAck, seq);
    st_release_sys(a.peer_flags + 2 * kFlagStride + kCeAck, seq);
    st_release_gpu(a.state + kCeLast, seq);
    st_release_gpu(a.state + kCeLast1, seq);
    st_release_gpu(a.state, seq);
}

// 4-pp. 2-slot ping-pong end: ack only sub-slot `sub = a.slot_bytes & 1` (peer_flags already offset by sub).
extern "C" __global__ void tp_ce_end_pp(MailArgs a) {
    if (threadIdx.x != 0 || ld_relaxed_gpu(a.state + 2) != 0u) return;
    const uint32_t sub = static_cast<uint32_t>(a.slot_bytes & 1u);
    const uint32_t seq = ld_relaxed_gpu(a.state) + 1u;
    st_release_sys(a.peer_flags + kCeAck, seq);
    st_release_gpu(a.state + kCeLast + sub, seq);
    st_release_gpu(a.state, seq);
}

// The RoCE variant (roce.zig): blocks stage into the send slot, the last rings the doorbell, a host proxy RDMA-writes.
namespace tftp {

constexpr int kRoceHcas = 2;
// ctrl words shared with roce.zig's proxy: [0] doorbell seq, [4 + slot] padded bytes, [8] completed, [16..21] failure
constexpr int kRoceSeq = 0;
constexpr int kRoceSlotBytes = 4;
constexpr int kRoceCompleted = 8;
constexpr int kRoceFailed = 16;
constexpr int kRoceAbort = 12;  // wait_flag reads ctrl[kCtrlAbort]: the RoCE abort word is passed as that ctrl

struct RoceArgs {
    const uint8_t *in;
    uint8_t *out;
    uint8_t *send_slots;        // this rank's send slots (pinned host, read by the NIC)
    const uint8_t *recv_slots;  // this rank's receive slots (written by the peer's NIC)
    const uint32_t *flags;      // this rank's flags [2][kRoceHcas], written by the peer's NIC
    uint32_t *ctrl;
    uint32_t *state;            // device: [0] epoch, [1] tail counter, [2] poison, [3] stage counter
    uint64_t nbytes;
    uint64_t slot_bytes;
    uint64_t timeout_ns;
    uint32_t rank;
    uint32_t mode;
    uint32_t n_hca;
    uint32_t opts;  // TF_TP_ROCE_FAST: bit 0 fast, bits 8-15 pollers a flag, bits 16-31 start stagger ns; 0: classic
    // gather only (nullptr: every shard is nbytes): lens[r] = rank r's bytes, padded to 16 on the wire
    const int32_t *lens;
    uint64_t chunk;  // chunked gathers: this op's offset into each shard (at most a slot of each from there; else 0)
};

// Rank r's bytes this op: ``nbytes``, or lens[r] capped at nbytes.
__device__ __forceinline__ uint64_t roce_shard(const RoceArgs &a, uint32_t r) {
    if (a.lens == nullptr) {
        return a.nbytes;
    }
    const int32_t v = __ldg(a.lens + r);
    const uint64_t n = v > 0 ? static_cast<uint64_t>(v) : 0u;
    return n < a.nbytes ? n : a.nbytes;
}

// The bytes a copy of an n-byte shard moves: n rounded up to 16 when that stays inside a 16-aligned stride, else n.
__device__ __forceinline__ uint64_t roce_span(const RoceArgs &a, uint64_t n) {
    if (a.lens == nullptr || (a.nbytes & 15u) != 0u) {
        return n;
    }
    return (n + 15u) & ~uint64_t(15u);
}

// A shard's bytes past `off`, at most a slot (chunked gathers; off 0 and a shard within the slot: the shard).
__device__ __forceinline__ uint64_t roce_part(const RoceArgs &a, uint64_t shard, uint64_t off) {
    const uint64_t rest = shard > off ? shard - off : 0u;
    return rest < a.slot_bytes ? rest : a.slot_bytes;
}

}  // namespace tftp

// Present in images whose RoceArgs carry ``chunk`` (roce.zig refuses TF_TP_ROCE_CHUNKED_KB without it); never launched.
extern "C" __global__ void tp_roce_chunk_abi() {}
// Present in images that chunk a gather with no lens too (``nbytes`` past the slot): --encrypt-link refuses others.
extern "C" __global__ void tp_roce_fixed_chunk_abi() {}

extern "C" __global__ void __launch_bounds__(512) tp_roce(RoceArgs a) {
    __shared__ uint32_t s_head[2];  // poison, seq
    __shared__ uint32_t s_bad;
    __shared__ uint32_t s_done[kRoceHcas];  // fast: some poller of HCA h saw its flag
    const bool fast = (a.opts & 1u) != 0u;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;

    if (tid == 0) {
        s_head[0] = ld_relaxed_gpu(a.state + 2);
        s_head[1] = ld_relaxed_gpu(a.state) + 1u;
        s_bad = 0u;
    }
    if (tid < static_cast<uint32_t>(kRoceHcas)) {
        s_done[tid] = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) {
        return;
    }
    const uint32_t seq = s_head[1];
    const uint64_t slot = seq & 1u;
    const bool var = a.mode == kGather && a.lens != nullptr;
    // a gather with no lens past the slot: every shard is nbytes, moved a slot at a time from ``chunk``
    const bool big = a.mode == kGather && a.lens == nullptr && a.nbytes > a.slot_bytes;
    const uint64_t off = var || big ? a.chunk : 0u;
    const uint64_t mine = var || big ? roce_part(a, roce_shard(a, a.rank), off) : a.nbytes;
    const uint64_t theirs = var || big ? roce_part(a, roce_shard(a, 1u - a.rank), off) : a.nbytes;
    const uint64_t padded = var ? (mine < 16u ? 16u : (mine + 15u) & ~uint64_t(15u)) : (mine + 15u) & ~uint64_t(15u);
    if (off != 0u && mine == 0u && theirs == 0u) {
        return;  // nothing past this offset on either rank: no op, the epoch stays (both ranks skip alike)
    }
    if (padded > a.slot_bytes) {  // never staged past a slot: a refused wait (why 3), the transport poisoned
        if (tid == 0 && blockIdx.x == 0) {
            fail_record(a.state + 2, a.ctrl + kRoceFailed, seq, 0u, 0u, 3u, 0u);
        }
        return;
    }

    // 1. stage this block's share into the send slot; the last block to finish rings the doorbell
    copy_any<false>(fast, a.send_slots + slot * a.slot_bytes, a.in + off, var ? roce_span(a, mine) : mine, index,
                    stride);
    __syncthreads();
    if (tid == 0 && fast) {
        // lean doorbell: release RMW per block arrival, the last acquires, then a release store (no SC system fences)
        const bool last = gdim == 1u || atom_add_acq_rel_sys(a.state + 3, 1u) == gdim - 1u;
        if (last) {
            if (gdim > 1u) {
                st_release_gpu(a.state + 3, 0u);
            }
            st_relaxed_sys(a.ctrl + kRoceSlotBytes + slot, static_cast<uint32_t>(padded));
            st_release_sys(a.ctrl + kRoceSeq, seq);
        }
    } else if (tid == 0) {
        fence_sc_sys();
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 3, 1u) == gdim - 1u;
        if (last) {
            if (gdim > 1u) {
                st_release_gpu(a.state + 3, 0u);
                fence_sc_sys();  // every block's staging (seen through the counter) before the doorbell
            }
            st_relaxed_sys(a.ctrl + kRoceSlotBytes + slot, static_cast<uint32_t>(padded));
            st_release_sys(a.ctrl + kRoceSeq, seq);
        }
    }
    if (a.mode == kGather) {
        copy_any<false>(fast, a.out + static_cast<uint64_t>(a.rank) * a.nbytes + off, a.in + off,
                        var ? roce_span(a, mine) : mine, index, stride);
    }

    // 2. every HCA's flag for this slot; fast: poller k of HCA h is thread 32 k + h, started k x stagger ns late
    const uint32_t pollers = (a.opts >> 8) & 0xffu;
    const uint32_t stagger_ns = a.opts >> 16;
    if (fast) {
        const uint32_t lane = tid & 31u;
        const uint32_t k = tid >> 5;
        if (lane < a.n_hca && k < (pollers == 0u ? 1u : pollers)) {
            if (k > 0u && stagger_ns != 0u) {
                __nanosleep(k * stagger_ns);
            }
            uint32_t seen = 0u, why = 0u, waited = 0u;
            if (!wait_flag_shared(a.flags + (slot * kRoceHcas + lane) * kFlagStride, seq, a.ctrl + kRoceAbort,
                                  a.timeout_ns, &seen, &why, &waited, &s_done[lane])) {
                s_bad = 1u;
                fail_record(a.state + 2, a.ctrl + kRoceFailed, seq, seen, lane, why, waited);
            }
        }
    } else if (tid == 0) {
        for (uint32_t h = 0; h < a.n_hca; h++) {
            uint32_t seen = 0u, why = 0u, waited = 0u;
            if (!wait_flag(a.flags + (slot * kRoceHcas + h) * kFlagStride, seq, a.ctrl + kRoceAbort, a.timeout_ns, &seen,
                           &why, &waited)) {
                s_bad = 1u;
                fail_record(a.state + 2, a.ctrl + kRoceFailed, seq, seen, h, why, waited);
                break;
            }
        }
    }
    __syncthreads();

    // 3. copy out of the receive slot the peer's NIC wrote
    if (s_bad == 0u) {
        const uint8_t *inbox = a.recv_slots + slot * a.slot_bytes;
        switch (a.mode) {
            case kGather:
                copy_any<true>(fast, a.out + static_cast<uint64_t>(1u - a.rank) * a.nbytes + off, inbox,
                               var ? roce_span(a, theirs) : theirs, index, stride);
                break;
            case kExchange:
                copy_any<true>(fast, a.out, inbox, a.nbytes, index, stride);
                break;
            case kSumF32:
                sum_bytes<false>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
            default:
                sum_bytes<true>(a.out, a.in, inbox, a.nbytes, a.rank, index, stride);
                break;
        }
    }

    // 4. the epoch, as tp_mailbox; the host also sees the last completed seq
    __syncthreads();
    if (tid == 0) {
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? s_bad == 0u : ld_relaxed_gpu(a.state + 2) == 0u;
        if (last && gdim > 1u) {
            st_release_gpu(a.state + 1, 0u);
        }
        if (last && ok) {
            st_release_gpu(a.state, seq);
            st_relaxed_sys(a.ctrl + kRoceCompleted, seq);
        }
    }
}

// The versioned multirank gather protocol leaves the two-rank kernel unchanged. Three ranks or more on one host; tp_...
