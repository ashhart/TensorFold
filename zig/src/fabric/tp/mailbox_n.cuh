// tp_mailbox for three ranks or more on one host (included by mailbox.cu after its helpers; mailbox.zig launches it)...

namespace tftp {

constexpr uint32_t kMaxWorld = 8;

struct MailArgsN {
    const uint8_t *in;                    // this rank's shard (device)
    uint8_t *out;                         // gather [world n], sums [n]
    uint32_t *state;                      // device: [0] epoch, [1] tail counter, [2] poison
    uint32_t *ctrl;                       // shared control words
    uint8_t *out_slots[kMaxWorld];        // this rank's slot (parity 0) in rank r's inbox; null at this rank
    uint32_t *out_flags[kMaxWorld];       // this rank's flag lines (parity 0, block 0) there
    const uint8_t *in_slots[kMaxWorld];   // rank r's slot (parity 0) in this rank's inbox
    const uint32_t *in_flags[kMaxWorld];  // rank r's flag lines there
    uint64_t nbytes;                      // bytes a rank
    uint64_t slot_bytes;
    uint64_t timeout_ns;
    uint32_t rank;
    uint32_t mode;
    uint32_t world;
    uint32_t pad;
    uint64_t row_bytes;                   // kGatherRows (mailbox.cu's Mode): rows of this many bytes,
    uint64_t out_pitch;                   // landing this far apart in out,
    uint64_t rank_stride;                 // rank r's at out + r rank_stride
};

// Pair i <- the ranks' best in rank order: a later rank's only where its value is strictly greater (ties and a NaN k...
__device__ __forceinline__ void pick_n(const MailArgsN &a, uint64_t slot, uint64_t index, uint64_t stride) {
    for (uint64_t i = index; i < (a.nbytes >> 3); i += stride) {
        uint2 best = a.rank == 0 ? reinterpret_cast<const uint2 *>(a.in)[i]
                                 : ld_relaxed_sys_v2(a.in_slots[0] + slot * a.slot_bytes + (i << 3));
        for (uint32_t r = 1; r < a.world; ++r) {
            const uint2 v = r == a.rank ? reinterpret_cast<const uint2 *>(a.in)[i]
                                        : ld_relaxed_sys_v2(a.in_slots[r] + slot * a.slot_bytes + (i << 3));
            if (__uint_as_float(v.x) > __uint_as_float(best.x)) best = v;
        }
        reinterpret_cast<uint2 *>(a.out)[i] = best;
    }
}

// fail_record, plus the rank whose flag the failed wait was for (word 6).
__device__ __forceinline__ void fail_record_from(uint32_t *poison, uint32_t *rec, uint32_t seq, uint32_t seen,
                                                 uint32_t who, uint32_t why, uint32_t waited, uint32_t from) {
    if (atom_cas_gpu(poison, 0u, 1u) == 0u) {
        st_relaxed_sys(rec + 1, seq);
        st_relaxed_sys(rec + 2, seen);
        st_relaxed_sys(rec + 3, who);
        st_relaxed_sys(rec + 4, why);
        st_relaxed_sys(rec + 5, waited);
        st_relaxed_sys(rec + 6, from);
        fence_sc_sys();
        st_relaxed_sys(rec, 1u);
        fence_sc_sys();
    }
}

// Element i of the shard (Size 4: f32 bits, Size 2: bf16 bits) into dst, one thread an element: the sums below read...
template <int Size>
__device__ __forceinline__ void stage_elems(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                            uint64_t stride) {
    for (uint64_t i = index; i < n / Size; i += stride) {
        if constexpr (Size == 4) {
            reinterpret_cast<uint32_t *>(dst)[i] = reinterpret_cast<const uint32_t *>(src)[i];
        } else {
            reinterpret_cast<uint16_t *>(dst)[i] = reinterpret_cast<const uint16_t *>(src)[i];
        }
    }
}

__device__ __forceinline__ float bf16_lo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t x) { return __uint_as_float(x & 0xffff0000u); }

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t *>(&r);
}

// The 16-byte pack i of rank r's shard: this rank's from the input, the others' from the inbox (system scope).
__device__ __forceinline__ uint4 pack_of(const MailArgsN &a, uint32_t r, uint64_t slot, uint64_t i) {
    if (r == a.rank) return reinterpret_cast<const uint4 *>(a.in)[i];
    return ld_relaxed_sys_v4(a.in_slots[r] + slot * a.slot_bytes + (i << 4));
}

// out <- shard 0 + shard 1 + ... in rank order, fp32, one rounding for bf16; `vec`: in, out and n 16-byte aligned.
template <bool Bf16>
__device__ __forceinline__ void sum_n(const MailArgsN &a, uint64_t slot, bool vec, uint64_t index, uint64_t stride) {
    const uint32_t world = a.world;
    if (vec) {
        const uint64_t packs = a.nbytes >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            uint4 v[kMaxWorld];
#pragma unroll
            for (uint32_t r = 0; r < kMaxWorld; ++r) {
                if (r < world) v[r] = pack_of(a, r, slot, i);
            }
            const uint32_t *w0 = reinterpret_cast<const uint32_t *>(&v[0]);
            float acc[Bf16 ? 8 : 4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (Bf16) {
                    acc[2 * k] = bf16_lo(w0[k]);
                    acc[2 * k + 1] = bf16_hi(w0[k]);
                } else {
                    acc[k] = __uint_as_float(w0[k]);
                }
            }
#pragma unroll
            for (uint32_t r = 1; r < kMaxWorld; ++r) {
                if (r < world) {
                    const uint32_t *wr = reinterpret_cast<const uint32_t *>(&v[r]);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        if constexpr (Bf16) {
                            acc[2 * k] = __fadd_rn(acc[2 * k], bf16_lo(wr[k]));
                            acc[2 * k + 1] = __fadd_rn(acc[2 * k + 1], bf16_hi(wr[k]));
                        } else {
                            acc[k] = __fadd_rn(acc[k], __uint_as_float(wr[k]));
                        }
                    }
                }
            }
            uint4 o;
            uint32_t *wo = reinterpret_cast<uint32_t *>(&o);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (Bf16) {
                    wo[k] = pack_bf16x2(acc[2 * k], acc[2 * k + 1]);
                } else {
                    wo[k] = __float_as_uint(acc[k]);
                }
            }
            reinterpret_cast<uint4 *>(a.out)[i] = o;
        }
        return;
    }
    const uint64_t count = a.nbytes / (Bf16 ? 2u : 4u);
    for (uint64_t i = index; i < count; i += stride) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < kMaxWorld; ++r) {
            if (r < world) {
                float x;
                if constexpr (Bf16) {
                    const uint32_t bits = r == a.rank ? reinterpret_cast<const uint16_t *>(a.in)[i]
                                                      : ld_relaxed_sys_u16(a.in_slots[r] + slot * a.slot_bytes + (i << 1));
                    x = __uint_as_float(bits << 16);
                } else {
                    const uint32_t bits =
                        r == a.rank ? reinterpret_cast<const uint32_t *>(a.in)[i]
                                    : ld_relaxed_sys(reinterpret_cast<const uint32_t *>(a.in_slots[r] + slot * a.slot_bytes) + i);
                    x = __uint_as_float(bits);
                }
                acc = r == 0 ? x : __fadd_rn(acc, x);  // rank 0's value itself: 0 + -0 would lose its sign
            }
        }
        if constexpr (Bf16) {
            reinterpret_cast<uint16_t *>(a.out)[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
        } else {
            reinterpret_cast<uint32_t *>(a.out)[i] = __float_as_uint(acc);
        }
    }
}

}  // namespace tftp

extern "C" __global__ void __launch_bounds__(512) tp_mailbox_n(MailArgsN a) {
    __shared__ uint32_t s_head[2];  // poison, seq
    __shared__ uint32_t s_bad;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint64_t index = static_cast<uint64_t>(blockIdx.x) * blockDim.x + tid;
    const uint64_t stride = static_cast<uint64_t>(gdim) * blockDim.x;

    // a poisoned transport does nothing (the host raises on its next check); poison and epoch in one round trip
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
    const bool sum = a.mode == kSumF32 || a.mode == kSumBf16;
    const bool vec = ((reinterpret_cast<uint64_t>(a.in) | reinterpret_cast<uint64_t>(a.out) | a.nbytes) & 15u) == 0u;

    // 1. this block's share of the shard into this rank's slot of every peer's inbox (a sum's in the grain it adds)
    for (uint32_t r = 0; r < a.world; ++r) {
        if (r == a.rank) continue;
        uint8_t *dst = a.out_slots[r] + slot * a.slot_bytes;
        if (a.mode == kPick) {
            stage_pairs(dst, a.in, a.nbytes, index, stride);
        } else if (!sum || vec) {
            copy_bytes<false>(dst, a.in, a.nbytes, index, stride);
        } else if (a.mode == kSumF32) {
            stage_elems<4>(dst, a.in, a.nbytes, index, stride);
        } else {
            stage_elems<2>(dst, a.in, a.nbytes, index, stride);
        }
    }
    __syncthreads();
    // then this block's flag in each, one lane a peer (system-scope release after a system fence)
    if (tid < a.world && tid != a.rank) {
        fence_sc_sys();
        st_release_sys(a.out_flags[tid] + flag_at, seq);
    }
    // the local shard while the peers' writes travel
    if (a.mode == kGather) {
        copy_bytes<false>(a.out + static_cast<uint64_t>(a.rank) * a.nbytes, a.in, a.nbytes, index, stride);
    } else if (a.mode == kGatherRows) {
        copy_rows<false>(a.out + a.rank * a.rank_stride, a.out_pitch, a.in, a.row_bytes, a.nbytes, index, stride);
    }

    // 2. every peer's block of the same index, one lane a peer (each wrote exactly the bytes this block reads)
    if (tid < a.world && tid != a.rank) {
        uint32_t seen = 0u, why = 0u, waited = 0u;
        if (!wait_flag(a.in_flags[tid] + flag_at, seq, a.ctrl, a.timeout_ns, &seen, &why, &waited)) {
            s_bad = 1u;
            fail_record_from(a.state + 2, a.ctrl + kCtrlRank + 8u * a.rank, seq, seen, blockIdx.x, why, waited, tid);
        }
    }
    __syncthreads();

    // 3. copy out or add, gated by this block's own waits
    if (s_bad == 0u) {
        switch (a.mode) {
            case kGather:
                for (uint32_t r = 0; r < a.world; ++r) {
                    if (r == a.rank) continue;
                    copy_bytes<true>(a.out + static_cast<uint64_t>(r) * a.nbytes, a.in_slots[r] + slot * a.slot_bytes,
                                     a.nbytes, index, stride);
                }
                break;
            case kSumF32:
                sum_n<false>(a, slot, vec, index, stride);
                break;
            case kSumBf16:
                sum_n<true>(a, slot, vec, index, stride);
                break;
            case kGatherRows:
                for (uint32_t r = 0; r < a.world; ++r) {
                    if (r == a.rank) continue;
                    copy_rows<true>(a.out + r * a.rank_stride, a.out_pitch, a.in_slots[r] + slot * a.slot_bytes,
                                    a.row_bytes, a.nbytes, index, stride);
                }
                break;
            case kPick:
                pick_n(a, slot, index, stride);
                break;
            default:  // a pair exchange is the two-rank kernel's alone (mailbox.zig refuses it here)
                break;
        }
    }

    // 4. the last block publishes the epoch, unless a wait of this launch failed (later launches stay no-ops)
    __syncthreads();
    if (tid == 0) {
        // the counter is back at 0 for the next launch (stream order), whatever its grid
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? s_bad == 0u : ld_relaxed_gpu(a.state + 2) == 0u;
        if (last && gdim > 1u) {
            atomicExch(a.state + 1, 0u);  // single-stream launch order: visible to next grid atomics
            __threadfence();
        }
        if (last && ok) {
            st_release_gpu(a.state, seq);
        }
    }
}
