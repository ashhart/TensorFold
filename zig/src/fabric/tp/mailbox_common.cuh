#pragma once

// One-shot exchange through pinned host memory the GPUs map (the TP mailbox; mailbox.zig is its host side).

#include <cuda_bf16.h>
#include <stdint.h>

// Protocol adapted from b12x's RoCEnante (Apache-2.0): a device epoch, slots by seq parity, a seq flag after the data.
namespace tftp {

constexpr int kMaxBlocks = 16;
constexpr int kFlagStride = 32;  // words: one 128-byte line per flag
// ctrl words: [0] abort (any rank, any host thread); per rank r at 16 + 8 r: failed, seq, seen, block, why, waited us
constexpr int kCtrlAbort = 0;
constexpr int kCtrlRank = 16;

// kGatherRows: each rank's nbytes are rows of row_bytes; rank r's row i lands at out + r rank_stride + i out_pitch (...
enum Mode : uint32_t { kGather = 0, kSumF32 = 1, kSumBf16 = 2, kExchange = 3, kGatherRows = 4, kPick = 5, kSumQ16 = 6 };

struct MailArgs {
    const uint8_t *in;          // this rank's shard (device)
    uint8_t *out;               // gather [2 n], exchange / sums / pick [n], gather rows: see Mode
    uint8_t *peer_slots;        // the peer's inbox data, as this GPU maps it
    uint32_t *peer_flags;       // the peer's inbox flags
    const uint8_t *my_slots;    // this rank's inbox data
    const uint32_t *my_flags;   // this rank's inbox flags
    uint32_t *state;            // device: [0] epoch, [1] tail counter, [2] poison
    uint32_t *ctrl;             // shared control words
    uint64_t nbytes;            // bytes a rank
    uint64_t slot_bytes;
    uint64_t timeout_ns;
    uint32_t rank;
    uint32_t mode;
    // kGatherRows only (older images stop at mode; the host passes these to images with tp_mailbox_rows_abi)
    uint64_t row_bytes;
    uint64_t out_pitch;
    uint64_t rank_stride;
};

// Arguments for tp_mailbox_moe_sum: fuses Flash-Next's masked MoE slot sum directly into the 2-rank FP32 mailbox sum...
struct MailMoeArgs {
    const float *y;
    const float *wts;
    const int *picks_ep;
    const __nv_bfloat16 *shared_bf16;
    float *out;
    uint8_t *peer_slots;
    uint32_t *peer_flags;
    const uint8_t *my_slots;
    const uint32_t *my_flags;
    uint32_t *state;
    uint32_t *ctrl;
    uint64_t slot_bytes;
    uint64_t timeout_ns;
    uint32_t rank;
    int rows;
    int dims;
    int slots;
    int skip;
    int has_shared;
};

// Arguments for tp_mailbox_moe_wb: fuses masked MoE slot sum + 2-rank FP32 all-reduce + HC writeback (H + PSS) into...
struct MailMoeWbArgs {
    const float *y;
    const float *wts;
    const int *picks_ep;
    const __nv_bfloat16 *shared_bf16;
    float *out;
    __nv_bfloat16 *h;
    float *pss;
    const __nv_bfloat16 *inj;
    uint8_t *peer_slots;
    uint32_t *peer_flags;
    const uint8_t *my_slots;
    const uint32_t *my_flags;
    uint32_t *state;
    uint32_t *ctrl;
    uint64_t slot_bytes;
    uint64_t timeout_ns;
    uint32_t rank;
    int rows;
    int dims;
    int streams;
    int slots;
    int skip;
    int has_shared;
    int wire_mode;  // 0: f32 (1024 B/slice), 1: q16 (528 B/slice), 2: bf16 (512 B/slice), 3: bf16_ep32 lossless packed
};

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4(const void *p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u8(const uint8_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys(uint32_t *p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu(uint32_t *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t *p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_sys(uint32_t *p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.sys.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t atom_cas_gpu(uint32_t *p, uint32_t cmp, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

__device__ __forceinline__ uint64_t globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// dst[i] <- src[i] for i in [0, n), grid-stride, 16-byte vectors when aligned; SysSrc: system-scope loads.
template <bool SysSrc>
__device__ __forceinline__ void copy_bytes(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                           uint64_t stride) {
    const uint64_t a = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | n;
    if ((a & 15u) == 0u) {
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const uint4 v = SysSrc ? ld_relaxed_sys_v4(src + (i << 4)) : reinterpret_cast<const uint4 *>(src)[i];
            reinterpret_cast<uint4 *>(dst)[i] = v;
        }
    } else {
        for (uint64_t i = index; i < n; i += stride) {
            dst[i] = static_cast<uint8_t>(SysSrc ? ld_relaxed_sys_u8(src + i) : src[i]);
        }
    }
}

// TF_TP_ROCE_FAST: copy_bytes with two grid strides' loads issued before their stores (same bytes, one round trip).
template <bool SysSrc>
__device__ __forceinline__ void copy_bytes2(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                            uint64_t stride) {
    const uint64_t a = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | n;
    if ((a & 15u) != 0u) {
        copy_bytes<SysSrc>(dst, src, n, index, stride);
        return;
    }
    const uint64_t packs = n >> 4;
    for (uint64_t i = index; i < packs; i += 2u * stride) {
        const uint64_t j = i + stride;
        uint4 v0, v1 = make_uint4(0u, 0u, 0u, 0u);
        if (SysSrc) {
            v0 = ld_relaxed_sys_v4(src + (i << 4));
            if (j < packs) v1 = ld_relaxed_sys_v4(src + (j << 4));
        } else {
            v0 = reinterpret_cast<const uint4 *>(src)[i];
            if (j < packs) v1 = reinterpret_cast<const uint4 *>(src)[j];
        }
        reinterpret_cast<uint4 *>(dst)[i] = v0;
        if (j < packs) reinterpret_cast<uint4 *>(dst)[j] = v1;
    }
}

template <bool SysSrc>
__device__ __forceinline__ void copy_any(bool fast, uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                         uint64_t stride) {
    if (fast) {
        copy_bytes2<SysSrc>(dst, src, n, index, stride);
    } else {
        copy_bytes<SysSrc>(dst, src, n, index, stride);
    }
}

__device__ __forceinline__ uint32_t add_bf16x2(uint32_t x, uint32_t y) {
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&y));
    const __nv_bfloat162 r = __floats2bfloat162_rn(a.x + b.x, a.y + b.y);
    return *reinterpret_cast<const uint32_t *>(&r);
}

__device__ __forceinline__ uint32_t add_f32(uint32_t x, uint32_t y) {
    return __float_as_uint(__uint_as_float(x) + __uint_as_float(y));
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u16(const uint8_t *p) {
    uint16_t v;
    asm volatile("ld.relaxed.sys.global.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint16_t add_bf16(uint16_t x, uint16_t y) {
    const __nv_bfloat16 r = __float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(x)) +
                                                __bfloat162float(__ushort_as_bfloat16(y)));
    return __bfloat16_as_ushort(r);
}

// out <- mine + peer's, rank 0's first; IEEE addition commutes, so both ranks get the same bits.
template <bool Bf16>
__device__ __forceinline__ void sum_bytes(uint8_t *out, const uint8_t *mine, const uint8_t *peer, uint64_t n,
                                          uint32_t rank, uint64_t index, uint64_t stride) {
    const uint64_t al = reinterpret_cast<uint64_t>(out) | reinterpret_cast<uint64_t>(mine) |
                        reinterpret_cast<uint64_t>(peer) | n;
    if ((al & 15u) == 0u) {
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const uint4 m = reinterpret_cast<const uint4 *>(mine)[i];
            const uint4 p = ld_relaxed_sys_v4(peer + (i << 4));
            const uint4 a = rank == 0 ? m : p;
            const uint4 b = rank == 0 ? p : m;
            uint4 r;
            r.x = Bf16 ? add_bf16x2(a.x, b.x) : add_f32(a.x, b.x);
            r.y = Bf16 ? add_bf16x2(a.y, b.y) : add_f32(a.y, b.y);
            r.z = Bf16 ? add_bf16x2(a.z, b.z) : add_f32(a.z, b.z);
            r.w = Bf16 ? add_bf16x2(a.w, b.w) : add_f32(a.w, b.w);
            reinterpret_cast<uint4 *>(out)[i] = r;
        }
    } else if (Bf16) {
        for (uint64_t i = index; i < (n >> 1); i += stride) {
            const uint16_t m = reinterpret_cast<const uint16_t *>(mine)[i];
            const uint16_t p = static_cast<uint16_t>(ld_relaxed_sys_u16(peer + (i << 1)));
            reinterpret_cast<uint16_t *>(out)[i] = rank == 0 ? add_bf16(m, p) : add_bf16(p, m);
        }
    } else {
        for (uint64_t i = index; i < (n >> 2); i += stride) {
            const uint32_t m = reinterpret_cast<const uint32_t *>(mine)[i];
            const uint32_t p = ld_relaxed_sys(reinterpret_cast<const uint32_t *>(peer) + i);
            reinterpret_cast<uint32_t *>(out)[i] = rank == 0 ? add_f32(m, p) : add_f32(p, m);
        }
    }
}

// Per-256-col block-scaled int16 (528 B/slice = 256 int16 + float scale + 12 B pad): slice-aligned copy for tp_mailb...
__device__ __forceinline__ void copy_q16_slices(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                                uint64_t stride) {
    const uint64_t n_slices = n / 528u;
    const uint32_t lt = static_cast<uint32_t>(index & 255u);
    const uint64_t sc_step = stride >> 8;
    for (uint64_t sc = index >> 8; sc < n_slices; sc += sc_step) {
        if (lt < 33u) {
            reinterpret_cast<uint4 *>(dst + sc * 528u)[lt] = reinterpret_cast<const uint4 *>(src + sc * 528u)[lt];
        }
    }
}

__device__ __forceinline__ void bar_grp(uint32_t grp) {
    if (grp) asm volatile("bar.sync 2, 256;" ::: "memory");
    else asm volatile("bar.sync 1, 256;" ::: "memory");
}

// Unpack both local (`mine`) and peer (`peer`) Q16 slices and add in rank order (rank 0 + rank 1) into FP32 `out`, g...
__device__ __forceinline__ void sum_q16_bytes(uint8_t *out, const uint8_t *mine, const uint8_t *peer, uint64_t n,
                                              uint32_t rank, uint64_t index, uint64_t stride) {
    alignas(16) __shared__ uint8_t s_q16[2 * 528];
    const uint64_t n_slices = n / 528u;
    const uint32_t grp = (threadIdx.x >> 8) & 1u;
    const uint32_t lt = static_cast<uint32_t>(index & 255u);
    const uint32_t lane = lt & 31u;
    const uint64_t sc_step = stride >> 8;
    float *out_f = reinterpret_cast<float *>(out);
    for (uint64_t sc = index >> 8; sc < n_slices; sc += sc_step) {
        const uint8_t *ms = mine + sc * 528u;
        const uint8_t *ps = peer + sc * 528u;
        uint8_t *sp = s_q16 + grp * 528u;
        if (lt < 33u) {
            reinterpret_cast<uint4 *>(sp)[lt] = ld_relaxed_sys_v4(ps + (lt << 4));
        }
        bar_grp(grp);
        float m_scale = 0.0f;
        if (lane == 0u) {
            m_scale = *reinterpret_cast<const float *>(ms + 512);
        }
        m_scale = __shfl_sync(0xffffffffu, m_scale, 0);
        const float p_scale = *reinterpret_cast<const float *>(sp + 512);
        const int16_t mq = reinterpret_cast<const int16_t *>(ms)[lt];
        const int16_t pq = reinterpret_cast<const int16_t *>(sp)[lt];
        const float m =
            (m_scale == 0.0f) ? 0.0f : (isfinite(m_scale) ? __fmul_rn(static_cast<float>(mq), m_scale) : m_scale);
        const float p =
            (p_scale == 0.0f) ? 0.0f : (isfinite(p_scale) ? __fmul_rn(static_cast<float>(pq), p_scale) : p_scale);
        out_f[(sc << 8) + lt] = rank == 0u ? __fadd_rn(m, p) : __fadd_rn(p, m);
        if (sc + sc_step < n_slices) bar_grp(grp);
    }
}

// n bytes of src (rows of row_bytes, contiguous) into dst rows `pitch` apart, grid-stride; 16-byte vectors when ever...
template <bool SysSrc>
__device__ __forceinline__ void copy_rows(uint8_t *dst, uint64_t pitch, const uint8_t *src, uint64_t row_bytes,
                                          uint64_t n, uint64_t index, uint64_t stride) {
    const uint64_t a = reinterpret_cast<uint64_t>(dst) | reinterpret_cast<uint64_t>(src) | pitch | row_bytes | n;
    if ((a & 15u) == 0u) {
        const uint64_t per = row_bytes >> 4;
        const uint64_t packs = n >> 4;
        for (uint64_t i = index; i < packs; i += stride) {
            const uint64_t row = i / per;
            const uint64_t col = (i - row * per) << 4;
            const uint4 v = SysSrc ? ld_relaxed_sys_v4(src + (i << 4)) : reinterpret_cast<const uint4 *>(src)[i];
            *reinterpret_cast<uint4 *>(dst + row * pitch + col) = v;
        }
    } else {
        for (uint64_t i = index; i < n; i += stride) {
            const uint64_t row = i / row_bytes;
            const uint64_t col = i - row * row_bytes;
            dst[row * pitch + col] = static_cast<uint8_t>(SysSrc ? ld_relaxed_sys_u8(src + i) : src[i]);
        }
    }
}

__device__ __forceinline__ uint2 ld_relaxed_sys_v2(const void *p) {
    uint2 v;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p) : "memory");
    return v;
}

// A pick's (f32 value, u32 id) pairs into the peer's slot, one thread a pair: phase 3 reads and writes pair i with t...
__device__ __forceinline__ void stage_pairs(uint8_t *dst, const uint8_t *src, uint64_t n, uint64_t index,
                                            uint64_t stride) {
    for (uint64_t i = index; i < (n >> 3); i += stride) {
        reinterpret_cast<uint2 *>(dst)[i] = reinterpret_cast<const uint2 *>(src)[i];
    }
}

// Pair i <- rank 1's where its value is strictly greater than rank 0's, else rank 0's (a NaN on either side: rank 0'...
__device__ __forceinline__ void pick_pairs(uint8_t *out, const uint8_t *mine, const uint8_t *peer, uint64_t n,
                                           uint32_t rank, uint64_t index, uint64_t stride) {
    for (uint64_t i = index; i < (n >> 3); i += stride) {
        const uint2 m = reinterpret_cast<const uint2 *>(mine)[i];
        const uint2 p = ld_relaxed_sys_v2(peer + (i << 3));
        const uint2 a = rank == 0 ? m : p;
        const uint2 b = rank == 0 ? p : m;
        reinterpret_cast<uint2 *>(out)[i] = __uint_as_float(b.x) > __uint_as_float(a.x) ? b : a;
    }
}

// Thread 0 of a block: spin until the peer block's flag holds seq; false on abort (why 1) or timeout (why 2).
__device__ __noinline__ bool wait_flag(const uint32_t *flag, uint32_t seq, const uint32_t *ctrl, uint64_t timeout_ns,
                                       uint32_t *seen, uint32_t *why, uint32_t *waited_us) {
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0;
    while (true) {
        const uint32_t v = ld_acquire_sys(flag);
        if (v == seq) {
            *seen = v;
            return true;
        }
        if ((++polls & 63u) == 0u) {
            const uint64_t now = globaltimer();
            const bool aborted = ld_relaxed_sys(ctrl + kCtrlAbort) != 0u;
            const bool late = now > t0 && now - t0 > timeout_ns;
            if (aborted || late) {
                *seen = ld_acquire_sys(flag);
                *why = aborted ? 1u : 2u;
                *waited_us = now > t0 ? static_cast<uint32_t>((now - t0) / 1000u) : 0u;
                return *seen == seq;
            }
        }
    }
}

// TF_TP_ROCE_FAST: wait_flag for one of several pollers of a flag; `done` (shared) ends the others once one saw it.
__device__ __noinline__ bool wait_flag_shared(const uint32_t *flag, uint32_t seq, const uint32_t *ctrl,
                                              uint64_t timeout_ns, uint32_t *seen, uint32_t *why, uint32_t *waited_us,
                                              volatile uint32_t *done) {
    const uint64_t t0 = globaltimer();
    uint32_t polls = 0;
    while (true) {
        const uint32_t v = ld_acquire_sys(flag);
        if (v == seq) {
            *done = 1u;
            *seen = v;
            return true;
        }
        if (*done != 0u) {
            *seen = seq;
            return true;
        }
        if ((++polls & 63u) == 0u) {
            const uint64_t now = globaltimer();
            const bool aborted = ld_relaxed_sys(ctrl + kCtrlAbort) != 0u;
            const bool late = now > t0 && now - t0 > timeout_ns;
            if (aborted || late) {
                *seen = ld_acquire_sys(flag);
                *why = aborted ? 1u : 2u;
                *waited_us = now > t0 ? static_cast<uint32_t>((now - t0) / 1000u) : 0u;
                if (*seen == seq) {
                    *done = 1u;
                    return true;
                }
                return *done != 0u;
            }
        }
    }
}

// One failure record a rank (the first failing wait's): its fields, then its valid word, each fenced at system scope.
__device__ __forceinline__ void fail_record(uint32_t *poison, uint32_t *rec, uint32_t seq, uint32_t seen, uint32_t who,
                                            uint32_t why, uint32_t waited) {
    if (atom_cas_gpu(poison, 0u, 1u) == 0u) {
        st_relaxed_sys(rec + 1, seq);
        st_relaxed_sys(rec + 2, seen);
        st_relaxed_sys(rec + 3, who);
        st_relaxed_sys(rec + 4, why);
        st_relaxed_sys(rec + 5, waited);
        fence_sc_sys();
        st_relaxed_sys(rec, 1u);
        fence_sc_sys();
    }
}

}  // namespace tftp

