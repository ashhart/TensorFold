// Direct CUDA IPC P2P all-gather and rank-order FP32 all-reduce (2 or 4 ranks, sm_70+, graph-capturable).

#include <stdint.h>

namespace tf_p2p {

constexpr uint32_t kMaxWorld = 4;
constexpr uint32_t kMaxBlocks = 8;
constexpr uint32_t kFlagStride = 128;  // bytes: one cache line per (parity, peer, block) flag

// ctrl (device-mapped host memory): [0] abort, [1] failed, [2] seq, [3] seen, [4] peer, [5] why.
constexpr uint32_t kCtrlAbort = 0;

struct Args {
    const uint4* in;
    uint4* out;
    uint8_t* inbox[kMaxWorld];  // inbox[r]: rank r's device inbox (own for r == rank, IPC-opened for peers)
    uint32_t* state;            // device: [0] epoch, [1] tail counter, [2] poison
    uint32_t* ctrl;             // mapped host: abort + first failure diagnostics
    uint64_t slot_bytes;        // bytes per (parity, peer) data slot (multiple of 256)
    uint64_t flags_off;         // byte offset from inbox base to flags region
    uint64_t timeout_ns;        // flag wait timeout in nanoseconds
    uint32_t packs;             // 16-byte uint4 count per rank
    uint32_t rank;              // 0 .. world - 1
    uint32_t world;             // 2 or 4
    uint32_t pad;
};

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ uint4 ld_relaxed_sys4(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void st_relaxed_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu(uint32_t* p, uint32_t v) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t atom_cas_gpu(uint32_t* p, uint32_t cmp, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(old)
                 : "l"(p), "r"(cmp), "r"(v)
                 : "memory");
    return old;
}

__device__ __forceinline__ void fence_sc_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

__device__ __forceinline__ uint64_t globaltimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __noinline__ bool wait_flag(const uint32_t* flag, uint32_t seq, const uint32_t* ctrl, uint64_t timeout_ns,
                                       uint32_t* seen, uint32_t* why) {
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
                return *seen == seq;
            }
        }
    }
}

__device__ __forceinline__ void record_fail(uint32_t* poison, uint32_t* ctrl, uint32_t seq, uint32_t seen,
                                            uint32_t peer, uint32_t why) {
    if (atom_cas_gpu(poison, 0u, 1u) == 0u) {
        st_relaxed_sys(ctrl + 2, seq);
        st_relaxed_sys(ctrl + 3, seen);
        st_relaxed_sys(ctrl + 4, peer);
        st_relaxed_sys(ctrl + 5, why);
        fence_sc_sys();
        st_relaxed_sys(ctrl + 1, 1u);
        fence_sc_sys();
    }
}

// MODE: 0 = all-gather (out[r * packs + i]), 1 = deterministic rank-order FP32 all-reduce (safe when in == out).
template <int MODE>
__device__ __forceinline__ void run_body(Args a) {
    __shared__ uint32_t s_head[2];
    __shared__ uint32_t s_bad;
    const uint32_t tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    const uint32_t at = blockIdx.x * blockDim.x + tid;
    const uint32_t stride = gdim * blockDim.x;

    if (tid == 0u) {
        s_head[0] = ld_relaxed_gpu(a.state + 2);
        uint32_t next = ld_relaxed_gpu(a.state) + 1u;
        if (next == 0u) next = 2u;  // preserve parity alternation and never reuse initial 0
        s_head[1] = next;
        s_bad = 0u;
    }
    __syncthreads();
    if (s_head[0] != 0u) return;

    const uint32_t seq = s_head[1];
    const uint32_t slot = seq & 1u;
    const uint32_t peers = a.world - 1u;

    uint4* peer_dst[kMaxWorld];
#pragma unroll
    for (uint32_t r = 0u; r < kMaxWorld; ++r) {
        if (r < a.world && r != a.rank) {
            const uint32_t p_in_r = (a.rank < r) ? a.rank : (a.rank - 1u);
            peer_dst[r] = reinterpret_cast<uint4*>(a.inbox[r] + (slot * peers + p_in_r) * a.slot_bytes);
        } else {
            peer_dst[r] = nullptr;
        }
    }

    // 1. Read local input once and push simultaneously to every peer's inbox over P2P NVLink.
    uint4* own_out = (MODE == 0) ? (a.out + static_cast<size_t>(a.rank) * a.packs) : nullptr;
    const bool copy_own = (MODE == 0) && (own_out != a.in);
    for (uint32_t i = at; i < a.packs; i += stride) {
        const uint4 v = a.in[i];
#pragma unroll
        for (uint32_t r = 0u; r < kMaxWorld; ++r) {
            if (r < a.world && r != a.rank) peer_dst[r][i] = v;
        }
        if (copy_own) own_out[i] = v;
    }
    __syncthreads();

    // 2. Release this block's per-peer flag (one lane per peer).
    if (tid < a.world && tid != a.rank) {
        const uint32_t p_in_r = (a.rank < tid) ? a.rank : (a.rank - 1u);
        uint32_t* fl = reinterpret_cast<uint32_t*>(
            a.inbox[tid] + a.flags_off + ((slot * peers + p_in_r) * kMaxBlocks + blockIdx.x) * kFlagStride);
        fence_sc_sys();
        st_release_sys(fl, seq);
    }

    // 3. Wait for every peer's matching block flag in this rank's inbox (one lane per peer).
    if (tid < a.world && tid != a.rank) {
        const uint32_t p_from_r = (tid < a.rank) ? tid : (tid - 1u);
        const uint32_t* my_fl = reinterpret_cast<const uint32_t*>(
            a.inbox[a.rank] + a.flags_off + ((slot * peers + p_from_r) * kMaxBlocks + blockIdx.x) * kFlagStride);
        uint32_t seen = 0u, why = 0u;
        if (!wait_flag(my_fl, seq, a.ctrl, a.timeout_ns, &seen, &why)) {
            s_bad = 1u;
            record_fail(a.state + 2, a.ctrl, seq, seen, tid, why);
        }
    }
    __syncthreads();

    // 4. Consume local inbox shards in rank order.
    if (s_bad == 0u) {
        const uint4* peer_src[kMaxWorld];
#pragma unroll
        for (uint32_t r = 0u; r < kMaxWorld; ++r) {
            if (r < a.world && r != a.rank) {
                const uint32_t p_from_r = (r < a.rank) ? r : (r - 1u);
                peer_src[r] = reinterpret_cast<const uint4*>(
                    a.inbox[a.rank] + (slot * peers + p_from_r) * a.slot_bytes);
            } else {
                peer_src[r] = a.in;
            }
        }
        if constexpr (MODE == 0) {
            for (uint32_t i = at; i < a.packs; i += stride) {
#pragma unroll
                for (uint32_t r = 0u; r < kMaxWorld; ++r) {
                    if (r < a.world && r != a.rank) {
                        (a.out + static_cast<size_t>(r) * a.packs)[i] = ld_relaxed_sys4(peer_src[r] + i);
                    }
                }
            }
        } else {
            // Deterministic ascending rank order: rank 0 + rank 1 + ... + rank (world - 1).
            for (uint32_t i = at; i < a.packs; i += stride) {
                uint4 v[kMaxWorld];
#pragma unroll
                for (uint32_t r = 0u; r < kMaxWorld; ++r) {
                    if (r < a.world) {
                        v[r] = (r == a.rank) ? a.in[i] : ld_relaxed_sys4(peer_src[r] + i);
                    }
                }
                float acc0 = __uint_as_float(v[0].x);
                float acc1 = __uint_as_float(v[0].y);
                float acc2 = __uint_as_float(v[0].z);
                float acc3 = __uint_as_float(v[0].w);
#pragma unroll
                for (uint32_t r = 1u; r < kMaxWorld; ++r) {
                    if (r < a.world) {
                        acc0 = __fadd_rn(acc0, __uint_as_float(v[r].x));
                        acc1 = __fadd_rn(acc1, __uint_as_float(v[r].y));
                        acc2 = __fadd_rn(acc2, __uint_as_float(v[r].z));
                        acc3 = __fadd_rn(acc3, __uint_as_float(v[r].w));
                    }
                }
                a.out[i] = make_uint4(__float_as_uint(acc0), __float_as_uint(acc1),
                                      __float_as_uint(acc2), __float_as_uint(acc3));
            }
        }
    }

    // 5. Last block publishes the completed epoch for the next stream-ordered launch.
    __syncthreads();
    if (tid == 0u) {
        const bool last = gdim == 1u || atom_add_acq_rel_gpu(a.state + 1, 1u) == gdim - 1u;
        const bool ok = gdim == 1u ? (s_bad == 0u) : (ld_relaxed_gpu(a.state + 2) == 0u);
        if (last && gdim > 1u) {
            atomicExch(a.state + 1, 0u);
            __threadfence();
        }
        if (last && ok) st_release_gpu(a.state, seq);
    }
}

}  // namespace tf_p2p

extern "C" __global__ void __launch_bounds__(256) tf_p2p_gather(tf_p2p::Args a) {
    tf_p2p::run_body<0>(a);
}

extern "C" __global__ void __launch_bounds__(256) tf_p2p_sum_f32(tf_p2p::Args a) {
    tf_p2p::run_body<1>(a);
}
