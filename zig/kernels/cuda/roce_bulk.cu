// GPU-driven bulk double-buffered pipelined RoCE collectives and fused MoE combine-RS (clean-room).

#include <cuda_bf16.h>
#include <stdint.h>

namespace tf_roce_bulk {

constexpr int kMaxWorld = 8;
constexpr int kMaxPeers = kMaxWorld - 1;
constexpr int kMaxHcas = 2;
constexpr int kSlots = 2;
constexpr int kFlagStride = 128;
constexpr int kClasses = 4;

// Control words in the 4 KiB ctrl page shared with the host proxy (roce_bulk.zig).
constexpr int C_SEQ = 0;
constexpr int C_CONSUMED = 1;
constexpr int C_SEND_DONE = 2;
constexpr int C_ERROR = 3;
constexpr int C_HCA = 4;
constexpr int C_PEER = 5;
constexpr int C_ABORT = 6;
constexpr int C_SLOT_META = 16;
constexpr int C_META_STRIDE = 16;

constexpr uint32_t kModeBroadcast = 0u;
constexpr uint32_t kModePersonalized = 1u;

// Device counters (u32): [0] epoch, [1] poison, [2..9] stage[klass][slot], [10..17] consume[klass][slot].
constexpr int K_EPOCH = 0;
constexpr int K_POISON = 1;
constexpr int K_STAGE = 2;
constexpr int K_CONSUME = 10;

struct BulkRegion {
    uint8_t* recv;
    uint8_t* flags;
    uint8_t* send;
    uint32_t* ctrl;
    uint32_t* counters;
    int64_t slot_bytes;
    uint32_t spin_limit;
    int32_t rank;
    int32_t world;
    int32_t stripes;
    int32_t klass;
    uint32_t pad_;
};

static_assert(sizeof(BulkRegion) == 72, "BulkRegion ABI size");

struct MoeCombineParams {
    const __nv_bfloat16* dout;
    const float* wts;
    const int32_t* order;
    const __nv_bfloat16* shout;
    void* out;
    int64_t rows;
    int64_t col0;
    int64_t cols;
    int64_t dout_stride;
    int64_t shout_stride;
    int64_t out_stride;
    int32_t topk;
    int32_t out_bf16;
};

static_assert(sizeof(MoeCombineParams) == 96, "MoeCombineParams ABI size");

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

__device__ __forceinline__ uint32_t ld_relaxed_sys_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u8 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_relaxed_sys_f32(const float* p) {
    return __uint_as_float(ld_relaxed_sys(reinterpret_cast<const uint32_t*>(p)));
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

__device__ __forceinline__ uint32_t arrive_acq_rel_gpu(uint32_t* p) {
    uint32_t old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
    return old;
}

__device__ __forceinline__ uint32_t cas_gpu(uint32_t* p, uint32_t cmp, uint32_t v) {
    uint32_t old;
    asm volatile("atom.relaxed.gpu.global.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "l"(p), "r"(cmp), "r"(v) : "memory");
    return old;
}

__device__ __forceinline__ void fence_sys() { asm volatile("fence.sc.sys;" ::: "memory"); }

__device__ __forceinline__ bool region_valid(const BulkRegion& reg) {
    return reg.world >= 2 && reg.world <= kMaxWorld && reg.rank >= 0 && reg.rank < reg.world &&
           reg.stripes >= 1 && reg.stripes <= kMaxHcas && reg.klass >= 0 && reg.klass < kClasses &&
           reg.slot_bytes >= 16;
}

__device__ __forceinline__ int32_t sender_of(int32_t rank, int32_t peer) {
    return peer < rank ? peer : peer + 1;
}

__device__ __forceinline__ int32_t peer_of(int32_t rank, int32_t other) {
    return other < rank ? other : other - 1;
}

__device__ __forceinline__ int64_t share_lo(int64_t rows, int32_t world, int32_t r) {
    const int64_t base = rows / world;
    const int64_t extra = rows % world;
    return static_cast<int64_t>(r) * base + (r < extra ? r : extra);
}

__device__ __forceinline__ int64_t share_count(int64_t rows, int32_t world, int32_t r) {
    return rows / world + (r < (rows % world) ? 1 : 0);
}

__device__ __forceinline__ uint8_t* send_slot(const BulkRegion& reg, uint32_t slot, int32_t peer) {
    const int64_t peers = reg.world - 1;
    return reg.send + (static_cast<int64_t>(slot) * peers + peer) * reg.slot_bytes;
}

__device__ __forceinline__ const uint8_t* recv_slot(const BulkRegion& reg, uint32_t slot, int32_t peer) {
    const int64_t peers = reg.world - 1;
    return reg.recv + (static_cast<int64_t>(slot) * peers + peer) * reg.slot_bytes;
}

__device__ __forceinline__ void record_error(const BulkRegion& reg, uint32_t seq, uint32_t hca, uint32_t peer) {
    if (cas_gpu(reg.counters + K_POISON, 0u, seq == 0u ? 1u : seq) == 0u) {
        st_relaxed_sys(reg.ctrl + C_HCA, hca);
        st_relaxed_sys(reg.ctrl + C_PEER, peer);
        fence_sys();
        st_release_sys(reg.ctrl + C_ERROR, seq == 0u ? 1u : seq);
    }
}

// Copies n bytes with 16-byte uint4 vectorization when pointers align, falling back to byte copies on tails.
template <bool SysSrc>
__device__ __forceinline__ void copy_u8(uint8_t* dst, const uint8_t* src, int64_t n, int64_t at, int64_t stride) {
    const uintptr_t aligned = (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u;
    if (aligned == 0u) {
        const int64_t packs = n >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (int64_t i = at; i < packs; i += stride) {
            dst4[i] = SysSrc ? ld_relaxed_sys4(src4 + i) : src4[i];
        }
        for (int64_t i = (packs << 4) + at; i < n; i += stride) {
            dst[i] = static_cast<uint8_t>(SysSrc ? ld_relaxed_sys_u8(src + i) : src[i]);
        }
    } else {
        for (int64_t i = at; i < n; i += stride) {
            dst[i] = static_cast<uint8_t>(SysSrc ? ld_relaxed_sys_u8(src + i) : src[i]);
        }
    }
}

__device__ __forceinline__ void wait_send_done(const BulkRegion& reg, uint32_t seq) {
    if (threadIdx.x == 0) {
        uint32_t polls = 0u;
        const uint32_t need = seq - static_cast<uint32_t>(kSlots);
        while (true) {
            const uint32_t done = ld_acquire_sys(reg.ctrl + C_SEND_DONE);
            if (static_cast<int32_t>(done - need) >= 0) break;
            if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) break;
            if (ld_relaxed_sys(reg.ctrl + C_ABORT) != 0u || ++polls >= reg.spin_limit) {
                record_error(reg, seq, 0u, static_cast<uint32_t>(reg.rank));
                break;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void publish_piece(const BulkRegion& reg, uint32_t seq, uint32_t mode,
                                              const uint32_t peer_bytes[kMaxPeers], uint32_t piece_idx) {
    const uint32_t slot = seq & 1u;
    const int32_t peers = reg.world - 1;
    __syncthreads();
    if (threadIdx.x == 0) {
        fence_sys();
        uint32_t* cnt = reg.counters + K_STAGE + reg.klass * kSlots + slot;
        if ((arrive_acq_rel_gpu(cnt) + 1u) % gridDim.x == 0u) {
            uint32_t* meta = reg.ctrl + C_SLOT_META + slot * C_META_STRIDE;
            st_relaxed_sys(meta + 0, mode);
            st_relaxed_sys(meta + 1, seq);
            for (int32_t p = 0; p < peers; ++p) st_relaxed_sys(meta + 2 + p, peer_bytes[p]);
            st_relaxed_sys(meta + 10, piece_idx);
            fence_sys();
            st_release_sys(reg.ctrl + C_SEQ, seq);
        }
    }
}

__device__ __forceinline__ void wait_peer_flags(const BulkRegion& reg, uint32_t seq) {
    const uint32_t slot = seq & 1u;
    const int32_t peers = reg.world - 1;
    const int32_t tid = threadIdx.x;
    if (tid < peers * reg.stripes) {
        const int32_t p = tid / reg.stripes;
        const int32_t s = tid - p * reg.stripes;
        const uint32_t* flag = reinterpret_cast<const uint32_t*>(
            reg.flags + ((static_cast<int64_t>(slot) * peers + p) * reg.stripes + s) * kFlagStride);
        uint32_t polls = 0u;
        while (ld_acquire_sys(flag) != seq) {
            if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) break;
            if (ld_relaxed_sys(reg.ctrl + C_ABORT) != 0u || ++polls >= reg.spin_limit) {
                record_error(reg, seq, static_cast<uint32_t>(s), static_cast<uint32_t>(sender_of(reg.rank, p)));
                break;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void mark_consumed(const BulkRegion& reg, uint32_t seq, bool is_last) {
    const uint32_t slot = seq & 1u;
    fence_sys();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t* cnt = reg.counters + K_CONSUME + reg.klass * kSlots + slot;
        if ((arrive_acq_rel_gpu(cnt) + 1u) % gridDim.x == 0u) {
            fence_sys();
            st_release_sys(reg.ctrl + C_CONSUMED, seq);
            if (is_last && ld_relaxed_sys(reg.ctrl + C_ERROR) == 0u) {
                st_release_gpu(reg.counters + K_EPOCH, seq);
            }
        }
    }
}

// Double-buffered pipelined driver: stages piece i+1 while piece i transfers over dual HCAs.
template <typename Op>
__device__ __forceinline__ void run_pipelined(const BulkRegion& reg, int64_t num_pieces, Op op) {
    if (num_pieces <= 0 || !region_valid(reg)) return;
    if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) return;
    const uint32_t base_seq = ld_relaxed_gpu(reg.counters + K_EPOCH);
    uint32_t peer_bytes[kMaxPeers];

    // Prologue: stage piece 0 and ring doorbell so RDMA begins immediately.
    const uint32_t seq0 = base_seq + 1u;
    wait_send_done(reg, seq0);
    if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) return;
    op.stage(0, seq0 & 1u, peer_bytes);
    publish_piece(reg, seq0, Op::kMode, peer_bytes, 0u);

    for (int64_t pi = 0; pi < num_pieces; ++pi) {
        if (pi + 1 < num_pieces) {
            const uint32_t seq_next = base_seq + static_cast<uint32_t>(pi) + 2u;
            wait_send_done(reg, seq_next);
            if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) return;
            op.stage(pi + 1, seq_next & 1u, peer_bytes);
            publish_piece(reg, seq_next, Op::kMode, peer_bytes, static_cast<uint32_t>(pi + 1));
        }
        const uint32_t seq_cur = base_seq + static_cast<uint32_t>(pi) + 1u;
        wait_peer_flags(reg, seq_cur);
        if (ld_relaxed_gpu(reg.counters + K_POISON) != 0u) return;
        op.consume(pi, seq_cur & 1u);
        mark_consumed(reg, seq_cur, pi + 1 == num_pieces);
    }
}

struct AllGatherOp {
    static constexpr uint32_t kMode = kModeBroadcast;
    const uint8_t* in;
    uint8_t* out;
    int64_t shard_bytes;
    BulkRegion reg;
    int64_t at;
    int64_t stride;

    __device__ __forceinline__ void stage(int64_t pi, uint32_t slot, uint32_t peer_bytes[kMaxPeers]) const {
        const int64_t off = pi * reg.slot_bytes;
        const int64_t rem = shard_bytes - off;
        const int64_t len = rem < reg.slot_bytes ? rem : reg.slot_bytes;
        copy_u8<false>(send_slot(reg, slot, 0), in + off, len, at, stride);
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) peer_bytes[p] = static_cast<uint32_t>(len);
    }

    __device__ __forceinline__ void consume(int64_t pi, uint32_t slot) const {
        const int64_t off = pi * reg.slot_bytes;
        const int64_t rem = shard_bytes - off;
        const int64_t len = rem < reg.slot_bytes ? rem : reg.slot_bytes;
        copy_u8<false>(out + static_cast<int64_t>(reg.rank) * shard_bytes + off, in + off, len, at, stride);
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t r = sender_of(reg.rank, p);
            copy_u8<true>(out + static_cast<int64_t>(r) * shard_bytes + off, recv_slot(reg, slot, p), len, at, stride);
        }
    }
};

struct ReduceScatterF32Op {
    static constexpr uint32_t kMode = kModePersonalized;
    const float* partial;
    void* out;
    int64_t rows;
    int64_t cols;
    int64_t piece_elems;
    int32_t out_bf16;
    BulkRegion reg;
    int64_t at;
    int64_t stride;

    __device__ __forceinline__ int64_t elems_for(int32_t r, int64_t e0) const {
        const int64_t total = share_count(rows, reg.world, r) * cols;
        if (e0 >= total) return 0;
        const int64_t rem = total - e0;
        return rem < piece_elems ? rem : piece_elems;
    }

    __device__ __forceinline__ void stage(int64_t pi, uint32_t slot, uint32_t peer_bytes[kMaxPeers]) const {
        const int64_t e0 = pi * piece_elems;
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t q = sender_of(reg.rank, p);
            const int64_t ne = elems_for(q, e0);
            if (ne > 0) {
                const int64_t base = share_lo(rows, reg.world, q) * cols + e0;
                copy_u8<false>(send_slot(reg, slot, p), reinterpret_cast<const uint8_t*>(partial + base), ne * 4, at,
                               stride);
            }
            peer_bytes[p] = static_cast<uint32_t>(ne * 4);
        }
    }

    __device__ __forceinline__ void consume(int64_t pi, uint32_t slot) const {
        const int64_t e0 = pi * piece_elems;
        const int64_t ne = elems_for(reg.rank, e0);
        const int64_t my_base = share_lo(rows, reg.world, reg.rank) * cols + e0;
        const float* recv_ptrs[kMaxPeers];
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            recv_ptrs[p] = reinterpret_cast<const float*>(recv_slot(reg, slot, p));
        }
        for (int64_t i = at; i < ne; i += stride) {
            float acc = reg.rank == 0 ? partial[my_base + i] : ld_relaxed_sys_f32(recv_ptrs[0] + i);
            for (int32_t r = 1; r < reg.world; ++r) {
                const float term = r == reg.rank ? partial[my_base + i]
                                                 : ld_relaxed_sys_f32(recv_ptrs[peer_of(reg.rank, r)] + i);
                acc = __fadd_rn(acc, term);
            }
            if (out_bf16 != 0) {
                static_cast<__nv_bfloat16*>(out)[e0 + i] = __float2bfloat16_rn(acc);
            } else {
                static_cast<float*>(out)[e0 + i] = acc;
            }
        }
    }
};

struct AllToAllU8Op {
    static constexpr uint32_t kMode = kModePersonalized;
    const uint8_t* in;
    uint8_t* out;
    int64_t rows;
    int64_t row_bytes;
    BulkRegion reg;
    int64_t at;
    int64_t stride;

    __device__ __forceinline__ int64_t bytes_for(int32_t r, int64_t off) const {
        const int64_t total = share_count(rows, reg.world, r) * row_bytes;
        if (off >= total) return 0;
        const int64_t rem = total - off;
        return rem < reg.slot_bytes ? rem : reg.slot_bytes;
    }

    __device__ __forceinline__ void stage(int64_t pi, uint32_t slot, uint32_t peer_bytes[kMaxPeers]) const {
        const int64_t off = pi * reg.slot_bytes;
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t q = sender_of(reg.rank, p);
            const int64_t len = bytes_for(q, off);
            if (len > 0) {
                const int64_t src_base = share_lo(rows, reg.world, q) * row_bytes + off;
                copy_u8<false>(send_slot(reg, slot, p), in + src_base, len, at, stride);
            }
            peer_bytes[p] = static_cast<uint32_t>(len);
        }
    }

    __device__ __forceinline__ void consume(int64_t pi, uint32_t slot) const {
        const int64_t off = pi * reg.slot_bytes;
        const int64_t my_total = share_count(rows, reg.world, reg.rank) * row_bytes;
        const int64_t my_len = bytes_for(reg.rank, off);
        if (my_len <= 0) return;
        const int64_t my_src = share_lo(rows, reg.world, reg.rank) * row_bytes + off;
        copy_u8<false>(out + static_cast<int64_t>(reg.rank) * my_total + off, in + my_src, my_len, at, stride);
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t q = sender_of(reg.rank, p);
            copy_u8<true>(out + static_cast<int64_t>(q) * my_total + off, recv_slot(reg, slot, p), my_len, at, stride);
        }
    }
};

// Combines per-pick BF16 dout (sorted by ascending expert id) + shared expert shout in FP32 for (row, col0 + c).
__device__ __forceinline__ float combine_elem(const MoeCombineParams& p, int64_t row, int64_t c) {
    const int64_t col = p.col0 + c;
    const int64_t row_base = row * p.topk;
    float acc = 0.0f;
    for (int32_t k = 0; k < p.topk; ++k) {
        const int32_t slot_k = p.order != nullptr ? p.order[row_base + k] : k;
        if (slot_k < 0) continue;
        const float v = __bfloat162float(p.dout[(row_base + slot_k) * p.dout_stride + col]);
        acc = p.wts != nullptr ? __fmaf_rn(p.wts[row_base + slot_k], v, acc) : __fadd_rn(acc, v);
    }
    if (p.shout != nullptr) {
        acc = __fadd_rn(acc, __bfloat162float(p.shout[row * p.shout_stride + col]));
    }
    return acc;
}

struct MoeCombineRsOp {
    static constexpr uint32_t kMode = kModePersonalized;
    MoeCombineParams mp;
    int64_t piece_elems;
    BulkRegion reg;
    int64_t at;
    int64_t stride;

    __device__ __forceinline__ int64_t elems_for(int32_t r, int64_t e0) const {
        const int64_t total = share_count(mp.rows, reg.world, r) * mp.cols;
        if (e0 >= total) return 0;
        const int64_t rem = total - e0;
        return rem < piece_elems ? rem : piece_elems;
    }

    __device__ __forceinline__ void stage(int64_t pi, uint32_t slot, uint32_t peer_bytes[kMaxPeers]) const {
        const int64_t e0 = pi * piece_elems;
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            const int32_t q = sender_of(reg.rank, p);
            const int64_t ne = elems_for(q, e0);
            const int64_t q_lo = share_lo(mp.rows, reg.world, q);
            float* dst = reinterpret_cast<float*>(send_slot(reg, slot, p));
            for (int64_t i = at; i < ne; i += stride) {
                const int64_t lin = e0 + i;
                const int64_t local_row = lin / mp.cols;
                const int64_t c = lin - local_row * mp.cols;
                dst[i] = combine_elem(mp, q_lo + local_row, c);
            }
            peer_bytes[p] = static_cast<uint32_t>(ne * 4);
        }
    }

    __device__ __forceinline__ void consume(int64_t pi, uint32_t slot) const {
        const int64_t e0 = pi * piece_elems;
        const int64_t ne = elems_for(reg.rank, e0);
        const int64_t my_lo = share_lo(mp.rows, reg.world, reg.rank);
        const float* recv_ptrs[kMaxPeers];
        const int32_t peers = reg.world - 1;
        for (int32_t p = 0; p < peers; ++p) {
            recv_ptrs[p] = reinterpret_cast<const float*>(recv_slot(reg, slot, p));
        }
        for (int64_t i = at; i < ne; i += stride) {
            const int64_t lin = e0 + i;
            const int64_t local_row = lin / mp.cols;
            const int64_t c = lin - local_row * mp.cols;
            const float own = combine_elem(mp, my_lo + local_row, c);
            float sum = reg.rank == 0 ? own : ld_relaxed_sys_f32(recv_ptrs[0] + i);
            for (int32_t r = 1; r < reg.world; ++r) {
                const float term = r == reg.rank ? own : ld_relaxed_sys_f32(recv_ptrs[peer_of(reg.rank, r)] + i);
                sum = __fadd_rn(sum, term);
            }
            const int64_t out_at = local_row * mp.out_stride + c;
            if (mp.out_bf16 != 0) {
                static_cast<__nv_bfloat16*>(mp.out)[out_at] = __float2bfloat16_rn(sum);
            } else {
                static_cast<float*>(mp.out)[out_at] = sum;
            }
        }
    }
};

}  // namespace tf_roce_bulk

// Bulk 1-byte/16-byte aligned pipelined all-gather: [M/W, D] -> [M, D] across arbitrary payloads.
extern "C" __global__ void __launch_bounds__(512) roce_all_gather_bulk(
    const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int64_t shard_bytes, tf_roce_bulk::BulkRegion reg) {
    if (shard_bytes <= 0 || reg.slot_bytes <= 0) return;
    const int64_t num_pieces = (shard_bytes + reg.slot_bytes - 1) / reg.slot_bytes;
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const tf_roce_bulk::AllGatherOp op{in, out, shard_bytes, reg, at, stride};
    tf_roce_bulk::run_pipelined(reg, num_pieces, op);
}

// Bulk row-sharded reduce-scatter over FP32 partials summed in ascending rank order 0..W-1 (optional BF16 out).
extern "C" __global__ void __launch_bounds__(512) roce_reduce_scatter_f32(
    const float* __restrict__ partial, void* __restrict__ out, int64_t rows, int64_t cols, int32_t out_bf16,
    tf_roce_bulk::BulkRegion reg) {
    if (rows <= 0 || cols <= 0 || reg.world < 2 || reg.slot_bytes < 16) return;
    const int64_t piece_elems = (reg.slot_bytes / 16) * 4;
    const int64_t max_elems = ((rows + reg.world - 1) / reg.world) * cols;
    const int64_t num_pieces = (max_elems + piece_elems - 1) / piece_elems;
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const tf_roce_bulk::ReduceScatterF32Op op{partial, out, rows, cols, piece_elems, out_bf16, reg, at, stride};
    tf_roce_bulk::run_pipelined(reg, num_pieces, op);
}

// Row-sliced bulk all-to-all copies opaque row payloads without activation conversion.
extern "C" __global__ void __launch_bounds__(512) roce_all_to_all_u8(
    const uint8_t* __restrict__ in, uint8_t* __restrict__ out, int64_t rows, int64_t row_bytes,
    tf_roce_bulk::BulkRegion reg) {
    if (rows <= 0 || row_bytes <= 0 || reg.world < 2 || reg.slot_bytes <= 0) return;
    const int64_t max_bytes = ((rows + reg.world - 1) / reg.world) * row_bytes;
    const int64_t num_pieces = (max_bytes + reg.slot_bytes - 1) / reg.slot_bytes;
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const tf_roce_bulk::AllToAllU8Op op{in, out, rows, row_bytes, reg, at, stride};
    tf_roce_bulk::run_pipelined(reg, num_pieces, op);
}

// Fused MoE combine + reduce-scatter: sums BF16 dout + shout in FP32 straight into RDMA send, rank-folds 0..W-1.
extern "C" __global__ void __launch_bounds__(512) roce_moe_combine_rs_f32(
    tf_roce_bulk::MoeCombineParams mp, tf_roce_bulk::BulkRegion reg) {
    if (mp.rows <= 0 || mp.cols <= 0 || reg.world < 2 || reg.slot_bytes < 16) return;
    const int64_t piece_elems = (reg.slot_bytes / 16) * 4;
    const int64_t max_elems = ((mp.rows + reg.world - 1) / reg.world) * mp.cols;
    const int64_t num_pieces = (max_elems + piece_elems - 1) / piece_elems;
    const int64_t at = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const tf_roce_bulk::MoeCombineRsOp op{mp, piece_elems, reg, at, stride};
    tf_roce_bulk::run_pipelined(reg, num_pieces, op);
}
