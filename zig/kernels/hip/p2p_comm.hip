// Lossless 2-rank intra-node HIP P2P IPC collective kernels (exact native wire, rank-0-first reduction).

#include "ops/common.hpp"

namespace {

constexpr int kDtypeU8 = 1;
constexpr int kDtypeI32 = 2;
constexpr int kDtypeI64 = 4;
constexpr int kDtypeF16 = 6;
constexpr int kDtypeF32 = 7;
constexpr int kDtypeBF16 = 9;

__device__ __forceinline__ float load_bf16(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16u);
}

__device__ __forceinline__ uint16_t store_bf16(float v) {
    return float_to_bf16(v);
}

__device__ __forceinline__ bool aligned16(const void* a, const void* b, size_t bytes) {
    return (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u) && ((bytes & 15u) == 0u);
}

__device__ __forceinline__ bool epoch_before(uint32_t seen, uint32_t target) {
    return static_cast<int32_t>(seen - target) < 0;
}

__device__ __forceinline__ void copy_bytes_grid(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                                size_t bytes, size_t tid, size_t stride) {
    if (aligned16(src, dst, bytes)) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        const size_t n4 = bytes >> 4u;
        for (size_t i = tid; i < n4; i += stride) d4[i] = s4[i];
    } else {
        for (size_t i = tid; i < bytes; i += stride) dst[i] = src[i];
    }
}

__device__ __forceinline__ void copy_bytes_dual(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst_peer,
                                                uint8_t* __restrict__ dst_local, size_t bytes,
                                                size_t tid, size_t stride) {
    const bool copy_local = (dst_local != nullptr && dst_local != src);
    if (!copy_local) {
        copy_bytes_grid(src, dst_peer, bytes, tid, stride);
        return;
    }
    if (aligned16(src, dst_peer, bytes) && ((reinterpret_cast<uintptr_t>(dst_local) & 15u) == 0u)) {
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        uint4* __restrict__ p4 = reinterpret_cast<uint4*>(dst_peer);
        uint4* __restrict__ l4 = reinterpret_cast<uint4*>(dst_local);
        const size_t n4 = bytes >> 4u;
        for (size_t i = tid; i < n4; i += stride) {
            const uint4 v = s4[i];
            p4[i] = v;
            l4[i] = v;
        }
    } else {
        for (size_t i = tid; i < bytes; i += stride) {
            const uint8_t v = src[i];
            dst_peer[i] = v;
            dst_local[i] = v;
        }
    }
}

__device__ __forceinline__ void reduce_elems_grid(const uint8_t* __restrict__ local_in,
                                                  const uint8_t* __restrict__ peer_in,
                                                  uint8_t* __restrict__ out,
                                                  size_t n, int dtype, uint32_t rank,
                                                  size_t tid, size_t stride) {
    if (dtype == kDtypeF32) {
        const size_t bytes = n * 4u;
        if (aligned16(local_in, peer_in, bytes) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
            const float4* __restrict__ l4 = reinterpret_cast<const float4*>(local_in);
            const float4* __restrict__ p4 = reinterpret_cast<const float4*>(peer_in);
            float4* __restrict__ o4 = reinterpret_cast<float4*>(out);
            const size_t n4 = n >> 2u;
            for (size_t i = tid; i < n4; i += stride) {
                const float4 a = (rank == 0u) ? l4[i] : p4[i];
                const float4 b = (rank == 0u) ? p4[i] : l4[i];
                o4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            }
        } else {
            const float* __restrict__ lf = reinterpret_cast<const float*>(local_in);
            const float* __restrict__ pf = reinterpret_cast<const float*>(peer_in);
            float* __restrict__ of = reinterpret_cast<float*>(out);
            for (size_t i = tid; i < n; i += stride) {
                const float a = (rank == 0u) ? lf[i] : pf[i];
                const float b = (rank == 0u) ? pf[i] : lf[i];
                of[i] = a + b;
            }
        }
    } else if (dtype == kDtypeBF16) {
        const uint16_t* __restrict__ lb = reinterpret_cast<const uint16_t*>(local_in);
        const uint16_t* __restrict__ pb = reinterpret_cast<const uint16_t*>(peer_in);
        uint16_t* __restrict__ ob = reinterpret_cast<uint16_t*>(out);
        for (size_t i = tid; i < n; i += stride) {
            const float a = load_bf16((rank == 0u) ? lb[i] : pb[i]);
            const float b = load_bf16((rank == 0u) ? pb[i] : lb[i]);
            ob[i] = store_bf16(a + b);
        }
    } else if (dtype == kDtypeF16) {
        const __half* __restrict__ lh = reinterpret_cast<const __half*>(local_in);
        const __half* __restrict__ ph = reinterpret_cast<const __half*>(peer_in);
        __half* __restrict__ oh = reinterpret_cast<__half*>(out);
        for (size_t i = tid; i < n; i += stride) {
            const float a = __half2float((rank == 0u) ? lh[i] : ph[i]);
            const float b = __half2float((rank == 0u) ? ph[i] : lh[i]);
            oh[i] = __float2half_rn(a + b);
        }
    } else if (dtype == kDtypeI32) {
        const int32_t* __restrict__ li = reinterpret_cast<const int32_t*>(local_in);
        const int32_t* __restrict__ pi = reinterpret_cast<const int32_t*>(peer_in);
        int32_t* __restrict__ oi = reinterpret_cast<int32_t*>(out);
        for (size_t i = tid; i < n; i += stride) oi[i] = li[i] + pi[i];
    } else if (dtype == kDtypeI64) {
        const int64_t* __restrict__ li = reinterpret_cast<const int64_t*>(local_in);
        const int64_t* __restrict__ pi = reinterpret_cast<const int64_t*>(peer_in);
        int64_t* __restrict__ oi = reinterpret_cast<int64_t*>(out);
        for (size_t i = tid; i < n; i += stride) oi[i] = li[i] + pi[i];
    } else {
        for (size_t i = tid; i < n; i += stride) out[i] = static_cast<uint8_t>(local_in[i] + peer_in[i]);
    }
}

__device__ __forceinline__ void p2p_barrier_block(uint32_t* peer_flag, const uint32_t* local_flag, uint32_t ep) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (threadIdx.x == 0u) {
        __scoped_atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        while (epoch_before(__scoped_atomic_load_n(local_flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM), ep)) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void tf_p2p_allgather_small(
    const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf,
    uint8_t* __restrict__ peer_recv_base,
    const uint8_t* __restrict__ local_recv_base,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_epoch,
    uint32_t rank,
    size_t slot_bytes,
    size_t bytes
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    uint8_t* __restrict__ my_slot = recv_buf + static_cast<size_t>(rank) * bytes;
    uint8_t* __restrict__ peer_slot = recv_buf + static_cast<size_t>(1u - rank) * bytes;
    copy_bytes_dual(send_buf, peer_recv_base + off, my_slot, bytes, threadIdx.x, blockDim.x);
    p2p_barrier_block(peer_flag, local_flag, ep);
    copy_bytes_grid(local_recv_base + off, peer_slot, bytes, threadIdx.x, blockDim.x);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_p2p_allreduce_small(
    const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf,
    uint8_t* __restrict__ peer_recv_base,
    const uint8_t* __restrict__ local_recv_base,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_epoch,
    uint32_t rank,
    int dtype,
    size_t slot_bytes,
    size_t n_elems,
    size_t bytes
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    copy_bytes_grid(send_buf, peer_recv_base + off, bytes, threadIdx.x, blockDim.x);
    p2p_barrier_block(peer_flag, local_flag, ep);
    reduce_elems_grid(send_buf, local_recv_base + off, recv_buf, n_elems, dtype, rank, threadIdx.x, blockDim.x);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_p2p_broadcast_small(
    const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ recv_buf,
    uint8_t* __restrict__ peer_recv_base,
    const uint8_t* __restrict__ local_recv_base,
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_epoch,
    uint32_t rank,
    uint32_t root,
    size_t slot_bytes,
    size_t bytes
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    __shared__ uint32_t s_ep;
    if (threadIdx.x == 0u) {
        s_ep = (*dev_epoch) + 1u;
        *dev_epoch = s_ep;
    }
    __syncthreads();
    const uint32_t ep = s_ep;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    if (rank == root) {
        copy_bytes_dual(send_buf, peer_recv_base + off, recv_buf, bytes, threadIdx.x, blockDim.x);
        p2p_barrier_block(peer_flag, local_flag, ep);
    } else {
        if (threadIdx.x == 0u) {
            while (epoch_before(__scoped_atomic_load_n(local_flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM), ep)) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        __syncthreads();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
        copy_bytes_grid(local_recv_base + off, recv_buf, bytes, threadIdx.x, blockDim.x);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (threadIdx.x == 0u) {
            __scoped_atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_p2p_push_bytes(
    const uint8_t* __restrict__ send_buf,
    uint8_t* __restrict__ peer_recv_base,
    uint8_t* __restrict__ local_dst,
    const uint32_t* __restrict__ dev_epoch,
    size_t slot_bytes,
    size_t bytes
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    const uint32_t ep = (*dev_epoch) + 1u;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    copy_bytes_dual(send_buf, peer_recv_base + off, local_dst, bytes, tid, stride);
#endif
}

extern "C" __global__ __launch_bounds__(32) void tf_p2p_sync_epoch(
    uint32_t* __restrict__ peer_flag,
    const uint32_t* __restrict__ local_flag,
    uint32_t* __restrict__ dev_epoch
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    if (threadIdx.x == 0u) {
        const uint32_t ep = (*dev_epoch) + 1u;
        *dev_epoch = ep;
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __scoped_atomic_store_n(peer_flag, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        while (epoch_before(__scoped_atomic_load_n(local_flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM), ep)) {
            __builtin_amdgcn_s_sleep(1);
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
    }
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_p2p_pull_bytes(
    const uint8_t* __restrict__ local_recv_base,
    uint8_t* __restrict__ dst_buf,
    const uint32_t* __restrict__ dev_epoch,
    size_t slot_bytes,
    size_t bytes
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    const uint32_t ep = *dev_epoch;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    copy_bytes_grid(local_recv_base + off, dst_buf, bytes, tid, stride);
#endif
}

extern "C" __global__ __launch_bounds__(256) void tf_p2p_reduce_large(
    const uint8_t* __restrict__ local_in,
    const uint8_t* __restrict__ local_recv_base,
    uint8_t* __restrict__ out_buf,
    const uint32_t* __restrict__ dev_epoch,
    uint32_t rank,
    int dtype,
    size_t slot_bytes,
    size_t n_elems
) {
#if defined(__gfx942__)
    __builtin_trap();
#else
    const uint32_t ep = *dev_epoch;
    const size_t off = static_cast<size_t>(ep & 1u) * slot_bytes;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    reduce_elems_grid(local_in, local_recv_base + off, out_buf, n_elems, dtype, rank, tid, stride);
#endif
}
