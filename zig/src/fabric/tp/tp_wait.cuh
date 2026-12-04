// A consumer kernel's wait for a mailbox exchange running CONCURRENTLY on another graph branch (D8: the consumer iss...
#pragma once
#include <cstdint>

namespace tftp_wait {

__device__ __forceinline__ uint32_t ld_acq_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t ld_rlx_gpu(const uint32_t *p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t timer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

}  // namespace tftp_wait

// Thread 0 of the node before the fork: the epoch the next exchange will move past.
__device__ __forceinline__ void tp_snapshot(const uint32_t *state, uint32_t *snap) {
    *snap = tftp_wait::ld_rlx_gpu(state);
}

// true: the exchange since the snapshot is complete and its data visible; false: poisoned or timed out.
__device__ __noinline__ bool tp_wait_done(const uint32_t *state, const uint32_t *snap, uint64_t timeout_ns) {
    const uint32_t before = tftp_wait::ld_rlx_gpu(snap);
    const uint64_t t0 = tftp_wait::timer_ns();
    uint32_t polls = 0;
    while (true) {
        if (tftp_wait::ld_acq_gpu(state) != before) return true;
        if ((++polls & 63u) == 0u) {
            if (tftp_wait::ld_rlx_gpu(state + 2) != 0u) return false;
            const uint64_t now = tftp_wait::timer_ns();
            const bool timed_out = (t0 != 0 && now > t0 && now - t0 > timeout_ns) || (t0 == 0 && polls >= (1u << 26));
            if (timed_out) {
                atomicCAS(const_cast<uint32_t *>(state) + 2, 0u, 1u);  // poison: the peer or the exchange is gone
                return tftp_wait::ld_acq_gpu(state) != before;
            }
        }
    }
}
