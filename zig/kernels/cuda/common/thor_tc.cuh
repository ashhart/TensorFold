// Shared sm_110a tcgen05 and TMA device primitives for Thor kernels (mbarrier, tensor copy, TMEM, BF16 MMA).
#pragma once

#include <cuda.h>
#include <stdint.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_THOR_TC 1
#else
#define TF_THOR_TC 0
#endif

namespace tf_thor_tc {

__device__ __forceinline__ uint32_t shared_u32(const void* ptr) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// Instruction descriptor for tcgen05 BF16xBF16 -> FP32 K-major MMA with M = 128 and N = n_cols.
__host__ __device__ constexpr uint32_t bf16_idesc(uint32_t n_cols) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((n_cols >> 3) << 17) | ((128u >> 4) << 24);
}

// Shared-memory descriptor for 128-byte swizzled K-major 8-row atoms (1,024-byte stride between 8-row groups).
__device__ __forceinline__ uint64_t swizzle128_desc(uint32_t smem_addr) {
  return static_cast<uint64_t>((smem_addr & 0x3FFFFu) >> 4) | (1ull << 16) |
         (static_cast<uint64_t>(1024u >> 4) << 32) | (1ull << 46) | (2ull << 61);
}

#if TF_THOR_TC
__device__ __forceinline__ void mbar_init(uint32_t addr, uint32_t arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(addr), "r"(arrivals) : "memory");
}
__device__ __forceinline__ void mbar_init_fence() {
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t addr, uint32_t parity) {
  uint32_t done;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(done) : "r"(addr), "r"(parity) : "memory");
  } while (!done);
}
__device__ __forceinline__ void mbar_arrive(uint32_t addr) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(addr) : "memory");
}

// Arrive on a shared mbarrier while registering `tx_bytes` of expected async TMA traffic.
__device__ __forceinline__ void mbar_expect_tx(uint32_t addr, uint32_t tx_bytes) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n"
               ::"r"(addr), "r"(tx_bytes) : "memory");
}

// Issue a 2D global-to-shared TMA tensor tile load tracked by `mbar`.
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* desc, int col, int row, uint32_t mbar) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
      ::"r"(dst), "l"(reinterpret_cast<uint64_t>(desc)), "r"(col), "r"(row), "r"(mbar) : "memory");
}
__device__ __forceinline__ void tc_fence_before() {
  asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
}
__device__ __forceinline__ void tc_fence_after() {
  asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
}

// Allocate `cols` columns of CTA tensor memory (power of two >= 32) from one converged warp.
__device__ __forceinline__ void tmem_alloc(uint32_t slot_addr, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(slot_addr), "r"(cols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tmem_dealloc(uint32_t tmem_addr, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(tmem_addr), "r"(cols) : "memory");
}

// Load 32 lanes x 32 32-bit columns from tensor memory into per-lane registers and wait for completion.
__device__ __forceinline__ void tmem_load_32x32(uint32_t tmem_addr, uint32_t (&vals)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(vals[0]), "=r"(vals[1]), "=r"(vals[2]), "=r"(vals[3]), "=r"(vals[4]), "=r"(vals[5]), "=r"(vals[6]),
        "=r"(vals[7]), "=r"(vals[8]), "=r"(vals[9]), "=r"(vals[10]), "=r"(vals[11]), "=r"(vals[12]), "=r"(vals[13]),
        "=r"(vals[14]), "=r"(vals[15]), "=r"(vals[16]), "=r"(vals[17]), "=r"(vals[18]), "=r"(vals[19]), "=r"(vals[20]),
        "=r"(vals[21]), "=r"(vals[22]), "=r"(vals[23]), "=r"(vals[24]), "=r"(vals[25]), "=r"(vals[26]), "=r"(vals[27]),
        "=r"(vals[28]), "=r"(vals[29]), "=r"(vals[30]), "=r"(vals[31])
      : "r"(tmem_addr) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

// Issue one BF16 tcgen05 MMA into tensor memory from an elected lane of a converged warp.
__device__ __forceinline__ void tc_mma_bf16(uint32_t tmem_dst, uint64_t desc_a, uint64_t desc_b, uint32_t idesc,
                                            uint32_t accum_flag) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
      ::"r"(tmem_dst), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accum_flag) : "memory");
}

// Signal `mbar` from an elected lane once all previously issued tcgen05 MMAs complete.
__device__ __forceinline__ void tc_commit_mbar(uint32_t mbar) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(mbar) : "memory");
}
#endif

}  // namespace tf_thor_tc
