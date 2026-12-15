// A CPU stand-in for the CUDA surface common/mla.cuh's chunk tiles use: 256 lanes as cooperative fibers.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#define __device__
#define __global__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__
#define __align__(n) alignas(n)
#define __restrict__

namespace sim {

struct Index {
  unsigned x, y, z;
};
inline Index block_at;
inline Index dim_at{256, 1, 1};
inline Index lane_at[256];
inline int current = 0;
alignas(16) inline unsigned char shared[1 << 17];

// Fibers: each simulated thread runs on its own stack until it waits at a barrier, then yields to the scheduler.
#if defined(__x86_64__)
extern "C" void tf_sim_switch(void** from, void* to);
asm(R"(.text
.globl tf_sim_switch
.type tf_sim_switch,@function
tf_sim_switch:
  pushq %rbp
  pushq %rbx
  pushq %r12
  pushq %r13
  pushq %r14
  pushq %r15
  subq $8, %rsp
  stmxcsr (%rsp)
  fnstcw 4(%rsp)
  movq %rsp, (%rdi)
  movq %rsi, %rsp
  ldmxcsr (%rsp)
  fldcw 4(%rsp)
  addq $8, %rsp
  popq %r15
  popq %r14
  popq %r13
  popq %r12
  popq %rbx
  popq %rbp
  ret
)");
#else
#error "the MLA host simulator switches fibers on x86_64 only"
#endif

constexpr int max_threads = 256, stack_bytes = 1 << 16;
inline unsigned char* stacks = nullptr;
inline void* fiber_sp[max_threads];
inline void* scheduler_sp = nullptr;
inline bool finished[max_threads];
inline void (*body)() = nullptr;

[[noreturn]] inline void trampoline() {
  body();
  finished[current] = true;
  void* dead;
  tf_sim_switch(&dead, scheduler_sp);
  std::abort();
}

inline void* prepare(int i) {
  uintptr_t top = (reinterpret_cast<uintptr_t>(stacks + (size_t)(i + 1) * stack_bytes)) & ~uintptr_t(15);
  void** sp = reinterpret_cast<void**>(top);
  *--sp = nullptr;
  *--sp = reinterpret_cast<void*>(&trampoline);
  for (int r = 0; r < 6; ++r) *--sp = nullptr;
  --sp;
  uint32_t csr[2];
  asm volatile("stmxcsr %0" : "=m"(csr[0]));
  asm volatile("fnstcw %0" : "=m"(*reinterpret_cast<uint16_t*>(&csr[1])));
  std::memcpy(sp, csr, 8);
  return sp;
}

struct Barrier {
  int arrived = 0;
  unsigned generation = 0;
};
inline Barrier warp_bar[max_threads / 32];
inline Barrier block_bar;
inline unsigned progress = 0;

inline void wait_at(Barrier& b, int size) {
  const unsigned g = b.generation;
  if (++b.arrived == size) {
    b.arrived = 0;
    ++b.generation;
    ++progress;
    return;
  }
  while (b.generation == g) tf_sim_switch(&fiber_sp[current], scheduler_sp);
}

inline void warp_sync() { wait_at(warp_bar[current >> 5], 32); }

// One block of `threads` lanes through `fn`; aborts when a sweep finds every waiting lane stuck.
inline void run_block(int threads, void (*fn)()) {
  if (!stacks) stacks = static_cast<unsigned char*>(std::malloc((size_t)max_threads * stack_bytes));
  body = fn;
  dim_at = {(unsigned)threads, 1, 1};
  for (int i = 0; i < threads; ++i) {
    finished[i] = false;
    fiber_sp[i] = prepare(i);
    lane_at[i] = {(unsigned)i, 0, 0};
  }
  for (auto& b : warp_bar) b = {};
  block_bar = {};
  for (;;) {
    bool all = true;
    const unsigned before = progress;
    int done = 0;
    for (int i = 0; i < threads; ++i) {
      if (finished[i]) {
        ++done;
        continue;
      }
      all = false;
      current = i;
      tf_sim_switch(&scheduler_sp, fiber_sp[i]);
      if (finished[i]) ++progress;
    }
    if (all) return;
    if (progress == before) std::abort();
  }
}

// Per-warp exchange slots for the collective instructions.
struct Slots {
  uint32_t a[32][4];
  uint32_t b[32][2];
  unsigned addr[32];
  float f[32];
};
inline Slots slots[max_threads / 32];

}  // namespace sim

#define threadIdx (sim::lane_at[sim::current])
#define blockIdx (sim::block_at)
#define blockDim (sim::dim_at)

struct __nv_bfloat16 {
  uint16_t x;
};
struct __nv_bfloat162 {
  __nv_bfloat16 x, y;
};
struct float2 {
  float x, y;
};
struct __half2 {
  uint16_t x, y;
};
struct __half2_raw {
  uint16_t x, y;
};
enum __nv_fp8_interpretation_t { __NV_E4M3, __NV_E5M2 };
__half2_raw __nv_cvt_fp8x2_to_halfraw2(uint16_t, __nv_fp8_interpretation_t);
float2 __half22float2(__half2);

inline float tf_sim_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t tf_sim_word(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
inline float tf_sim_bf(uint16_t h) { return tf_sim_bits((uint32_t)h << 16); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  uint32_t u = tf_sim_word(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return {(uint16_t)((u >> 16) | 0x40)};
  u += 0x7fffu + ((u >> 16) & 1u);
  return {(uint16_t)(u >> 16)};
}
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return {__float2bfloat16_rn(a), __float2bfloat16_rn(b)}; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }

template <class T>
inline T __shfl_xor_sync(unsigned, T v, int mask) {
  static_assert(sizeof(T) == 4, "32-bit shuffles only");
  sim::Slots& s = sim::slots[sim::current >> 5];
  const int lane = sim::current & 31;
  std::memcpy(&s.f[lane], &v, 4);
  sim::warp_sync();
  T out;
  std::memcpy(&out, &s.f[lane ^ mask], 4);
  sim::warp_sync();
  return out;
}

namespace tf_common {
inline uint32_t smem(const void* p) {
  return (uint32_t)(static_cast<const unsigned char*>(p) - sim::shared);
}
inline void cp16z(void* dst, const void* src, bool read) {
  if (read)
    std::memcpy(dst, src, 16);
  else
    std::memset(dst, 0, 16);
}
inline void cp_commit() {}
template <int N>
inline void cp_wait() {}
}  // namespace tf_common

namespace qmm_frag {
// ldmatrix .x4: lane L names row L % 8 of matrix L / 8; register i gets matrix i's row L / 4, cols 2 (L % 4) + {0, 1}.
inline void ldmatrix_any(uint32_t* r, unsigned a, bool trans) {
  sim::Slots& s = sim::slots[sim::current >> 5];
  const int lane = sim::current & 31;
  s.addr[lane] = a;
  sim::warp_sync();
  for (int i = 0; i < 4; ++i) {
    if (!trans) {
      std::memcpy(&r[i], sim::shared + s.addr[8 * i + lane / 4] + 4 * (lane % 4), 4);
    } else {
      uint16_t lo, hi;
      std::memcpy(&lo, sim::shared + s.addr[8 * i + 2 * (lane % 4)] + 2 * (lane / 4), 2);
      std::memcpy(&hi, sim::shared + s.addr[8 * i + 2 * (lane % 4) + 1] + 2 * (lane / 4), 2);
      r[i] = (uint32_t)lo | ((uint32_t)hi << 16);
    }
  }
  sim::warp_sync();
}
inline void ldmatrix4(uint32_t* r, unsigned a) { ldmatrix_any(r, a, false); }
inline void ldmatrix4t(uint32_t* r, unsigned a) { ldmatrix_any(r, a, true); }
}  // namespace qmm_frag

namespace glm_router {
// mma.m16n8k16 bf16 -> fp32: each lane's four outputs from the warp's fragments, k ascending through one fused chain.
inline void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  sim::Slots& s = sim::slots[sim::current >> 5];
  const int lane = sim::current & 31;
  for (int i = 0; i < 4; ++i) s.a[lane][i] = a[i];
  for (int i = 0; i < 2; ++i) s.b[lane][i] = b[i];
  sim::warp_sync();
  auto A = [&](int row, int k) {
    const int holder = (row & 7) * 4 + (k & 7) / 2, reg = (row >> 3) + 2 * (k >> 3);
    return tf_sim_bf((uint16_t)(s.a[holder][reg] >> (16 * (k & 1))));
  };
  auto B = [&](int k, int col) {
    const int holder = col * 4 + (k & 7) / 2, reg = k >> 3;
    return tf_sim_bf((uint16_t)(s.b[holder][reg] >> (16 * (k & 1))));
  };
  const int g = lane >> 2, q = lane & 3;
  float d[4];
  for (int e = 0; e < 4; ++e) {
    const int row = g + (e >> 1) * 8, col = 2 * q + (e & 1);
    float acc = c[e];
    for (int k = 0; k < 16; ++k) acc = std::fma(A(row, k), B(k, col), acc);
    d[e] = acc;
  }
  sim::warp_sync();
  for (int e = 0; e < 4; ++e) c[e] = d[e];
}
}  // namespace glm_router

namespace glm_triton {
inline float exp_approx(float x) { return std::exp2(__fmul_rn(x, 0x1.715476p+0f)); }
}  // namespace glm_triton

inline void __syncthreads() { sim::wait_at(sim::block_bar, (int)sim::dim_at.x); }
