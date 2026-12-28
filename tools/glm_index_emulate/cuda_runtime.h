// Host stand-ins for the CUDA names glm_index_*.cuh use: cooperative fibers per block on x86_64/aarch64, OS threads elsewhere.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#if (defined(__x86_64__) || defined(__aarch64__)) && !defined(_WIN32)
#define EMU_USE_FIBERS 1
#else
#define EMU_USE_FIBERS 0
#include <atomic>
#include <barrier>
#endif
#define __global__
#define __device__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __restrict__
#define __launch_bounds__(x)
#define __shared__ static
#define __align__(x) __attribute__((aligned(x)))
struct dim3 { unsigned x, y, z; };
struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
#if EMU_USE_FIBERS
inline dim3 threadIdx, blockIdx, blockDim;
extern "C" void emu_fiber_switch(void** from_sp, void* to_sp);
namespace emu {
inline constexpr int MAX_THREADS = 1024;
inline constexpr size_t STACK_BYTES = 65536;
enum State : uint8_t { RUN = 0, AT_BLOCK_BAR = 1, DONE = 2 };
inline void* main_sp = nullptr;
inline void* fiber_sp[MAX_THREADS];
inline State state[MAX_THREADS];
inline int cur = -1;
inline int warp_base = 0;
inline uint32_t warp_run_mask = 0;
inline uint32_t warp_bar_mask = 0;
inline uint32_t xbuf[MAX_THREADS];
inline const void* pbuf[MAX_THREADS];

inline void switch_to_next_in_warp(int from) {
  if (warp_run_mask == 0) {
    if (warp_bar_mask != 0) {
      warp_run_mask = warp_bar_mask;
      warp_bar_mask = 0;
    } else {
      cur = -1;
      emu_fiber_switch(&fiber_sp[from], main_sp);
      return;
    }
  }
  const int next = warp_base + __builtin_ctz(warp_run_mask);
  if (next == from) return;
  cur = next;
  threadIdx.x = (unsigned)next;
  emu_fiber_switch(&fiber_sp[from], fiber_sp[next]);
}

inline void yield_warp() {
  const int from = cur;
  const uint32_t bit = 1u << (from - warp_base);
  warp_run_mask &= ~bit;
  warp_bar_mask |= bit;
  switch_to_next_in_warp(from);
}

inline void yield_block() {
  const int from = cur;
  const uint32_t bit = 1u << (from - warp_base);
  warp_run_mask &= ~bit;
  state[from] = AT_BLOCK_BAR;
  switch_to_next_in_warp(from);
}

[[noreturn]] inline void finish_fiber() {
  const int from = cur;
  const uint32_t bit = 1u << (from - warp_base);
  warp_run_mask &= ~bit;
  state[from] = DONE;
  switch_to_next_in_warp(from);
  __builtin_unreachable();
}
}  // namespace emu
inline void __syncthreads() { emu::yield_block(); }
inline void warp_sync() { emu::yield_warp(); }
inline int atomicAdd(int* p, int v) { const int old = *p; *p = old + v; return old; }
inline int atomicMax(int* p, int v) { const int old = *p; if (v > old) *p = v; return old; }
#else
inline thread_local dim3 threadIdx, blockIdx, blockDim;
namespace emu {
inline std::barrier<>* block_bar;
inline std::barrier<>* warp_bar[32];
inline uint32_t xbuf[1024];
inline const void* pbuf[1024];
}  // namespace emu
inline void __syncthreads() { emu::block_bar->arrive_and_wait(); }
inline void warp_sync() { emu::warp_bar[threadIdx.x >> 5]->arrive_and_wait(); }
inline int atomicAdd(int* p, int v) { return std::atomic_ref<int>(*p).fetch_add(v); }
inline int atomicMax(int* p, int v) {
  std::atomic_ref<int> a(*p);
  int old = a.load();
  while (old < v && !a.compare_exchange_weak(old, v)) {}
  return old;
}
#endif
template <class T, class Fn>
inline T shuffle(T v, Fn src_of) {
  const int t = (int)threadIdx.x, l = t & 31, base = t - l;
  uint32_t w;
  std::memcpy(&w, &v, 4);
  emu::xbuf[t] = w;
  warp_sync();
  const int s = src_of(l);
  std::memcpy(&v, &emu::xbuf[base + (s >= 0 ? s : l)], 4);
  warp_sync();
  return v;
}
inline int __shfl_up_sync(unsigned, int v, int d) {
  return shuffle(v, [d](int l) { return l >= d ? l - d : -1; });
}
inline float __shfl_xor_sync(unsigned, float v, int o) {
  return shuffle(v, [o](int l) { return l ^ o; });
}
// the warp votes glm_index_decode.cuh takes: every lane of the warp calls them, as on the device
inline unsigned __ballot_sync(unsigned, int pred) {
  const int t = (int)threadIdx.x, l = t & 31, base = t - l;
  emu::xbuf[t] = pred ? 1u : 0u;
  warp_sync();
  unsigned m = 0;
  for (int i = 0; i < 32; i++) m |= emu::xbuf[base + i] ? 1u << i : 0u;
  warp_sync();
  return m;
}
inline int __any_sync(unsigned mask, int pred) { return __ballot_sync(mask, pred) != 0; }
inline unsigned __match_any_sync(unsigned, int v) {
  const int t = (int)threadIdx.x, l = t & 31, base = t - l;
  emu::xbuf[t] = (uint32_t)v;
  warp_sync();
  unsigned m = 0;
  for (int i = 0; i < 32; i++) m |= emu::xbuf[base + i] == (uint32_t)v ? 1u << i : 0u;
  warp_sync();
  return m;
}
inline int __popc(unsigned x) { return __builtin_popcount(x); }
inline int __ffs(int x) { return __builtin_ffs(x); }
inline int __float_as_int(float f) { int i; std::memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; std::memcpy(&f, &i, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __expf(float f) { return std::exp(f); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
#ifdef __APPLE__
// glibc's sincosf, which Apple's libm does not declare (model and kernel both turn through it, so they stay equal)
inline void sincosf(float x, float* s, float* c) {
  *s = std::sin(x);
  *c = std::cos(x);
}
#endif
using std::fmaxf;
using std::max;
using std::min;
