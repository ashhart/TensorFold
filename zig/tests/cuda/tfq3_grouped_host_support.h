// Host execution of TFQ3 CUDA bodies: one OS thread per CUDA thread, real block and warp barriers and shuffles.
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define __device__
#define __global__
#define __forceinline__ inline
#define __restrict__ __restrict
#define __shared__ static

namespace tq3h {
template <class T, class X> T bits_as(X x) {
  static_assert(sizeof(T) == sizeof(X));
  T out;
  memcpy(&out, &x, sizeof(T));
  return out;
}

// The test injects the oracle's exp, so the contract isolates the kernels' order and rounding from libm.
inline float (*math_exp)(float) = nullptr;

struct Barrier {
  pthread_mutex_t mu;
  pthread_cond_t cv;
  int live, arrived;
  uint64_t gen;
  void init(int n) {
    pthread_mutex_init(&mu, nullptr);
    pthread_cond_init(&cv, nullptr);
    live = n;
    arrived = 0;
    gen = 0;
  }
  void done() {
    pthread_cond_destroy(&cv);
    pthread_mutex_destroy(&mu);
  }
  void release() {
    arrived = 0;
    ++gen;
    pthread_cond_broadcast(&cv);
  }
  void wait() {
    pthread_mutex_lock(&mu);
    const uint64_t at = gen;
    if (++arrived >= live) {
      release();
    } else {
      while (gen == at) pthread_cond_wait(&cv, &mu);
    }
    pthread_mutex_unlock(&mu);
  }
  void leave() {
    pthread_mutex_lock(&mu);
    --live;
    if (arrived > 0 && arrived >= live) release();
    pthread_mutex_unlock(&mu);
  }
};

// One block: its barrier, and per warp a barrier, a shuffle row and the m16n8k16 fragment registers of each lane.
struct Block {
  Barrier all;
  Barrier warp[32];
  uint64_t shfl[32][32];
  uint32_t frag_a[32][32][4];
  uint32_t frag_b[32][32][2];
};
struct Dim3 {
  uint32_t x, y, z;
};
struct Lane {
  Block* blk;
  uint32_t warp, lane;
};
inline thread_local Lane here{};
}  // namespace tq3h

inline thread_local tq3h::Dim3 threadIdx{}, blockIdx{};

struct __half {
  uint16_t bits;
};
struct __half2 {
  __half x, y;
};
struct __nv_bfloat16 {
  uint16_t bits;
};
struct float2 {
  float x, y;
};
struct float4 {
  float x, y, z, w;
};
struct uint2 {
  uint32_t x, y;
};
struct uint4 {
  uint32_t x, y, z, w;
};
struct int2 {
  int x, y;
};
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }
template <class T> T __ldg(const T* p) { return *p; }
inline float __expf(float x) { return tq3h::math_exp(x); }

inline float __half2float(__half h) { return float(tq3h::bits_as<_Float16>(h.bits)); }
inline __half __float2half(float f) { return {tq3h::bits_as<uint16_t>(_Float16(f))}; }
inline __half __float2half_rz(float f) {
  _Float16 h = _Float16(f);
  if (fabsf(float(h)) > fabsf(f)) h = tq3h::bits_as<_Float16>(uint16_t(tq3h::bits_as<uint16_t>(h) - 1u));
  return {tq3h::bits_as<uint16_t>(h)};
}
inline float2 __half22float2(__half2 h) { return {__half2float(h.x), __half2float(h.y)}; }

// __hfma2's one rounding: the exact a * b + c, held to odd in double, so the half rounding is not a second one.
inline __half hfma(__half a, __half b, __half c) {
  const double p = double(__half2float(a)) * double(__half2float(b));
  const double q = double(__half2float(c));
  double s = p + q;
  const double v = s - q;
  const double err = (p - v) + (q - (s - v));
  if (err != 0.0 && (tq3h::bits_as<uint64_t>(s) & 1u) == 0u) s = nextafter(s, err > 0.0 ? INFINITY : -INFINITY);
  return {tq3h::bits_as<uint16_t>(_Float16(s))};
}
inline __half2 __hfma2(__half2 a, __half2 b, __half2 c) { return {hfma(a.x, b.x, c.x), hfma(a.y, b.y, c.y)}; }

inline float __bfloat162float(__nv_bfloat16 b) { return tq3h::bits_as<float>(uint32_t(b.bits) << 16); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) {
  const uint32_t u = tq3h::bits_as<uint32_t>(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return {uint16_t((u >> 16) | 0x40u)};
  return {uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16)};
}
inline __nv_bfloat16 __float2bfloat16(float f) { return __float2bfloat16_rn(f); }
inline __nv_bfloat16 __float2bfloat16_rz(float f) { return {uint16_t(tq3h::bits_as<uint32_t>(f) >> 16)}; }

inline void __syncthreads() { tq3h::here.blk->all.wait(); }
inline void __syncwarp() { tq3h::here.blk->warp[tq3h::here.warp].wait(); }
template <class T> T __shfl_xor_sync(unsigned, T x, int off) {
  static_assert(sizeof(T) <= 8);
  tq3h::Block* b = tq3h::here.blk;
  const uint32_t w = tq3h::here.warp, l = tq3h::here.lane;
  uint64_t raw = 0;
  memcpy(&raw, &x, sizeof(T));
  b->shfl[w][l] = raw;
  b->warp[w].wait();
  raw = b->shfl[w][l ^ uint32_t(off)];
  b->warp[w].wait();
  T out;
  memcpy(&out, &raw, sizeof(T));
  return out;
}

namespace qmm_frag {
// IEEE binary128 for the one rounding below: Clang has __float128 on x86_64 only; aarch64 Linux's long double is it.
#if defined(__x86_64__)
using quad = __float128;
#else
using quad = long double;
static_assert(LDBL_MANT_DIG == 113, "the host mma oracle sums in IEEE binary128, which this target has no type for");
#endif

inline float frag_half(uint32_t reg, uint32_t k) { return __half2float({uint16_t(k & 1u ? reg >> 16 : reg)}); }

// mma.sync m16n8k16 row.col f32.f16.f16.f32 by its PTX fragment layout: one rounding of the exact sum per call.
inline void mma_f16_v(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  tq3h::Block* blk = tq3h::here.blk;
  const uint32_t w = tq3h::here.warp, l = tq3h::here.lane;
  memcpy(blk->frag_a[w][l], a, sizeof(a));
  memcpy(blk->frag_b[w][l], b, sizeof(b));
  blk->warp[w].wait();
  const uint32_t g = l >> 2, t = (l & 3u) * 2u;
  for (uint32_t i = 0; i < 4u; ++i) {
    const uint32_t row = g + (i >= 2u ? 8u : 0u), col = t + (i & 1u);
    quad s = d[i];
    for (uint32_t k = 0; k < 16u; ++k) {
      const uint32_t a_reg = (row >= 8u ? 1u : 0u) + (k >= 8u ? 2u : 0u);
      const float av = frag_half(blk->frag_a[w][(row & 7u) * 4u + (k & 7u) / 2u][a_reg], k);
      const float bv = frag_half(blk->frag_b[w][col * 4u + (k & 7u) / 2u][k >= 8u ? 1u : 0u], k);
      s += quad(av) * quad(bv);
    }
    d[i] = float(s);
  }
  blk->warp[w].wait();
}
}  // namespace qmm_frag

namespace tq3h {
template <class F> struct Start {
  Block* blk;
  uint32_t t;
  Dim3 block;
  F* body;
  static void* run(void* p) {
    const Start* s = static_cast<const Start*>(p);
    here = Lane{s->blk, s->t / 32u, s->t % 32u};
    threadIdx = Dim3{s->t, 0u, 0u};
    blockIdx = s->block;
    (*s->body)();
    s->blk->warp[s->t / 32u].leave();
    s->blk->all.leave();
    return nullptr;
  }
};

// Runs one block of `threads` CUDA threads to completion; blocks of a launch run one after another.
template <class F> void run_block(Dim3 block, uint32_t threads, F body) {
  if (threads == 0u || threads > 1024u) abort();
  Block* blk = static_cast<Block*>(calloc(1, sizeof(Block)));
  Start<F>* starts = static_cast<Start<F>*>(calloc(threads, sizeof(Start<F>)));
  pthread_t* pool = static_cast<pthread_t*>(calloc(threads, sizeof(pthread_t)));
  if (blk == nullptr || starts == nullptr || pool == nullptr) abort();
  blk->all.init(int(threads));
  for (uint32_t w = 0; w < 32u; ++w) blk->warp[w].init(w * 32u < threads ? int(min(32u, threads - w * 32u)) : 0);
  for (uint32_t t = 0; t < threads; ++t) {
    starts[t] = Start<F>{blk, t, block, &body};
    if (pthread_create(&pool[t], nullptr, &Start<F>::run, &starts[t]) != 0) abort();
  }
  for (uint32_t t = 0; t < threads; ++t) pthread_join(pool[t], nullptr);
  blk->all.done();
  for (auto& b : blk->warp) b.done();
  free(pool);
  free(starts);
  free(blk);
}

template <class F> void run_grid(uint32_t gx, uint32_t gy, uint32_t threads, F body) {
  for (uint32_t y = 0; y < gy; ++y)
    for (uint32_t x = 0; x < gx; ++x) run_block(Dim3{x, y, 0u}, threads, body);
}
}  // namespace tq3h
