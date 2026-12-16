// Host execution of generated Metal bodies: one OS thread per Metal thread, real barriers, shuffles and atomics.
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#undef isnan
#undef isfinite
namespace q4cv_rt {
using uint = unsigned;
using ushort = uint16_t;
using ulong = uint64_t;
struct uint2 { uint x, y; };
struct atomic_uint { uint v; };
constexpr int memory_order_relaxed = __ATOMIC_RELAXED;
inline void atomic_store_explicit(atomic_uint* a, uint x, int) { __atomic_store_n(&a->v, x, __ATOMIC_RELAXED); }
inline uint atomic_load_explicit(atomic_uint* a, int) { return __atomic_load_n(&a->v, __ATOMIC_RELAXED); }
inline uint atomic_fetch_add_explicit(atomic_uint* a, uint x, int) {
  return __atomic_fetch_add(&a->v, x, __ATOMIC_RELAXED);
}
namespace mem_flags { constexpr int mem_threadgroup = 1; }

// The test injects the oracle's exp and log, so the contract isolates kernel order and rounding from libm.
inline float (*math_exp)(float) = nullptr;
inline float (*math_log)(float) = nullptr;
namespace metal {
inline float exp(float x) { return math_exp(x); }
inline float log(float x) { return math_log(x); }
}

template <class T, class X> T as_type(X x) {
  static_assert(sizeof(T) == sizeof(X));
  T out;
  memcpy(&out, &x, sizeof(T));
  return out;
}
inline bool isnan(float x) { return (as_type<uint>(x) & 0x7fffffffu) > 0x7f800000u; }
inline bool isfinite(float x) { return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u; }
inline uint min(uint a, uint b) { return a < b ? a : b; }
inline uint max(uint a, uint b) { return a > b ? a : b; }
inline float min(float a, float b) { return fminf(a, b); }
inline float max(float a, float b) { return fmaxf(a, b); }
inline uint clz(uint x) { return x == 0u ? 32u : uint(__builtin_clz(x)); }

// Metal's float to bfloat conversion: round to nearest even; a NaN keeps its sign and payload, quieted.
struct bfloat {
  uint16_t bits;
  bfloat() = default;
  explicit bfloat(float value) {
    const uint u = as_type<uint>(value);
    bits = isnan(value) ? uint16_t((u >> 16) | 0x40u) : uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  operator float() const { return as_type<float>(uint(bits) << 16); }
};
static_assert(sizeof(bfloat) == 2);

// A barrier over the threads still running: a returned thread leaves, so the others are never held for it.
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

// One threadgroup: its barrier, one barrier and exchange row per simdgroup, and poisoned threadgroup memory.
struct Group {
  Barrier all;
  Barrier simd[32];
  uint64_t slots[32][32];
  alignas(16) unsigned char arena[16384];
};
struct Lane {
  Group* g;
  uint tid, lane, sg;
  size_t cursor;
};
inline thread_local Lane here{};

template <class T> T* tg_array(size_t n) {
  const size_t at = (here.cursor + alignof(T) - 1) & ~(alignof(T) - 1);
  here.cursor = at + n * sizeof(T);
  if (here.cursor > sizeof(here.g->arena)) abort();
  return reinterpret_cast<T*>(here.g->arena + at);
}
inline void threadgroup_barrier(int) { here.g->all.wait(); }
template <class T> T simd_shuffle_xor(T x, ushort off) {
  static_assert(sizeof(T) <= 8);
  uint64_t raw = 0;
  memcpy(&raw, &x, sizeof(T));
  here.g->slots[here.sg][here.lane] = raw;
  here.g->simd[here.sg].wait();
  raw = here.g->slots[here.sg][here.lane ^ off];
  here.g->simd[here.sg].wait();
  T out;
  memcpy(&out, &raw, sizeof(T));
  return out;
}

template <class F> struct Start {
  Group* g;
  uint t;
  F* body;
  static void* run(void* p) {
    const Start* s = static_cast<const Start*>(p);
    here = Lane{s->g, s->t, s->t % 32u, s->t / 32u, 0};
    (*s->body)(s->t, s->t % 32u, s->t / 32u);
    s->g->simd[s->t / 32u].leave();
    s->g->all.leave();
    return nullptr;
  }
};

// Runs `threads` Metal threads of one threadgroup to completion; the arena starts as 0xA5 bytes each time.
template <class F> void run_group(uint threads, F body) {
  if (threads == 0u || threads > 1024u) abort();
  Group* g = static_cast<Group*>(calloc(1, sizeof(Group)));
  Start<F>* starts = static_cast<Start<F>*>(calloc(threads, sizeof(Start<F>)));
  pthread_t* pool = static_cast<pthread_t*>(calloc(threads, sizeof(pthread_t)));
  if (g == nullptr || starts == nullptr || pool == nullptr) abort();
  memset(g->arena, 0xA5, sizeof(g->arena));
  g->all.init(int(threads));
  for (uint s = 0; s < 32u; ++s) g->simd[s].init(s * 32u < threads ? int(min(32u, threads - s * 32u)) : 0);
  for (uint t = 0; t < threads; ++t) {
    starts[t] = Start<F>{g, t, &body};
    if (pthread_create(&pool[t], nullptr, &Start<F>::run, &starts[t]) != 0) abort();
  }
  for (uint t = 0; t < threads; ++t) pthread_join(pool[t], nullptr);
  g->all.done();
  for (auto& b : g->simd) b.done();
  free(pool);
  free(starts);
  free(g);
}
}  // namespace q4cv_rt
