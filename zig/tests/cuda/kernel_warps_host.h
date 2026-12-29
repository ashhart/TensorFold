// CUDA kernels on the host with warps: a block's threads as fibers that meet at barriers and at a warp's shuffles.

// A lane that misses a shuffle the others wait in, or a thread that misses a barrier for good, ends the run as stuck.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <algorithm>
#include <cmath>
#include <vector>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static          // one for all fibers; what a block leaves is there for the next one
using std::isfinite;
using std::max;
using std::min;
struct int2 { int x, y; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(16) uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct Dim { int x, y, z; };
inline Dim blockIdx, threadIdx, blockDim, gridDim;

namespace warps {
constexpr int MOST = 1024, STACK = 1 << 15;
enum State { RUN, WARP, BLOCK, DONE };
inline State state[MOST];
inline std::vector<char> stacks;
inline void (*body)(void*);
inline void* arg;
inline int now;
inline uint64_t slot[2][MOST];     // a shuffle's values; a lane writes the next one while others read this one
inline int turn[MOST];

inline void* sp[MOST];
inline void* home;
extern "C" void tf_warps_switch(void** from, void* to);
#if defined(__x86_64__)
constexpr int KEPT = 8, BACK = 6;     // words a switch leaves on the stack, and the one it returns to
asm(R"(
.text
.weak tf_warps_switch
.type tf_warps_switch, @function
tf_warps_switch:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, (%rdi)
    movq %rsi, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
)");
#elif defined(__aarch64__)
constexpr int KEPT = 20, BACK = 11;
asm(R"(
.text
.weak tf_warps_switch
.type tf_warps_switch, %function
tf_warps_switch:
    sub sp, sp, #160
    stp x19, x20, [sp]
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    stp d8, d9, [sp, #96]
    stp d10, d11, [sp, #112]
    stp d12, d13, [sp, #128]
    stp d14, d15, [sp, #144]
    mov x9, sp
    str x9, [x0]
    mov sp, x1
    ldp x19, x20, [sp]
    ldp x21, x22, [sp, #16]
    ldp x23, x24, [sp, #32]
    ldp x25, x26, [sp, #48]
    ldp x27, x28, [sp, #64]
    ldp x29, x30, [sp, #80]
    ldp d8, d9, [sp, #96]
    ldp d10, d11, [sp, #112]
    ldp d12, d13, [sp, #128]
    ldp d14, d15, [sp, #144]
    add sp, sp, #160
    ret
)");
#else
#error "no switch between fibers for this machine"
#endif
inline void leave() { tf_warps_switch(&sp[now], home); }
inline void enter(int t) { tf_warps_switch(&home, sp[t]); }
inline void first() { body(arg); state[now] = DONE; leave(); }
inline void make(int t) {
    uintptr_t top = (reinterpret_cast<uintptr_t>(stacks.data()) + static_cast<size_t>(t + 1) * STACK) & ~uintptr_t(15);
    void** p = reinterpret_cast<void**>(top) - KEPT;
    std::fill(p, p + KEPT, nullptr);
    p[BACK] = reinterpret_cast<void*>(&first);
    sp[t] = p;
}

inline void wait(State s) { state[now] = s; leave(); }

// One block of N threads; false: it can not go on.
inline bool block(int N) {
    stacks.resize(static_cast<size_t>(MOST) * STACK);
    for (int t = 0; t < N; ++t) { make(t); state[t] = RUN; turn[t] = 0; }
    for (;;) {
        for (int t = 0; t < N; ++t) if (state[t] == RUN) {
            now = t;
            threadIdx = {t, 0, 0};
            enter(t);
        }
        bool moved = false;
        int blocked = 0, done = 0;
        for (int w = 0; w < N; w += 32) {
            const int end = std::min(N, w + 32);
            int in = 0;
            for (int t = w; t < end; ++t) { in += state[t] == WARP; blocked += state[t] == BLOCK; done += state[t] == DONE; }
            if (in == end - w) { for (int t = w; t < end; ++t) state[t] = RUN; moved = true; }
        }
        if (done == N) return true;
        if (!moved && blocked + done == N) { for (int t = 0; t < N; ++t) if (state[t] == BLOCK) state[t] = RUN; moved = true; }
        if (!moved) return false;
    }
}

template <typename T> inline T from(T v, int lane) {
    static_assert(sizeof(T) <= 8, "a shuffled value");
    const int t = now, i = turn[t]++ & 1;
    uint64_t raw = 0;
    memcpy(&raw, &v, sizeof(T));
    slot[i][t] = raw;
    wait(WARP);
    const int src = (t & ~31) + lane;
    memcpy(&v, &slot[i][src], sizeof(T));
    return v;
}

inline bool stuck = false;
// A launch: every block of the grid, its order turned around by `mix` (0: as numbered).
template <typename F> void launch(int gx, int gy, int threads, unsigned mix, F f) {
    gridDim = {gx, gy, 1};
    blockDim = {threads, 1, 1};
    body = [](void* a) { (*static_cast<F*>(a))(); };
    arg = &f;
    std::vector<int> order(static_cast<size_t>(gx) * gy);
    for (size_t i = 0; i < order.size(); ++i) order[i] = static_cast<int>(i);
    for (size_t i = order.size(); mix && i > 1; --i) { mix = mix * 1664525u + 1013904223u; std::swap(order[i - 1], order[(mix >> 8) % i]); }
    for (int b : order) {
        blockIdx = {b % gx, b / gx, 0};
        if (!block(threads)) stuck = true;
    }
}
}  // namespace warps

inline void __syncthreads() { warps::wait(warps::BLOCK); }
inline void __threadfence() {}
template <typename T> inline T __shfl_xor_sync(unsigned, T v, int o) { return warps::from(v, (warps::now & 31) ^ o); }
template <typename T> inline T __shfl_sync(unsigned, T v, int lane) { return warps::from(v, lane & 31); }
template <typename T> inline T __shfl_up_sync(unsigned, T v, int o) {
    const int lane = warps::now & 31;
    return warps::from(v, lane >= o ? lane - o : lane);
}
inline unsigned __match_any_sync(unsigned, int v) {
    const int t = warps::now, i = warps::turn[t] & 1;
    (void)warps::from(v, 0);
    unsigned same = 0;
    for (int l = 0; l < 32; ++l) {
        int o;
        memcpy(&o, &warps::slot[i][(t & ~31) + l], sizeof o);
        if (o == v) same |= 1u << l;
    }
    return same;
}
inline int atomicAdd(int* p, int v) { const int old = *p; *p += v; return old; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __ffs(int v) { return __builtin_ffs(v); }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename A, typename B> inline A tf_bits(B b) { A a; static_assert(sizeof a == sizeof b, "bits"); memcpy(&a, &b, sizeof a); return a; }
inline float __uint_as_float(unsigned v) { return tf_bits<float>(v); }
inline float __int_as_float(int v) { return tf_bits<float>(v); }
inline unsigned __float_as_uint(float v) { return tf_bits<unsigned>(v); }
inline int __float_as_int(float v) { return tf_bits<int>(v); }
inline double __longlong_as_double(long long v) { return tf_bits<double>(v); }
