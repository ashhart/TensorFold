// Host CUDA builtins: every thread of a block is a fiber, and barriers and shuffles need all of their threads.
#pragma once

#define _XOPEN_SOURCE 700
#define _DARWIN_C_SOURCE
#include <fenv.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ucontext.h>

#include <algorithm>
#include <random>
#include <vector>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#include <sanitizer/common_interface_defs.h>
#define FIBER_ASAN 1
#endif
#endif

#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static

struct Dim { unsigned x, y, z; };
struct uint2 { unsigned x, y; };
struct uint4 { unsigned x, y, z, w; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
struct __half { uint16_t bits; };
struct __nv_bfloat16 { uint16_t bits; };
static Dim threadIdx, blockIdx, gridDim, blockDim;

template <class T, class U> static T bits_as(U v) {
    static_assert(sizeof(T) == sizeof(U));
    T out;
    memcpy(&out, &v, sizeof(T));
    return out;
}
static float2 make_float2(float x, float y) { return {x, y}; }
static float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
static uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
template <class T> static T __ldg(const T* p) {
    if (reinterpret_cast<uintptr_t>(p) % sizeof(T)) abort();
    return *p;
}
static float __uint_as_float(unsigned v) { return bits_as<float>(v); }
static unsigned __float_as_uint(float v) { return bits_as<unsigned>(v); }
static float __fadd_rn(float a, float b) { return a + b; }
static double __dadd_ru(double a, double b) {
    const int prev = fegetround();
    fesetround(FE_UPWARD);
    volatile double va = a;
    volatile double vb = b;
    volatile double out = va + vb;
    fesetround(prev);
    return out;
}
static float __fmul_rn(float a, float b) { return a * b; }
static float __fdiv_rn(float a, float b) { return a / b; }
static float __fsqrt_rn(float v) { return sqrtf(v); }
static float __half2float(__half h) { return float(bits_as<_Float16>(h.bits)); }
static __half __float2half_rn(float f) { return {bits_as<uint16_t>(_Float16(f))}; }
static float __bfloat162float(__nv_bfloat16 b) { return bits_as<float>(unsigned(b.bits) << 16); }
static uint16_t __bfloat16_as_ushort(__nv_bfloat16 b) { return b.bits; }
static __nv_bfloat16 __float2bfloat16_rn(float f) {
    const unsigned u = bits_as<unsigned>(f);
    return {uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16)};
}

namespace fiber {
constexpr int max_threads = 1024;
static int threads = 128;
constexpr size_t stack_bytes = 64 << 10;
enum State { ready, at_warp, at_block, done };
static ucontext_t home, ctx[max_threads];
static std::vector<char> stacks[max_threads];
static State state[max_threads];
static int now;
static unsigned turn[max_threads];
static uint32_t cells[max_threads][2][6];
static void (*body)();
static const void* home_stack;
static size_t home_size;

static void enter(void** fake, const void* stack, size_t size) {
#ifdef FIBER_ASAN
    __sanitizer_start_switch_fiber(fake, stack, size);
#else
    (void)fake, (void)stack, (void)size;
#endif
}
static void entered(void* fake, const void** stack, size_t* size) {
#ifdef FIBER_ASAN
    __sanitizer_finish_switch_fiber(fake, stack, size);
#else
    (void)fake, (void)stack, (void)size;
#endif
}
static void wait(State s) {
    const int me = now;
    state[me] = s;
    void* fake = nullptr;
    enter(&fake, home_stack, home_size);
    swapcontext(&ctx[me], &home);
    entered(fake, &home_stack, &home_size);
}
static void start() {
    entered(nullptr, &home_stack, &home_size);
    body();
    state[now] = done;
    enter(nullptr, home_stack, home_size);
    swapcontext(&ctx[now], &home);
}
static bool all(int first, int count, State s) {
    for (int i = first; i < first + count; ++i) if (state[i] != s) return false;
    return true;
}
static void init_fiber(int t) {
    stacks[t].resize(stack_bytes);
    getcontext(&ctx[t]);
    ctx[t].uc_stack.ss_sp = stacks[t].data();
    ctx[t].uc_stack.ss_size = stack_bytes;
    ctx[t].uc_link = nullptr;
    makecontext(&ctx[t], start, 0);
    state[t] = ready;
    turn[t] = 0;
}
static void block(void (*f)()) {
    threads = int(blockDim.x);
    if (threads % 32 || threads > max_threads) abort();
    body = f;
    for (int t = 0; t < threads; ++t) init_fiber(t);
    for (unsigned round = 0; !all(0, threads, done); ++round) {
        // Alternate the order so a missing barrier reads stale or overwritten shared memory in one direction.
        for (int i = 0; i < threads; ++i) {
            const int t = round & 1 ? threads - 1 - i : i;
            if (state[t] != ready) continue;
            now = t;
            threadIdx = {unsigned(t), 0, 0};
            void* fake = nullptr;
            enter(&fake, stacks[t].data(), stack_bytes);
            swapcontext(&home, &ctx[t]);
            entered(fake, nullptr, nullptr);
        }
        bool moved = false;
        for (int w = 0; w * 32 < threads; ++w) if (all(w * 32, 32, at_warp)) {
            std::fill(state + w * 32, state + w * 32 + 32, ready);
            moved = true;
        }
        // An exited thread leaves the block barrier, as on the device; a warp operation still needs all 32.
        if (!moved && !all(0, threads, done)) {
            for (int t = 0; t < threads; ++t) if (state[t] != at_block && state[t] != done) {
                fprintf(stderr, "threads diverged at a barrier or shuffle\n");
                abort();
            }
            for (int t = 0; t < threads; ++t) if (state[t] == at_block) state[t] = ready;
        }
    }
}
// Publishes this lane's words and returns their slot once all 32 lanes have published.
static unsigned share(const uint32_t* v, int count) {
    const unsigned slot = turn[now]++ & 1;
    memcpy(cells[now][slot], v, size_t(count) * 4);
    wait(at_warp);
    return slot;
}
}  // namespace fiber

static void __syncwarp() { fiber::wait(fiber::at_warp); threadIdx = {unsigned(fiber::now), 0, 0}; }
static void __syncthreads() { fiber::wait(fiber::at_block); threadIdx = {unsigned(fiber::now), 0, 0}; }
static float __shfl_xor_sync(unsigned mask, float v, int offset, int width = 32) {
    if (mask != 0xffffffffu || offset >= width) abort();
    const uint32_t raw = bits_as<uint32_t>(v);
    const unsigned slot = fiber::share(&raw, 1);
    threadIdx = {unsigned(fiber::now), 0, 0};
    return bits_as<float>(fiber::cells[fiber::now ^ offset][slot][0]);
}
static double __shfl_xor_sync(unsigned mask, double v, int offset, int width = 32) {
    if (mask != 0xffffffffu || offset >= width) abort();
    uint32_t raw[2];
    memcpy(raw, &v, sizeof(raw));
    const unsigned slot = fiber::share(raw, 2);
    threadIdx = {unsigned(fiber::now), 0, 0};
    double out;
    memcpy(&out, fiber::cells[fiber::now ^ offset][slot], sizeof(out));
    return out;
}
namespace tf_common { static void unpack8(const uint4&, float*) { abort(); } }
