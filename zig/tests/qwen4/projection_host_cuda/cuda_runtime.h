// Cooperative Linux warp instrument for the actual CUDA projection translation unit.
#pragma once
#include <ucontext.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
struct dim3 { unsigned x = 0, y = 0, z = 0; };
static dim3 threadIdx, blockIdx, blockDim;
struct alignas(16) uint4 { unsigned x, y, z, w; };
static inline float __uint_as_float(unsigned u) { float f; memcpy(&f, &u, 4); return f; }
static inline unsigned __float_as_uint(float f) { unsigned u; memcpy(&u, &f, 4); return u; }
namespace warp_host {
struct Lane {
    ucontext_t context;
    alignas(16) unsigned char stack[16384];
    float input = 0, result = 0, a = 0, b = 0;
    unsigned source = 0;
    bool waiting = false, done = false, pair = false;
};
static Lane lanes[32];
static ucontext_t scheduler;
static unsigned current, warp_base;
static int mutation;
static unsigned long long shuffles, fmas;
static void (*invoke)();
static void entry(int i) {
    current = unsigned(i); threadIdx.x = warp_base + current;
    invoke(); lanes[i].done = true;
}
static float shuffle(unsigned mask, float input, unsigned source) {
    if (mask != 0xffffffffu || source >= 32) abort();
    if (current == 0) ++shuffles;
    Lane& l = lanes[current];
    l.input = input; l.source = source; l.waiting = true;
    swapcontext(&l.context, &scheduler);
    return l.result;
}
static void resume(unsigned i) {
    current = i; threadIdx.x = warp_base + i;
    swapcontext(&scheduler, &lanes[i].context);
}
static void run(void (*fn)(), unsigned base) {
    invoke = fn; warp_base = base;
    for (unsigned i = 0; i < 32; ++i) {
        Lane& l = lanes[i]; l.waiting = l.done = l.pair = false;
        getcontext(&l.context);
        l.context.uc_stack.ss_sp = l.stack; l.context.uc_stack.ss_size = sizeof(l.stack);
        l.context.uc_link = &scheduler;
        makecontext(&l.context, reinterpret_cast<void (*)()>(entry), 1, int(i));
        resume(i);
    }
    for (;;) {
        unsigned done = 0;
        for (auto& l : lanes) done += unsigned(l.done);
        if (done == 32) break;
        if (done) { fprintf(stderr, "divergent full-mask shuffle\n"); abort(); }
        for (auto& l : lanes) {
            if (!l.waiting || !lanes[l.source].waiting) abort();
            l.result = lanes[l.source].input;
        }
        for (auto& l : lanes) l.waiting = false;
        for (unsigned i = 0; i < 32; ++i) resume(i);
    }
}
}
static inline float __shfl_sync(unsigned mask, float f, int source) {
    return warp_host::shuffle(mask, f, unsigned(source));
}
static inline float __shfl_xor_sync(unsigned mask, float f, int delta) {
    if (warp_host::mutation == 2) delta = delta == 2 ? 1 : delta == 1 ? 2 : delta;
    return warp_host::shuffle(mask, f, warp_host::current ^ unsigned(delta));
}
static inline float __fmaf_rn(float a, float b, float c) {
    if (warp_host::current == 0) ++warp_host::fmas;
    auto& l = warp_host::lanes[warp_host::current];
    if (warp_host::mutation == 1) {
        l.pair = !l.pair;
        if (l.pair) { l.a = a; l.b = b; }
        else return fmaf(l.a, l.b, fmaf(a, b, 0.0f));
    }
    return fmaf(a, b, c);
}
