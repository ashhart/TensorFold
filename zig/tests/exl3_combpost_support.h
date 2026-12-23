// Host threadgroups for unchanged Metal bodies: one pthread a lane, real simdgroup and threadgroup barriers.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define TF_FAST_UNROLL _Pragma("clang loop unroll(full)")
#define TF_FAST_CTL 0
#undef isfinite
// every name below stays in its translation unit: the test links one built without and one with contraction
namespace {
using uint = unsigned;
using ushort = unsigned short;
using uchar = unsigned char;
using ulong = unsigned long;
using half = _Float16;
struct uint2 { uint x, y; };
struct uint3 { uint x, y, z; };
inline bool isfinite(float x) { uint32_t u; memcpy(&u, &x, 4); return (u & 0x7f800000u) != 0x7f800000u; }
template <class T, class X> T as_type(X x) {
    static_assert(sizeof(T) == sizeof(X));
    T out;
    memcpy(&out, &x, sizeof(T));
    return out;
}
struct bfloat {
    uint16_t bits;
    bfloat() = default;
    explicit bfloat(float value) {
        uint32_t u;
        memcpy(&u, &value, 4);
        bits = (u & 0x7fffffffu) > 0x7f800000u ? uint16_t((u >> 16) | 0x40) : uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
    }
    operator float() const { uint32_t u = uint32_t(bits) << 16; float v; memcpy(&v, &u, 4); return v; }
};
namespace mem_flags { constexpr int mem_none = 0, mem_threadgroup = 1, mem_device = 2; }
struct TfGroup { pthread_barrier_t all; pthread_barrier_t simd[8]; float lanes[8][32]; };
static TfGroup* tf_group;
static thread_local uint tf_lane, tf_simd;
inline float simd_shuffle_xor(float v, ushort mask) {
    tf_group->lanes[tf_simd][tf_lane] = v;
    pthread_barrier_wait(&tf_group->simd[tf_simd]);
    const float peer = tf_group->lanes[tf_simd][(tf_lane ^ mask) & 31u];
    pthread_barrier_wait(&tf_group->simd[tf_simd]);
    return peer;
}
inline void threadgroup_barrier(int) { pthread_barrier_wait(&tf_group->all); }
struct TfLane { void (*body)(void*, uint, uint); void* arg; uint lane, simd; };
static void* tf_lane_main(void* p) {
    TfLane* l = static_cast<TfLane*>(p);
    tf_lane = l->lane;
    tf_simd = l->simd;
    l->body(l->arg, l->lane, l->simd);
    return nullptr;
}
// One threadgroup of `threads` lanes, every lane a thread; returns when all have left the body.
static void tf_run_group(uint threads, void (*body)(void*, uint, uint), void* arg) {
    if (threads == 0 || threads > 256 || threads % 32) abort();
    TfGroup group;
    if (pthread_barrier_init(&group.all, nullptr, threads)) abort();
    for (uint s = 0; s < threads / 32; ++s) if (pthread_barrier_init(&group.simd[s], nullptr, 32)) abort();
    tf_group = &group;
    pthread_t ids[256];
    TfLane lanes[256];
    for (uint t = 0; t < threads; ++t) {
        lanes[t] = {body, arg, t % 32, t / 32};
        if (pthread_create(&ids[t], nullptr, tf_lane_main, &lanes[t])) abort();
    }
    for (uint t = 0; t < threads; ++t) pthread_join(ids[t], nullptr);
    tf_group = nullptr;
    for (uint s = 0; s < threads / 32; ++s) pthread_barrier_destroy(&group.simd[s]);
    pthread_barrier_destroy(&group.all);
}
}
