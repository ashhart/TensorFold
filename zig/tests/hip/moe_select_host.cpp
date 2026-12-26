// The production tf_moe_select as one 32-lane wave of host threads, without a HIP runtime or device.
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#define __device__
#define __global__
#define __shared__ static
#define __launch_bounds__(threads)
#define __syncthreads() wave.arrive_and_wait()

struct Index {
    unsigned x, y, z;
};
static thread_local Index threadIdx;
static Index blockIdx, blockDim{32, 1, 1};
static std::barrier wave(32);

struct __half {
    uint16_t data;
};
static float __half2float(__half) { __builtin_trap(); }
static __half __float2half_rn(float) { __builtin_trap(); }
static uint32_t __float_as_uint(float v) {
    uint32_t bits;
    memcpy(&bits, &v, 4);
    return bits;
}
struct hip_bfloat16 {
    uint16_t data;
    hip_bfloat16() = default;
    explicit hip_bfloat16(float v) {
        const uint32_t u = __float_as_uint(v);
        data = v != v ? 0x7fc0 : static_cast<uint16_t>((u + (((u >> 16) & 1u) + 0x7fffu)) >> 16);
    }
    operator float() const {
        const uint32_t bits = static_cast<uint32_t>(data) << 16;
        float v;
        memcpy(&v, &bits, 4);
        return v;
    }
};
static float tf_host_rsqrtf(float v) { return 1.0f / sqrtf(v); }
#define rsqrtf tf_host_rsqrtf  // newer glibc declares its own rsqrtf
template <typename T>
static T exchange(T v, unsigned from) {
    static T sent[32];
    sent[threadIdx.x] = v;
    wave.arrive_and_wait();
    const T got = sent[from];
    wave.arrive_and_wait();
    return got;
}
template <typename T>
static T __shfl(T v, int lane, int) { return exchange(v, lane); }
template <typename T>
static T __shfl_xor(T v, int mask, int) { return exchange(v, threadIdx.x ^ mask); }

#include "ops/act.hip"

extern "C" void tf_moe_select_host(const float* logits, int* pick, float* wts, int* items, int* members, int capacity,
                                   int rows, int experts, int top_k) {
    for (int row = 0; row < rows; ++row) {
        blockIdx.x = row;
        std::thread lanes[32];
        for (unsigned lane = 0; lane < 32; ++lane) {
            lanes[lane] = std::thread([=] {
                threadIdx.x = lane;
                tf::rocm::tf_moe_select(logits, pick, wts, items, members, capacity, experts, top_k);
            });
        }
        for (auto& lane : lanes) lane.join();
    }
}
