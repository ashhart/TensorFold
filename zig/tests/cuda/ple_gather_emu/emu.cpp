// gemma4_ple.cuh's rows over gathered copies and gemma4_ple_gather.cu in place, as host C++: 64 threads a block.
#include <barrier>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>
struct dim3 { unsigned x, y, z; };
inline thread_local dim3 threadIdx, blockIdx;
#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __launch_bounds__(x)
#define __shared__ static
namespace emu {
inline std::barrier<>* bar;
inline float lanes[64];
}  // namespace emu
inline void __syncthreads() { emu::bar->arrive_and_wait(); }
inline float __shfl_xor_sync(unsigned, float v, int o) {
  emu::lanes[threadIdx.x] = v;
  emu::bar->arrive_and_wait();
  const float r = emu::lanes[threadIdx.x ^ (unsigned)o];
  emu::bar->arrive_and_wait();
  return r;
}
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
// one thread of a block calls it, so a plain read-modify-write is the device's atomic
inline unsigned atomicOr(unsigned* p, unsigned v) {
  const unsigned old = *p;
  *p = old | v;
  return old;
}
#include "gemma4_ple_gather.cu"

// Every block of a (gx, gy) grid in turn on 64 threads; a block's shared words live until all 64 leave it.
template <class F>
static void grid(unsigned gx, unsigned gy, F kernel) {
  std::barrier<> bar(64);
  emu::bar = &bar;
  std::vector<std::thread> threads;
  for (unsigned t = 0; t < 64; t++)
    threads.emplace_back([&, t] {
      threadIdx = {t, 0, 0};
      for (unsigned y = 0; y < gy; y++)
        for (unsigned x = 0; x < gx; x++) {
          blockIdx = {x, y, 0};
          kernel();
          bar.arrive_and_wait();
        }
    });
  for (auto& t : threads) t.join();
}

// fused 0: parts copied out, then tf_ple::rows (FP16 widened to its FP32 specialization); 1: the fused kernel.
extern "C" int tf_ple_gather_emu(int fused, int f16, const uint32_t* ids, const uint16_t* p, const uint16_t* table,
                                 const uint16_t* w, uint16_t* out, int rows, int parts, int first, long long stride,
                                 unsigned vocab, float scale, float token, float mix, float eps, unsigned* fault) {
  if (rows <= 0 || parts <= 0 || first < 0 || stride <= 0) return -1;
  auto P = reinterpret_cast<const __nv_bfloat16*>(p);
  auto W = reinterpret_cast<const __nv_bfloat16*>(w);
  auto O = reinterpret_cast<__nv_bfloat16*>(out);
  if (fused) {
    if (f16) {
      auto T = reinterpret_cast<const __half*>(table);
      grid(rows, parts, [&] { tf_gemma4_ple_gather_f16(ids, P, T, W, O, fault, parts, first, stride, vocab, scale, token, mix, eps); });
    } else {
      auto T = reinterpret_cast<const __nv_bfloat16*>(table);
      grid(rows, parts, [&] { tf_gemma4_ple_gather_bf16(ids, P, T, W, O, fault, parts, first, stride, vocab, scale, token, mix, eps); });
    }
    return 0;
  }
  const size_t span = (size_t)parts * 256;
  for (int r = 0; r < rows; r++)
    if (ids[r] >= vocab) return -1;
  if (f16) {
    std::vector<float> copies((size_t)rows * span);
    for (int r = 0; r < rows; r++)
      for (size_t k = 0; k < span; k++)
        copies[r * span + k] = __half2float(__half{table[ids[r] * stride + (long long)first * 256 + k]});
    grid(rows, parts, [&] { tf_ple::rows(P, copies.data(), W, O, parts, scale, token, mix, eps, 0); });
  } else {
    std::vector<uint16_t> copies((size_t)rows * span);
    for (int r = 0; r < rows; r++)
      std::memcpy(&copies[r * span], &table[ids[r] * stride + (long long)first * 256], span * 2);
    auto T = reinterpret_cast<const __nv_bfloat16*>(copies.data());
    grid(rows, parts, [&] { tf_ple::rows(P, T, W, O, parts, scale, token, mix, eps, 0); });
  }
  return 0;
}
