#pragma once

namespace tf_common {

// Visit k32 groups in order, refilling each register slot after its sum. Slot d is also the group parity.
struct K32RegisterRing {
  template <typename Stage, typename Load, typename Sum>
  static __device__ __forceinline__ void run(int KG, Load load, Sum sum) {
    constexpr int D = 2;
    Stage st[D];
#pragma unroll
    for (int d = 0; d < D; ++d)
      if (d < KG) load(st[d], d, d);
    for (int g0 = 0; g0 < KG; g0 += D) {
#pragma unroll
      for (int d = 0; d < D; ++d) {
        const int g = g0 + d;
        if (g < KG) {
          sum(st[d]);
          if (g + D < KG) load(st[d], g + D, d);
        }
      }
    }
  }
};

}  // namespace tf_common
