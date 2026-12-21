#pragma once

#include "cp_async.cuh"

namespace tf_common {

// A CTA's STAGES shared slots filled by cp.async, G units a step: step k lands in slot k % STAGES.
template <int STAGES, int G>
struct CpStageRing {
  // Before the loop: steps 0 .. STAGES - 2 in flight. fill(slot, unit) issues one step's copies on every thread.
  template <typename Fill>
  static __device__ __forceinline__ void prime(int steps, Fill& fill) {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < steps) fill(s, s * G);
      cp_commit();
    }
  }

  // At the top of step k: its slot has landed for the CTA, and step k + STAGES - 1 refills the slot step k - 1 read.
  template <typename Fill>
  static __device__ __forceinline__ void next(int k, int steps, Fill& fill) {
    cp_wait<STAGES - 2>();
    __syncthreads();
    if (k + STAGES - 1 < steps) fill((k + STAGES - 1) % STAGES, (k + STAGES - 1) * G);
    cp_commit();
  }
};

}  // namespace tf_common
