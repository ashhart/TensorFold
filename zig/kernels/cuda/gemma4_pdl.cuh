// Gemma 4 prompt/decode kernels: signal the next grid, then wait for the previous grid (sm_90+).
#pragma once

#include "common/qmm_frag.cuh"

namespace gemma4_pdl {

// The next grid may launch once every CTA of this one has run this (or ended).
__device__ __forceinline__ void trigger() {
  qmm_frag::grid_launch();
}

// Returns once the grid before has completed and its writes are visible; read those coherently (no const __restrict__).
__device__ __forceinline__ void wait() {
  qmm_frag::grid_wait();
}

// A kernel enters before reading predecessor outputs; plain launches retain their arithmetic.
__device__ __forceinline__ void enter() {
  trigger();
  wait();
}

}  // namespace gemma4_pdl
