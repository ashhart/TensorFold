// Opt-in Thor (sm_110) bit-exact MoE dead-row pick masker for capped speculative verify batches.
#include <stdint.h>

// Masks routed expert picks/weights on dead speculative tail rows (alive[r] == 0) to (-1, 0.0f) in place.
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_vl1_mask_picks(int* __restrict__ picks, float* __restrict__ wts, const unsigned char* __restrict__ alive,
                           int rows, int top_k, int slots) {
  if (rows <= 0 || top_k <= 0 || slots < top_k) return;
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(rows) * top_k;
  if (idx >= total) return;
  const long long r = idx / top_k;
  const long long k = idx - r * top_k;
  if (alive[r] == 0) {
    const long long p = r * slots + k;
    picks[p] = -1;
    wts[p] = 0.0f;
  }
}
