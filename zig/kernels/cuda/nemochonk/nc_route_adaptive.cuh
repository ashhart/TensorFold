// 0x666c6f's L8 fold: a row keeps min_keep picks, then the fewest covering the share; folded slots ride pick 0 at w 0.
#pragma once
#include <stdint.h>

namespace nc_adaptive {

struct Args {
  unsigned topk;
  unsigned min_keep;
  float cover;
};

// ids/w are the row's score-ordered picks and weights. Returns the kept count.
__device__ __forceinline__ unsigned fold(unsigned* ids, float* w, Args a) {
  if (a.topk <= a.min_keep) return a.topk;
  float total = 0.f;
  for (unsigned k = 0; k < a.topk; ++k) total += w[k];
  const float need = total * a.cover;
  float cum = 0.f;
  unsigned keep = a.topk;
  for (unsigned k = 0; k < a.topk; ++k) {
    cum += w[k];
    if (k + 1u >= a.min_keep && cum >= need) {
      keep = k + 1u;
      break;
    }
  }
  for (unsigned k = keep; k < a.topk; ++k) {
    ids[k] = ids[0];
    w[k] = 0.f;
  }
  return keep;
}

}  // namespace nc_adaptive
