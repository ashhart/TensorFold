#ifndef TF_CORE_FP8_HALF_EXACT_H
#define TF_CORE_FP8_HALF_EXACT_H

static inline bool tf_fp8_half_exact(unsigned int bits) {
  const unsigned int mag = bits & 0x7FFFu;
  if (mag == 0u) return true;
  if (mag < 0x3380u || mag > 0x477Fu) return false;
  if (mag >= 0x3700u) return true;
  const unsigned int shift = 110u - (mag >> 7u);
  return ((0x80u | (mag & 0x7Fu)) & ((1u << shift) - 1u)) == 0u;
}

#endif
