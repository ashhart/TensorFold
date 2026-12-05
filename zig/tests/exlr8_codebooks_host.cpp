// Exercise the exact scalar code and windows included by the Metal and CUDA fused decoders.
#include "../kernels/metal/core/exlr8_codebooks.h"
extern "C" float tf_exlr8_v4_host_value(unsigned book, unsigned state, bool odd) {
  return tf_exlr8_v4_value(book, state, odd);
}
extern "C" void tf_exlr8_v4_host_tile(unsigned tag, const unsigned char* bytes, float* out) {
  const unsigned words = 4u * tf_exlr8_v4_halves(tag);
  for (unsigned lane = 0; lane < 32; ++lane) {
    const unsigned at = tf_exlr8_v4_start(tag, lane) / 32u;
    unsigned x, y, z;
    __builtin_memcpy(&x, bytes + 4u * at, 4);
    __builtin_memcpy(&y, bytes + 4u * ((at + 1u) % words), 4);
    __builtin_memcpy(&z, bytes + 4u * ((at + 2u) % words), 4);
    float w[8];
    tf_exlr8_v4_unpack(tag, x, y, z, lane, w);
    for (unsigned n = 0; n < 8; ++n) {
      const unsigned r = 2u * (lane % 4u) + (n & 1u) + 8u * ((n >> 1u) & 1u);
      const unsigned c = lane / 4u + 8u * (n >> 2u);
      out[r * 16u + c] = w[n];
    }
  }
}

#include "../kernels/metal/core/exlr8_dense_v4.h"
extern "C" void tf_exlr8_v4_host_dense(const unsigned char* bytes, unsigned format, unsigned outs, unsigned ins,
    unsigned long long w, unsigned long long s, unsigned tag, float* out) {
  for (unsigned o = 0; o < outs; ++o) for (unsigned i = 0; i < ins; ++i)
    out[o * ins + i] = tf_e8_dense_v4(bytes, format, o, i, outs, ins, w, s, tag);
}
