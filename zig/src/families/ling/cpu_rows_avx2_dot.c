// Four FMA chains follow cpu_rows_avx2.zig; only these functions require AVX2 and FMA.
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>

#define ISA __attribute__((target("avx2,fma")))

static inline ISA __attribute__((always_inline)) __m256 weights8(const unsigned char *bytes, size_t at, int bf16) {
    if (!bf16) {
        __m256 value;
        __builtin_memcpy(&value, bytes + at * 4, 32);
        return value;
    }
    __m128i words;
    __builtin_memcpy(&words, bytes + at * 2, 16);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

static inline ISA __attribute__((always_inline)) float dot(const unsigned char *bytes, const float *x, size_t width, int bf16) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; width - i >= 32; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i), weights8(bytes,i,bf16), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+8), weights8(bytes,i+8,bf16), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+16), weights8(bytes,i+16,bf16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(x+i+24), weights8(bytes,i+24,bf16), s3);
    }
    float lanes[8];
    _mm256_storeu_ps(lanes, _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(s0,s1),s2),s3));
    float sum = 0;
    for (size_t j = 0; j < 8; ++j) sum += lanes[j];
    for (; i < width; ++i) {
        uint32_t bits;
        if (bf16) {
            uint16_t word;
            __builtin_memcpy(&word, bytes+i*2, 2);
            bits = (uint32_t)word << 16;
        } else __builtin_memcpy(&bits, bytes+i*4, 4);
        float w;
        __builtin_memcpy(&w, &bits, 4);
        sum = __builtin_fmaf(x[i], w, sum);
    }
    return sum;
}

ISA float tf_ling_dot_f32_avx2(const unsigned char *w, const float *x, size_t n) {
    return dot(w,x,n,0);
}
ISA float tf_ling_dot_bf16_avx2(const unsigned char *w, const float *x, size_t n) {
    return dot(w,x,n,1);
}
