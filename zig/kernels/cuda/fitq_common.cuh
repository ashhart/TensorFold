// FITQ A8 kernels' frame, segment table and exact float helpers: one IEEE RNE op each, so the CPU mirror replays them
#pragma once
#include <cstdint>

namespace tf_fitq {

#define FQ_DEV __device__ __forceinline__

// IEEE single operations, never contracted into an FMA
FQ_DEV float fmul(float a, float b) { return __fmul_rn(a, b); }
FQ_DEV float fadd(float a, float b) { return __fadd_rn(a, b); }
FQ_DEV float fsub(float a, float b) { return __fsub_rn(a, b); }
FQ_DEV float fdiv(float a, float b) { return __fdiv_rn(a, b); }
FQ_DEV float i2f(int a) { return __int2float_rn(a); }
FQ_DEV uint32_t f2u(float f) { return __float_as_uint(f); }
FQ_DEV float u2f(uint32_t u) { return __uint_as_float(u); }
FQ_DEV float fneg_if(float x, uint32_t bit) { return u2f(f2u(x) ^ (bit << 31)); }

// fp16 bits to fp32, exact (subnormals included)
FQ_DEV float h2f_bits(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 0) {
        if (m == 0) return u2f(s);
        const float v = float(m) * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    if (e == 31) return u2f(s | 0x7F800000u | (m << 13));
    return u2f(s | ((e + 112) << 23) | (m << 13));
}
FQ_DEV float bf2f_bits(uint16_t b) { return u2f(uint32_t(b) << 16); }
// fp32 to bf16 bits, round to nearest even, NaN kept quiet
FQ_DEV uint16_t f2bf_bits(float f) {
    const uint32_t u = f2u(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// Warp tile 128 x 64 = 8 x 4 file tiles (SPEC 5.1); lane (g, t) = 4 g + t holds file tile (8 bi + g, 4 bj + t).
constexpr int TR = 128, KSPAN = 64, FJ = 8, FF = 2;
constexpr int TOKPAD = 16;   // decode path: at most 16 token rows a launch (two n8 tiles)
// IMMA (j, f) A register i = stream register REG: tile row 2 j + (i & 1), column group 2 f + (i >> 1)
FQ_DEV constexpr int REG(int j, int f, int i) { return (2 * j + (i & 1)) * 4 + 2 * f + (i >> 1); }
// block row of mma row 16 j + g + 8 b; mma k 32 f + 16 h + 4 t + e is column 16 t + 8 f + 4 h + e (natural order)
FQ_DEV constexpr int mrow(int j, int g, int b) { return 16 * g + 2 * j + b; }

// One matrix of a launch; the host's fitq.zig Seg mirrors this layout field for field.
struct Seg {
    const void* w;            // kernel-order tiles: [n128 / 128][kt] warp tiles x (W / 4 chunks x 32 lanes) x 16 B
    int kt, kts, nks;         // 64-column k-tiles, k-tiles a split, splits (decode path; from N and K only)
    int N, n128;              // rows, rows rounded up to 128 (scratch row stride)
    int ntok;                 // token rows when the launch passes rows = 0
    const int* tok_in;        // activation row of token slot n (nullptr: n)
    const int8_t* xq;         // int8 activations [rows][ldx]
    int ldx;
    const float* xamax;       // unnormalised absmax a row
    const int* xsum;          // sum of a row's int8 values
    int* acc;                 // [TOKPAD][n128] int32 split-K scratch, zero between launches
    unsigned* cnt;            // [n128 / 128] arrival counters, zero between launches
    uint16_t* out;            // bf16 output [rows][ldo]
    int ldo;
    const uint16_t* srow;     // fp16 row scales [N]
    const uint32_t* osign;    // output-side sign bits (bit r of word r / 32), nullptr when rot_out = 1
    int bo;                   // output Hadamard block (rot_out: 1 .. 128)
    float g;                  // unit / (127 sqrt(rot_in) sqrt(rot_out))
    float c;                  // centre of the code plane (c256 / 256, exact in fp32; plain 8-bit: 128)
    int unit0, units;         // decode path: first unit and units (128-row blocks x splits) of this segment
    int b0;                   // prompt path: first 128-row block of this segment among the table's
};

// A decode launch's segments as the kernel's parameter (__grid_constant__): every field is read from the constant ban
constexpr int SEG_TAB = 5;
struct SegTab {
    Seg s[SEG_TAB];
    FQ_DEV const Seg& operator[](int i) const { return s[i]; }
};

// A8 epilogue z = (float(acc) - c float(xsum)) (xamax g s_row): one function for decode, prompt and the CPU mirror.
FQ_DEV float epi_z(int acc, float cx, float mg, uint16_t srow) { return fmul(fsub(i2f(acc), cx), fmul(mg, h2f_bits(srow))); }

// sm_90+ Programmatic Dependent Launch (PDL) grid-dependency triggers (no-op below sm_90).
FQ_DEV void fitq_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
FQ_DEV void fitq_pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
template <class T>
FQ_DEV const T* fitq_pdl_dep(const T* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(p) :: "memory");
#endif
    return p;
}

}  // namespace tf_fitq
