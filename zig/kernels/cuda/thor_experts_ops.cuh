// Thor (sm_110a) routed NVFP4 experts on tcgen05, W4A16: production's sm_110 formula (FlashInfer's W4A16 grouped GEMM).
// Each e2m1 code times its e4m3 scale is exact in bf16, so a weight tile is decoded straight into tensor memory; bf16
// MMAs sum all of K in fp32, the expert's global scale multiplies the sum, SwiGLU runs on fp32 and rounds once.
// Swap-AB: 128 weight channels a tile are the MMA's M (gate-up: 64 gate + the same 64 up), an item's rows its N, and every
// tile and tactic runs the same K order and MMA shape, so a row's bits never depend on the rows beside it or the call.
// Warps: 0-15 decode the packed blocks into tensor memory (16x256b, the packed lane order; four warps a lane quarter, a
// k32 group each a stage); 16-23 sum each stage's D parts in fp32 registers and run the epilogue (two warps a quarter,
// half the columns each); 24 copies the weight blocks (bulk, evict-first), 25-26 gather the rows (cp.async), 27 issues
// the MMAs and owns tensor memory. Decode warps never wait on an MMA's result, only on a free A buffer.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_THOR_TC 1
#else
#define TF_THOR_TC 0
#endif

namespace tf_thor {

constexpr int DW = 16;            // decode warps: four a lane quarter
constexpr int EW = 8;             // sum + epilogue warps: two a lane quarter
constexpr int WPROD = DW + EW;     // the weight-copy warp
constexpr int MMAW = WPROD + 3;   // the MMA warp, which also allocates tensor memory
constexpr int THREADS = 32 * (MMAW + 1);

#if TF_THOR_TC
constexpr int G = 4;              // k32 groups a stage (128 inputs)
constexpr int BLK = 576;          // bytes a packed (32 channels, 32 inputs) block: 512 of codes, 64 of e4m3 scales
constexpr int NA = 4;             // tensor-memory A buffers (G * 16 columns each); the D parts follow them
constexpr int TCOLS = 512;
constexpr uint32_t FULL = 0xffffffffu;

__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n" ::"r"(b), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  } while (!ok);
}
__device__ __forceinline__ uint64_t evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void bulk(uint32_t dst, const void* src, uint32_t bytes, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::"r"(
          dst),
      "l"(src), "r"(bytes), "r"(b), "l"(policy)
      : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols) : "memory");
}
__device__ __forceinline__ void tm_relinquish() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }

// 16 lanes x 256 bits, twice along the columns: m16n8's C order (r0 r1: lane gq, columns 2t 2t+1; r2 r3: lane gq + 8)
__device__ __forceinline__ void st16x256x2(uint32_t t, const uint32_t (&r)[8]) {
  asm volatile("tcgen05.st.sync.aligned.16x256b.x2.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" ::"r"(t), "r"(r[0]),
               "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
               : "memory");
}
// 32 lanes x 32 bits, 8 columns: thread i writes lane i
__device__ __forceinline__ void st32x32x8(uint32_t t, const uint32_t (&r)[8]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n" ::"r"(t), "r"(r[0]),
               "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7])
               : "memory");
}
// 32 lanes x 32 bits, 16 columns: thread i writes lane i (V_T2's running sums)
__device__ __forceinline__ void st32x32x16(uint32_t t, const uint32_t (&r)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16};\n" ::"r"(t),
      "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), "r"(r[8]), "r"(r[9]),
      "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15])
      : "memory");
}
// 32 lanes x 32 bits, 16 columns: thread i reads lane i; the wait ties the registers so no use moves above it
__device__ __forceinline__ void ld32x32x16(uint32_t t, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "[%16];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(t)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7]),
                 "+r"(v[8]), "+r"(v[9]), "+r"(v[10]), "+r"(v[11]), "+r"(v[12]), "+r"(v[13]), "+r"(v[14]), "+r"(v[15])
               :
               : "memory");
}
__device__ __forceinline__ void ld32x32x4(uint32_t t, uint32_t (&v)[4]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3])
               : "r"(t)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]) : : "memory");
}
__device__ __forceinline__ void ld32x32x8(uint32_t t, uint32_t (&v)[8]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
               : "r"(t)
               : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n"
               : "+r"(v[0]), "+r"(v[1]), "+r"(v[2]), "+r"(v[3]), "+r"(v[4]), "+r"(v[5]), "+r"(v[6]), "+r"(v[7])
               :
               : "memory");
}
// ONE: one load and one wait for 8 columns (the same values as two 4-column loads)
template <int CW, bool ONE = false>
__device__ __forceinline__ void ldcols(uint32_t t, uint32_t (&v)[CW]) {
  if constexpr (CW == 32) {
    ld32x32x16(t, *reinterpret_cast<uint32_t(*)[16]>(&v[0]));
    ld32x32x16(t + 16, *reinterpret_cast<uint32_t(*)[16]>(&v[16]));
  } else if constexpr (CW == 16) {
    ld32x32x16(t, v);
  } else if constexpr (CW == 8 && ONE) {
    ld32x32x8(t, v);
  } else if constexpr (CW == 8) {
    ld32x32x4(t, *reinterpret_cast<uint32_t(*)[4]>(&v[0]));
    ld32x32x4(t + 4, *reinterpret_cast<uint32_t(*)[4]>(&v[4]));
  } else {
    ld32x32x4(t, v);
  }
}
// D[d] (+)= A[a] (tensor memory, K-major) x B[b] (shared, K-major): kind::f16, cta_group::1
__device__ __forceinline__ void mma(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(
          d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// mma and commit issued by an elected lane of a converged warp (V_ELECT): one issue, no per-thread issue loop (about 16
// cycles an MMA where a lane-0 branch's issue loop takes about 93, thor-probe mmarate)
__device__ __forceinline__ void mma_e(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(
          d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(
          b)
      : "memory");
}
// D[d] (+)= A (shared, K-major, descriptor a) x B[b]: the probe's shared-memory A form
__device__ __forceinline__ void mma_ss(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(
          d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void commit(uint32_t b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" ::"r"(b) : "memory");
}
// Rows r0..r3 of the 2D tensor map m, 64 bf16 each from column c, into dst as four 128-byte rows (the map's 128-byte
// swizzle); the 512 bytes complete on barrier b (TMA tile::gather4)
__device__ __forceinline__ void gather4(uint32_t dst, const void* m, int c, int r0, int r1, int r2, int r3, uint32_t b) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5, "
      "%6}], [%7];\n" ::"r"(dst),
      "l"(m), "r"(c), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(b)
      : "memory");
}
#endif

// D f32, A and B bf16, both K-major, M = 128, N = n
__host__ __device__ __forceinline__ uint32_t idesc_bf16(uint32_t n, int m_shift) {
  return (1u << 4) | (1u << 7) | (1u << 10) | ((n >> 3) << 17) | ((128u >> 4) << m_shift);
}
// No swizzle, K-major: 8-row x 16-byte core matrices; lbo between K neighbours, sbo between 8-row groups
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46);
}
// 128-byte swizzle, K-major (what TMA writes): 8-row x 128-byte atoms, sbo 1024 between 8-row groups; a K step of 16
// inputs starts 32 bytes on inside its atom
__device__ __forceinline__ uint64_t sdesc128(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
// The B operand of a stage's K step j: rows by cp.async in [K/8][NMAX/8][8][16 bytes], or by TMA (V_TMA) in
// [2 K halves][NMAX rows][128 bytes] of swizzled atoms
template <bool TMA, int NMAX>
__device__ __forceinline__ uint64_t bdesc(uint32_t bs, int j) {
  if constexpr (TMA)
    return sdesc128(bs + (uint32_t)(j >> 2) * (NMAX * 128) + (uint32_t)(j & 3) * 32);
  else
    return sdesc(bs + j * 2 * (NMAX * 16), NMAX * 16, 128);
}

// e2m1 nibbles at bits s and s + 16 of w as a bf16 pair (nvfp4_experts.cu's fp4pair)
__device__ __forceinline__ uint32_t fp4pair(uint32_t w, int s) {
  const uint32_t v = w >> s;
  const uint32_t t = ((v & 0x00070007u) << 6) | ((v & 0x00080008u) << 12);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7E807E80u), "r"(0x80008000u));
  return r;
}
// e4m3 bytes in the low byte of each half of x as a bf16 pair (exact: 2^120 rebias of the bits in place)
__device__ __forceinline__ uint32_t e4m3pair(uint32_t x) {
  const uint32_t t = ((x & 0x007F007Fu) << 4) | ((x & 0x00800080u) << 8);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
  return r;
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

// One k32 group of two channels (wa: fragment lane gq, wb: lane gq + 8) as 16x256b x2 registers: K-step h's columns
// 2t, 2t+1 hold inputs 16h + 4t + {0,1}, {2,3}; sw0/sw1 are the scale words of steps 0/1, sel picks (wa's, wb's) byte.
__device__ __forceinline__ void frag(uint32_t (&r)[8], uint32_t wa, uint32_t wb, uint32_t sw0, uint32_t sw1, uint32_t sel) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t sc = e4m3pair(__byte_perm(h ? sw1 : sw0, 0u, sel));
    const uint32_t sa = __byte_perm(sc, 0u, 0x1010u), sb = __byte_perm(sc, 0u, 0x3232u);
    r[4 * h + 0] = bmul(fp4pair(wa, 8 * h), sa);
    r[4 * h + 1] = bmul(fp4pair(wa, 8 * h + 4), sa);
    r[4 * h + 2] = bmul(fp4pair(wb, 8 * h), sb);
    r[4 * h + 3] = bmul(fp4pair(wb, 8 * h + 4), sb);
  }
}

#if TF_THOR_TC
// The hardware conversions (V_CVT): an e2m1 pair in byte 0 or byte 2 of x (low nibble the low half), two e4m3 bytes (byte 0
// the low half); every e2m1 and e4m3 value is exact in bf16, so these give fp4pair's and e4m3pair's bits.
__device__ __forceinline__ uint32_t e2m1b0(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {s, _}, l;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r)
      : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e2m1b2(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {s, _}, h;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r)
      : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tcvt.rn.bf16x2.e4m3x2 %0, l;\n\t}\n" : "=r"(r) : "r"(x));
  return r;
}
// w's K pairs (fp4pair's nibbles s and s + 16) one a byte: t0 bytes 0/2 = s 0/8, t1 bytes 0/2 = s 4/12. The permute puts
// bytes b0 b2 b1 b3 in order (nibbles n0 n1 n4 n5 n2 n3 n6 n7 from bit 0), so each pair is 8 bits apart.
__device__ __forceinline__ void kpairs(uint32_t w, uint32_t& t0, uint32_t& t1) {
  const uint32_t u = __byte_perm(w, 0u, 0x3120u);
  const uint32_t u4 = u >> 4, u8 = u >> 8;
  t0 = (u & 0x000F000Fu) | (u4 & 0x00F000F0u);
  t1 = (u4 & 0x000F000Fu) | (u8 & 0x00F000F0u);
}
// a times sc's low (bmul_lo) or high (bmul_hi) half in both halves: the broadcast folds into the multiply's operand
__device__ __forceinline__ uint32_t bmul_lo(uint32_t a, uint32_t sc) {
  uint32_t r;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 s;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 s, {l, l};\n\tmul.rn.bf16x2 %0, %1, s;\n\t}\n"
      : "=r"(r)
      : "r"(a), "r"(sc));
  return r;
}
__device__ __forceinline__ uint32_t bmul_hi(uint32_t a, uint32_t sc) {
  uint32_t r;
  asm("{\n\t.reg .b16 l, h;\n\t.reg .b32 s;\n\tmov.b32 {l, h}, %2;\n\tmov.b32 s, {h, h};\n\tmul.rn.bf16x2 %0, %1, s;\n\t}\n"
      : "=r"(r)
      : "r"(a), "r"(sc));
  return r;
}
// frag by the hardware conversions; sel2 puts (wa's, wb's) scale byte in bytes (0, 1)
__device__ __forceinline__ void frag_cvt(uint32_t (&r)[8], uint32_t wa, uint32_t wb, uint32_t sw0, uint32_t sw1,
                                         uint32_t sel2) {
  uint32_t a0, a1, b0, b1;
  kpairs(wa, a0, a1);
  kpairs(wb, b0, b1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t sc = e4m3x2(__byte_perm(h ? sw1 : sw0, 0u, sel2));
    r[4 * h + 0] = bmul_lo(h ? e2m1b2(a0) : e2m1b0(a0), sc);
    r[4 * h + 1] = bmul_lo(h ? e2m1b2(a1) : e2m1b0(a1), sc);
    r[4 * h + 2] = bmul_hi(h ? e2m1b2(b0) : e2m1b0(b0), sc);
    r[4 * h + 3] = bmul_hi(h ? e2m1b2(b1) : e2m1b0(b1), sc);
  }
}

#endif

__device__ __forceinline__ uint32_t comp(const uint4& v, int c) {
  return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w;
}

struct Item {
  int e, first, cnt;
};

__device__ __forceinline__ Item item_of(const int* __restrict__ items, int it, int skip) {
  Item r;
  r.e = __ldg(items + 3 * it);
  r.first = __ldg(items + 3 * it + 1);
  r.cnt = __ldg(items + 3 * it + 2);
  if (r.e == skip) r.cnt = 0;
  return r;
}

// A unit of a two-tile plan: its item, first channel tile and tiles, and whether its rows are multicast (V_CL)
struct Unit {
  Item im;
  int t0, nt;
  bool mc;
};
// Unit u of ni items (TU units an item, TPU tiles a unit, T tiles an item); false: an empty item (every role skips it).
// Unit u of ni items (TU units an item, TPU tiles a unit, T tiles an item); false: empty item.
__device__ __forceinline__ bool unit_at(const int* __restrict__ items, int skip, int u, int T, int TU, int TPU, Unit& un) {
  const int iu = u / TU;
  un.t0 = (u - iu * TU) * TPU;
  un.nt = min(TPU, T - un.t0);
  un.im = item_of(items, iu, skip);
  un.mc = false;
  return un.im.cnt > 0;
}

// Variants (VAR bits; each gives the same bits as 0): V_CVT decodes with the hardware e2m1/e4m3 conversions, V_EPI loads
// the epilogue's members and scales before the unit's stages and reads 8 sum columns in one tensor-memory load; on decode
// plans (NMAX 16) V_G8 takes 8 k32 groups a stage (256 inputs, 3 A buffers; with PARTS 2 a D part still sums 8 K-steps,
// so the fp32 sums run in the same order), V_M2 gives the rows one warp and the MMAs two, alternating stages, so one
// warp's barrier waits and commits overlap the other's MMAs.
constexpr int V_CVT = 1;
constexpr int V_EPI = 2;
constexpr int V_G8 = 4;
constexpr int V_M2 = 8;
constexpr int V_ELECT = 16;  // the MMA warp runs whole and issues its MMAs and commits through elect.sync
constexpr int V_TMA = 32;    // prompt plans (64-pair items): one warp gathers the rows by TMA (tile::gather4)
constexpr int V_T2 = 64;     // prompt plans: a unit takes two channel tiles of an item, so each stage's rows are gathered
                             // once for both (two A buffers and two D parts a stage; the running sums in tensor memory)
// V_KA (with V_T2; NOT base's bits): the tensor core sums all of K into the unit's D (production's FlashInfer W4A16
// formula: one fp32 accumulator over every K-step in K order) and the sum warps read it once, for the epilogue, instead
// of adding a fresh D part a stage; two D sets (one a unit) alternate in the D-part and running-sum columns. The fp32 down
// output shows the tensor core's accumulator (s21-r1: 3.2-3.5x the portable kernels' error vs FP64, where the gate-up's
// SwiGLU-rounded bf16 output keeps meb's error), so the engine takes _ek on gate-up only.
constexpr int V_KA = 128;
// V_Y16 (fp32 down entries; production's formula for the MoE combine, NOT today's bits downstream): the epilogue stores
// each pair's sums rounded once to bf16 (round to nearest even) in the upper half of the pair's fp32 row of out (bf16
// index pr * 2N + N + ch), where tf_thor_hc_wb_moe16 reads them and tf_thor_hc_y16_widen widens them in place for any
// other reader; the sums are the variant's own.
constexpr int V_Y16 = 256;
// V_P2 (with V_Y16; V_Y16's bits): the epilogue takes the columns two at a time (epi_pairs): lanes 2j and 2j + 1 swap one
// value, so each lane stores two adjacent channels of one row in one predicated 32-bit store: half the stores, no branch a
// column, the row address one multiply-add from a lane base. On the gate-up (V_KA only; epi_col's bits): epi_gpairs, four
// columns a group: lanes l and l + 16 swap one value a column pair so all 32 lanes run SwiGLU, each on its own column, then
// lane pairs swap one result so each lane stores two adjacent channels of one row in one predicated 32-bit store.
constexpr int V_P2 = 512;

#if TF_THOR_TC
// A stage's k32 groups g = sub (mod NS) of one 128-lane channel tile into tensor memory.
template <bool GATED, int VAR, int G, int NS>
__device__ __forceinline__ void decode_tile(const uint8_t* ws, uint32_t acol, int gc, int q, int sub, int lane,
                                            int gq, uint32_t sel, uint32_t sel2) {
  for (int g = sub; g < gc; g += NS) {
    uint32_t r0[8], r1[8];
    if (GATED) {
      const int blk = q >> 1, p = q & 1;
      const uint8_t* b0 = ws + ((blk * G + g) * 2) * BLK;
      const uint8_t* b1 = b0 + BLK;
      if constexpr ((VAR & V_CVT) != 0) {
        const uint2 c0 = *reinterpret_cast<const uint2*>(b0 + lane * 16 + p * 8);
        const uint2 c1 = *reinterpret_cast<const uint2*>(b1 + lane * 16 + p * 8);
        const uint8_t* sp0 = b0 + 512 + (gq >> 1) * 16 + p * 4;
        const uint8_t* sp1 = b1 + 512 + (gq >> 1) * 16 + p * 4;
        frag_cvt(r0, c0.x, c0.y, *reinterpret_cast<const uint32_t*>(sp0),
                 *reinterpret_cast<const uint32_t*>(sp0 + 8), sel2);
        frag_cvt(r1, c1.x, c1.y, *reinterpret_cast<const uint32_t*>(sp1),
                 *reinterpret_cast<const uint32_t*>(sp1 + 8), sel2);
      } else {
        const uint4 c0 = *reinterpret_cast<const uint4*>(b0 + lane * 16);
        const uint4 c1 = *reinterpret_cast<const uint4*>(b1 + lane * 16);
        const uint4 s0 = *reinterpret_cast<const uint4*>(b0 + 512 + (gq >> 1) * 16);
        const uint4 s1 = *reinterpret_cast<const uint4*>(b1 + 512 + (gq >> 1) * 16);
        frag(r0, comp(c0, 2 * p), comp(c0, 2 * p + 1), comp(s0, p), comp(s0, 2 + p), sel);
        frag(r1, comp(c1, 2 * p), comp(c1, 2 * p + 1), comp(s1, p), comp(s1, 2 + p), sel);
      }
    } else {
      const uint8_t* b0 = ws + (q * G + g) * BLK;
      const uint4 c = *reinterpret_cast<const uint4*>(b0 + lane * 16);
      const uint4 s = *reinterpret_cast<const uint4*>(b0 + 512 + (gq >> 1) * 16);
      if constexpr ((VAR & V_CVT) != 0) {
        frag_cvt(r0, c.x, c.y, s.x, s.z, sel2);
        frag_cvt(r1, c.z, c.w, s.y, s.w, sel2);
      } else {
        frag(r0, c.x, c.y, s.x, s.z, sel);
        frag(r1, c.z, c.w, s.y, s.w, sel);
      }
    }
    st16x256x2(acol + ((uint32_t)(32 * q) << 16) + g * 16, r0);
    st16x256x2(acol + ((uint32_t)(32 * q + 16) << 16) + g * 16, r1);
  }
}

// The epilogue of an item's column n (a row of the item) for this lane's channel ch: its sum times the expert's scale,
// then SwiGLU rounded once to bf16 (gate-up: lanes 0-15 hold the gate, lanes 16-31 the up of the same channels) or the
// fp32 value (down; Y16: rounded once to bf16 in the upper half of the row's fp32 slot), at the row the column's member
// names
template <bool GATED, bool Y16 = false>
__device__ __forceinline__ void epi_col(float sum, float alpha, int n, int cnt, int m0, int m1, int lane, int ch,
                                        void* __restrict__ out, int N, float limit) {
  const float a = sum * alpha;
  const int pr = __shfl_sync(FULL, n < 32 ? m0 : m1, n & 31);
  if (GATED) {
    const float o = __shfl_xor_sync(FULL, a, 16);
    if (lane < 16 && n < cnt) {
      float g = a, up = o;
      if (limit > 0.f) {
        g = fminf(g, limit);
        up = fminf(fmaxf(up, -limit), limit);
      }
      const float y = g / (1.f + expf(-g)) * up;
      reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pr * N + ch] = __float2bfloat16_rn(y);
    }
  } else if (n < cnt) {
    if (Y16) {
      reinterpret_cast<__nv_bfloat16*>(out)[(size_t)pr * 2 * N + N + ch] = __float2bfloat16_rn(a);
    } else {
      reinterpret_cast<float*>(out)[(size_t)pr * N + ch] = a;
    }
  }
}

__device__ __forceinline__ float as_f(float x) { return x; }
__device__ __forceinline__ float as_f(uint32_t x) { return __uint_as_float(x); }

// One 32-bit global store under its own predicate (no branch around it)
__device__ __forceinline__ void st_if_b32(void* p, uint32_t v, bool on) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q st.global.b32 [%0], %1;\n\t}" ::"l"(p), "r"(v),
               "r"((uint32_t)on));
}

// V_P2's epilogue (the down's Y16 slots) of the item's columns n0 .. n0 + COLS - 1 for this lane's channel ch (a tile base
// is even): per column pair, the even lane of each lane pair stores column n's two channels and the odd lane column n + 1's,
// each value its sum times the expert's scale rounded once to bf16 (round to nearest even, as epi_col), at bf16 index
// pr * 2N + N + (ch & ~1): the bytes of epi_col's two 16-bit stores; columns past the item store nothing.
template <int COLS, typename T>
__device__ __forceinline__ void epi_pairs(const T (&v)[COLS], float alpha, int n0, int cnt, int m0, int m1, int lane,
                                          int ch, void* __restrict__ out, int N) {
  static_assert(COLS % 2 == 0, "column pairs");
  const bool odd = (lane & 1) != 0;
  uint8_t* const row0 = reinterpret_cast<uint8_t*>(out) + 2 * ((size_t)N + (size_t)(ch & ~1));
  const uint32_t rowb = 4u * (uint32_t)N;  // bytes of a pair's fp32 row of out
#pragma unroll
  for (int i = 0; i < COLS; i += 2) {
    const float a0 = as_f(v[i]) * alpha, a1 = as_f(v[i + 1]) * alpha;
    const float o = __shfl_xor_sync(FULL, odd ? a0 : a1, 1);  // the partner's value of this lane's column
    const int n = n0 + i + (odd ? 1 : 0);
    const int pr = __shfl_sync(FULL, n0 + i < 32 ? m0 : m1, n & 31);  // a pair never straddles column 32
    const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? o : a0, odd ? a1 : o);  // .x: channel ch & ~1
    st_if_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
  }
}

// V_P2's epilogue on the gate-up (epi_col's bits) of the item's columns n0 .. n0 + COLS - 1 for this lane's channel ch
// (lanes 0-15 hold the gate, lanes 16-31 the up of the same 16 channels; a tile base is even), four columns a group: per
// column pair (n, n + 1) lanes l and l + 16 swap one value, so lane l holds column n's gate and up and lane l + 16 column
// n + 1's, and every lane runs epi_col's SwiGLU (its sum times its own scale, the clamp, g / (1 + e^-g) * up) on its own
// column; then the even lane of each lane pair stores the pair's two channels of its first column (n or n + 1) and the odd
// lane of its second (n + 2 or n + 3), each value rounded once to bf16 (round to nearest even), at bf16 index pr * N +
// (ch & ~1): the bytes of epi_col's 16-bit stores; columns past the item store nothing (a group past it runs nothing).
template <int COLS, typename T>
__device__ __forceinline__ void epi_gpairs(const T (&v)[COLS], float alpha, int n0, int cnt, int m0, int m1, int lane,
                                           int ch, void* __restrict__ out, int N, float limit) {
  static_assert(COLS % 4 == 0, "column groups of four");
  const bool hi = lane >= 16, odd = (lane & 1) != 0;
  uint8_t* const row0 = reinterpret_cast<uint8_t*>(out) + 2 * (size_t)(ch & ~1);
  const uint32_t rowb = 2u * (uint32_t)N;  // bytes of a pair's bf16 row of out
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    if (n0 + i >= cnt) break;  // warp-uniform: the item ends before this group
    float y[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a0 = as_f(v[i + 2 * j]) * alpha, a1 = as_f(v[i + 2 * j + 1]) * alpha;
      const float o = __shfl_xor_sync(FULL, hi ? a0 : a1, 16);  // gate lane: column n's up; up lane: column n + 1's gate
      float g = hi ? o : a0, up = hi ? a1 : o;
      if (limit > 0.f) {
        g = fminf(g, limit);
        up = fminf(fmaxf(up, -limit), limit);
      }
      y[j] = g / (1.f + expf(-g)) * up;
    }
    const float p = __shfl_xor_sync(FULL, odd ? y[0] : y[1], 1);  // the partner's value of this lane's store
    const int n = n0 + i + (hi ? 1 : 0) + (odd ? 2 : 0);
    const int pr = __shfl_sync(FULL, n0 + i < 32 ? m0 : m1, n & 31);  // a group never straddles column 32
    const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? p : y[0], odd ? y[1] : p);  // .x: channel ch & ~1
    st_if_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
  }
}
#endif

}  // namespace tf_thor
