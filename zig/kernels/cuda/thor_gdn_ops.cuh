// Thor (sm_110a) prompt Gated DeltaNet: the chunked delta rule on tcgen05, front and back fused, one CTA a value head.
//
// Per 64-row chunk with state S0 (DV x DK), log-gates lam, Lam = cumsum(lam), gam = exp(Lam) (WY form of the rule
// S_r = g_r S_{r-1} + beta_r (v_r - g_r S_{r-1} k_r) k_r^T, y_r = S_r q_r):
//   A[j][i] = beta_j exp(Lam_j - Lam_i) k_j.k_i (i < j),  T = (I + A)^-1  (fp32 forward substitution)
//   W = T diag(beta gam) K,  Vt = T diag(beta) V,  U = Vt - W S0^T          (U: the chunk's pseudo-values)
//   Y = diag(gam) Q S0^T + P U,  P[j][i] = exp(Lam_j - Lam_i) q_j.k_i (i <= j)
//   S1 = gam_63 S0 + U^T diag(exp(Lam_63 - Lam)) K
// The state's GEMMs run transposed on tcgen05 (M = 128 = DV, D in tensor memory): U^T and Y^T as [dv][j], S1 as [dv][dk].
// S0 and U enter the MMAs as fp16 hi + lo pairs (about 22 bits), every other operand as fp16 (q, k rounded once, as
// production's chunked kernel), every sum in fp32; S stays fp32 in tensor memory from chunk to chunk and between calls.
// Warps 0-3 (the chain, thread = dv = tensor-memory lane) hold S and issue the MMAs; warps 4-11 (prep) run a chunk ahead:
// the front (conv, SiLU, q/k L2 norms, gates: fn_gdn_front's arithmetic), K K^T and Q K^T (mma.sync), T (fp32, 16 x 16
// blocks), W (mma.sync), the operands in the MMAs' no-swizzle K-major layout, and the back (fn_gdn_norm's arithmetic on
// fp16 read-outs) on the chain warps after their read-outs (they wait 3 / 4 of a chunk otherwise). q and k belong to the
// key head its 3 value heads share: tf_thor_gdn_qk (a pre-pass, every key head once) makes their conv bits; each chunk's q
// / k rows reach AM / KR by one bulk copy each once the chunk before has used them, v's conv window its stage by bulk
// copies of its rows, issued by the chain warps while group 2's MMAs run (group 1 has read the stage's B1; two chunks
// ahead). Speed (the TEST-ONLY trace entry's phase stamps decided the order): every global load of a task is in flight
// before its first use, q / k rows are XOR-swizzled and normed by ldmatrix / stmatrix, the math runs without branches
// (nvcc's IEEE fast paths, bf16 rounding on the integer pipe, rows computed then selected: the same bits) so independent
// rows interleave; shared stores follow the shared loads they could alias (the compiler keeps their order); and the
// long row loops run as rolled passes of 8 rows, since both roles' loop code must stay in the instruction cache
// (rolling back_norm alone took ~0.5 ms off a 7,680-row call).

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_TG_TC 1
#else
#define TF_TG_TC 0
#endif

namespace tg {
constexpr int NK = 16, NV = 48, DK = 128, DV = 128, TAPS = 4;
template <int NV_> struct Dim {
  static constexpr int C = 2 * NK * DK + NV_ * DV;  // conv channels
  static constexpr int PW = C + NV_ * DV + 2 * NV_;  // projection row: qkv | z | b | a
};
constexpr int C = Dim<NV>::C;
constexpr int PW = Dim<NV>::PW;
constexpr int CH = 64;                    // chunk rows
constexpr int NCHAIN = 128, NPREP = 256, THREADS = NCHAIN + NPREP;
// shared memory (bytes): two stages, then the prep's scratch
constexpr int B1 = 0;                     // [-W ; Q~]: 128 rows x 128 K (dk), fp16
constexpr int KT = B1 + 128 * 128 * 2;    // K~^T: 128 rows (dk) x 64 K (i)
constexpr int VT = KT + 128 * 64 * 2;     // V^T: 128 rows (dv) x 64 K (i)
constexpr int TB = VT + 128 * 64 * 2;     // T diag(beta): 64 rows (j) x 64 K (i)
constexpr int PM = TB + 64 * 64 * 2;      // P: 64 rows (j) x 64 K (i)
constexpr int STG = PM + 64 * 64 * 2;     // 81,920 a stage
constexpr int KR = 2 * STG;               // k rows: 64 x 128 K, fp16 (bf16 conv bits before the norm)
constexpr int AM = KR + 64 * 128 * 2;     // q rows (fp16, 64 x 128) for Q K^T, then A (fp32 [64][64])
constexpr int TG = AM + 64 * 64 * 4;      // T diag(beta gam): 64 x 64 K, fp16
constexpr int YB = TG + 64 * 64 * 2;      // read-outs: [64][128] fp16
constexpr int SM = YB + 64 * 128 * 2;     // small: lam, Lam, beta, rinv [64] each, g63 x2, barriers, tensor-memory slot
constexpr int SMEM = SM + 4 * 64 * 4 + 16 + 10 * 8 + 16;
// tensor memory columns (512 allocated)
constexpr uint32_t T_D1 = 0, T_SF = 128, T_SHI = 256, T_SLO = 320, T_UHI = 384, T_ULO = 416;

// element (r, k) of an operand of R rows in the no-swizzle K-major layout: 8-row x 16-byte core matrices, row groups
// 128 bytes apart (SBO), K groups R * 16 bytes apart (LBO)
__device__ __forceinline__ uint32_t off(int R, int r, int k) {
  return (uint32_t)((k >> 3) * (R * 16) + (r >> 3) * 128 + (r & 7) * 16 + (k & 7) * 2);
}
// q / k rows in AM and KR (64 x 128, 2 bytes): row-major, 256 bytes a row, its 16-byte chunks XOR-swizzled by row & 7, so
// a row's channels, a channel's rows and ldmatrix's 8-row reads each touch every bank once
__device__ __forceinline__ uint32_t rsw(int r, int k) {
  return (uint32_t)(r * 256 + (((k >> 3) ^ (r & 7)) << 4) + (k & 7) * 2);
}
// x rounded to bf16 (nearest, ties to even) and back: __float2bfloat16_rn's bits for every finite x, on the integer pipe
__device__ __forceinline__ float bf(float x) {
  const uint32_t u = __float_as_uint(x);
  return __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
}
__device__ __forceinline__ float blo(uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bhi(uint32_t x) { return __uint_as_float(x & 0xFFFF0000u); }
__device__ __forceinline__ float warp_sum(float x) {
  for (int o = 16; o; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  return x;
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
// nvcc's IEEE fast paths (sm_110 SASS of 1.0f / d, a / d, sqrtf) without their range-check branches: the same bits
// wherever that check passes (all finite inputs these blocks see: |x| well inside 2^-100 .. 2^100, divisors in [1, 2^126)),
// so the rows' instruction streams interleave instead of each sitting behind a branch
__device__ __forceinline__ float fma_(float a, float b, float c) {
  float d;
  asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
  return d;
}
__device__ __forceinline__ float rcp_(float d) {
  float q;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(d));
  return fma_(q, fma_(-d, q, 1.0f), q);
}
__device__ __forceinline__ float div_(float a, float d) {
  float q0;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q0) : "f"(d));
  const float q1 = fma_(q0, fma_(-d, q0, 1.0f), q0), q = fma_(a, q1, 0.0f);
  return fma_(q1, fma_(-d, q, a), q);
}
__device__ __forceinline__ float sqrt_(float x) {
  float r, s, h;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(s) : "f"(x), "f"(r));
  asm("mul.ftz.f32 %0, %1, 0f3F000000;" : "=f"(h) : "f"(r));
  return fma_(fma_(-s, s, x), h, s);
}
// <=0.5 ULP 1/sqrt(x) via MUFU.RSQ + 1 Newton-Raphson step (1 MUFU vs 2 MUFU for rcp_(sqrt_(x))).
__device__ __forceinline__ float rsqrt_(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return fma_(fma_(-x, __fmul_rn(r, r), 1.0f), __fmul_rn(0.5f, r), r);
}
__device__ __forceinline__ float sigmoid_(float x) { return rcp_(1.0f + expf(-x)); }
__device__ __forceinline__ float softplusf_(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ uint32_t h2(float a, float b) {
  const __half2 h = __floats2half2_rn(a, b);  // one packed conversion, the same bits as two __float2half_rn
  return *reinterpret_cast<const uint32_t*>(&h);
}
// a = hi + lo, both fp16: the hi pair and the lo pair of (a, b)
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo) {
  const __half2 h = __floats2half2_rn(a, b);
  hi = *reinterpret_cast<const uint32_t*>(&h);
  lo = h2(a - __low2float(h), b - __high2float(h));
}
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }

// Trace (TEST-ONLY tf_thor_gdn_trace): lane 0 of every warp writes clock64 at fixed points of each chunk into
// tr[((cta (nc + 1) + c) 12 + warp) NS + k] (prep iteration c = chunk c's operands, then chunk c - 1's back; row nc = the
// last back); after those rows, each CTA's globaltimer and clock64 at its start and its end (4 words).
constexpr int NS = 24;
__device__ __forceinline__ uint64_t clk() {
  uint64_t c;
  asm volatile("mov.u64 %0, %%clock64;\n" : "=l"(c)::"memory");
  return c;
}
__device__ __forceinline__ uint64_t gclk() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;\n" : "=l"(t)::"memory");
  return t;
}
template <bool ON>
struct Ts {
  uint64_t* p;
  __device__ __forceinline__ void row(uint64_t* tr, int nc, int c) {
    if constexpr (ON) p = tr + ((size_t)(blockIdx.x * (nc + 1) + c) * (THREADS / 32) + (threadIdx.x >> 5)) * NS;
  }
  __device__ __forceinline__ void at(int k) const {
    if constexpr (ON)
      if ((threadIdx.x & 31) == 0) p[k] = clk();
  }
};

#if TF_TG_TC
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(b) : "memory");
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
// V19 Blackwell hardware-sleep mbarrier wait (PTX 8.0+ suspendTimeHint = 10M ns -> zero SMEM polling bank conflicts).
__device__ __forceinline__ void bar_wait_timed(uint32_t b, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 10000000;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(ok)
        : "r"(b), "r"(parity)
        : "memory");
  } while (!ok);
}
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n\t}\n" ::"r"(b), "r"(bytes)
               : "memory");
}
// bytes (a multiple of 16) from global src to shared dst, completing on mbarrier b
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t b) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
               "l"(src), "r"(bytes), "r"(b)
               : "memory");
}
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void chain_bar() { asm volatile("bar.sync 2, 128;\n" ::: "memory"); }
__device__ __forceinline__ void prep_bar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }

// 32 lanes x 32 bits x 32 columns: thread i reads / writes lane i
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(t)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void ld16(uint32_t t, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "[%16];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(t)
      : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st32(uint32_t t, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
      : "memory");
}
__device__ __forceinline__ void st16(uint32_t t, const uint32_t* v) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
      : "memory");
}
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }
// D[d] (+)= A (tensor memory [a]) x B (shared, descriptor b), kind::f16, by an elected lane of a converged warp
__device__ __forceinline__ void mma_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(
          d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
// D[d] (+)= A (shared, descriptor a) x B (shared, descriptor b)
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(
          d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc)
      : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(
          b)
      : "memory");
}
#endif

// fp16 A and B, fp32 D, both K-major, M = 128, N = n (thor_experts' idesc_bf16 with the fp16 formats)
__device__ __forceinline__ uint32_t idesc_f16(uint32_t n) { return (1u << 4) | ((n >> 3) << 17) | ((128u >> 4) << 24); }
// the no-swizzle K-major descriptor of K step s (16 inputs) of an operand of R rows at shared address a
__device__ __forceinline__ uint64_t kdesc(uint32_t a, int R, int s) {
  const uint32_t addr = a + (uint32_t)s * (uint32_t)(R * 32), lbo = (uint32_t)(R * 16), sbo = 128;
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46);
}

// mma.sync m16n8k16, fp16 inputs, fp32 sums (the prep's 64-row products)
__device__ __forceinline__ void hmma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1),
               "r"(r2), "r"(r3)
               : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

// Inputs of one call. SERVED: projection rows P [rows][PW] bf16 after the conv window cs [TAPS - 1][C]; the gated norm
// into out [rows][NV DV] bf16 and its 32-channel sums into xs [rows][NV DV / 32]. Else (tests): q, k fp32 [rows][NK][DK]
// (normed, q scaled), v fp32 [rows][NV][DV], g (linear) and beta fp32 [rows][NV]; y fp32 [rows][NV][DV] (fp16 values).
struct Args {
  const __nv_bfloat16* P;
  const __nv_bfloat16* cs;
  const __nv_bfloat16* cw;
  const float* a_log;
  const float* dt_bias;
  const __nv_bfloat16* norm_w;
  float eps;
  __nv_bfloat16* out;
  float* xs;
  const float* q;
  const float* k;
  const float* v;
  const float* g;
  const float* beta;
  float* y;
  const float* state_in;
  float* state_out;
  int rows;
  uint64_t* trace;  // TEST-ONLY trace entry; null otherwise
  const unsigned char* qk;  // served: tf_thor_gdn_qk's planes [q | k][NK][rows] of 256-byte rows (AM / KR's layout)
};
constexpr int WIN = B1;  // served: v's conv window during the front (rows r0 - 3 .. r0 + 63, 256 bytes; B1 is written after)

#if TF_TG_TC
// the conv, SiLU and bf16 of one channel's rows j0 .. j0 + R - 1 (raw: its window, wr: its 4 taps); rows from n give 0
template <int R>
__device__ __forceinline__ void front_conv(int j0, int n, const unsigned short (&raw)[R + TAPS - 1], uint2 wr,
                                           float (&o)[R]) {
  const float w[TAPS] = {__uint_as_float(wr.x << 16), __uint_as_float(wr.x & 0xFFFF0000u), __uint_as_float(wr.y << 16),
                         __uint_as_float(wr.y & 0xFFFF0000u)};
#pragma unroll
  for (int j = 0; j < R; ++j) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) acc = acc + w[tap] * __uint_as_float((uint32_t)raw[j + tap] << 16);
    const float y = bf(div_(acc, 1.0f + expf(-acc)));
    o[j] = j0 + j < n ? y : 0.0f;
  }
}
// served front, v in 1,024 units of 8 rows (unit u: channel u & 127, rows 8 (u >> 7) .. + 7): task p < 64 (the warps
// whose gates and cumsum come first) unit p, the others units p + 192 k (k < 5). Its window from the stage's WIN rows
// (inv), its values as fp16 V^T. q / k rows from n of a short chunk are zeroed here (the copies bring rows 0 .. n - 1).
template <bool TR>
__device__ __forceinline__ void front_v(const Args& A, unsigned char* sm, unsigned char* st, int p, int n, int hv,
                                        uint32_t inv, uint32_t par, const Ts<TR>& ts) {
  const int nu = p < CH ? 1 : 5;
  uint2 wr[5];  // each unit's 4 taps, in flight before the window wait
#pragma unroll
  for (int k = 0; k < 5; ++k)
    if (k < nu) wr[k] = *reinterpret_cast<const uint2*>(A.cw + (2 * NK * DK + hv * DV + ((p + 192 * k) & (DV - 1))) * TAPS);
  bar_wait(inv, par);
  ts.at(17);
  const unsigned short* win = reinterpret_cast<const unsigned short*>(st + WIN);
#pragma unroll 1
  for (int k = 0; k < nu; ++k) {
    const int u = p + 192 * k, dv = u & (DV - 1), jm = 8 * (u >> 7);
    unsigned short raw[8 + TAPS - 1];
#pragma unroll
    for (int q = 0; q < 8 + TAPS - 1; ++q) raw[q] = win[(jm + q) * DV + dv];  // window row jm + q = P row r0 + jm + q - 3
    uint2 w = wr[0];
#pragma unroll
    for (int m = 1; m < 5; ++m) w = k == m ? wr[m] : w;
    float o[8];
    front_conv<8>(jm, n, raw, w, o);
    *reinterpret_cast<uint4*>(st + VT + off(128, dv, jm)) =
        make_uint4(h2(o[0], o[1]), h2(o[2], o[3]), h2(o[4], o[5]), h2(o[6], o[7]));
  }
  for (int i = p; i < 2 * (CH - n) * 16; i += NPREP) {  // q / k rows n .. 63: zero (bf16 0, as the conv gives them)
    const int isk = i / ((CH - n) * 16), e = i % ((CH - n) * 16);
    *reinterpret_cast<uint4*>(sm + (isk ? KR : AM) + (n + e / 16) * 256 + (e % 16) * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
}
// served, chunks 0 and 1, by chain warp 0 (lane `lane`) before the first chunk: chunk c's v window rows r0 - 3 ..
// r0 + n - 1 (before row 0: the conv state cs) into stage c & 1's WIN, completing on inv (later chunks: the group 2 step)
template <int NV_ = NV>
__device__ __forceinline__ void issue_v(const Args& A, unsigned char* sm, int c, int hv, int lane, uint32_t inv) {
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int r0 = c * CH, n = min(CH, A.rows - r0), vch = 2 * NK * DK + hv * DV;
  if (lane == 0) {
    proxy_fence();
    bar_expect(inv, (uint32_t)(n + TAPS - 1) * 256);
  }
  __syncwarp();
  const uint32_t win = su32(sm + (c & 1) * STG + WIN);
  for (int w = lane; w < n + TAPS - 1; w += 32) {
    const int at = r0 - (TAPS - 1) + w;  // the P row (before 0: conv state row at + 3)
    const __nv_bfloat16* src = at < 0 ? A.cs + (size_t)(at + TAPS - 1) * C_ + vch : A.P + (size_t)at * PW_ + vch;
    bulk_g2s(win + w * 256, src, 256, inv);
  }
}
// served, by one thread: chunk c's q and k rows (the pre-pass's bits) into AM / KR, completing on inqk
template <int NV_ = NV>
__device__ __forceinline__ void issue_qk(const Args& A, unsigned char* sm, int c, int hv, uint32_t inqk) {
  const int r0 = c * CH, n = min(CH, A.rows - r0), hk = hv / (NV_ / NK);
  const unsigned char* q = A.qk + ((size_t)hk * A.rows + r0) * 256;
  proxy_fence();
  bar_expect(inqk, (uint32_t)(2 * n) * 256);
  bulk_g2s(su32(sm + AM), q, (uint32_t)n * 256, inqk);
  bulk_g2s(su32(sm + KR), q + (size_t)NK * A.rows * 256, (uint32_t)n * 256, inqk);
}
// the back (fn_gdn_norm's arithmetic, the bits the prep warps made before) on the chain warps. back_z: chain thread t's
// gate rows z, channels 2 (t & 63) and + 1 of rows (t >> 6) + 2 i (bf16 pairs), loaded as the chunk starts
template <int NV_ = NV>
__device__ __forceinline__ void back_z(const Args& A, int r0, int n, int hv, int t, uint32_t (&z2)[CH / 2]) {
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int jb = t >> 6;
  const uint32_t* zp = reinterpret_cast<const uint32_t*>(A.P + (size_t)(r0 + jb) * PW_ + C_ + hv * DV + 2 * (t & 63));
#pragma unroll
  for (int i = 0; i < CH / 2; ++i) z2[i] = jb + 2 * i < n ? __ldg(zp + (size_t)i * PW_) : 0u;  // PW words = 2 rows
}
// 1 / rms of rows 16 w .. + 15 (chain warp w) from the fp16 read-outs: lane l sums channels 4 l .. + 3 in order, then
// warp_sum's levels (the prep's order); lane i keeps row 16 w + i's. FULL (n = 64, every chunk but a call's last): no row check.
template <bool FULL>
__device__ __forceinline__ void back_rinv(const Args& A, unsigned char* sm, int n, int warp, int lane) {
  const __half* yb = reinterpret_cast<const __half*>(sm + YB);
  float* rinv = reinterpret_cast<float*>(sm + SM) + 192;
  float ss[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {  // rows from n of a short chunk: stale read-outs, never stored
    const int j = 16 * warp + i;
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float y = __half2float(yb[j * DV + lane * 4 + e]);
      s = s + y * y;
    }
    ss[i] = s;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1)  // warp_sum's levels, all rows a level
#pragma unroll
    for (int i = 0; i < 16; ++i) ss[i] += __shfl_xor_sync(0xffffffffu, ss[i], o);
  float mine = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const float r = rcp_(sqrt_(ss[i] / (float)DV + A.eps));
    mine = lane == i ? r : mine;
  }
  if (lane < 16 && (FULL || 16 * warp + lane < n)) rinv[16 * warp + lane] = mine;
}
// the gated norm of chain thread t's channels 2 (t & 63), + 1 in rows (t >> 6) + 2 i: out (bf16 pairs) and xs, each
// 32-channel group's sum by the xor tree over its 16 lanes (channel distance 16 .. 2) then the lane's pair (distance 1):
// warp_sum's pairs over one channel a lane, so the same bits
template <bool FULL, int NV_ = NV>
__device__ __forceinline__ void back_norm(const Args& A, unsigned char* sm, int r0, int n, int hv, int t,
                                          uint32_t (&z2)[CH / 2]) {
  const __half* yb = reinterpret_cast<const __half*>(sm + YB);
  const float* rinv = reinterpret_cast<const float*>(sm + SM) + 192;
  const int c2 = 2 * (t & 63), jb = t >> 6, lane = t & 31;
  const float nw0 = __bfloat162float(A.norm_w[c2]), nw1 = __bfloat162float(A.norm_w[c2 + 1]);
  auto row = [&](int j, uint32_t z) {
    const __half2 y2 = *reinterpret_cast<const __half2*>(yb + j * DV + c2);
    const float ri = rinv[j];
    const float yn0 = bf(bf(__low2float(y2) * ri) * nw0), yn1 = bf(bf(__high2float(y2) * ri) * nw1);
    const float o0 = bf(yn0 * sigmoid_(blo(z))), o1 = bf(yn1 * sigmoid_(bhi(z)));
    *reinterpret_cast<uint32_t*>(A.out + (size_t)(r0 + j) * NV_ * DV + hv * DV + c2) =
        (__float_as_uint(o0) >> 16) | (__float_as_uint(o1) & 0xFFFF0000u);
    float s0 = o0, s1 = o1;
#pragma unroll
    for (int h = 8; h; h >>= 1) {
      s0 += __shfl_xor_sync(0xffffffffu, s0, h);
      s1 += __shfl_xor_sync(0xffffffffu, s1, h);
    }
    if ((lane & 15) == 0) A.xs[(size_t)(r0 + j) * (NV_ * DV / 32) + hv * (DV / 32) + (c2 >> 5)] = s0 + s1;
  };
#pragma unroll 1
  for (int q = 0; q < 4; ++q) {  // rows jb + 16 q + 2 u
#pragma unroll
    for (int u = 0; u < 8; ++u)
      if (FULL || jb + 16 * q + 2 * u < n) row(jb + 16 * q + 2 * u, z2[u]);  // warp-uniform (jb is a warp's)
#pragma unroll
    for (int k = 0; k < CH / 2 - 8; ++k) z2[k] = z2[k + 8];
  }
}

// prep: chunk c's operands into stage s (rows r0 .. r0 + n - 1; rows past n are zero, gate 1, beta 0)
// served gates: row r0 + p's b and a (thread p < 64) as bf16 bits (b low, a high), loaded a chunk before their use
template <int NV_ = NV>
__device__ __forceinline__ uint32_t gates_load(const Args& A, int r0, int p, int hv) {
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  if (r0 + p >= A.rows) return 0u;
  const unsigned short* pr = reinterpret_cast<const unsigned short*>(A.P) + (size_t)(r0 + p) * PW_ + C_ + NV_ * DV + hv;
  return (uint32_t)__ldg(pr) | ((uint32_t)__ldg(pr + NV_) << 16);
}

// Fast expf / rcp / sigmoid via MUFU.EX2 + MUFU.RCP (~2e-7 FP32 accuracy << 5e-4 FP16 / 4e-3 BF16 ULP).
__device__ __forceinline__ float fast_expf_(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x * 1.4426950408889634f));
  return y;
}
__device__ __forceinline__ float fast_rcp_(float d) {
  float q;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(d));
  return q;
}
__device__ __forceinline__ float fast_sigmoid_(float x) { return fast_rcp_(1.0f + fast_expf_(-x)); }

// Hardware BF16x2 pack (1 F2FP instruction for 2 floats: low = bf16(a), high = bf16(b)).
__device__ __forceinline__ uint32_t bf2_pack(float a, float b) {
  uint32_t d;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(d) : "f"(a), "f"(b));
  return d;
}

// Fast fused 4-tap causal conv + SiLU (unrounded f32; avoids tanh.approx negative-tail catastrophic cancellation).
__device__ __forceinline__ float conv4_silu_f32(float x0, float x1, float x2, float x3, float w0, float w1, float w2,
                                                float w3, bool valid) {
  float acc = __fmul_rn(w0, x0);
  acc = __fmaf_rn(w1, x1, acc);
  acc = __fmaf_rn(w2, x2, acc);
  acc = __fmaf_rn(w3, x3, acc);
  const float y = acc * fast_rcp_(1.0f + fast_expf_(-acc));
  return valid ? y : 0.0f;
}

// 1-term & 2-term TF32 split + m16n8k8 TF32 warp MMA for T = (I + A)^-1.
__device__ __forceinline__ uint32_t to_tf32(float x) {
  uint32_t hi;
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi) : "f"(x));
  return hi;
}
__device__ __forceinline__ void split_tf32(float x, uint32_t& hi, uint32_t& lo) {
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(hi) : "f"(x));
  const float rem = x - __uint_as_float(hi);
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(lo) : "f"(rem));
}
__device__ __forceinline__ void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// L2 cache persistence hints for the L2-hot macro-strip scratch (Thor 32 MiB L2).
__device__ __forceinline__ uint64_t l2_policy_evict_last() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t l2_policy_evict_first() {
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void st_l2_last_u32(void* dst, uint32_t v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.b32 [%0], %1, %2;\n" ::"l"(dst), "r"(v), "l"(pol) : "memory");
}
__device__ __forceinline__ void st_l2_last_u4(void* dst, uint4 v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(dst), "r"(v.x),
               "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* dst, uint4 v) {
  asm volatile("st.global.cs.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void st_cs_u2(void* dst, uint2 v) {
  asm volatile("st.global.cs.v2.b32 [%0], {%1, %2};\n" ::"l"(dst), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void st_cs_u32(void* dst, uint32_t v) {
  asm volatile("st.global.cs.b32 [%0], %1;\n" ::"l"(dst), "r"(v) : "memory");
}
// Worker C local L2 discard helper (zero shared-header edits; ptr MUST be 128B aligned).
__device__ __forceinline__ void v17c_l2_discard_128(const void* ptr) {
  asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(ptr) : "memory");
}
// Swizzled 128x4 scale-factor byte offset matching cuBLASLt VEC32_UE8M0 / thor_lane.cu bit-for-bit.
__device__ __forceinline__ size_t sf_swizzle_128x4(long long row, int col, int cp) {
  return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
          ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}
// Hardware FP32x4 -> E4M3FNx4 (satfinite) packed directly into one u32 via mov.b32 (zero shift+OR packing).
__device__ __forceinline__ uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  uint32_t out;
  asm("{\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
      "mov.b32 %0, {lo, hi};\n\t}\n"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}
// Direct FP32 register -> OCP MXFP8 32-elem block quantizer & streaming emitter (4 consecutive lanes per 32-elem block).
// Takes pre-ri values t[8] and positive row RMS scale ri > 0, factoring ri out of the 8 per-element multiplies:
//   amax(ri * t) = ri * amax(t),  (t[k] * ri) * inv_scale = t[k] * (ri * inv_scale)
// Eliminates all 3x BF16 pack/unpack round-trips, blk8_bf16_absmax, ldexpf, and 8 FP32 FMULs/row.
template <int K_OUT>
__device__ __forceinline__ void mxfp8_quant_emit_row_4lane(const float (&t)[8], float ri, bool emit, long long row,
                                                           int hv, int g16, uint8_t* __restrict__ out_mx8_q,
                                                           uint8_t* __restrict__ out_mx8_sf) {
  constexpr int CP_MX8 = K_OUT >> 5;
  const float m01 = fmaxf(fabsf(t[0]), fabsf(t[1]));
  const float m23 = fmaxf(fabsf(t[2]), fabsf(t[3]));
  const float m45 = fmaxf(fabsf(t[4]), fabsf(t[5]));
  const float m67 = fmaxf(fabsf(t[6]), fabsf(t[7]));
  float amax = fmaxf(fmaxf(m01, m23), fmaxf(m45, m67));
  const float ri_div_448 = __fmul_rn(ri, 1.0f / 448.0f);
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  uint32_t e = 127u;
  float inv_scale = 1.0f;
  if (amax > 0.0f) {
    const float ratio = __fmul_rn(amax, ri_div_448);
    const uint32_t bits = __float_as_uint(ratio);
    e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    // Lower bound 21 prevents ri * 2^(127-e) overflow (0 * Inf = NaN) on ultra-subnormal <2.7e-30 noise for ri <= 2^20.
    e = min(max(e, 21u), 254u);
    // 0x00400000u == exact IEEE-754 subnormal 2^-127 (bit-identical to ldexpf(1.0f, -127), zero branch/lib call).
    inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
  }
  const float q_scale = __fmul_rn(ri, inv_scale);
  const uint32_t w0 = f4_to_e4m3x4(__fmul_rn(t[0], q_scale), __fmul_rn(t[1], q_scale),
                                   __fmul_rn(t[2], q_scale), __fmul_rn(t[3], q_scale));
  const uint32_t w1 = f4_to_e4m3x4(__fmul_rn(t[4], q_scale), __fmul_rn(t[5], q_scale),
                                   __fmul_rn(t[6], q_scale), __fmul_rn(t[7], q_scale));
  const uint32_t e_1 = __shfl_xor_sync(0xffffffffu, e, 4);
  const uint32_t e_01 = e | (e_1 << 8);
  const uint32_t e_23 = __shfl_xor_sync(0xffffffffu, e_01, 8);
  const uint32_t sf4 = e_01 | (e_23 << 16);
  if (emit) {
    st_cs_u2(out_mx8_q + (size_t)row * K_OUT + hv * DV + 8 * g16, make_uint2(w0, w1));
    if (g16 == 0) {
      st_cs_u32(out_mx8_sf + sf_swizzle_128x4(row, hv * 4, CP_MX8), sf4);
    }
  }
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* src) {
  uint4 v;
  asm volatile("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src));
  return v;
}
__device__ __forceinline__ uint4 ld_l2_last_u4(const void* src, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.L2::cache_hint.v4.b32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src), "l"(pol));
  return v;
}
__device__ __forceinline__ uint2 ld_cs_u2(const void* src) {
  uint2 v;
  asm volatile("ld.global.cs.v2.b32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(src));
  return v;
}
__device__ __forceinline__ uint32_t ld_cs_u32(const void* src) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(src));
  return v;
}
__device__ __forceinline__ unsigned short ld_cs_u16(const void* src) {
  unsigned short v;
  asm volatile("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(src));
  return v;
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t b, uint64_t pol) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(b), "l"(pol)
      : "memory");
}

// -----------------------------------------------------------------------------
// 2-Stage L2-Hot Macro-Strip WY + Pure tcgen05 Scan layout (NV = 32, NK = 16).
// -----------------------------------------------------------------------------
#endif
constexpr int STRIP_MAX_CHUNKS = 10;
// V19 2D (G=4 head-groups x S=1280 rows) geometry: 4 K-heads + 8 V-heads per group, 3072 BF16 cols/row.
constexpr int V19_G4_NK = 4;
constexpr int V19_G4_NV = 8;
constexpr int V19_G4_CG = 2 * V19_G4_NK * DK + V19_G4_NV * DV;   // 2048 conv channels/group
constexpr int V19_G4_PW = V19_G4_CG + V19_G4_NV * DV;             // 3072 cols/row: [Q_g(512)|K_g(512)|V_g(1024)|Z_g(1024)]
constexpr int V19_G4_MAX_SUB_CHUNKS = 20;                          // fits g63_sm[20] (80 B) inside S2_META (128 B)!
// V19 2D (G=2 head-groups x S=256..768 rows) geometry: 8 K-heads + 16 V-heads per group, 6144 BF16 cols/row.
constexpr int V19_G2_NK = 8;
constexpr int V19_G2_NV = 16;
constexpr int V19_G2_CG = 2 * V19_G2_NK * DK + V19_G2_NV * DV;   // 4096 conv channels/group
constexpr int V19_G2_PW = V19_G2_CG + V19_G2_NV * DV;             // 6144 cols/row: [Q_g(1024)|K_g(1024)|V_g(2048)|Z_g(2048)]
constexpr int V19_G2_MAX_SUB_CHUNKS = 12;                          // 12 * 16 * 80 KiB = 15.0 MiB/slot; fits g63_sm[20]!
constexpr int S_B1 = 0;                                    // [-W ; Q~]: 128 x 128 fp16 (32,768 B)
constexpr int S_VT = S_B1 + 128 * 128 * 2;                 // V^T:       128 x  64 fp16 (16,384 B)
constexpr int S_TB = S_VT + 128 * 64 * 2;                  // T*diag(b):  64 x  64 fp16 ( 8,192 B)
constexpr int S_G1_BYTES = S_TB + 64 * 64 * 2;             // 57,344 B (56 KiB): contiguous Group-1 TMA block
constexpr int S_KT = S_G1_BYTES;                           // K~^T:      128 x  64 fp16 (16,384 B)
constexpr int S_PM = S_KT + 128 * 64 * 2;                  // P:          64 x  64 fp16 ( 8,192 B)
constexpr int S_G2_BYTES = 128 * 64 * 2 + 64 * 64 * 2;     // 24,576 B (24 KiB): contiguous Group-2 TMA block
constexpr int S_SLOT_BYTES = S_G1_BYTES + S_G2_BYTES;      // 81,920 B (80 KiB) per (hv, c_local)

// Stage 1 (tf_thor_gdn_wy_prep_strip_v32): 55,808 B (54.5 KiB -> 4 CTAs/SM = 80 CTAs/wave across all 20 SMs!).
// A0 & A1 store only the 10 lower-triangular 16x16 blocks (16 x 20 f32 = 1,280 B/block -> 12,800 B each!).
constexpr int S1_BLK_STRIDE = 20;                          // 16B-aligned, 0 bank conflicts on A & float4 diag solve
constexpr int S1_BLK_FLOATS = 16 * S1_BLK_STRIDE;          // 320 floats = 1,280 B/block
constexpr int S1_TRI_BYTES = 10 * S1_BLK_FLOATS * 4;       // 12,800 B (12.5 KiB)
constexpr int S1_M2_BLK_FLOATS = 256;                      // V19.1: 16x16 m_off2 swizzled (0.0-way bank conflicts)
constexpr int S1_M2_TRI_BYTES = 10 * S1_M2_BLK_FLOATS * 4; // 10,240 B (10.0 KiB)
constexpr int S1_Q = 0;                                    // 16,384 B: Q (rsw 16 KiB) -> overwritten by A0 / T0 (12.5 KiB)
constexpr int S1_K = S1_Q + 64 * 128 * 2;                  // 16,384 B: K (rsw 16 KiB, live through W0 & W1)
constexpr int S1_A1 = S1_K + 64 * 128 * 2;                 // 12,800 B: A1 / T1 (10 lower-tri 16x20 f32 blocks)
constexpr int S1_TG = S1_A1 + S1_TRI_BYTES;                //  8,192 B: K~^T staging (4 KiB), 8x M_buf (8 KiB), TG (8 KiB)
constexpr int S1_META = S1_TG + 64 * 64 * 2;               //  2,048 B: lam0/cum0/bet0/bg0 + lam1/cum1/bet1/bg1
constexpr int SMEM_S1 = S1_META + 8 * 64 * 4;              // 55,808 B (54.5 KiB; 4x(55808+1024)=227,328 <= 233,472 B!)

// Stage 2 (tf_thor_gdn_tc_scan_strip_v32*): 114,816 B (112.125 KiB -> 2 CTAs/SM at 228 KiB carveout, K=64 bursts!).
// 2 x (114,816 + 1,024) = 231,680 B <= 233,472 B (228 KiB) -> ALL 32 V-heads in 1 single wave!
constexpr int S2_B1 = 0;                                   // 32,768 B
constexpr int S2_VT = S2_B1 + 128 * 128 * 2;               // 16,384 B
constexpr int S2_TB = S2_VT + 128 * 64 * 2;                //  8,192 B
constexpr int S2_KT = S2_TB + 64 * 64 * 2;                 // 16,384 B
constexpr int S2_PM = S2_KT + 128 * 64 * 2;                //  8,192 B
constexpr int S2_SBUF0 = S2_PM + 64 * 64 * 2;              // 16,384 B (K=64 S_hi slab; aliases YB 16 KiB!)
constexpr int S2_SBUF1 = S2_SBUF0 + 128 * 64 * 2;          // 16,384 B (K=64 S_lo slab; aliases rinv[64] in epilogue!)
constexpr int S2_YB = S2_SBUF0;                            // 16,384 B (read-outs [64][128] fp16)
constexpr int S2_RINV = S2_SBUF1;                          //    256 B (rinv[64] f32 during back_rinv/back_norm)
constexpr int S2_META = S2_SBUF1 + 128 * 64 * 2;           //    128 B (5 mbarriers [0..39] + slot [40] + g63_sm[10] [48..87])
constexpr int SMEM_S2 = S2_META + 128;                     // 114,816 B
constexpr uint32_t TS_SF = 0;                              // 0..127 (128 cols): FP32 state S (128 x 128)
constexpr uint32_t TS_D1 = 128;                            // 128..255 (128 cols): Group 1 [U^T; Y^T], Group 2 [U_hi; U_lo]

// -----------------------------------------------------------------------------
// V13-F2 Persistent 16-CTA GDN (1 K-head + 2 V-heads/CTA, 1 CTA/SM, S in TMEM).
// Keeps both FP32 states S0/S1 permanently resident in TMEM across all chunks:
//   - 448 / 512 TMEM cols (S0=128, S1=128, D1=128, S16/U=64)
//   - 225,280 B (220.00 KiB <= 227 KiB Thor opt-in SMEM), 0 spills
//   - Deletes qk pre-pass (16.1 GB), 103x S reloads (12.96 GB), 6,150 launches!
// -----------------------------------------------------------------------------
constexpr int V13_CHAIN_WARP0 = 0;  // Warps 0..3 = Chain/Epilogue (128T), Warps 4..11 = Prep (256T)
static_assert((V13_CHAIN_WARP0 & 3) == 0,
              "Blackwell tcgen05 TMEM requires Chain/EPI warp_id % 4 == quarter_id");

constexpr int V13_B1 = 0;                                  // 32,768 B ([-W ; Q~] 128 x 128 fp16)
constexpr int V13_KT = V13_B1 + 128 * 128 * 2;             // 16,384 B (K~^T 128 x 64 fp16)
constexpr int V13_VT = V13_KT + 128 * 64 * 2;              // 16,384 B (V^T 128 x 64 fp16)
constexpr int V13_TB = V13_VT + 128 * 64 * 2;              //  8,192 B (T*diag(b) 64 x 64 fp16)
constexpr int V13_PM = V13_TB + 64 * 64 * 2;               //  8,192 B (P 64 x 64 fp16)
constexpr int V13_STG = V13_PM + 64 * 64 * 2;              // 81,920 B (80 KiB per head stage)
constexpr int V13_STG0 = 0;                                // 81,920 B (V-head 0 operand stage)
constexpr int V13_STG1 = V13_STG0 + V13_STG;               // 81,920 B (V-head 1 operand stage)
// Prep private scratch (10 packed lower-tri 16x16 f32 XOR-swizzled m_off2 blocks = 10,240 B, 0 bank conflicts!):
constexpr int V13_TRI_BYTES = 10 * 256 * 4;                // 10,240 B (10 KiB)
constexpr int V13_PQ = V13_STG1 + V13_STG;                 // 16,384 B: Q (rsw) -> A0/T0 (10 KiB) + M[8..9] (2 KiB)
constexpr int V13_PK = V13_PQ + 64 * 128 * 2;              // 16,384 B: K (rsw, live through W0 & W1)
constexpr int V13_PA1 = V13_PK + 64 * 128 * 2;             // 10,240 B: A1/T1 (10 lower-tri 16x16 m_off2 f32 blocks)
constexpr int V13_PTG = V13_PA1 + V13_TRI_BYTES;           //  8,192 B: M[0..7] (8 KiB) -> TG (64 x 64 fp16)
// Chain private 32-row readout half-buffer (h=0: rows 0..31, h=1: rows 32..63; rsw bank-free!):
constexpr int V13_PYB = V13_PTG + 64 * 64 * 2;             //  8,192 B
// Shared metadata (2,048 B):
constexpr int V13_META = V13_PYB + 32 * 128 * 2;           // 223,232 B
constexpr int V13_O_CUM0 = V13_META + 0 * 256;             // 256 B
constexpr int V13_O_BET0 = V13_META + 1 * 256;             // 256 B
constexpr int V13_O_BG0 = V13_META + 2 * 256;              // 256 B
constexpr int V13_O_CUM1 = V13_META + 3 * 256;             // 256 B
constexpr int V13_O_BET1 = V13_META + 4 * 256;             // 256 B
constexpr int V13_O_BG1 = V13_META + 5 * 256;              // 256 B
constexpr int V13_O_RINV = V13_META + 6 * 256;             // 128 B (rinv[32], Chain private)
constexpr int V13_O_CARRY = V13_O_RINV + 128;              //   8 B (Hillis-Steele carry[2], Prep private)
constexpr int V13_O_G63 = V13_O_CARRY + 8;                 //   8 B (g63[2], guarded by empty/full)
constexpr int V13_O_SLOT = V13_O_G63 + 8;                  //   4 B (TMEM alloc base)
constexpr int V13_O_BARS = V13_META + 1792;                // 128 B (up to 16 mbarriers; 6 used, 8B aligned)
constexpr int SMEM_V13 = V13_META + 2048;                  // 225,280 B = exact 220.00 KiB

// TMEM column map: 448 / 512 columns used (64 spare cols 448..511):
constexpr uint32_t TP_S0 = 0;                              //   0..127 (128 cols): V-head 0 FP32 state S
constexpr uint32_t TP_S1 = 128;                            // 128..255 (128 cols): V-head 1 FP32 state S
constexpr uint32_t TP_D1 = 256;                            // 256..383 (128 cols): Group 1/2 [U^T; Y^T] FP32
constexpr uint32_t TP_S16 = 384;                           // 384..447 ( 64 cols): S_FP16 single-pass MMA A
constexpr uint32_t TP_UHI = 384;                           // 384..415 ( 32 cols): U_hi FP16 (aliases dead TP_S16)
constexpr uint32_t TP_ULO = 416;                           // 416..447 ( 32 cols): U_lo FP16 when !FAST_U
constexpr uint32_t V13_TMEM_USED = 448;
constexpr uint32_t V13_TMEM_ALLOC = 512;

static_assert((V13_STG0 & 1023) == 0 && (V13_STG1 & 1023) == 0, "V13 stages must be 1024 B aligned for tcgen05");
static_assert((V13_B1 & 1023) == 0 && (V13_KT & 1023) == 0 && (V13_VT & 1023) == 0 && (V13_TB & 1023) == 0 &&
                  (V13_PM & 1023) == 0,
              "V13 tcgen05 operand slabs must be 1024 B aligned");
static_assert(V13_TRI_BYTES + 2 * 1024 <= 64 * 128 * 2, "A0/T0 + M[8..9] must fit in V13_PQ (16 KiB)");
static_assert(SMEM_V13 == 225280 && SMEM_V13 <= 220 * 1024, "SMEM_V13 must stay <= 220 KiB");
static_assert(SMEM_V13 + 1024 <= 227 * 1024, "SMEM_V13 + 1 KiB reserved must fit Thor 227 KiB opt-in SMEM");
static_assert(V13_TMEM_USED == 448 && V13_TMEM_USED <= V13_TMEM_ALLOC && V13_TMEM_ALLOC == 512,
              "V13 TMEM must stay within 448 / 512 cols");

}  // namespace tg
