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

#endif
}  // namespace tg
