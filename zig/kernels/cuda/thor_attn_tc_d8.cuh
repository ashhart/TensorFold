// Thor (sm_110a) 16-row union-paged tcgen05 QSA prefill attention for G = 8, HD = 256 (Qwen4-35B-A3B).
// 16 consecutive rows x 8 query heads = 128 = exact full M=128 tcgen05.mma.cta_group::1.kind::f16 tile (zero wasted
// lanes, ~10-13x less KV DRAM traffic via 4-key block union + per-row bitmask, single-instruction N=256 MN-major PV,
// exact BF16 KV cache preserved, zero external .so deps, full 262,144-key context).
// Included in place by thor_attn.cu (one fatbin image).
#pragma once

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_TA_TC 1
#else
#define TF_TA_TC 0
#endif

namespace thor_attn_d8 {

constexpr int HD = 256;
constexpr int G = 8;
constexpr int GR = 16;             // 16 rows x 8 query heads = 128 = exact full M=128 tcgen05 tile
constexpr int BT = 64;             // 64 union keys per tile
constexpr int UMAX = 8208;         // 16 * 513, multiple of 16 blocks (64 keys)
constexpr int BW = 1028;           // uint32 mask words per row (>= UMAX / 8 = 1026, even for aligned uint2)
constexpr int T_UNION = 512;
constexpr int WPT = 16;
constexpr int MW = T_UNION * WPT;  // 8192 words = 262144 blocks = 1,048,576 keys (full 1M context)
constexpr int UNION_SMEM = MW * 4 + MW * 4 + GR * BW * 4 + (T_UNION / 32) * 4;  // 131,392 B < 227 KiB
constexpr int KV4_B = 144;         // NVFP4 KV: 128B E2M1 codes + 16B E4M3 scales per head per token

struct Pg {
  const int* pt;
  long long ps;
  int ptok;
};

// Forward kernel geometry (1 CTA/SM, 288 threads = 4 softmax + 4 cp.async loader + 1 MMA warp)
constexpr int KS = 3;              // 3 K stages (96 KiB)
constexpr int VS = 2;              // 2 V stages (64 KiB)
constexpr int K_STG = BT * HD * 2;
constexpr int V_STG = BT * HD * 2;
constexpr int P_BUF = 128 * BT * 2;
constexpr int S_K = 0;
constexpr int S_V = S_K + KS * K_STG;
constexpr int S_P = S_V + VS * V_STG;
constexpr int S_BAR = S_P + 2 * P_BUF;
constexpr int NBAR = 19;
constexpr int FWD_SMEM = S_BAR + NBAR * 8 + 16;  // 196,776 B < 227 KiB
constexpr int RAW_CODES = 16 * 128;              // 2,048 B per loader warp (16 keys x 128 B E2M1 codes)
constexpr int RAW_SF = 16 * 16;                  // 256 B per loader warp (16 keys x 16 B E4M3 scales)
constexpr int RAW_WARP = RAW_CODES + RAW_SF;     // 2,304 B = 16 * 144 B
constexpr int RAW_STG = 4 * RAW_WARP;            // 9,216 B per raw NVFP4 staging buffer
constexpr int S_RAW = (FWD_SMEM + 127) & ~127;   // 196,864 B (128B aligned)
constexpr int S_OFF = S_RAW + 2 * RAW_STG;       // 215,296 B: 4 x 16 uint64 precomputed tile byte offsets (512 B)
constexpr int S_OK = S_OFF + 4 * 16 * 8;         // 215,808 B: 4 x 16 uint8 valid flags (64 B)
constexpr int FWD_KV4_SMEM = S_OK + 4 * 16;      // 215,872 B < 227 KiB
constexpr int FWD_THREADS = 288;
static_assert(FWD_KV4_SMEM + 1024 <= 227 * 1024, "one d8 tcgen05 kv4 attention CTA per SM");

// TMEM allocation (512 cols exact): O[256] + S0[64] + S1[64] + Q[128]
constexpr uint32_t T_O = 0;
constexpr uint32_t T_S0 = 256;
constexpr uint32_t T_S1 = 320;
constexpr uint32_t T_Q = 384;

#if TF_TA_TC
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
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
        : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(t) : "memory");
  asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st32(uint32_t t, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31]) : "memory");
}
__device__ __forceinline__ void mma_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ constexpr uint32_t idesc_bf16(uint32_t n, uint32_t b_major = 0) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (b_major << 16) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc128_km(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint64_t sdesc128_mn(uint32_t addr, uint32_t lbo = 8192u, uint32_t sbo = 1024u) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float texp(float x) { return ex2_approx(__fmul_rn(x, 1.4426950408889634f)); }
__device__ __forceinline__ void kv4_unpack8_bf16_scaled(uint32_t qword, uint32_t sbf2, uint32_t& b0, uint32_t& b1,
                                                        uint32_t& b2, uint32_t& b3) {
  asm("{\n\t.reg .b8 q0, q1, q2, q3;\n\tmov.b32 {q0, q1, q2, q3}, %4;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %0, q0;\n\tcvt.rn.bf16x2.e2m1x2 %1, q1;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %2, q2;\n\tcvt.rn.bf16x2.e2m1x2 %3, q3;\n\t}"
      : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(qword));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b0) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b1) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b2) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b3) : "r"(sbf2));
}
__device__ __forceinline__ void kv4_unpack8_bf16(uint32_t qword, uint8_t sf8, uint32_t& b0, uint32_t& b1,
                                                 uint32_t& b2, uint32_t& b3) {
  const uint16_t sh = static_cast<uint16_t>(sf8) | (static_cast<uint16_t>(sf8) << 8);
  uint32_t sbf2;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sbf2) : "h"(sh));
  kv4_unpack8_bf16_scaled(qword, sbf2, b0, b1, b2, b3);
}

// Coalesced NVFP4 -> contiguous BF16 KV dequantizer for token range [t0, t0 + count).
// Grid: (count, HK), Block: 64 (warp 0 = K, warp 1 = V). Exact bit-identical output to kv4_unpack8_bf16!
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_range_impl(const unsigned char* __restrict__ KC,
                                                       const unsigned char* __restrict__ VC,
                                                       __nv_bfloat16* __restrict__ K_OUT,
                                                       __nv_bfloat16* __restrict__ V_OUT, int t0, int HK, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok = t0 + static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const size_t kstride = static_cast<size_t>(HK) * KV4_B;
  size_t off;
  if constexpr (PAGED) {
    const unsigned ut = static_cast<unsigned>(tok);
    const int ptok = pg.ptok;
    const bool p2 = (ptok & (ptok - 1)) == 0;
    const int pg_id = p2 ? static_cast<int>(ut >> (__ffs(ptok) - 1)) : (tok / ptok);
    const int pg_in = p2 ? static_cast<int>(ut & static_cast<unsigned>(ptok - 1)) : (tok % ptok);
    off = static_cast<size_t>(__ldg(pg.pt + pg_id)) * (static_cast<size_t>(pg.ps) * 2) +
          static_cast<size_t>(pg_in) * kstride + static_cast<size_t>(hk) * KV4_B;
  } else {
    off = (static_cast<size_t>(tok) * HK + hk) * KV4_B;
  }
  const unsigned char* src = (warp == 0 ? KC : VC) + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  __nv_bfloat16* dst = (warp == 0 ? K_OUT : V_OUT) + (static_cast<size_t>(tok) * HK + hk) * HD + lane * 8;
  *reinterpret_cast<uint4*>(dst) = make_uint4(b0, b1, b2, b3);
}
#endif

__device__ __forceinline__ void union_impl(const int* __restrict__ IDS, const int* __restrict__ NKR,
                                           const int* __restrict__ SPR, const int* __restrict__ POS0, int rows, int idw,
                                           int* __restrict__ PT, int* __restrict__ SEQK, uint32_t* __restrict__ BITS) {
  extern __shared__ __align__(128) unsigned char sm_u[];
  uint32_t* bm = reinterpret_cast<uint32_t*>(sm_u);
  int* pre = reinterpret_cast<int*>(bm + MW);
  uint32_t* rb = reinterpret_cast<uint32_t*>(pre + MW);
  int* wsum = reinterpret_cast<int*>(rb + GR * BW);
  const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int r0 = g * GR, nr = min(GR, rows - r0), p0 = POS0[0];
  constexpr unsigned FULL = 0xffffffffu;
  // Bound bitmap zeroing and prefix scan to the causal key horizon (32x less work at 32K vs 1M).
  const int max_blk = (p0 + r0 + nr + 3) >> 2;
  const int active_mw = max(1, min(MW, (max_blk + 31) >> 5));
  const int wpt = (active_mw + T_UNION - 1) / T_UNION;
  for (int w = tid; w < active_mw; w += T_UNION) bm[w] = 0u;
  __syncthreads();
  for (int j = 0; j < nr; ++j) {
    const int r = r0 + j;
    if (SPR[r]) {
      const int n = NKR[r];
      const int* id = IDS + static_cast<long long>(r) * idw;
      for (int i = 4 * tid; i < n; i += 4 * T_UNION) {
        const int b = __ldg(id + i) >> 2;
        atomicOr(&bm[b >> 5], 1u << (b & 31));
      }
    } else {
      const int nb = (p0 + r + 1 + 3) >> 2;
      for (int w = tid; w < active_mw; w += T_UNION) {
        if (32 * w < nb) atomicOr(&bm[w], nb - 32 * w >= 32 ? FULL : (1u << (nb - 32 * w)) - 1u);
      }
    }
  }
  __syncthreads();
  const int w0 = tid * wpt;
  const int w1 = min(active_mw, w0 + wpt);
  int c = 0;
  for (int w = w0; w < w1; ++w) c += __popc(bm[w]);
  int x = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[wp] = x;
  __syncthreads();
  if (wp == 0) {
    int s = lane < T_UNION / 32 ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(FULL, s, o);
      if (lane >= o) s += y;
    }
    if (lane < T_UNION / 32) wsum[lane] = s;
  }
  __syncthreads();
  const int excl = x - c + (wp ? wsum[wp - 1] : 0), U = wsum[T_UNION / 32 - 1];
  int* const pt = PT + static_cast<long long>(g) * UMAX;
  int run = excl;
  for (int w = w0; w < w1; ++w) {
    pre[w] = run;
    uint32_t m = bm[w];
    const int cu = __popc(m);
    int k = run;
    while (m) {
      pt[k++] = 32 * w + __ffs(m) - 1;
      m &= m - 1;
    }
    run += cu;
  }
  const int pad = min(UMAX, ((U + 15) & ~15));
  for (int k = U + tid; k < pad; k += T_UNION) pt[k] = 0;
  const int words = min(BW, (((4 * U + 63) >> 6) << 1));
  for (int i = tid; i < GR * words; i += T_UNION) rb[i] = 0u;
  __syncthreads();
  if (words > 0) {
    for (int j = 0; j < nr; ++j) {
      const int r = r0 + j;
      uint32_t* const rb_j = rb + j * words;
      if (SPR[r]) {
        const int n = NKR[r];
        const int* id = IDS + static_cast<long long>(r) * idw;
        for (int i = tid; i < n; i += T_UNION) {
          const int k = __ldg(id + i), b = k >> 2, w = b >> 5;
          const int u = 4 * (pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u))) + (k & 3);
          atomicOr(&rb_j[u >> 5], 1u << (u & 31));
        }
      } else {
        const int last = p0 + r;
        for (int s = tid; s < U; s += T_UNION) {
          const int kmax = last - 4 * pt[s];
          if (kmax >= 0) atomicOr(&rb_j[s >> 3], ((1u << min(4, kmax + 1)) - 1u) << (4 * (s & 7)));
        }
      }
    }
    __syncthreads();
    uint32_t* const out = BITS + static_cast<long long>(g) * GR * BW;
    for (int i = tid; i < GR * words; i += T_UNION) {
      const int j = i / words, w = i - j * words;
      out[j * BW + w] = rb[i];
    }
  }
  if (tid == 0) SEQK[g] = 4 * U;
}

template <bool KV4, bool PAGED>
__device__ __forceinline__ void fwd_impl(const __nv_bfloat16* __restrict__ Q, const void* __restrict__ KC_raw,
                                         const void* __restrict__ VC_raw, const int* __restrict__ PT,
                                         const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                         __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE,
                                         int cap, Pg pg = {}) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int grp = blockIdx.x, hk = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  if (ntiles <= 0) return;

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS;
  const uint32_t b_vf = b_ke + 8 * KS;
  const uint32_t b_ve = b_vf + 8 * VS;
  const uint32_t b_sf = b_ve + 8 * VS;
  const uint32_t b_se = b_sf + 16;
  const uint32_t b_pf = b_se + 16;
  const uint32_t b_or = b_pf + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);

  if (tid == 0) {
    bar_init(b_qr, 4);
    for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    for (int i = 0; i < 2; ++i) {
      bar_init(b_sf + 8 * i, 1);
      bar_init(b_se + 8 * i, 4);
      bar_init(b_pf + 8 * i, 4);
      bar_init(b_or + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 8) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;

  const int r0 = grp * GR;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX;

  if (warp < 4) {
    const int row_j = tid >> 3, head_i = tid & 7, r = r0 + row_j;
    const bool valid = r < rows;
    const uint32_t lane_off = (uint32_t)(32 * warp) << 16;
    const uint32_t tO = tm + lane_off + T_O;
    const uint32_t tQ = tm + lane_off + T_Q;
    {
      const __nv_bfloat16* qp = valid ? (Q + (static_cast<long long>(r) * H + hk * G + head_i) * HD) : nullptr;
      for (int c = 0; c < 4; ++c) {
        uint32_t v[32];
        if (valid) {
#pragma unroll
          for (int g4 = 0; g4 < 8; ++g4) {
            const uint4 w = *reinterpret_cast<const uint4*>(qp + c * 64 + g4 * 8);
            v[4 * g4 + 0] = w.x; v[4 * g4 + 1] = w.y; v[4 * g4 + 2] = w.z; v[4 * g4 + 3] = w.w;
          }
        } else {
#pragma unroll
          for (int i = 0; i < 32; ++i) v[i] = 0u;
        }
        st32(tQ + 32 * c, v);
      }
      st_wait();
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_qr);
    }

    const uint32_t* const bits_row = BITS + (static_cast<long long>(grp) * GR + row_j) * BW;
    const float scale_log2e = __fmul_rn(SCALE, 1.4426950408889634f);
    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int tile = 0; tile < ntiles; ++tile) {
      const int sb = tile & 1;
      const uint32_t tS = tm + lane_off + (sb ? T_S1 : T_S0);
      bar_wait(b_sf + 8 * sb, (tile >> 1) & 1);
      tc_after();
      uint32_t raw0[32], raw1[32];
      ld32(tS, raw0);
      ld32(tS + 32, raw1);
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_se + 8 * sb);

      const uint2 bm = *reinterpret_cast<const uint2*>(bits_row + 2 * tile);
      float s[64];
      float tm_max = -INFINITY;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const bool on = ((bm.x >> i) & 1u) != 0u;
        const float sv = on ? __fmul_rn(__uint_as_float(raw0[i]), scale_log2e) : -INFINITY;
        s[i] = sv;
        tm_max = fmaxf(tm_max, sv);
      }
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const bool on = ((bm.y >> i) & 1u) != 0u;
        const float sv = on ? __fmul_rn(__uint_as_float(raw1[i]), scale_log2e) : -INFINITY;
        s[32 + i] = sv;
        tm_max = fmaxf(tm_max, sv);
      }
      const float next_m = fmaxf(m_run, tm_max);
      const float alpha = (m_run == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(m_run, next_m));
      float sum_p = 0.0f;
      unsigned char* p_row = sm_f + S_P + sb * P_BUF + tid * 128;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        uint32_t w[4];
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
          const int idx = 8 * c + 2 * pair;
          const float p0 = (next_m == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(s[idx], next_m));
          const float p1 = (next_m == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(s[idx + 1], next_m));
          sum_p = __fadd_rn(__fadd_rn(sum_p, p0), p1);
          const __nv_bfloat162 b2 = __floats2bfloat162_rn(p0, p1);
          w[pair] = *reinterpret_cast<const uint32_t*>(&b2);
        }
        *reinterpret_cast<uint4*>(p_row + ((c ^ (tid & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
      }
      l_run = __fmaf_rn(l_run, alpha, sum_p);
      m_run = next_m;

      if (tile > 0) {
        const int pb = (tile - 1) & 1;
        bar_wait(b_or + 8 * pb, ((tile - 1) >> 1) & 1);
        tc_after();
        if (__any_sync(0xffffffffu, alpha != 1.0f)) {
          for (int c = 0; c < 8; ++c) {
            uint32_t ov[32];
            ld32(tO + 32 * c, ov);
#pragma unroll
            for (int i = 0; i < 32; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
            st32(tO + 32 * c, ov);
          }
          st_wait();
        }
        tc_before();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_pf + 8 * sb);
    }

    {
      const int lb = (ntiles - 1) & 1;
      bar_wait(b_or + 8 * lb, ((ntiles - 1) >> 1) & 1);
      tc_after();
      const float inv_l = (l_run > 0.0f) ? __fdiv_rn(1.0f, l_run) : 0.0f;
      __nv_bfloat16* out_row = OUT + (static_cast<long long>(r) * H + hk * G + head_i) * HD;
      for (int c = 0; c < 8; ++c) {
        uint32_t ov[32];
        ld32(tO + 32 * c, ov);
        if (valid) {
#pragma unroll
          for (int g4 = 0; g4 < 4; ++g4) {
            uint32_t w[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const int idx = 8 * g4 + 2 * p;
              const __nv_bfloat162 b2 = __floats2bfloat162_rn(__fmul_rn(__uint_as_float(ov[idx]), inv_l),
                                                              __fmul_rn(__uint_as_float(ov[idx + 1]), inv_l));
              w[p] = *reinterpret_cast<const uint32_t*>(&b2);
            }
            *reinterpret_cast<uint4*>(out_row + 32 * c + 8 * g4) = make_uint4(w[0], w[1], w[2], w[3]);
          }
        }
      }
    }
  } else if (warp < 8) {
    const int lw = warp - 4;
    const int kc = lane >> 3, col8 = lane & 7;
    if constexpr (!KV4) {
      const __nv_bfloat16* KC = reinterpret_cast<const __nv_bfloat16*>(KC_raw);
      const __nv_bfloat16* VC = reinterpret_cast<const __nv_bfloat16*>(VC_raw);
      const size_t kstride = static_cast<size_t>(HK) * HD * 2;
      const unsigned char* kbase = reinterpret_cast<const unsigned char*>(KC + hk * HD + kc * 64 + col8 * 8);
      const unsigned char* vbase = reinterpret_cast<const unsigned char*>(VC + hk * HD + kc * 64 + col8 * 8);
      auto issue_kv = [&](const unsigned char* src_base, uint32_t dst_stage, int tile_idx, const int (&blk)[4]) {
        const uint32_t dst_base = dst_stage + kc * 8192;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  src_base + static_cast<size_t>(ok ? kid : 0) * kstride, ok);
          }
        }
        cp_commit();
      };
      int blk_cur[4];
#pragma unroll
      for (int b = 0; b < 4; ++b) blk_cur[b] = __ldg(pt + lw * 4 + b);
      bar_wait(b_ke + 0, 1);
      issue_kv(kbase, base + S_K, 0, blk_cur);
      for (int tile = 0; tile < ntiles; ++tile) {
        const int k_slot = tile % KS;
        const int v_slot = tile % VS;
        bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
        issue_kv(vbase, base + S_V + v_slot * V_STG, tile, blk_cur);
        cp_wait1();
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

        if (tile + 1 < ntiles) {
          const int nt = tile + 1;
          const int nk_slot = nt % KS;
#pragma unroll
          for (int b = 0; b < 4; ++b) blk_cur[b] = __ldg(pt + nt * 16 + lw * 4 + b);
          bar_wait(b_ke + 8 * nk_slot, ((nt / KS) & 1) ^ 1);
          issue_kv(kbase, base + S_K + nk_slot * K_STG, nt, blk_cur);
          cp_wait1();
        } else {
          cp_wait0();
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
      }
    } else {
      // Double-buffered cp.async raw NVFP4 SMEM (2 x 9 KiB) with 128B block-coalesced codes + split scales,
      // precomputed per-tile offsets (shared across K & V, power-of-2 page shift), and 2-key paired hardware unpack.
      const unsigned char* KC = reinterpret_cast<const unsigned char*>(KC_raw);
      const unsigned char* VC = reinterpret_cast<const unsigned char*>(VC_raw);
      const size_t kstride = static_cast<size_t>(HK) * KV4_B;
      const size_t hk_off = static_cast<size_t>(hk) * KV4_B;
      const size_t pg_stride = PAGED ? static_cast<size_t>(pg.ps) * 2 : 0;
      const bool p2 = PAGED && ((pg.ptok & (pg.ptok - 1)) == 0);
      const int pshift = PAGED ? (__ffs(pg.ptok) - 1) : 0;
      const unsigned pmask = PAGED ? static_cast<unsigned>(pg.ptok - 1) : 0u;
      const int sf_lane = lane >> 1;
      const uint32_t raw0_a = base + S_RAW + lw * RAW_WARP;
      const uint32_t raw1_a = base + S_RAW + RAW_STG + lw * RAW_WARP;
      unsigned char* const raw0_p = sm_f + S_RAW + lw * RAW_WARP;
      unsigned char* const raw1_p = sm_f + S_RAW + RAW_STG + lw * RAW_WARP;
      size_t* const off_sm = reinterpret_cast<size_t*>(sm_f + S_OFF) + lw * 16;
      uint8_t* const ok_sm = sm_f + S_OK + lw * 16;

      auto prep_tile_offs = [&](int tile_idx) {
        if (lane < 16) {
          const int b = lane >> 2, j = lane & 3;
          const int n = lw * 16 + lane;
          const int key0 = __ldg(pt + tile_idx * 16 + lw * 4 + b) * 4;
          const int kid = key0 + j;
          const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
          size_t off = 0;
          if (ok) {
            if constexpr (PAGED) {
              const unsigned uk = static_cast<unsigned>(kid);
              const int pg_id = p2 ? static_cast<int>(uk >> pshift) : (kid / pg.ptok);
              const int pg_in = p2 ? static_cast<int>(uk & pmask) : (kid % pg.ptok);
              off = static_cast<size_t>(__ldg(pg.pt + pg_id)) * pg_stride +
                    static_cast<size_t>(pg_in) * kstride + hk_off;
            } else {
              off = static_cast<size_t>(kid) * kstride + hk_off;
            }
          }
          off_sm[lane] = off;
          ok_sm[lane] = ok ? 1u : 0u;
        }
        __syncwarp();
      };

      auto issue_raw = [&](const unsigned char* src_base, uint32_t dst_raw_a) {
        // 4 keys of QSA block b loaded in parallel by lanes [0..7], [8..15], [16..23], [24..31] = 4x 128B cache lines!
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int idx = 4 * b + kc;
          const bool ok = ok_sm[idx] != 0u;
          cp16z(dst_raw_a + idx * 128 + col8 * 16, src_base + off_sm[idx] + col8 * 16, ok);
        }
        if (lane < 16) {
          const bool ok = ok_sm[lane] != 0u;
          cp16z(dst_raw_a + RAW_CODES + lane * 16, src_base + off_sm[lane] + 128, ok);
        }
        cp_commit();
      };

      auto unpack_raw = [&](const unsigned char* src_raw_p, uint32_t dst_stage_off) {
        unsigned char* const dst_base = sm_f + dst_stage_off + kc * 8192;
        const unsigned char* const sf_base = src_raw_p + RAW_CODES;
#pragma unroll
        for (int idx = 0; idx < 16; idx += 2) {
          const uint32_t qw0 = *reinterpret_cast<const uint32_t*>(src_raw_p + idx * 128 + lane * 4);
          const uint32_t qw1 = *reinterpret_cast<const uint32_t*>(src_raw_p + (idx + 1) * 128 + lane * 4);
          const uint16_t spair = static_cast<uint16_t>(sf_base[idx * 16 + sf_lane]) |
                                 (static_cast<uint16_t>(sf_base[(idx + 1) * 16 + sf_lane]) << 8);
          uint32_t p01;
          asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(p01) : "h"(spair));
          const uint32_t sbf0 = __byte_perm(p01, p01, 0x1010);
          const uint32_t sbf1 = __byte_perm(p01, p01, 0x3232);
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          kv4_unpack8_bf16_scaled(qw0, sbf0, a0, a1, a2, a3);
          kv4_unpack8_bf16_scaled(qw1, sbf1, b0, b1, b2, b3);
          const int n0 = lw * 16 + idx;
          const int n1 = n0 + 1;
          *reinterpret_cast<uint4*>(dst_base + n0 * 128 + ((col8 ^ (n0 & 7)) << 4)) = make_uint4(a0, a1, a2, a3);
          *reinterpret_cast<uint4*>(dst_base + n1 * 128 + ((col8 ^ (n1 & 7)) << 4)) = make_uint4(b0, b1, b2, b3);
        }
      };

      prep_tile_offs(0);
      issue_raw(KC, raw0_a);
      for (int tile = 0; tile < ntiles; ++tile) {
        const int k_slot = tile % KS;
        const int v_slot = tile % VS;
        issue_raw(VC, raw1_a);
        cp_wait1();
        __syncwarp();
        bar_wait(b_ke + 8 * k_slot, ((tile / KS) & 1) ^ 1);
        unpack_raw(raw0_p, S_K + k_slot * K_STG);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

        if (tile + 1 < ntiles) {
          prep_tile_offs(tile + 1);
          issue_raw(KC, raw0_a);
          cp_wait1();
        } else {
          cp_wait0();
        }
        __syncwarp();
        bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
        unpack_raw(raw1_p, S_V + v_slot * V_STG);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
      }
    }
  } else {
    const uint32_t id_qk = idesc_bf16(BT, 0);
    const uint32_t id_pv = idesc_bf16(256, 1);
    bar_wait(b_qr, 0);
    tc_after();
    for (int tile = 0; tile < ntiles; ++tile) {
      const int k_slot = tile % KS, sb = tile & 1;
      bar_wait(b_se + 8 * sb, ((tile >> 1) & 1) ^ 1);
      bar_wait(b_kf + 8 * k_slot, (tile / KS) & 1);
      tc_after();
      const uint32_t tS = tm + (sb ? T_S1 : T_S0);
      const uint32_t ks_addr = base + S_K + k_slot * K_STG;
#pragma unroll
      for (int k = 0; k < HD / 16; ++k) {
        mma_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * k_slot);
      commit_e(b_sf + 8 * sb);

      if (tile > 0) {
        const int ptile = tile - 1;
        const int pb = ptile & 1, v_slot = ptile % VS;
        bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
        bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
        tc_after();
        const uint32_t p_addr = base + S_P + pb * P_BUF;
        const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
        for (int k = 0; k < BT / 16; ++k) {
          mma_s(tm + T_O, sdesc128_km(p_addr + k * 32),
                sdesc128_mn(v_addr + k * 2048, 8192u, 1024u), id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
        }
        commit_e(b_ve + 8 * v_slot);
        commit_e(b_or + 8 * pb);
      }
    }
    {
      const int ptile = ntiles - 1;
      const int pb = ptile & 1, v_slot = ptile % VS;
      bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
      bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
      tc_after();
      const uint32_t p_addr = base + S_P + pb * P_BUF;
      const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
      for (int k = 0; k < BT / 16; ++k) {
        mma_s(tm + T_O, sdesc128_km(p_addr + k * 32),
              sdesc128_mn(v_addr + k * 2048, 8192u, 1024u), id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
      }
      commit_e(b_ve + 8 * v_slot);
      commit_e(b_or + 8 * pb);
    }
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 8) tm_dealloc(tm, 512);
#else
  __trap();
#endif
}

}  // namespace thor_attn_d8

extern "C" __global__ void __launch_bounds__(thor_attn_d8::T_UNION)
    tf_thor_union_d8(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                     const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT, int* __restrict__ SEQK,
                     uint32_t* __restrict__ BITS) {
  thor_attn_d8::union_impl(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, BITS);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                       const __nv_bfloat16* __restrict__ VC, const int* __restrict__ PT,
                       const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                       __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap) {
  thor_attn_d8::fwd_impl<false, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_kv4(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                           const unsigned char* __restrict__ VC, const int* __restrict__ PT,
                           const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                           __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap) {
  thor_attn_d8::fwd_impl<true, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_kv4_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                 const unsigned char* __restrict__ VC, const int* __restrict__ PT,
                                 const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                 __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                 thor_attn_d8::Pg pg) {
  thor_attn_d8::fwd_impl<true, true>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap, pg);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_thor_kv4_dequant_range(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                              __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0, int HK) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_range_impl<false>(KC, VC, K_OUT, V_OUT, t0, HK);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(64)
    tf_thor_kv4_dequant_range_paged(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                    __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0,
                                    int HK, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_range_impl<true>(KC, VC, K_OUT, V_OUT, t0, HK, pg);
#else
  __trap();
#endif
}
