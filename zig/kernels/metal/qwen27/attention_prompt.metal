// Prompt rows' attention in absolute 512-key chunks: a row's bits never depend on how its prompt was cut.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant constexpr int PG = Q27_G, PKVH = Q27_KVH, PD = 256, PH = 128, PCK = 512, PTK = 32; // after attention_mpp.metal's G
// kv_heads is the rank's, not the model's: a split attention writes local node rows.
struct Q27PromptArgs { int start, rows, chunks, rp, key_stride, value_stride; float scale2; int kv_heads; };
typedef vec<float, 8> q27f8;
typedef vec<bfloat, 8> q27b8;
typedef vec<half, 8> q27h8;

// Rows fm and fm+8, columns fn..fn+3 of a 16-row block; past `limit` at a chunk's edge, rows read zero.
template <bool EDGE>
inline q27b8 q27_frag(const device bfloat* p, int stride, short fm, short fn, int row, int limit) {
  const device bfloat* r0 = p + fm * stride + fn;
  if (!EDGE) return q27b8(*(const device vec<bfloat, 4>*)r0, *(const device vec<bfloat, 4>*)(r0 + 8 * stride));
  const vec<bfloat, 4> z = vec<bfloat, 4>(0);
  return q27b8(row + fm < limit ? *(const device vec<bfloat, 4>*)r0 : z, row + fm + 8 < limit ? *(const device vec<bfloat, 4>*)(r0 + 8 * stride) : z);
}

// A value fragment; under `mask` (0x8000, else 0) a value that isn't finite reads as a zero of its sign.
template <bool EDGE, bool MASKED>
inline q27b8 q27_vfrag(const device bfloat* p, short fm, short fn, int row, int limit, ushort mask) {
  if (!MASKED) return q27_frag<EDGE>(p, PD, fm, fn, row, limit);
  vec<ushort, 8> x = as_type<vec<ushort, 8>>(q27_frag<EDGE>(p, PD, fm, fn, row, limit));
  const vec<ushort, 8> inf = ((x & ushort(0x7F80)) + ushort(0x0080)) & mask;  // bit 15 where the exponent is all ones
  x &= ~((inf >> 15) * ushort(0x7FFF));
  return as_type<q27b8>(x);
}

// S[16][32] += Q[16][16] K[32][16]^T, fp32 sums.
inline void q27_mma_s(thread q27f8& c0, thread q27f8& c1, q27b8 a, q27b8 b0, q27b8 b1) {
  constexpr auto d = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  _Pragma("clang loop unroll(full)") // a runtime index into a cooperative tensor is several times slower
  for (int i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

// O[16][32] += P[16][16] V[16][32], half P and fp32 sums.
inline void q27_mma_o(thread q27f8& c0, thread q27f8& c1, q27h8 a, q27b8 b0, q27b8 b1) {
  constexpr auto d = matmul2d_descriptor(16, 32, 16, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;
  auto ca = op.template get_left_input_cooperative_tensor<half, bfloat, float>();
  auto cb = op.template get_right_input_cooperative_tensor<half, bfloat, float>();
  auto cc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ca)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) { ca[i] = a[i]; cb[i] = b0[i]; cb[8 + i] = b1[i]; cc[i] = c0[i]; cc[8 + i] = c1[i]; }
  op.run(ca, cb, cc);
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) { c0[i] = cc[i]; c1[i] = cc[8 + i]; }
}

// Running state of one tile half: O over its 128 columns, and each row's max and sum (log2 domain).
struct Q27PromptRun { q27f8 O[8]; float m0, m1, l0, l1; };

// Adds the step's non-finite values (zeros in its P V) times P where a row sees the key; P passes through xs.
template <bool EDGE>
inline void q27_prompt_unmask(thread Q27PromptRun& r, q27h8 p0, q27h8 p1, int kt, int kend, const device bfloat* v,
    threadgroup float (*xs)[32][16], ushort sg, ushort lane, short fm, short fn, int n0, int n1) {
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) { xs[sg][lane][i] = float(p0[i]); xs[sg][lane][8 + i] = float(p1[i]); }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const int keys = EDGE ? min(PTK, kend - kt) : PTK;
  for (int d = 0; d < keys; d++) {
    const int b = d >> 4, g = (d >> 2) & 3, i = d & 3;
    const ushort from = ((fm & 4) << 2) | ((g & 2) << 2) | ((fm & 3) << 1) | (g & 1);
    const float pa = xs[sg][from][8 * b + i], pb = xs[sg][from][8 * b + 4 + i];
    const int key = kt + d;
    const device bfloat* row = v + (int64_t)key * PD + fn;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; j++)
      for (int x = 0; x < 4; x++) {
        const float val = float(row[16 * j + x]);
        if (isfinite(val)) continue;
        if (key < n0) r.O[j][x] += pa * val;
        if (key < n1) r.O[j][4 + x] += pb * val;
      }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
}

// One 32-key step at `kt`: S halves summed low first, masked by each row's key count, then softmax and O += PV.
template <bool EDGE, bool MASKED>
inline void q27_prompt_step(thread Q27PromptRun& r, int kt, int kend, const device bfloat* q, const device bfloat* k, const device bfloat* v,
    threadgroup float (*xs)[32][16], ushort sg, ushort lane, short fm, short fn, short h, int n0, int n1, float scale2, ushort mask) {
  q27f8 s0 = 0.0f, s1 = 0.0f;
  _Pragma("clang loop unroll_count(4)") // whole unrolling hoists every K load ahead of the products and runs slower
  for (int d = 0; d < 8; d++) q27_mma_s(s0, s1, q27_frag<false>(q + d * 16, PD, fm, fn, 0, 16), q27_frag<EDGE>(k + kt * PD + d * 16, PD, fm, fn, kt, kend), q27_frag<EDGE>(k + (kt + 16) * PD + d * 16, PD, fm, fn, kt + 16, kend));
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) { xs[sg][lane][i] = s0[i]; xs[sg][lane][8 + i] = s1[i]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 8; i++) {
    const float o0 = xs[sg ^ 1][lane][i], o1 = xs[sg ^ 1][lane][8 + i];
    s0[i] = h ? o0 + s0[i] : s0[i] + o0;
    s1[i] = h ? o1 + s1[i] : s1[i] + o1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float x0 = -INFINITY, x1 = -INFINITY;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 4; i++) {
    const int key = kt + fn + i;
    s0[i] = key < n0 ? s0[i] * scale2 : -INFINITY;
    s1[i] = key + 16 < n0 ? s1[i] * scale2 : -INFINITY;
    s0[4 + i] = key < n1 ? s0[4 + i] * scale2 : -INFINITY;
    s1[4 + i] = key + 16 < n1 ? s1[4 + i] * scale2 : -INFINITY;
    x0 = max(x0, max(s0[i], s1[i]));
    x1 = max(x1, max(s0[4 + i], s1[4 + i]));
  }
  x0 = max(x0, simd_shuffle_xor(x0, 1)); x0 = max(x0, simd_shuffle_xor(x0, 8));
  x1 = max(x1, simd_shuffle_xor(x1, 1)); x1 = max(x1, simd_shuffle_xor(x1, 8));
  const float nm0 = max(r.m0, x0), nm1 = max(r.m1, x1);
  const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp2(r.m0 - nm0);
  const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp2(r.m1 - nm1);
  q27h8 p0, p1;
  float y0 = 0.0f, y1 = 0.0f;
  _Pragma("clang loop unroll(full)")
  for (int i = 0; i < 4; i++) {
    const float a0 = s0[i] == -INFINITY ? 0.0f : fast::exp2(s0[i] - nm0), a1 = s1[i] == -INFINITY ? 0.0f : fast::exp2(s1[i] - nm0);
    const float b0 = s0[4 + i] == -INFINITY ? 0.0f : fast::exp2(s0[4 + i] - nm1), b1 = s1[4 + i] == -INFINITY ? 0.0f : fast::exp2(s1[4 + i] - nm1);
    p0[i] = half(a0); p1[i] = half(a1); p0[4 + i] = half(b0); p1[4 + i] = half(b1);
    y0 += a0 + a1;
    y1 += b0 + b1;
  }
  y0 += simd_shuffle_xor(y0, 1); y0 += simd_shuffle_xor(y0, 8);
  y1 += simd_shuffle_xor(y1, 1); y1 += simd_shuffle_xor(y1, 8);
  if (x0 != -INFINITY) { r.l0 = r.l0 * f0 + y0; r.m0 = nm0; }
  if (x1 != -INFINITY) { r.l1 = r.l1 * f1 + y1; r.m1 = nm1; }
  if (f0 != 1.0f || f1 != 1.0f) {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; j++) for (int i = 0; i < 4; i++) { r.O[j][i] *= f0; r.O[j][4 + i] *= f1; }
  }
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 8; j += 2) {
    q27_mma_o(r.O[j], r.O[j + 1], p0, q27_vfrag<EDGE, MASKED>(v + kt * PD + j * 16, fm, fn, kt, kend, mask), q27_vfrag<EDGE, MASKED>(v + kt * PD + (j + 1) * 16, fm, fn, kt, kend, mask));
    q27_mma_o(r.O[j], r.O[j + 1], p1, q27_vfrag<EDGE, MASKED>(v + (kt + 16) * PD + j * 16, fm, fn, kt + 16, kend, mask), q27_vfrag<EDGE, MASKED>(v + (kt + 16) * PD + (j + 1) * 16, fm, fn, kt + 16, kend, mask));
  }
  if (MASKED && mask != 0) q27_prompt_unmask<EDGE>(r, p0, p1, kt, kend, v, xs, sg, lane, fm, fn, n0, n1);
}

// One chunk's partial per packed row: a simdgroup pair halves the head dim; only the last step reads bounded.
template <int SG, bool MASKED>
kernel void q27_attn_prompt(device const bfloat* QA [[buffer(0)]], device const Q27AttnReadPtrs* caches [[buffer(1)]], constant Q27PromptArgs& args [[buffer(2)]],
    device float* PO [[buffer(3)]], device float* PM [[buffer(4)]], device float* PL [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  const short qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
  const short h = sg & 1;
  const int tile = int(tg.z) * (SG / 2) + (sg >> 1);
  const int hk = int(tg.x), c = int(tg.y);
  const bool live = tile * 16 < args.rp;
  threadgroup float xs[SG][32][16];
  const int r0 = tile * 16 + fm, r1 = r0 + 8;
  const int n0 = live && r0 < args.rows * PG ? args.start + r0 / PG + 1 : 0;
  const int n1 = live && r1 < args.rows * PG ? args.start + r1 / PG + 1 : 0;
  const int last = min(args.rows * PG, (int(tg.z) + 1) * (SG / 2) * 16) - 1;
  const int seen_tg = args.start + last / PG + 1;
  const int kbeg = c * PCK;
  int kend = min(kbeg + PCK, args.start + args.rows);
  if (kbeg >= seen_tg) {
    if (live && h == 0 && (lane & 9) == 0) {
      const int64_t base = ((int64_t)hk * args.chunks + c) * args.rp + tile * 16;
      PM[base + fm] = -INFINITY; PL[base + fm] = 0.0f;
      PM[base + fm + 8] = -INFINITY; PL[base + fm + 8] = 0.0f;
    }
    return;
  }
  kend = min(kend, kbeg + (seen_tg - kbeg + PTK - 1) / PTK * PTK);
  const device bfloat* q = QA + ((int64_t)hk * args.rp + (live ? tile * 16 : 0)) * PD + h * PH;
  const device bfloat* k = caches[0].keys + (int64_t)hk * args.key_stride + h * PH;
  const device bfloat* v = caches[0].values + (int64_t)hk * args.value_stride + h * PH;
  Q27PromptRun r;
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 8; j++) r.O[j] = 0.0f;
  r.m0 = -INFINITY; r.m1 = -INFINITY; r.l0 = 0.0f; r.l1 = 0.0f;
  int kt = kbeg;
  if (!MASKED) {  // main's loop; q27_attn_prompt_pick sends MASKED when a value some row must not see isn't finite
    for (; kt + PTK <= kend; kt += PTK) q27_prompt_step<false, false>(r, kt, kend, q, k, v, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
    if (kt < kend) q27_prompt_step<true, false>(r, kt, kend, q, k, v, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
  } else {
    // 0 times a non-finite value is NaN: if one sits past `seen` (fewest keys a live row sees), mask, then unmask
    const int seen = simd_min(min(n0 ? n0 : INT_MAX, n1 ? n1 : INT_MAX));
    const ushort mask = q27_nonfinite(v, max(seen, kbeg), kend, lane) ? 0x8000 : 0;
    const int seen_by_all = kbeg + max(min(seen, kend) - kbeg, 0) / PTK * PTK;  // steps below it: every live row sees all 32 keys
    for (; kt < seen_by_all; kt += PTK) q27_prompt_step<false, false>(r, kt, kend, q, k, v, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
    for (; kt < kend; kt += PTK) q27_prompt_step<true, true>(r, kt, kend, q, k, v, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, mask);
  }
  if (!live) return;
  const int64_t base = ((int64_t)hk * args.chunks + c) * args.rp + tile * 16;
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 8; j++) {
    device float* dst = PO + (base + fm) * PD + h * PH + j * 16 + fn;
    *(device float4*)dst = float4(r.O[j][0], r.O[j][1], r.O[j][2], r.O[j][3]);
    *(device float4*)(dst + 8 * PD) = float4(r.O[j][4], r.O[j][5], r.O[j][6], r.O[j][7]);
  }
  if (h == 0 && (lane & 9) == 0) {
    PM[base + fm] = r.m0; PL[base + fm] = r.l0;
    PM[base + fm + 8] = r.m1; PL[base + fm + 8] = r.l1;
  }
}
#define Q27_PROMPT(SG, M, NAME) template [[host_name(NAME #SG)]] kernel void q27_attn_prompt<SG, M>(device const bfloat*, device const Q27AttnReadPtrs*, constant Q27PromptArgs&, device float*, device float*, device float*, uint3, ushort, ushort);
Q27_PROMPT(8, false, "q27_attn_prompt_")
Q27_PROMPT(8, true, "q27_attn_prompt_masked_")

#if !defined(TF_PAGE_TOKENS)
// Streaming FlashAttention-2 prompt kernel: loops over all causal keys [0 .. seen_tg) and writes normalized bf16 directly to OUT.
// Eliminates the O(rows * context) split-KV partial buffer and the second-pass merge kernel.
template <int SG, bool MASKED>
kernel void q27_attn_prompt_stream(device const bfloat* QA [[buffer(0)]], device const Q27AttnReadPtrs* caches [[buffer(1)]], constant Q27PromptArgs& args [[buffer(2)]],
    device bfloat* OUT [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
  const short qid = lane >> 2, fm = (qid & 4) | ((lane >> 1) & 3), fn = ((qid & 2) | (lane & 1)) * 4;
  const short h = sg & 1;
  const int tile = int(tg.z) * (SG / 2) + (sg >> 1);
  const int hk = int(tg.x);
  const bool live = tile * 16 < args.rp;
  threadgroup float xs[SG][32][16];
  const int r0 = tile * 16 + fm, r1 = r0 + 8;
  const int n0 = live && r0 < args.rows * PG ? args.start + r0 / PG + 1 : 0;
  const int n1 = live && r1 < args.rows * PG ? args.start + r1 / PG + 1 : 0;
  const int last = min(args.rows * PG, (int(tg.z) + 1) * (SG / 2) * 16) - 1;
  const int seen_tg = args.start + last / PG + 1;
  const int kend = min(args.start + args.rows, (seen_tg + PTK - 1) / PTK * PTK);
  const device bfloat* q = QA + ((int64_t)hk * args.rp + (live ? tile * 16 : 0)) * PD + h * PH;
  const device bfloat* ks = caches[0].keys + h * PH + (int64_t)hk * args.key_stride;
  const device bfloat* vs = caches[0].values + h * PH + (int64_t)hk * args.value_stride;
  Q27PromptRun rs;
  _Pragma("clang loop unroll(full)")
  for (int j = 0; j < 8; j++) rs.O[j] = 0.0f;
  rs.m0 = -INFINITY; rs.m1 = -INFINITY; rs.l0 = 0.0f; rs.l1 = 0.0f;
  int kt = 0;
  if (!MASKED) {
    for (; kt + PTK <= kend; kt += PTK) q27_prompt_step<false, false>(rs, kt, kend, q, ks, vs, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
    if (kt < kend) q27_prompt_step<true, false>(rs, kt, kend, q, ks, vs, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
  } else {
    const int seen = simd_min(min(n0 ? n0 : INT_MAX, n1 ? n1 : INT_MAX));
    const ushort mask = q27_nonfinite(vs, seen, kend, lane) ? 0x8000 : 0;
    const int seen_by_all = max(min(seen, kend), 0) / PTK * PTK;
    for (; kt < seen_by_all; kt += PTK) q27_prompt_step<false, false>(rs, kt, kend, q, ks, vs, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, 0);
    for (; kt < kend; kt += PTK) q27_prompt_step<true, true>(rs, kt, kend, q, ks, vs, xs, sg, lane, fm, fn, h, n0, n1, args.scale2, mask);
  }
  if (!live) return;
  const int heads = PG * args.kv_heads;
  if (r0 < args.rows * PG) {
    const float inv0 = 1.0f / rs.l0;
    const int64_t at0 = ((int64_t)(r0 / PG) * heads + (hk * PG + r0 % PG)) * PD + h * PH + fn;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; j++) {
      *(device bfloat4*)(OUT + at0 + j * 16) = bfloat4(bfloat(rs.O[j][0] * inv0), bfloat(rs.O[j][1] * inv0), bfloat(rs.O[j][2] * inv0), bfloat(rs.O[j][3] * inv0));
    }
  }
  if (r1 < args.rows * PG) {
    const float inv1 = 1.0f / rs.l1;
    const int64_t at1 = ((int64_t)(r1 / PG) * heads + (hk * PG + r1 % PG)) * PD + h * PH + fn;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 8; j++) {
      *(device bfloat4*)(OUT + at1 + j * 16) = bfloat4(bfloat(rs.O[j][4] * inv1), bfloat(rs.O[j][5] * inv1), bfloat(rs.O[j][6] * inv1), bfloat(rs.O[j][7] * inv1));
    }
  }
}
#define Q27_PROMPT_STREAM(SG, M, NAME) template [[host_name(NAME #SG)]] kernel void q27_attn_prompt_stream<SG, M>(device const bfloat*, device const Q27AttnReadPtrs*, constant Q27PromptArgs&, device bfloat*, uint3, ushort, ushort);
Q27_PROMPT_STREAM(2, false, "q27_attn_prompt_stream_")
Q27_PROMPT_STREAM(2, true, "q27_attn_prompt_stream_masked_")
Q27_PROMPT_STREAM(4, false, "q27_attn_prompt_stream_")
Q27_PROMPT_STREAM(4, true, "q27_attn_prompt_stream_masked_")
Q27_PROMPT_STREAM(8, false, "q27_attn_prompt_stream_")
Q27_PROMPT_STREAM(8, true, "q27_attn_prompt_stream_masked_")
#endif

// flag[0] = 1 if a value some row must not see isn't finite: keys start + 1 to start + rows, a simdgroup a key.
kernel void q27_attn_prompt_scan(device const Q27AttnReadPtrs* caches [[buffer(0)]], constant Q27PromptArgs& args [[buffer(1)]],
    device atomic_uint* flag [[buffer(2)]], uint3 tg [[threadgroup_position_in_grid]], uint3 groups [[threadgroups_per_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
  const device bfloat* v = caches[0].values + (int64_t)tg.x * args.value_stride;
  uint inf = 0;
  for (int key = args.start + 1 + int(tg.y) * sgs + sg; key < args.start + args.rows; key += int(groups.y) * sgs) {
    const uint4 w = *(const device uint4*)(v + (int64_t)key * PD + lane * 8);
    inf |= q27_inf2(w.x) | q27_inf2(w.y) | q27_inf2(w.z) | q27_inf2(w.w);
  }
  if (simd_any(inf != 0) && lane == 0) atomic_fetch_or_explicit(flag, 1u, memory_order_relaxed);
}

// The indirect grids: q27_attn_prompt's if the scan found nothing, else the masked kernel's (core/prompt_pick.metal).
TF_PROMPT_PICK(q27_attn_prompt_pick)

// A packed row's chunks merged in key order, normalized and written as the row's head output.
kernel void q27_attn_prompt_merge(device const float* PO [[buffer(0)]], device const float* PM [[buffer(1)]], device const float* PL [[buffer(2)]],
    constant Q27PromptArgs& args [[buffer(3)]], device bfloat* OUT [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int hk = int(tg.x), r = int(tg.y);
  constexpr int DP = PD / 32;
  float m = -INFINITY, l = 0.0f, o[DP];
  for (int i = 0; i < DP; i++) o[i] = 0.0f;
  for (int c = 0; c < args.chunks; c++) {
    const int64_t row = ((int64_t)hk * args.chunks + c) * args.rp + r;
    const float mc = PM[row];
    if (mc == -INFINITY) continue;
    const float lc = PL[row];
    const float nm = max(m, mc);
    const float f1 = fast::exp2(m - nm), f2 = fast::exp2(mc - nm);
    l = l * f1 + lc * f2;
    for (int i = 0; i < DP; i++) o[i] = o[i] * f1 + PO[row * PD + lane * DP + i] * f2;
    m = nm;
  }
  const int node = r / PG, head = hk * PG + r % PG;
  const int64_t at = ((int64_t)node * (PG * args.kv_heads) + head) * PD + lane * DP;
  for (int i = 0; i < DP; i++) OUT[at + i] = static_cast<bfloat>(o[i] / l);
}

// A single Mac's query heads (Q27_G * Q27_KVH) are known at compile time: main's kernel, so one Mac runs unpaired code.
kernel void q27_attn_prompt_merge_single(device const float* PO [[buffer(0)]], device const float* PM [[buffer(1)]], device const float* PL [[buffer(2)]],
    constant Q27PromptArgs& args [[buffer(3)]], device bfloat* OUT [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int hk = int(tg.x), r = int(tg.y);
  constexpr int DP = PD / 32;
  float m = -INFINITY, l = 0.0f, o[DP];
  for (int i = 0; i < DP; i++) o[i] = 0.0f;
  for (int c = 0; c < args.chunks; c++) {
    const int64_t row = ((int64_t)hk * args.chunks + c) * args.rp + r;
    const float mc = PM[row];
    if (mc == -INFINITY) continue;
    const float lc = PL[row];
    const float nm = max(m, mc);
    const float f1 = fast::exp2(m - nm), f2 = fast::exp2(mc - nm);
    l = l * f1 + lc * f2;
    for (int i = 0; i < DP; i++) o[i] = o[i] * f1 + PO[row * PD + lane * DP + i] * f2;
    m = nm;
  }
  const int node = r / PG, head = hk * PG + r % PG;
  for (int i = 0; i < DP; i++) OUT[((int64_t)node * (PG * PKVH) + head) * PD + lane * DP + i] = static_cast<bfloat>(o[i] / l);
}
