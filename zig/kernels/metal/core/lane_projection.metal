#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// 1-16 bf16 rows share each group's weight read; every row's sums and split-K order hold at every width.

#ifndef TF_SIMD_FRAGS
#define TF_SIMD_FRAGS 0
#endif

#ifndef TF_PRECOMPUTE_SUMS
#define TF_PRECOMPUTE_SUMS 0
#endif
#ifndef TF_ROW_BLOCKS
#define TF_ROW_BLOCKS 0
#endif
// TF_INLINE_SUMS: each split adds its rows' group sums with the sums pass's own loop (no sums dispatch, same words).
#ifndef TF_INLINE_SUMS
#define TF_INLINE_SUMS 0
#endif
#if TF_INLINE_SUMS
// A split's groups at most; its (group, row) sums sit in threadgroup memory as XS does with stride 16.
constant constexpr int TF_GPS = (TF_GN + TF_SK - 1) / TF_SK;
#endif
#ifndef TF_YS
#define TF_YS TF_N
#endif
// Output rows lie TF_YS elements apart, so a member of a fused stack writes its columns of the fused rows.
#define TF_ODD_WORDS (TF_GROUP * TF_BITS / 32 % 2)

constant constexpr int NT = 32, GS = TF_GROUP, KG = TF_K / GS, NF = NT / 16;
constant constexpr int WP = GS * TF_BITS / 32;

#if TF_ODD_WORDS
struct tf_raw { uint w[WP]; uint4 s[NF]; }; // 3- and 5-bit groups of 32 are an odd word count, loaded a word at a time
#else
struct tf_raw { uint2 w[WP / 2]; uint4 s[NF]; }; // a lane's packed code words and its scale/bias quads for one group
#endif

inline tf_raw tf_lane_fetch(const device uint* W, const device uint4* SB, int tile, int g, int g_end, int n0, int lane,
                            short fn) {
  tf_raw raw;
  const bool ok = g < g_end;
  const device uint2* src = (const device uint2*)(W + (((size_t)tile * KG + (ok ? g : 0)) * NT + lane) * WP);
#if TF_ODD_WORDS
  for (int i = 0; i < WP; i++) raw.w[i] = ok && n0 + lane < TF_N ? ((const device uint*)src)[i] : 0u;
#elif TF_BITS != 4 && TF_BITS != 8
  for (int i = 0; i < WP / 2; i++) raw.w[i] = ok && n0 + lane < TF_N ? src[i] : uint2(0);
#else
  for (int i = 0; i < WP / 2; i++) raw.w[i] = uint2(0);
#endif
#if TF_SIMD_FRAGS
  const device uint2* sb2 = (const device uint2*)SB;
  for (int f = 0; f < NF; f++) {
    const int col = n0 + f * 16 + fn;
    raw.s[f] = uint4(ok && col < TF_N ? sb2[((size_t)g * TF_N + col) / 2] : uint2(0),
                     ok && col + 8 < TF_N ? sb2[((size_t)g * TF_N + col + 8) / 2] : uint2(0));
  }
#else
  // Four lanes load the metadata quads and broadcast them; all 32 lanes fetch, even for inactive rows.
  const ushort leader = ushort((fn & 8) | ((fn >> 2) & 1));
  for (int f = 0; f < NF; f++) {
    const uint4 sb = lane == int(leader) && ok && n0 + f * 16 + fn < TF_N
      ? SB[((size_t)(ok ? g : 0) * TF_N + n0 + f * 16 + fn) / 4] : uint4(0);
    raw.s[f] = simd_shuffle(sb, leader);
  }
#endif
  return raw;
}

inline float tf_lane_xsum(const device bfloat* X, int m, int g, int M) {
  float acc = 0.0f;
  if (m < M) for (int i = 0; i < GS; i++) acc += float(X[(size_t)m * TF_K + g * GS + i]);
  return acc;
}

// Codes: 4/8-bit device views; 2/3-bit widened to nibbles, 5/6-bit to bytes.
#if TF_BITS == 4
#define TF_STAGE_CODES(raw)
#define TF_GROUP_PRODUCT(g) \
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> b( \
      (device uchar*)W + ((size_t)tile * KG + (g)) * (NT * GS / 2), dextents<int32_t, 2>(GS, NT)); \
    auto a = tA.slice((g) * GS, 0); \
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>(); \
    op.run(a, b, P);
#elif TF_BITS == 8
#define TF_STAGE_CODES(raw)
#define TF_GROUP_PRODUCT(g) \
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> b( \
      (device uint8_t*)W + ((size_t)tile * KG + (g)) * (NT * GS), dextents<int32_t, 2>(GS, NT)); \
    auto a = tA.slice((g) * GS, 0); \
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>(); \
    op.run(a, b, P);
#else
#if TF_BITS < 4
inline void tf_stage_codes(threadgroup uint* stage, thread const tf_raw& raw, int lane) {
    uint words[WP + 1];
#if TF_ODD_WORDS
    for (int i = 0; i < WP; i++) words[i] = raw.w[i];
#else
    for (int i = 0; i < WP / 2; i++) { words[2*i] = raw.w[i].x; words[2*i+1] = raw.w[i].y; }
#endif
    words[WP] = 0u;
#if TF_BITS == 3
    for (int c = 0; c < GS / 8; c++) {
      const int bit = 24 * c, i = bit >> 5, sh = bit & 31;
      uint pack = words[i] >> sh;
      if (sh > 8) pack |= words[i + 1] << (32 - sh);
      uint nib = 0u;
      for (int j = 0; j < 8; j++) nib |= ((pack >> (3 * j)) & 7u) << (4 * j);
      stage[lane * (GS / 8) + c] = nib;
    }
#else
    for (int c = 0; c < GS / 8; c++) { // word c/2's half c%2: 8 codes of 2 bits to 8 nibbles
      uint v = (words[c >> 1] >> (16 * (c & 1))) & 0xFFFFu;
      v = (v | (v << 8)) & 0x00FF00FFu;
      v = (v | (v << 4)) & 0x0F0F0F0Fu;
      v = (v | (v << 2)) & 0x33333333u;
      stage[lane * (GS / 8) + c] = v;
    }
#endif
}
#else
inline void tf_stage_codes(threadgroup uint* stage, thread const tf_raw& raw, int lane) {
    uint words[WP + 1];
#if TF_ODD_WORDS
    for (int i = 0; i < WP; i++) words[i] = raw.w[i];
#else
    for (int i = 0; i < WP / 2; i++) { words[2*i] = raw.w[i].x; words[2*i+1] = raw.w[i].y; }
#endif
    words[WP] = 0u;
    for (int c = 0; c < GS / 4; c++) {
      uint word = 0u;
      for (int j = 0; j < 4; j++) {
        const int bit = (4*c + j) * TF_BITS, i = bit >> 5, sh = bit & 31;
        uint code = words[i] >> sh;
        if (sh + TF_BITS > 32) code |= words[i+1] << (32-sh);
        word |= (code & ((1u << TF_BITS)-1u)) << (8*j);
      }
      stage[lane * (GS / 4) + c] = word;
    }
}
#endif
#define TF_STAGE_CODES(raw) tf_stage_codes(stage, raw, lane);
#define TF_GROUP_PRODUCT(g) \
    simdgroup_barrier(mem_flags::mem_threadgroup); \
    auto a = tA.slice((g) * GS, 0); \
    auto P = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>(); \
    op.run(a, b, P); \
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif

#if TF_PRECOMPUTE_SUMS
#define TF_SUM_VALUE(row, g) ((row) < M ? XS[(g) * mdims[1] + (row)] : 0.0f)
#else
#define TF_SUM_VALUE(row, g) tf_lane_xsum(X, row, g, M)
#endif

// Each group loads packed codes or stages widened codes, performs the tensor product, then applies the scale/bias FMAs.
#define TF_LANE_GROUP(g, raw)                                                                                  \
  {                                                                                                            \
    TF_STAGE_CODES(raw) \
    float s[NF][4], bb[NF][4];                                                                                 \
    for (int f = 0; f < NF; f++) {                                                                             \
      const vec<bfloat, 8> v = as_type<vec<bfloat, 8>>(raw.s[f]);                                              \
      for (int j = 0; j < 4; j++) { s[f][j] = float(v[2 * j]); bb[f][j] = float(v[2 * j + 1]); }               \
    }                                                                                                          \
    raw = tf_lane_fetch(W, sbv, tile, (g) + TF_PF, g_end, n0, lane, fn);                                       \
    TF_GROUP_PRODUCT(g) \
    const float xs0 = TF_SUM_VALUE(fm, g); \
    const float xs1 = TF_SUM_VALUE(fm + 8, g); \
    for (int f = 0; f < NF; f++)                                                                               \
      for (int r = 0; r < 2; r++)                                                                              \
        for (int j = 0; j < 4; j++) {                                                                          \
          const int i = f * 8 + r * 4 + j;                                                                     \
          C[i] = fma(s[f][j], P[TF_SIMD_FRAGS ? r * 8 + f * 4 + j : i],                                         \
                     fma(bb[f][j], r ? xs1 : xs0, C[i]));                                       \
        }                                                                                                      \
  }

[[kernel]] void tf_lane(const device bfloat* X [[buffer(0)]], const device uint* W [[buffer(1)]],
    const device bfloat* SBt [[buffer(2)]], const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]],
#if TF_PRECOMPUTE_SUMS
    const device float* XS [[buffer(5)]],
#endif
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]],
#if TF_ROW_BLOCKS
    uint2 tg [[threadgroup_position_in_grid]]
#else
    uint tgx [[threadgroup_position_in_grid]]
#endif
) {
#if TF_ROW_BLOCKS
  const int row0 = int(tg.y) * 16, rows = mdims[0] - row0;
  if (rows <= 0) return;
  X += (size_t)row0 * TF_K;
  Y += (size_t)row0 * TF_YS;
#if TF_PRECOMPUTE_SUMS
  XS += row0;
#endif
#endif
  const int lane = int(lanei), sg = int(sgi);
  const short qid = short(lane) >> 2;
  const short fm = (qid & 4) | ((short(lane) >> 1) & 3);
#if TF_SIMD_FRAGS
  const short fn = ((short(lane) & 8) >> 1) | ((short(lane) & 1) << 1);
#else
  const short fn = ((qid & 2) | (short(lane) & 1)) * 4;
#endif
#if TF_ROW_BLOCKS
  const int M = min(rows, 16);
  const int tile = tf_tile(int(tg.x));
#else
  const int M = mdims[0];
  const int tile = tf_tile(int(tgx));
#endif
  const int n0 = tile * NT;
  const int g_begin = TF_G0 + (sg * TF_GN) / TF_SK, g_end = TF_G0 + ((sg + 1) * TF_GN) / TF_SK;
  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
#if TF_BITS < 4
  threadgroup uint stage_all[TF_SK * NT * (GS / 8)];
  threadgroup uint* stage = stage_all + sg * NT * (GS / 8);
  tensor<threadgroup uint4b_format, dextents<int32_t, 2>, tensor_inline> b((threadgroup uchar*)stage, dextents<int32_t, 2>(GS, NT));
#elif TF_BITS != 4 && TF_BITS != 8
  threadgroup uint stage_all[TF_SK * NT * (GS / 4)];
  threadgroup uint* stage = stage_all + sg * NT * (GS / 4);
  tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> b((threadgroup uint8_t*)stage, dextents<int32_t, 2>(GS, NT));
#endif
  const device uint4* sbv = (const device uint4*)SBt;
  float C[NF * 8];
  for (int i = 0; i < NF * 8; i++) C[i] = 0.0f;
#if TF_INLINE_SUMS && !TF_PRECOMPUTE_SUMS
  // the split's group sums up front, a (group, row) chain a lane at a time over the pass's rows: the same words
  threadgroup float xs_all[TF_SK * TF_GPS * 16];
  threadgroup float* XT = xs_all + sg * TF_GPS * 16;
  for (int p = lane; p < (g_end - g_begin) * 16; p += 32) XT[p] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = lane; p < (g_end - g_begin) * M; p += 32) XT[(p / M) * 16 + p % M] = tf_lane_xsum(X, p % M, g_begin + p / M, M);
  simdgroup_barrier(mem_flags::mem_threadgroup);
#undef TF_SUM_VALUE
#define TF_SUM_VALUE(row, g) XT[((g) - g_begin) * 16 + (row)]
#endif
  tf_raw r0 = tf_lane_fetch(W, sbv, tile, g_begin, g_end, n0, lane, fn);
#if TF_PF == 2
  tf_raw r1 = tf_lane_fetch(W, sbv, tile, g_begin + 1, g_end, n0, lane, fn);
  for (int g = g_begin; g < g_end; g += 2) {
    TF_LANE_GROUP(g, r0)
    if (g + 1 < g_end) TF_LANE_GROUP(g + 1, r1)
  }
#else
  for (int g = g_begin; g < g_end; g++) TF_LANE_GROUP(g, r0)
#endif
  threadgroup float part[(TF_SK > 1 ? TF_SK - 1 : 1) * NF * 8 * 32];
  if (TF_SK > 1) {
    if (sg > 0) for (int i = 0; i < NF * 8; i++) part[((sg - 1) * NF * 8 + i) * 32 + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0)
      for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < NF * 8; i++) C[i] += part[((s2 - 1) * NF * 8 + i) * 32 + lane];
  }
  if (sg == 0)
    for (int f = 0; f < NF; f++)
      for (int r = 0; r < 2; r++) {
        const int m = fm + 8 * r;
        const int nn = n0 + f * 16 + fn;
        if (m < M && nn < TF_N)
          for (int j = 0; j < 4; j++) {
            const int col = nn + (TF_SIMD_FRAGS ? (j & 1) + 8 * (j >> 1) : j);
            if (col < TF_N) Y[(size_t)m * TF_YS + col] = static_cast<TF_OUT>(C[f * 8 + r * 4 + j]);
          }
      }
}

#if TF_PRECOMPUTE_SUMS
kernel void tf_lane_sums(const device bfloat* X [[buffer(0)]],constant int& rows [[buffer(1)]],device float* XS [[buffer(2)]],constant int& stride [[buffer(3)]],uint index [[thread_position_in_grid]]) {
  const int row=int(index)%stride,group=int(index)/stride;
  if(group>=KG)return;
  XS[index]=tf_lane_xsum(X,row,group,rows);
}
#endif

#if TF_BITS == 4
kernel void tf_lane_pair(const device bfloat* X [[buffer(0)]],const device uint* W [[buffer(1)]],const device bfloat* SB [[buffer(2)]],const device int* mdims [[buffer(3)]],device TF_OUT* Y [[buffer(4)]],
#if TF_PRECOMPUTE_SUMS
const device float* XS [[buffer(5)]],
#endif
uint group_id [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],uint thread_id [[thread_position_in_threadgroup]],uint tile_id [[threadgroup_position_in_grid]]) {
  const uint sg=group_id/2,tip=thread_id-sg*64;
  const int M=mdims[0],tile=tf_tile(int(tile_id)),n0=tile*NT;
  const int first=TF_G0+(int(sg)*TF_GN)/TF_SK,last=TF_G0+((int(sg)+1)*TF_GN)/TF_SK;
  constexpr auto descriptor=matmul2d_descriptor(16,NT,GS,false,true,false,matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor,execution_simdgroups<2>> op;
  tensor<device bfloat,dextents<int32_t,2>,tensor_inline> a((device bfloat*)X,dextents<int32_t,2>(TF_K,M));
  tensor<device uint4b_format,dextents<int32_t,2>,tensor_inline> b0((device uchar*)W,dextents<int32_t,2>(GS,NT));
  auto a0=a.slice(0,0);
  auto p=op.template get_destination_cooperative_tensor<decltype(a0),decltype(b0),float>();
  short column[8],row[8];float value[8];
  for(int i=0;i<8;i++){auto index=p.get_multidimensional_index(i);column[i]=index[0];row[i]=index[1];value[i]=0.0f;}
  for(int group=first;group<last;group++) {
    tensor<device uint4b_format,dextents<int32_t,2>,tensor_inline> b((device uchar*)W+((size_t)tile*KG+group)*(NT*GS/2),dextents<int32_t,2>(GS,NT));
    auto x=a.slice(group*GS,0);op.run(x,b,p);
    for(int i=0;i<8;i++) {
      const int n=n0+column[i];
      const float scale=float(SB[(size_t(group)*TF_N+n)*2]),bias=float(SB[(size_t(group)*TF_N+n)*2+1]);
#if TF_PRECOMPUTE_SUMS
      const float sum=XS[group*16+row[i]];
#else
      const float sum=tf_lane_xsum(X,row[i],group,M);
#endif
      value[i]=fma(scale,p[i],fma(bias,sum,value[i]));
    }
  }
  threadgroup float partial[(TF_SK>1?TF_SK-1:1)*8*64];
  if(TF_SK>1) {
    if(sg>0) for(int i=0;i<8;i++) partial[((sg-1)*8+i)*64+tip]=value[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) for(int part=1;part<TF_SK;part++)for(int i=0;i<8;i++)value[i]+=partial[((part-1)*8+i)*64+tip];
  }
  if(sg==0)for(int i=0;i<8;i++)if(row[i]<M)Y[size_t(row[i])*TF_YS+n0+column[i]]=TF_OUT(value[i]);
}
#endif

#if (TF_BITS == 4 || TF_BITS == 5 || TF_BITS == 6 || TF_BITS == 8) && defined(TF_REG)
// A lane's codes (4/8-bit: two/four quads; 5/6-bit split-plane: low nibbles + hi plane), metadata quads and sums.
#if TF_BITS == 8
struct tf_reg_load { uint4 w[4]; uint4 q0, q1; float x0, x1; };
constant constexpr int TF_REG_STRIDE = 128;
#define TF_REG_CODES(wg, lane) {wg[lane], wg[32 + lane], wg[64 + lane], wg[96 + lane]}
#else
constant constexpr int TF_REG_STRIDE = TF_BITS == 6 ? 96 : TF_BITS == 5 ? 80 : 64;
struct tf_reg_load {
  uint4 w0, w1;
#if TF_BITS == 5
  uint2 h;
#elif TF_BITS == 6
  uint4 h;
#endif
  uint4 q0, q1;
  float x0, x1;
};
#if TF_BITS == 5
#define TF_REG_CODES(wg, lane) wg[lane], wg[32 + lane], ((const device uint2*)(wg + 64))[lane]
#elif TF_BITS == 6
#define TF_REG_CODES(wg, lane) wg[lane], wg[32 + lane], wg[64 + lane]
#else
#define TF_REG_CODES(wg, lane) wg[lane], wg[32 + lane]
#endif
#endif

#ifdef TF_FUSED
inline tf_reg_load tf_reg_fetch_w(const device uint4* wt, const device uint4* sbv, int g, int n, int lane) {
  const device uint4* wg = wt + (size_t)g * TF_REG_STRIDE;
  return {TF_REG_CODES(wg, lane), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], 0.0f, 0.0f};
}

template <typename XSP>
inline void tf_reg_sums(thread tf_reg_load& l, XSP XS, int g, int m, int stride) {
  l.x0 = XS[g * stride + m];
  l.x1 = XS[g * stride + m + 8];
}

template <typename XSP>
inline tf_reg_load tf_reg_fetch(const device uint4* wt, const device uint4* sbv, XSP XS, int g, int n, int m, int stride, int lane) {
  tf_reg_load l = tf_reg_fetch_w(wt, sbv, g, n, lane);
  tf_reg_sums(l, XS, g, m, stride);
  return l;
}
#else
inline tf_reg_load tf_reg_fetch(const device uint4* wt, const device uint4* sbv, const device float* XS, int g, int n, int m, int stride, int lane) {
  const device uint4* wg = wt + (size_t)g * TF_REG_STRIDE;
  return {TF_REG_CODES(wg, lane), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XS[g * stride + m], XS[g * stride + m + 8]};
}
#endif

#if TF_INLINE_SUMS
inline tf_reg_load tf_reg_fetch_tg(const device uint4* wt, const device uint4* sbv, const threadgroup float* XT, int g, int first, int n, int m, int lane) {
  const device uint4* wg = wt + (size_t)g * TF_REG_STRIDE;
  return {TF_REG_CODES(wg, lane), sbv[((size_t)g * TF_N + n) / 4], sbv[((size_t)g * TF_N + n + 16) / 4], XT[(g - first) * 16 + m], XT[(g - first) * 16 + m + 8]};
}
#endif

#ifndef TF_TPT
#define TF_TPT 1
#endif

// tf_lane's arithmetic with codes unpacked straight into tensor-op registers (4, 4+1, 4+2, and 8-bit).
#if defined(TF_REG_RM) && (TF_REG_RM > 1) && (TF_SK == 1) && (TF_BITS == 8) && !TF_INLINE_SUMS
[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]], const device bfloat* SB [[buffer(2)]],
    const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]], const device float* XS [[buffer(5)]],
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  (void)sgi;
  const int r0 = int(tg.y) * (16 * TF_REG_RM), rows = mdims[0] - r0;
  if (rows <= 0) return;
  X += (size_t)r0 * TF_K;
  Y += (size_t)r0 * TF_YS;
  XS += r0;
  const int lane = int(lanei), M_all = min(rows, 16 * TF_REG_RM), max_r = M_all - 1, stride = mdims[1], tile = tf_tile(int(tg.x)), n0 = tile * NT;
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = TF_G0, last = TF_G0 + TF_GN;
  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M_all));
  auto a0 = a.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
  const device uint4* wt = W + (size_t)tile * KG * TF_REG_STRIDE;
  const device uint4* sbv = (const device uint4*)SB;
  const half2 bias = half2(1024.0h);
  float C[TF_REG_RM][16];
  #pragma unroll
  for (int rb = 0; rb < TF_REG_RM; rb++) for (int i = 0; i < 16; i++) C[rb][i] = 0.0f;
  tf_reg_load next = {};
  if (first < last) next = tf_reg_fetch(wt, sbv, XS, first, n0 + nb, mb, stride, lane);
  for (int g = first; g < last; g++) {
    const tf_reg_load cur = next;
    #pragma unroll
    for (int w = 0; w < 8; w++) {
      const int e = 16 * (w & 1) + 2 * (w >> 1);
      const uint a_w = cur.w[w >> 1][2 * (w & 1)], c_w = cur.w[w >> 1][2 * (w & 1) + 1];
      b2[e] = as_type<half2>((a_w & 0xFFu) | ((a_w << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>(((a_w >> 16) & 0xFFu) | ((a_w >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>((c_w & 0xFFu) | ((c_w << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((c_w >> 16) & 0xFFu) | ((c_w >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
    }
    if (g + 1 < last) next = tf_reg_fetch(wt, sbv, XS, g + 1, n0 + nb, mb, stride, lane);
    const int xsg = g * stride;
    #pragma unroll
    for (int rb = 0; rb < TF_REG_RM; rb++) {
      if (rb * 16 >= M_all) break;
      auto x = a.slice(g * GS, rb * 16);
      op.run(x, cb, P);
      const float x0 = (rb == 0) ? cur.x0 : XS[xsg + min(rb * 16 + mb, max_r)];
      const float x1 = (rb == 0) ? cur.x1 : XS[xsg + min(rb * 16 + mb + 8, max_r)];
      #pragma unroll
      for (int j = 0; j < 4; j++) {
        const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
        const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
        C[rb][j] = fma(s0, P[j], fma(b0, x0, C[rb][j]));
        C[rb][4 + j] = fma(s0, P[4 + j], fma(b0, x1, C[rb][4 + j]));
        C[rb][8 + j] = fma(s1, P[8 + j], fma(b1, x0, C[rb][8 + j]));
        C[rb][12 + j] = fma(s1, P[12 + j], fma(b1, x1, C[rb][12 + j]));
      }
    }
  }
  for (int rb = 0; rb < TF_REG_RM; rb++) {
    const int M_r = min(M_all - rb * 16, 16);
    if (M_r <= 0) break;
    device TF_OUT* Yr = Y + (size_t)rb * 16 * TF_YS;
    for (int i = 0; i < 16; i++) {
      const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
      if (m < M_r && n < TF_N) Yr[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[rb][i]);
    }
  }
}
#else
[[kernel]] void tf_lane_reg(const device bfloat* X [[buffer(0)]], const device uint4* W [[buffer(1)]], const device bfloat* SB [[buffer(2)]],
    const device int* mdims [[buffer(3)]], device TF_OUT* Y [[buffer(4)]], const device float* XS [[buffer(5)]],
#ifdef TF_FUSED
    const device bfloat* A0 [[buffer(6)]], const device bfloat* A1 [[buffer(7)]], const device bfloat* A2 [[buffer(8)]],
    const device bfloat* A3 [[buffer(9)]], const device bfloat* A4 [[buffer(10)]], const device bfloat* A5 [[buffer(11)]],
    device bfloat* O0 [[buffer(12)]], device bfloat* O1 [[buffer(13)]], constant float4& F [[buffer(14)]], constant int4& I [[buffer(15)]],
#endif
    uint sgi [[simdgroup_index_in_threadgroup]], uint lanei [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
#ifdef TF_FUSED
  const int r0 = int(tg.y) * TF_ROW_TILE, M = min(mdims[0] - r0, TF_ROW_TILE), stride = TF_ROW_TILE;
  if (M <= 0) return;
  X += (size_t)r0 * TF_K;
#ifdef TF_EPILOGUE
  Y += (size_t)r0 * (TF_N / 2);
#else
  Y += (size_t)r0 * TF_YS;
#endif
  const int lane = int(lanei), ks = int(sgi) % TF_SK;
  const int tile = tf_tile(int(tg.x) * TF_TPT + int(sgi) / TF_SK), n0 = tile * NT, tp = int(sgi) / TF_SK;
#else
  const int r0 = int(tg.y) * 16, rows = mdims[0] - r0;
  if (rows <= 0) return;
  X += (size_t)r0 * TF_K;
  Y += (size_t)r0 * TF_YS;
  XS += r0;
  const int lane = int(lanei), ks = int(sgi), M = min(rows, 16), stride = mdims[1], tile = tf_tile(int(tg.x)), n0 = tile * NT;
#endif
  const int nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1), mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
  const int first = TF_G0 + (ks * TF_GN) / TF_SK, last = TF_G0 + ((ks + 1) * TF_GN) / TF_SK;
  constexpr auto desc = matmul2d_descriptor(16, NT, GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
#ifdef TF_FUSED
  const device uint4* wt = W + (size_t)tile * KG * TF_REG_STRIDE;
  const device uint4* sbv = (const device uint4*)SB;
  tf_reg_load next = {};
  if (first < last) next = tf_reg_fetch_w(wt, sbv, first, n0 + nb, lane);
  const tf_fused fa = {A0, A1, A2, A3, A4, A5, O0, O1, F, I};
  threadgroup bfloat xs[TF_XROWS > 0 ? TF_XROWS * TF_K : 1];
  threadgroup float xsum[KG * TF_ROW_TILE + 16];
  threadgroup float pscratch[16];
  const uint tid = sgi * 32 + lanei;
  if (tid < 16) xsum[KG * TF_ROW_TILE + tid] = 0.0f;
  if (M < TF_ROW_TILE) for (int g = int(tid); g < KG; g += TF_THREADS)
    for (int m = M; m < TF_ROW_TILE; m++) xsum[g * TF_ROW_TILE + m] = 0.0f;
  for (int m = 0; m < M; m++)
    tf_prologue(fa, X + (size_t)m * TF_K, xs + (TF_XROWS > 0 ? m * TF_K : 0), xsum + m, pscratch, tg.x == 0, r0 + m, stride, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const threadgroup float* xsp = xsum;
#if TF_XROWS > 0
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> a(xs, dextents<int32_t, 2>(TF_K, M));
#else
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
#endif
#else
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> a((device bfloat*)X, dextents<int32_t, 2>(TF_K, M));
#endif
  auto a0 = a.slice(0, 0);
  auto cb = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto P = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(cb)>, float>();
  thread half2* b2 = (thread half2*)&cb[0];
#ifndef TF_FUSED
  const device uint4* wt = W + (size_t)tile * KG * TF_REG_STRIDE;
  const device uint4* sbv = (const device uint4*)SB;
#endif
  const half2 bias = half2(1024.0h);
  float C[16];
  for (int i = 0; i < 16; i++) C[i] = 0.0f;
#ifdef TF_FUSED
  if (first < last) tf_reg_sums(next, xsp, first, mb, stride);
#define TF_REG_FETCH(g) tf_reg_fetch(wt, sbv, xsp, g, n0 + nb, mb, stride, lane)
#else
  tf_reg_load next = {};
#if TF_INLINE_SUMS
  threadgroup float xs_all[TF_SK * TF_GPS * 16];
  threadgroup float* XT = xs_all + ks * TF_GPS * 16;
  // one (group, row) sum a lane at a time over the pass's rows only; rows past it read zero
  for (int p = lane; p < (last - first) * 16; p += 32) XT[p] = 0.0f;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = lane; p < (last - first) * M; p += 32) XT[(p / M) * 16 + p % M] = tf_lane_xsum(X, p % M, first + p / M, M);
  simdgroup_barrier(mem_flags::mem_threadgroup);
#define TF_REG_FETCH(g) tf_reg_fetch_tg(wt, sbv, XT, g, first, n0 + nb, mb, lane)
#else
#define TF_REG_FETCH(g) tf_reg_fetch(wt, sbv, XS, g, n0 + nb, mb, stride, lane)
#endif
  if (first < last) next = TF_REG_FETCH(first);
#endif
  for (int g = first; g < last; g++) {
    const tf_reg_load cur = next;
    for (int w = 0; w < 8; w++) {
      const int e = 16 * (w & 1) + 2 * (w >> 1);
#if TF_BITS == 8
      // the 4-bit order a byte a code: word 2w holds that word's first four codes, 2w + 1 the four 16 deeper
      const uint a = cur.w[w >> 1][2 * (w & 1)], c = cur.w[w >> 1][2 * (w & 1) + 1];
      b2[e] = as_type<half2>((a & 0xFFu) | ((a << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>(((a >> 16) & 0xFFu) | ((a >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>((c & 0xFFu) | ((c << 8) & 0x00FF0000u) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((c >> 16) & 0xFFu) | ((c >> 8) & 0x00FF0000u) | 0x64006400u) - bias;
#else
      // 1024 + code as fp16 bits, codes (0,4) (1,5) (2,6) (3,7) of a word; subtracting 1024 is exact
      const uint word = w < 4 ? cur.w0[w] : cur.w1[w - 4], lo = word & 0x0F0F0F0Fu, hi = (word >> 4) & 0x0F0F0F0Fu;
#if TF_BITS == 5
      const uint hh = cur.h[w >> 2] >> (4 * (w & 3));
      b2[e]     = as_type<half2>((lo & 0x00FF00FFu)        | ((hh & 0x00010001u) << 4) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu)        | ((hh & 0x00020002u) << 3) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | ((hh & 0x00040004u) << 2) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | ((hh & 0x00080008u) << 1) | 0x64006400u) - bias;
#elif TF_BITS == 6
      const uint hh = cur.h[w >> 1] >> (8 * (w & 1));
      b2[e]     = as_type<half2>((lo & 0x00FF00FFu)        | ((hh & 0x00030003u) << 4) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu)        | ((hh & 0x000C000Cu) << 2) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | (hh & 0x00300030u)        | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | ((hh & 0x00C000C0u) >> 2) | 0x64006400u) - bias;
#else
      b2[e] = as_type<half2>((lo & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 1] = as_type<half2>((hi & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 8] = as_type<half2>(((lo >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
      b2[e + 9] = as_type<half2>(((hi >> 8) & 0x00FF00FFu) | 0x64006400u) - bias;
#endif
#endif
    }
    if (g + 1 < last) next = TF_REG_FETCH(g + 1);
    auto x = a.slice(g * GS, 0);
    op.run(x, cb, P);
    for (int j = 0; j < 4; j++) {
      const float s0 = as_type<float>(cur.q0[j] << 16), b0 = as_type<float>(cur.q0[j] & 0xFFFF0000u);
      const float s1 = as_type<float>(cur.q1[j] << 16), b1 = as_type<float>(cur.q1[j] & 0xFFFF0000u);
      C[j] = fma(s0, P[j], fma(b0, cur.x0, C[j]));
      C[4 + j] = fma(s0, P[4 + j], fma(b0, cur.x1, C[4 + j]));
      C[8 + j] = fma(s1, P[8 + j], fma(b1, cur.x0, C[8 + j]));
      C[12 + j] = fma(s1, P[12 + j], fma(b1, cur.x1, C[12 + j]));
    }
  }
#if defined(TF_FUSED) && TF_ROW_TILE > 1 && TF_ROW_TILE < 16
  // Store split-K partials for live rows only, without changing the order of their reduction.
  constexpr int PS = TF_ROW_TILE * 32;
  threadgroup float part[TF_TPT * (TF_SK > 1 ? TF_SK - 1 : 1) * PS];
  if (TF_SK > 1) {
    int slot[16];
    for (int i = 0; i < 16; i++) {
      const int m = mb + 8 * ((i >> 2) & 1);
      slot[i] = m < M ? m * 32 + nb + 16 * (i >> 3) + (i & 3) : -1;
    }
    if (ks > 0) for (int i = 0; i < 16; i++)
      if (slot[i] >= 0) part[((tp * (TF_SK - 1) + ks - 1) * PS) + slot[i]] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++)
      if (slot[i] >= 0) C[i] += part[((tp * (TF_SK - 1) + s2 - 1) * PS) + slot[i]];
  }
#elif defined(TF_FUSED)
  threadgroup float part[TF_TPT * (TF_SK > 1 ? TF_SK - 1 : 1) * 16 * 32];
  if (TF_SK > 1) {
    if (ks > 0) for (int i = 0; i < 16; i++) part[((tp * (TF_SK - 1) + ks - 1) * 16 + i) * 32 + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[i] += part[((tp * (TF_SK - 1) + s2 - 1) * 16 + i) * 32 + lane];
  }
#else
  threadgroup float part[(TF_SK > 1 ? TF_SK - 1 : 1) * 16 * 32];
  if (TF_SK > 1) {
    if (ks > 0) for (int i = 0; i < 16; i++) part[((ks - 1) * 16 + i) * 32 + lane] = C[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0) for (int s2 = 1; s2 < TF_SK; s2++) for (int i = 0; i < 16; i++) C[i] += part[((s2 - 1) * 16 + i) * 32 + lane];
  }
#endif
  if (ks != 0) return;
#ifdef TF_EPILOGUE
  tf_epilogue(fa, C, M, mb, n0 + nb, tile, Y);
#else
  for (int i = 0; i < 16; i++) {
    const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);
    if (m < M && n < TF_N) Y[(size_t)m * TF_YS + n] = static_cast<TF_OUT>(C[i]);
  }
#endif
}
#endif
#endif
