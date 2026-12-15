// DeepSeek V4.1 CSA2 decode specialisations: default 1-SG/2-SG exact kernels, or TF_DSV41_TURBO split-K kernels.

#if TF_DSV41_TURBO

struct TfAttnSwa4Shared {
  float tacc[3][TF_ATTN_D];
  float tml[4][2];
  uint tn[4];
};

template <typename T, bool PF>
inline void tf_attn_dec_swa_row(const device uint4* Q, const device uint4* W, const device TfAttnMeta* M,
                                const device float* SK, const device float* CS, device T* O, constant TfAttnArgs& a,
                                uint2 tg, uint sg, uint lane, threadgroup TfAttnSwa4Shared& sh) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfAttnMeta wm = m;
  if (TF_CTL == 2 && wm.pos > 0) wm.pos -= 1;
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  const int lo = max(max(wm.pos - int(TF_ATTN_WIN) + 1, 0), wm.p2 != 0 ? 0 : wm.wlo);
  const int wend = wm.p2 != 0 ? (wm.wlo - 1) : wm.pos;
  const int t0 = lo + int(sg) * 32;
  const int hi = min(wend, t0 + 31);
  tf_attn_window_slice<PF>(s, q, W, wm, lo, t0, hi, a.scale, lane);
  if (wm.p2 != 0 && sg == 0u) tf_attn_window_tree(s, q, W, wm, lo, a.scale, lane);
  if (sg > 0u) for (uint i = 0; i < 16; ++i) sh.tacc[sg - 1u][16 * lane + i] = s.acc[0][i];
  if (lane < 2) sh.tml[sg][lane] = lane ? s.l[0] : s.m[0];
  if (lane == 0) sh.tn[sg] = s.n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint c = 1; c < 4; ++c) {
    if (sh.tn[c] == 0) continue;
    float ac[16];
    for (uint i = 0; i < 16; ++i) ac[i] = sh.tacc[c - 1u][16 * lane + i];
    tf_attn_join(s, 0, sh.tml[c][0], sh.tml[c][1], ac);
  }
  tf_attn_store_ex(s, 0, SK[h0], CS + ulong(m.pos + m.rope) * 64, O, r, h0, a.rows, a.heads, (a.pad & 2u) != 0u, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_dec_swa(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)C;
  (void)I;
  threadgroup TfAttnSwa4Shared sh;
  tf_attn_dec_swa_row<T, PF>(Q, W, M, SK, CS, O, a, tg, sg, lane, sh);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_dec_segs_swa(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  (void)I;
  threadgroup TfAttnSwa4Shared sh;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_swa_row<T, PF>(Q, (const device uint4*)seg.window, M, SK, CS, O, a, tg, sg, lane, sh);
}

// 8-SG short-context compressed decode (<= 128 selected): SGs 0..3 take 32 window keys each, SGs 4..7 32 compressed.
struct TfAttnDec8SgShared {
  float tacc[7][TF_ATTN_D];
  float tml[8][2];
  uint tn[8];
  int tidx[TF_ATTN_RUN];
};

template <typename T, bool PF>
inline void tf_attn_dec_2sg_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                                const device int* I, const device TfAttnMeta* M, const device float* SK,
                                const device float* CS, device T* O, constant TfAttnArgs& a, uint2 tg, uint sg,
                                uint lane, threadgroup TfAttnDec8SgShared& sh) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  if (sg >= 4u && m.ncomp > 0) {
    const uint j = (sg - 4u) * 32u + lane;
    sh.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  if (sg < 4u) {
    const int lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.p2 != 0 ? 0 : m.wlo);
    const int wend = m.p2 != 0 ? (m.wlo - 1) : m.pos;
    const int t0 = lo + int(sg) * 32;
    const int hi = min(wend, t0 + 31);
    tf_attn_window_slice<PF>(s, q, W, m, lo, t0, hi, a.scale, lane);
    if (m.p2 != 0 && sg == 0u) tf_attn_window_tree(s, q, W, m, lo, a.scale, lane);
  } else if (m.ncomp > 0) {
    const int i0 = int((sg - 4u) * 32u);
    const int end = min(m.ncomp, i0 + 32);
    tf_attn_selected_range<PF>(s, q, C, (const threadgroup int*)sh.tidx, m, i0, end, a.scale, lane);
  }
  if (sg > 0u) for (uint i = 0; i < 16; ++i) sh.tacc[sg - 1u][16 * lane + i] = s.acc[0][i];
  if (lane < 2) sh.tml[sg][lane] = lane ? s.l[0] : s.m[0];
  if (lane == 0) sh.tn[sg] = s.n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint c = 1; c < 8; ++c) {
    if (sh.tn[c] == 0) continue;
    float ac[16];
    for (uint i = 0; i < 16; ++i) ac[i] = sh.tacc[c - 1u][16 * lane + i];
    tf_attn_join(s, 0, sh.tml[c][0], sh.tml[c][1], ac);
  }
  tf_attn_store_ex(s, 0, SK[h0], CS + ulong(m.pos + m.rope) * 64, O, r, h0, a.rows, a.heads, (a.pad & 2u) != 0u, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_dec_2sg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec8SgShared sh;
  tf_attn_dec_2sg_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_dec_segs_2sg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec8SgShared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_2sg_row<T, PF>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg, sg,
                             lane, sh);
}

#else

template <typename T, bool PF>
inline void tf_attn_dec_swa_row(const device uint4* Q, const device uint4* W, const device TfAttnMeta* M,
                                const device float* SK, const device float* CS, device T* O, constant TfAttnArgs& a,
                                uint2 tg, uint lane) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfAttnMeta wm = m;
  if (TF_CTL == 2 && wm.pos > 0) wm.pos -= 1;
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  tf_attn_window<PF>(s, q, W, wm, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_ex(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, r, h0 + hh, a.rows, a.heads,
                     (a.pad & 2u) != 0u, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_swa(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)C;
  (void)I;
  tf_attn_dec_swa_row<T, PF>(Q, W, M, SK, CS, O, a, tg, lane);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_segs_swa(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  (void)I;
  const TfDsv41Seg seg = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_swa_row<T, PF>(Q, (const device uint4*)seg.window, M, SK, CS, O, a, tg, lane);
}

struct TfAttnDec2SgShared {
  float tacc[TF_ATTN_HS][TF_ATTN_D];
  float tml[TF_ATTN_HS][2];
  uint tn;
  int tidx[TF_ATTN_RUN];
};

template <typename T, bool PF>
inline void tf_attn_dec_2sg_row(const device uint4* Q, const device uint4* W, const device uint4* C,
                                const device int* I, const device TfAttnMeta* M, const device float* SK,
                                const device float* CS, device T* O, constant TfAttnArgs& a, uint2 tg, uint sg,
                                uint lane, threadgroup TfAttnDec2SgShared& sh) {
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  TfAcc s;
  tf_attn_zero(s);
  if (sg == 0) {
    TfQ q;
    tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
    tf_attn_window<PF>(s, q, W, m, a.scale, lane);
  } else if (m.ncomp > 0) {
    for (uint u = 0; u < TF_ATTN_RUN / 32; ++u) {
      const uint j = 32 * u + lane;
      sh.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    TfQ q;
    tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
    tf_attn_selected<PF>(s, q, C, (const threadgroup int*)sh.tidx, m, 0, a.scale, lane);
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
      for (uint i = 0; i < 16; ++i) sh.tacc[hh][16 * lane + i] = s.acc[hh][i];
    if (lane < 2 * TF_ATTN_HS) sh.tml[lane / 2][lane % 2] = (lane % 2) ? s.l[lane / 2] : s.m[lane / 2];
    if (lane == 0) sh.tn = s.n;
  } else if (lane == 0) {
    sh.tn = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  if (sh.tn != 0) {
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
      float ac[16];
      for (uint i = 0; i < 16; ++i) ac[i] = sh.tacc[hh][16 * lane + i];
      tf_attn_join(s, hh, sh.tml[hh][0], sh.tml[hh][1], ac);
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_ex(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, r, h0 + hh, a.rows, a.heads,
                     (a.pad & 2u) != 0u, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_attn_dec_2sg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec2SgShared sh;
  tf_attn_dec_2sg_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_attn_dec_segs_2sg(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec2SgShared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_2sg_row<T, PF>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg, sg,
                             lane, sh);
}

#endif

// 10-SG Split-K decode for low rows (rows <= 2): 2 window SGs (64 keys each) + 8 comp SGs (64 keys each)!
struct TfAttnDec10Shared {
  float tacc[TF_ATTN_DNCH][TF_ATTN_HS][TF_ATTN_D];
  float tml[TF_ATTN_DNCH][TF_ATTN_HS][2];
  uint tn[TF_ATTN_DNCH];
  int tidx[TF_ATTN_SEL];
};

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_DNCH)]] void tf_dsv41_attn_dec_pf10(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec10Shared sh;
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  if (sg >= 2u) {
    const uint c = sg - 2u;
    for (uint u = 0; u < TF_ATTN_DRUN / 32u; ++u) {
      const uint j = c * TF_ATTN_DRUN + 32u * u + lane;
      sh.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const TfAttnMeta m = M[r];
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  if (sg < 2u) {
    const int lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.p2 != 0 ? 0 : m.wlo);
    const int wend = m.p2 != 0 ? (m.wlo - 1) : m.pos;
    const int t0 = lo + int(sg) * 64;
    const int hi = min(wend, t0 + 63);
    tf_attn_window_slice<PF>(s, q, W, m, lo, t0, hi, a.scale, lane);
    if (m.p2 != 0 && sg == 0u) tf_attn_window_tree(s, q, W, m, lo, a.scale, lane);
  } else {
    const uint c = sg - 2u;
    const int i0 = int(c * TF_ATTN_DRUN);
    const int end = min(m.ncomp, i0 + int(TF_ATTN_DRUN));
    tf_attn_selected_range<PF>(s, q, C, (const threadgroup int*)sh.tidx, m, i0, end, a.scale, lane);
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    for (uint i = 0; i < 16; ++i) sh.tacc[sg][hh][16 * lane + i] = s.acc[hh][i];
  if (lane < 2 * TF_ATTN_HS) sh.tml[sg][lane / 2][lane % 2] = (lane % 2) ? s.l[lane / 2] : s.m[lane / 2];
  if (lane == 0) sh.tn[sg] = s.n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint c = 1; c < TF_ATTN_DNCH; ++c) {
    if (sh.tn[c] == 0) continue;
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
      float ac[16];
      for (uint i = 0; i < 16; ++i) ac[i] = sh.tacc[c][hh][16 * lane + i];
      tf_attn_join(s, hh, sh.tml[c][hh][0], sh.tml[c][hh][1], ac);
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_ex(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, r, h0 + hh, a.rows, a.heads, (a.pad & 2u) != 0u, lane);
}

template [[host_name("tf_dsv41_attn_dec_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, false>) tf_dsv41_attn_dec_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, true>) tf_dsv41_attn_dec_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, false>) tf_dsv41_attn_dec_segs_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, true>) tf_dsv41_attn_dec_segs_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_2sg<bfloat, true>) tf_dsv41_attn_dec_2sg<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_2sg<bfloat, true>) tf_dsv41_attn_dec_segs_2sg<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_pf10_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_pf10<bfloat, true>) tf_dsv41_attn_dec_pf10<bfloat, true>;


// 8-SG split-K decode (2 window SGs, 6 compressed) over a 14,432-byte union of threadgroup memory.
struct TfAttnDec8UnionShared {
  union {
    float tacc[7][TF_ATTN_D];
    int   tidx[TF_ATTN_SEL];
  } u;
  float tml[8][2];
  uint  tn[8];
};

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_attn_dec_pf8(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec8UnionShared sh;
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  const uint tid = sg * 32u + lane;
  const TfAttnMeta m = M[r];
  const uint nload = min(uint(max(m.ncomp, 0)), TF_ATTN_SEL);
  for (uint j = tid; j < nload; j += 256u) sh.u.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  if (sg < 2u) {
    const int lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.p2 != 0 ? 0 : m.wlo);
    const int wend = m.p2 != 0 ? (m.wlo - 1) : m.pos;
    const int t0 = lo + int(sg) * 64;
    const int hi = min(wend, t0 + 63);
    tf_attn_window_slice<PF>(s, q, W, m, lo, t0, hi, a.scale, lane);
    if (m.p2 != 0 && sg == 0u) tf_attn_window_tree(s, q, W, m, lo, a.scale, lane);
  } else {
    const uint c = sg - 2u;
    const int per = (m.ncomp + 5) / 6;
    const int i0 = int(c) * per;
    const int end = min(m.ncomp, i0 + per);
    tf_attn_selected_range<PF>(s, q, C, (const threadgroup int*)sh.u.tidx, m, i0, end, a.scale, lane);
  }
  // Ensure all SGs finished reading sh.u.tidx before sg=1..7 write sh.u.tacc!
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg > 0u) {
    for (uint i = 0; i < 16; ++i) sh.u.tacc[sg - 1u][16 * lane + i] = s.acc[0][i];
  }
  if (lane < 2u) sh.tml[sg][lane] = lane ? s.l[0] : s.m[0];
  if (lane == 0u) sh.tn[sg] = s.n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) return;
  for (uint c = 1u; c < 8u; ++c) {
    if (sh.tn[c] == 0u) continue;
    float ac[16];
    for (uint i = 0; i < 16; ++i) ac[i] = sh.u.tacc[c - 1u][16 * lane + i];
    tf_attn_join(s, 0, sh.tml[c][0], sh.tml[c][1], ac);
  }
  tf_attn_store_ex(s, 0, SK[h0], CS + ulong(m.pos + m.rope) * 64, O, r, h0, a.rows, a.heads, (a.pad & 2u) != 0u, lane);
}
template [[host_name("tf_dsv41_attn_dec_pf8_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_pf8<bfloat, true>) tf_dsv41_attn_dec_pf8<bfloat, true>;
