// DeepSeek V4.1 CSA2 decode specialisations: 1-SG sliding-window-only and 2-SG short-context kernels.

// Sliding-window-only decode (no selected compressed rows): one simdgroup per head, no threadgroup memory or barriers.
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
  tf_attn_loadq(q, Q, r, h0, a.heads, lane);
  TfAcc s;
  tf_attn_zero(s);
  tf_attn_window<PF>(s, q, W, wm, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D,
                  lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_attn_dec_swa(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  (void)C;
  (void)I;
  tf_attn_dec_swa_row<T, PF>(Q, W, M, SK, CS, O, a, tg, lane);
}

// Sliding-window-only decode over several slots in one launch; control 6 reads slot 0's window.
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

// Short-context compressed-KV decode (at most one run of 128 selected rows): chunk 1 state and staged indices.
struct TfAttnDec2SgShared {
  float tacc[TF_ATTN_HS][TF_ATTN_D];
  float tml[TF_ATTN_HS][2];
  uint tn;
  int tidx[TF_ATTN_RUN];
};

// Two simdgroups: sg 0 holds the window in registers while sg 1 runs chunk 1, then sg 0 joins and stores.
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
    tf_attn_loadq(q, Q, r, h0, a.heads, lane);
    tf_attn_window<PF>(s, q, W, m, a.scale, lane);
  } else if (m.ncomp > 0) {
    for (uint u = 0; u < TF_ATTN_RUN / 32; ++u) {
      const uint j = 32 * u + lane;
      sh.tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    TfQ q;
    tf_attn_loadq(q, Q, r, h0, a.heads, lane);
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
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D,
                  lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_attn_dec_2sg(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDec2SgShared sh;
  tf_attn_dec_2sg_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

// Short-context compressed-KV decode over several slots in one launch; control 6 reads slot 0's keys.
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

template [[host_name("tf_dsv41_attn_dec_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, false>) tf_dsv41_attn_dec_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_swa<bfloat, true>) tf_dsv41_attn_dec_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, false>) tf_dsv41_attn_dec_segs_swa<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_swa_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_swa<bfloat, true>) tf_dsv41_attn_dec_segs_swa<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_2sg<bfloat, true>) tf_dsv41_attn_dec_2sg<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_segs_2sg_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs_2sg<bfloat, true>) tf_dsv41_attn_dec_segs_2sg<bfloat, true>;
