// Six projections share one launch and the core matvec arithmetic; relative, sink and gate reuse Q.
struct Ink2VisitDenseArgs {
  tf_bf16_mv_args a[6];
};

template <uint ROWS>
inline void tf_ink2_visit_dense_t(
    const device bfloat* Q, const device bfloat* K, const device bfloat* V,
    constant Ink2VisitDenseArgs& a,
    const device bfloat* WQ, const device bfloat* WK, const device bfloat* WV,
    const device bfloat* WR, const device bfloat* WS, const device bfloat* WG,
    device bfloat* YQ, device bfloat* YK, device bfloat* YV,
    device bfloat* YR, device bfloat* YS, device bfloat* YG,
    uint3 tg, uint sg, uint lane) {
  const uint j = tg.x * 8u + sg;
  const device bfloat* X = Q;
  const device bfloat* W = WQ;
  device bfloat* Y = YQ;
  uint start = 0u, n = a.a[0].n, role = 0u;
  if (j >= start + n) {
    start += n; n = a.a[1].n; role = 1u; X = K; W = WK; Y = YK;
  }
  if (j >= start + n) {
    start += n; n = a.a[2].n; role = 2u; X = V; W = WV; Y = YV;
  }
  if (j >= start + n) {
    start += n; n = a.a[3].n; role = 3u; X = Q; W = WR; Y = YR;
  }
  if (j >= start + n) {
    start += n; n = a.a[4].n; role = 4u; X = Q; W = WS; Y = YS;
  }
  if (j >= start + n) {
    start += n; n = a.a[5].n; role = 5u; X = Q; W = WG; Y = YG;
  }
  uint3 local_tg = tg;
  local_tg.x = (j - start) / 8u;
  tf_bf16_matvec_t<ROWS>(X, W, a.a[role], Y, local_tg, sg, lane);
}

#define TF_INK2_VISIT_DENSE(NAME, ROWS)                                                        \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                                \
      const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],              \
      const device bfloat* V [[buffer(2)]], constant Ink2VisitDenseArgs& a [[buffer(3)]],      \
      const device bfloat* WQ [[buffer(4)]], const device bfloat* WK [[buffer(5)]],            \
      const device bfloat* WV [[buffer(6)]], const device bfloat* WR [[buffer(7)]],            \
      const device bfloat* WS [[buffer(8)]], const device bfloat* WG [[buffer(9)]],            \
      device bfloat* YQ [[buffer(10)]], device bfloat* YK [[buffer(11)]],                      \
      device bfloat* YV [[buffer(12)]], device bfloat* YR [[buffer(13)]],                      \
      device bfloat* YS [[buffer(14)]], device bfloat* YG [[buffer(15)]],                      \
      uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],   \
      uint lane [[thread_index_in_simdgroup]]) {                                               \
    tf_ink2_visit_dense_t<ROWS>(Q, K, V, a, WQ, WK, WV, WR, WS, WG, YQ, YK, YV, YR, YS, YG,   \
                                tg, sg, lane);                                                  \
  }
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_1, 1)
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_2, 2)
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_4, 4)
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_8, 8)
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_16, 16)
TF_INK2_VISIT_DENSE(tf_ink2_visit_matvec_32, 32)
