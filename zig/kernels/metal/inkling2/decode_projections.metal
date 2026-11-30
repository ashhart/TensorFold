// One-token Q/K/V/relative/sink/gate projections; each output row keeps tf_bf16_matvec_t<1>'s arithmetic.
struct tf_ink2_decode_projections_args { uint group_starts[7]; tf_bf16_mv_args mv[6]; };

kernel void tf_ink2_decode_projections(
    const device bfloat* xq [[buffer(0)]], const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]], const device bfloat* wq [[buffer(3)]],
    const device bfloat* wk [[buffer(4)]], const device bfloat* wv [[buffer(5)]],
    const device bfloat* wr [[buffer(6)]], const device bfloat* ws [[buffer(7)]],
    const device bfloat* wg [[buffer(8)]], device bfloat* yq [[buffer(9)]],
    device bfloat* yk [[buffer(10)]], device bfloat* yv [[buffer(11)]],
    device bfloat* yr [[buffer(12)]], device bfloat* ys [[buffer(13)]],
    device bfloat* yg [[buffer(14)]], constant tf_ink2_decode_projections_args& a [[buffer(15)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint role = 0;
  while (role + 1 < 6 && tg.x >= a.group_starts[role + 1]) ++role;
  const device bfloat* x = role == 1 ? xk : role == 2 ? xv : xq;
  const device bfloat* w = role == 0 ? wq : role == 1 ? wk : role == 2 ? wv : role == 3 ? wr : role == 4 ? ws : wg;
  device bfloat* y = role == 0 ? yq : role == 1 ? yk : role == 2 ? yv : role == 3 ? yr : role == 4 ? ys : yg;
  tf_bf16_matvec_t<1>(x, w, a.mv[role], y, uint3(tg.x - a.group_starts[role], 0, 0), sg, lane);
}
