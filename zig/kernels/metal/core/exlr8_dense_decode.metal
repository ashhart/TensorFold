// Qualification: rows [out0, out0 + outs) of job 0's matrix over its inputs as fp32, row-major, ins wide.
kernel void tf_exlr8_dense_decode(const device uchar* W [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                  device float* out [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  const TfDenseJob j = jobs[0];
  const uint o = tg.y, c = tg.x;
  if (o >= j.outs) return;
  // ceil(ins / 128) chunks wide: a final partial chunk stores only its inputs
  const uint nv = tf_dense_valid(tf_dense_left(j, c), lane);
  float w[4];
  if (nv == 4) tf_dense_weights(W, j, j.out0 + o, c, lane, w);
  else tf_dense_tail(W, j, j.out0 + o, c, lane, nv, w);
  for (uint n = 0; n < nv; ++n) out[ulong(o) * j.ins + 128 * c + 4 * lane + n] = w[n];
}
