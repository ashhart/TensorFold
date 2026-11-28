// Inkling 2 dense rows: the router's scores, bf16 inputs and fp32 sums in a fixed chain (glue_common.h).

// out[row][j] = x[row] . W[j] over C columns, bf16 in, fp32 sums, the chain of ink2_rowdot (cps chunks a sub-group).
KERNEL(96) void ink2_dense(global const ushort *x, global const ushort *W, global void *out, int J, int C, int rows, int out_bf16, int act, int cps) {
  local float part[6][8];
  const int j = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int r0 = get_group_id(1) * 8, nr = min(8, rows - r0);
  global const ushort *wr = W + (long)j * C;
  float8 wv[4];
  for (int u = 0; u < 4; u++) {
    const int k = (sg * cps + u) * 128 + lane * 8;
    wv[u] = (u < cps && k < C) ? ld8(wr + k) : (float8)(0.0f);
  }
  for (int r = 0; r < 8; r++) {
    if (r >= nr) break;
    float a = 0.0f;
    for (int u = 0; u < 4; u++) {
      const int k = (sg * cps + u) * 128 + lane * 8;
      if (u >= cps || k >= C) break;
      const float8 xv = ld8(x + (long)(r0 + r) * C + k);
      a += wv[u].s0 * xv.s0; a += wv[u].s1 * xv.s1; a += wv[u].s2 * xv.s2; a += wv[u].s3 * xv.s3;
      a += wv[u].s4 * xv.s4; a += wv[u].s5 * xv.s5; a += wv[u].s6 * xv.s6; a += wv[u].s7 * xv.s7;
    }
    const float p = sub_group_reduce_add(a);
    if (lane == 0) part[sg][r] = p;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0 && lane < nr) {
    float s = part[0][lane];
    for (int i = 1; i < 6; i++) s += part[SLICE_AT(i, 6)][lane];
    if (act == 1) s = 1.0f / (1.0f + exp(-s));
    if (out_bf16) ((global ushort *)out)[(long)(r0 + lane) * J + j] = to_bf(s);
    else ((global float *)out)[(long)(r0 + lane) * J + j] = s;
  }
}
