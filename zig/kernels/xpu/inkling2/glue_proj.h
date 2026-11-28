// Inkling 2 fused projections on Xe2: one launch over the joined weights' 16-row tiles (glue_common.h).
typedef struct { // a tile's rows read input xi, its 16 outputs go to columns jl.. of a [rows][ld] slice at rows * oc
  uint xi, oc, ld, jl;
} Tile;

#define PKS 8 // sub-groups a work-group: the K columns cut in PKS slices, their sums added in slice order

// ink2_proj: W rows as the DPAS A operand (8 x 16), lane = input row as B; rows <= 32, K a multiple of 32 PKS.
KERNEL(16 * PKS) void ink2_proj(global const ushort *W, global const Tile *tiles, global const ushort *x0, global const ushort *x1,
                                global const ushort *x2, global ushort *out, uint t0, uint nt, uint K, uint rows) {
  local float part[PKS][4][8][16];
  const uint t = t0 + get_group_id(0);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const Tile tl = tiles[t];
  global const ushort *x = tl.xi == 0 ? x0 : tl.xi == 1 ? x1 : x2;
  const uint kc = K / PKS, kb = sg * kc;
  const bool two = rows > 16, in0 = lane < rows, in1 = lane + 16 < rows;
  global const uint *r0 = (global const uint *)(x + (long)(in0 ? lane : 0) * K);
  global const uint *r1 = (global const uint *)(x + (long)(in1 ? lane + 16 : 0) * K);
  const int wb = K * 2, hgt = (t0 + nt) * 16;
  float8 a[4] = {(float8)(0.0f), (float8)(0.0f), (float8)(0.0f), (float8)(0.0f)}; // [half * 2 + row block]
  for (uint k = kb; k < kb + kc; k += 32) {
    ushort8 wa[2], wc[2];
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)W, wb, hgt, wb, (int2)(k, t * 16), (private ushort *)wa);
    intel_sub_group_2d_block_read_16b_8r16x2c((global void *)W, wb, hgt, wb, (int2)(k, t * 16 + 8), (private ushort *)wc);
    const int8 b0 = in0 ? as_int8(vload8(0, r0 + k / 2)) : (int8)(0), b1 = in0 ? as_int8(vload8(0, r0 + k / 2 + 8)) : (int8)(0);
    a[0] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[0]), b0, a[0]);
    a[2] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[0]), b0, a[2]);
    a[0] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[1]), b1, a[0]);
    a[2] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[1]), b1, a[2]);
    if (two) {
      const int8 c0 = in1 ? as_int8(vload8(0, r1 + k / 2)) : (int8)(0), c1 = in1 ? as_int8(vload8(0, r1 + k / 2 + 8)) : (int8)(0);
      a[1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[0]), c0, a[1]);
      a[3] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[0]), c0, a[3]);
      a[1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wa[1]), c1, a[1]);
      a[3] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(wc[1]), c1, a[3]);
    }
  }
  for (int q = 0; q < 4; q++)
    for (int m = 0; m < 8; m++) part[sg][q][m][lane] = a[q][m];
  barrier(CLK_LOCAL_MEM_FENCE);
  // sub-group sg finishes block q = sg / 2, weight rows m = 4 (sg % 2) .. + 3: the PKS slices added in order
  const int q = sg / 2, row = lane + (q & 1) * 16;
  if (row >= rows) return;
  for (int i = 0; i < 4; i++) {
    const int m = (sg % 2) * 4 + i, l = (q >> 1) * 8 + m;
    if (tl.jl + l >= tl.ld) continue;
    float s = part[0][q][m][lane];
    for (int p = 1; p < PKS; p++) s += part[SLICE_AT(p, PKS)][q][m][lane];
    out[(long)rows * tl.oc + (long)row * tl.ld + tl.jl + l] = to_bf(s);
  }
}
