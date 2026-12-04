// XPU-VIT-GEMM-DPAS16: y = x w^T over K in blocks of 16, one DPAS per block, each taking the last as its accumulator.
KERNEL(16) void vit_gemm(global const ushort *x, global const ushort *w, global void *out, uint R, uint N, uint K, uint ldx, uint ldo,
                         uint mode) {
  const uint n0 = get_group_id(0) * 16, r0 = get_group_id(1) * 8, l = get_sub_group_local_id();
  const uint nb = K / 16;
  float8 acc = (float8)(0.0f);
  const bool wl = n0 + l < N;
  for (uint i = 0; i < nb; i++) {
    const uint k0 = 16 * K_AT(i, nb);
    short8 a;
    for (uint m = 0; m < 8; m++) a[m] = r0 + m < R ? (short)x[(ulong)(r0 + m) * ldx + k0 + l] : (short)0;
    int8 b = (int8)(0);
    if (wl) b = as_int8(vload8(0, (global const uint *)(w + (ulong)(n0 + l) * K + k0)));
    acc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc);
  }
  for (uint m = 0; m < 8; m++) {
    if (r0 + m >= R || !wl) continue;
    const ulong at = (ulong)(r0 + m) * ldo + n0 + l;
    if (mode == 0) ((global float *)out)[at] = acc[m];
    else ((global ushort *)out)[at] = OUT_BF(acc[m]);
  }
}
