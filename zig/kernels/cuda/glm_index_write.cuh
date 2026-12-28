// tf_glm_index_write's body, and tf_glm_index_write_axes': INDEX_AT(i) is the position pair i of the row turns at.
  glm_pdl::enter();
  constexpr int D = 128;
  const int64_t r = blockIdx.x, at = (int64_t)pos[0] + r;
  const int d0 = threadIdx.x * 4;
  float x[4];
  for (int j = 0; j < 4; ++j) x[j] = bf(kr[r * k_stride + d0 + j]);
  float s = x[0] + x[1];
  s = x[2] + s;
  s = x[3] + s;
  s = tf_common::warp_sum(s);
  const float mean = div_full(s, (float)D);
  float xc[4];
  for (int j = 0; j < 4; ++j) xc[j] = __fsub_rn(x[j], mean);  // sub.rn in Triton: never contracted
  float v = fmul(xc[1], xc[1]);
  v = __fmaf_rn(xc[0], xc[0], v);
  v = __fmaf_rn(xc[2], xc[2], v);
  v = __fmaf_rn(xc[3], xc[3], v);
  v = tf_common::warp_sum(v);
  const float sd = sqrt_approx(fadd(eps, div_full(v, (float)D)));
  float y[4];
  for (int j = 0; j < 4; ++j) y[j] = __fmaf_rn(div_full(xc[j], sd), bf(lnw[d0 + j]), bf(lnb[d0 + j]));
  if (d0 < rope)  // rope % 4 == 0: both of this lane's pairs
    for (int j = 0; j < 4; j += 2) glm_rope::pair(y[j], y[j + 1], INDEX_AT((d0 + j) / 2), inv, (d0 + j) / 2);
  for (int j = 0; j < 4; ++j) {
    const int d = d0 + j;
    ik[at * D + d] = __float2bfloat16_rn(y[j]);
    ig[at * D + d] = __float2bfloat16_rn(gr[r * D + d]);
  }
