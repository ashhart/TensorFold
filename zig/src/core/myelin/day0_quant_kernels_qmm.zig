//! Shared Day-0 MLX affine dequant dot-product helpers and batched M>1 QMM shader body.

pub const qdot_helpers =
    \\inline float day0_unpack3(const thread uint* ws, uint i) {
    \\  const uint bit = i * 3u;
    \\  const uint wi = bit >> 5u;
    \\  const uint sh = bit & 31u;
    \\  uint q = ws[wi] >> sh;
    \\  if (sh > 29u) q |= ws[wi + 1u] << (32u - sh);
    \\  return float(q & 7u);
    \\}
    \\inline float day0_unpack6(const thread uint* ws, uint i) {
    \\  const uint bit = i * 6u;
    \\  const uint wi = bit >> 5u;
    \\  const uint sh = bit & 31u;
    \\  uint q = ws[wi] >> sh;
    \\  if (sh > 26u) q |= ws[wi + 1u] << (32u - sh);
    \\  return float(q & 0x3Fu);
    \\}
    \\inline float day0_qdot_row(const device bfloat* X, const device uint* wr, const device bfloat* sr, const device bfloat* br, uint k, uint bits, uint group, uint lane) {
    \\  const uint ng = k / group;
    \\  float acc = 0.0f;
    \\  if (bits == 4u) {
    \\    const uint wpg = group >> 3u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * group + sub_w * 8u;
    \\      const float4 x0 = float4(*(const device bfloat4*)(X + k0));
    \\      const float4 x1 = float4(*(const device bfloat4*)(X + k0 + 4u));
    \\      const float4 q0 = float4(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu));
    \\      const float4 q1 = float4(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float((word >> 28u) & 0xFu));
    \\      const float d = dot(x0, q0) + dot(x1, q1);
    \\      const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    \\      acc = fma(s, d, fma(b, xs, acc));
    \\    }
    \\  } else if (bits == 8u) {
    \\    const uint wpg = group >> 2u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * group + sub_w * 4u;
    \\      const float4 x0 = float4(*(const device bfloat4*)(X + k0));
    \\      const float4 q0 = float4(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float((word >> 24u) & 0xFFu));
    \\      acc = fma(s, dot(x0, q0), fma(b, x0.x + x0.y + x0.z + x0.w, acc));
    \\    }
    \\  } else if (bits == 2u) {
    \\    const uint wpg = group >> 4u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * group + sub_w * 16u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const uint sh = j * 8u;
    \\        const float4 qv = float4(float((word >> sh) & 3u), float((word >> (sh + 2u)) & 3u), float((word >> (sh + 4u)) & 3u), float((word >> (sh + 6u)) & 3u));
    \\        d += dot(xv, qv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      acc = fma(s, d, fma(b, xs, acc));
    \\    }
    \\  } else if (bits == 3u) {
    \\    const uint bpg = group >> 5u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const uint k0 = g * group + sub_b * 32u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 8u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const float4 qv = float4(day0_unpack3(ws, j * 4u), day0_unpack3(ws, j * 4u + 1u), day0_unpack3(ws, j * 4u + 2u), day0_unpack3(ws, j * 4u + 3u));
    \\        d += dot(xv, qv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      acc = fma(s, d, fma(b, xs, acc));
    \\    }
    \\  } else {
    \\    const uint bpg = group >> 4u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const uint k0 = g * group + sub_b * 16u;
    \\      float d = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const float4 qv = float4(day0_unpack6(ws, j * 4u), day0_unpack6(ws, j * 4u + 1u), day0_unpack6(ws, j * 4u + 2u), day0_unpack6(ws, j * 4u + 3u));
    \\        d += dot(xv, qv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      acc = fma(s, d, fma(b, xs, acc));
    \\    }
    \\  }
    \\  return simd_sum(acc);
    \\}
    \\inline float2 day0_qdot_dual(const device bfloat* X, const device uint* wgr, const device bfloat* sgr, const device bfloat* bgr,
    \\                             const device uint* wur, const device bfloat* sur, const device bfloat* bur, uint k, uint bits, uint group, uint lane) {
    \\  const uint ng = k / group;
    \\  float ag = 0.0f, au = 0.0f;
    \\  if (bits == 4u) {
    \\    const uint wpg = group >> 3u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const uint idx = g * wpg + sub_w;
    \\      const uint wg = wgr[idx], wu = wur[idx];
    \\      const uint k0 = g * group + sub_w * 8u;
    \\      const float4 x0 = float4(*(const device bfloat4*)(X + k0));
    \\      const float4 x1 = float4(*(const device bfloat4*)(X + k0 + 4u));
    \\      const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    \\      const float4 g0 = float4(float(wg & 0xFu), float((wg >> 4u) & 0xFu), float((wg >> 8u) & 0xFu), float((wg >> 12u) & 0xFu));
    \\      const float4 g1 = float4(float((wg >> 16u) & 0xFu), float((wg >> 20u) & 0xFu), float((wg >> 24u) & 0xFu), float((wg >> 28u) & 0xFu));
    \\      const float4 u0 = float4(float(wu & 0xFu), float((wu >> 4u) & 0xFu), float((wu >> 8u) & 0xFu), float((wu >> 12u) & 0xFu));
    \\      const float4 u1 = float4(float((wu >> 16u) & 0xFu), float((wu >> 20u) & 0xFu), float((wu >> 24u) & 0xFu), float((wu >> 28u) & 0xFu));
    \\      ag = fma(float(sgr[g]), dot(x0, g0) + dot(x1, g1), fma(float(bgr[g]), xs, ag));
    \\      au = fma(float(sur[g]), dot(x0, u0) + dot(x1, u1), fma(float(bur[g]), xs, au));
    \\    }
    \\  } else if (bits == 8u) {
    \\    const uint wpg = group >> 2u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const uint idx = g * wpg + sub_w;
    \\      const uint wg = wgr[idx], wu = wur[idx];
    \\      const uint k0 = g * group + sub_w * 4u;
    \\      const float4 x0 = float4(*(const device bfloat4*)(X + k0));
    \\      const float xs = x0.x + x0.y + x0.z + x0.w;
    \\      const float4 g0 = float4(float(wg & 0xFFu), float((wg >> 8u) & 0xFFu), float((wg >> 16u) & 0xFFu), float((wg >> 24u) & 0xFFu));
    \\      const float4 u0 = float4(float(wu & 0xFFu), float((wu >> 8u) & 0xFFu), float((wu >> 16u) & 0xFFu), float((wu >> 24u) & 0xFFu));
    \\      ag = fma(float(sgr[g]), dot(x0, g0), fma(float(bgr[g]), xs, ag));
    \\      au = fma(float(sur[g]), dot(x0, u0), fma(float(bur[g]), xs, au));
    \\    }
    \\  } else if (bits == 2u) {
    \\    const uint wpg = group >> 4u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const uint idx = g * wpg + sub_w;
    \\      const uint wg = wgr[idx], wu = wur[idx];
    \\      const uint k0 = g * group + sub_w * 16u;
    \\      float dg = 0.0f, du = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const uint sh = j * 8u;
    \\        const float4 gv = float4(float((wg >> sh) & 3u), float((wg >> (sh + 2u)) & 3u), float((wg >> (sh + 4u)) & 3u), float((wg >> (sh + 6u)) & 3u));
    \\        const float4 uv = float4(float((wu >> sh) & 3u), float((wu >> (sh + 2u)) & 3u), float((wu >> (sh + 4u)) & 3u), float((wu >> (sh + 6u)) & 3u));
    \\        dg += dot(xv, gv);
    \\        du += dot(xv, uv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      ag = fma(float(sgr[g]), dg, fma(float(bgr[g]), xs, ag));
    \\      au = fma(float(sur[g]), du, fma(float(bur[g]), xs, au));
    \\    }
    \\  } else if (bits == 3u) {
    \\    const uint bpg = group >> 5u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint gws[3] = { wgr[wb], wgr[wb + 1u], wgr[wb + 2u] };
    \\      const uint uws[3] = { wur[wb], wur[wb + 1u], wur[wb + 2u] };
    \\      const uint k0 = g * group + sub_b * 32u;
    \\      float dg = 0.0f, du = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 8u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const float4 gv = float4(day0_unpack3(gws, j * 4u), day0_unpack3(gws, j * 4u + 1u), day0_unpack3(gws, j * 4u + 2u), day0_unpack3(gws, j * 4u + 3u));
    \\        const float4 uv = float4(day0_unpack3(uws, j * 4u), day0_unpack3(uws, j * 4u + 1u), day0_unpack3(uws, j * 4u + 2u), day0_unpack3(uws, j * 4u + 3u));
    \\        dg += dot(xv, gv);
    \\        du += dot(xv, uv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      ag = fma(float(sgr[g]), dg, fma(float(bgr[g]), xs, ag));
    \\      au = fma(float(sur[g]), du, fma(float(bur[g]), xs, au));
    \\    }
    \\  } else {
    \\    const uint bpg = group >> 4u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint gws[3] = { wgr[wb], wgr[wb + 1u], wgr[wb + 2u] };
    \\      const uint uws[3] = { wur[wb], wur[wb + 1u], wur[wb + 2u] };
    \\      const uint k0 = g * group + sub_b * 16u;
    \\      float dg = 0.0f, du = 0.0f, xs = 0.0f;
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        const float4 xv = float4(*(const device bfloat4*)(X + k0 + j * 4u));
    \\        const float4 gv = float4(day0_unpack6(gws, j * 4u), day0_unpack6(gws, j * 4u + 1u), day0_unpack6(gws, j * 4u + 2u), day0_unpack6(gws, j * 4u + 3u));
    \\        const float4 uv = float4(day0_unpack6(uws, j * 4u), day0_unpack6(uws, j * 4u + 1u), day0_unpack6(uws, j * 4u + 2u), day0_unpack6(uws, j * 4u + 3u));
    \\        dg += dot(xv, gv);
    \\        du += dot(xv, uv);
    \\        xs += xv.x + xv.y + xv.z + xv.w;
    \\      }
    \\      ag = fma(float(sgr[g]), dg, fma(float(bgr[g]), xs, ag));
    \\      au = fma(float(sur[g]), du, fma(float(bur[g]), xs, au));
    \\    }
    \\  }
    \\  return float2(simd_sum(ag), simd_sum(au));
    \\}
;

pub const qmm_body =
    \\kernel void day0_qmm_affine(
    \\    const device bfloat* X [[buffer(0)]],
    \\    const device uint* W [[buffer(1)]],
    \\    const device bfloat* S [[buffer(2)]],
    \\    const device bfloat* B [[buffer(3)]],
    \\    const device bfloat* BIAS [[buffer(4)]],
    \\    device bfloat* Y [[buffer(5)]],
    \\    constant QmmArgs& a [[buffer(6)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint nsg [[simdgroups_per_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]],
    \\    uint3 tgid [[threadgroup_position_in_grid]]) {
    \\  const uint col = tgid.x * nsg + sg;
    \\  const uint r0 = tgid.y * 4u;
    \\  if (col >= a.n || r0 >= a.m) return;
    \\  const uint nr = min(4u, a.m - r0);
    \\  const uint ng = a.k / a.group;
    \\  const size_t nw = (size_t(a.k) * a.bits) / 32u;
    \\  const device uint* wr = W + size_t(col) * nw;
    \\  const device bfloat* sr = S + size_t(col) * ng;
    \\  const device bfloat* br = B + size_t(col) * ng;
    \\  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    \\  if (a.bits == 4u) {
    \\    const uint wpg = a.group >> 3u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * a.group + sub_w * 8u;
    \\      const float4 w0 = fma(float4(float(word & 0xFu), float((word >> 4u) & 0xFu), float((word >> 8u) & 0xFu), float((word >> 12u) & 0xFu)), s, b);
    \\      const float4 w1 = fma(float4(float((word >> 16u) & 0xFu), float((word >> 20u) & 0xFu), float((word >> 24u) & 0xFu), float((word >> 28u) & 0xFu)), s, b);
    \\      for (uint r = 0; r < nr; ++r) {
    \\        const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;
    \\        acc[r] += dot(float4(*(const device bfloat4*)(xr)), w0) + dot(float4(*(const device bfloat4*)(xr + 4u)), w1);
    \\      }
    \\    }
    \\  } else if (a.bits == 8u) {
    \\    const uint wpg = a.group >> 2u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * a.group + sub_w * 4u;
    \\      const float4 w0 = fma(float4(float(word & 0xFFu), float((word >> 8u) & 0xFFu), float((word >> 16u) & 0xFFu), float((word >> 24u) & 0xFFu)), s, b);
    \\      for (uint r = 0; r < nr; ++r) {
    \\        const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;
    \\        acc[r] += dot(float4(*(const device bfloat4*)(xr)), w0);
    \\      }
    \\    }
    \\  } else if (a.bits == 2u) {
    \\    const uint wpg = a.group >> 4u;
    \\    const uint g_step = 32u / wpg;
    \\    const uint sub_g = lane / wpg;
    \\    const uint sub_w = lane - sub_g * wpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint word = wr[g * wpg + sub_w];
    \\      const uint k0 = g * a.group + sub_w * 16u;
    \\      float4 wv[4];
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        const uint sh = j * 8u;
    \\        wv[j] = fma(float4(float((word >> sh) & 3u), float((word >> (sh + 2u)) & 3u), float((word >> (sh + 4u)) & 3u), float((word >> (sh + 6u)) & 3u)), s, b);
    \\      }
    \\      for (uint r = 0; r < nr; ++r) {
    \\        const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;
    \\        float d = 0.0f;
    \\        #pragma unroll
    \\        for (uint j = 0; j < 4u; ++j) d += dot(float4(*(const device bfloat4*)(xr + j * 4u)), wv[j]);
    \\        acc[r] += d;
    \\      }
    \\    }
    \\  } else if (a.bits == 3u) {
    \\    const uint bpg = a.group >> 5u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const uint k0 = g * a.group + sub_b * 32u;
    \\      float4 wv[8];
    \\      #pragma unroll
    \\      for (uint j = 0; j < 8u; ++j) {
    \\        wv[j] = fma(float4(day0_unpack3(ws, j * 4u), day0_unpack3(ws, j * 4u + 1u), day0_unpack3(ws, j * 4u + 2u), day0_unpack3(ws, j * 4u + 3u)), s, b);
    \\      }
    \\      for (uint r = 0; r < nr; ++r) {
    \\        const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;
    \\        float d = 0.0f;
    \\        #pragma unroll
    \\        for (uint j = 0; j < 8u; ++j) d += dot(float4(*(const device bfloat4*)(xr + j * 4u)), wv[j]);
    \\        acc[r] += d;
    \\      }
    \\    }
    \\  } else {
    \\    const uint bpg = a.group >> 4u;
    \\    const uint g_step = 32u / bpg;
    \\    const uint sub_g = lane / bpg;
    \\    const uint sub_b = lane - sub_g * bpg;
    \\    for (uint g = sub_g; g < ng; g += g_step) {
    \\      const float s = float(sr[g]), b = float(br[g]);
    \\      const uint wb = (g * bpg + sub_b) * 3u;
    \\      const uint ws[3] = { wr[wb], wr[wb + 1u], wr[wb + 2u] };
    \\      const uint k0 = g * a.group + sub_b * 16u;
    \\      float4 wv[4];
    \\      #pragma unroll
    \\      for (uint j = 0; j < 4u; ++j) {
    \\        wv[j] = fma(float4(day0_unpack6(ws, j * 4u), day0_unpack6(ws, j * 4u + 1u), day0_unpack6(ws, j * 4u + 2u), day0_unpack6(ws, j * 4u + 3u)), s, b);
    \\      }
    \\      for (uint r = 0; r < nr; ++r) {
    \\        const device bfloat* xr = X + size_t(r0 + r) * a.k + k0;
    \\        float d = 0.0f;
    \\        #pragma unroll
    \\        for (uint j = 0; j < 4u; ++j) d += dot(float4(*(const device bfloat4*)(xr + j * 4u)), wv[j]);
    \\        acc[r] += d;
    \\      }
    \\    }
    \\  }
    \\  const float bv = a.has_bias ? float(BIAS[col]) : 0.0f;
    \\  for (uint r = 0; r < nr; ++r) {
    \\    float sum = simd_sum(acc[r]);
    \\    if (lane == 0u) Y[size_t(r0 + r) * a.n + col] = bfloat(sum + bv);
    \\  }
    \\}
;
