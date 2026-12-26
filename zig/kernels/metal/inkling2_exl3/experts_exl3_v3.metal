// EXL3 units V3 (TF_INK_UNITS_V3): count<=8 half-M path, half2 codebook add, and 8KB/4KB/0B TG.
#if TF_INK_UNITS_V3

#if defined(TF_INK_K2_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 4u)
#define EXL3_V3_STATIC_FAST 4
#elif defined(TF_INK_K6_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 6u)
#define EXL3_V3_STATIC_FAST 6
#elif defined(TF_INK_K4_FAST) && defined(TF_INK_UNITS_HALVES) && (TF_INK_UNITS_HALVES == 8u)
#define EXL3_V3_STATIC_FAST 8
#endif

// Codebook 0/1 exponents stay in [12, 15], so half2 lane addition is exact (0/65536 diffs vs FP32-rounded sum).
inline half exl3_v3_lutv(device const half* lut, uint cb, uint s) {
  (void)lut; (void)cb;
#ifdef TF_INK_UNITS_CODEBOOK
#if TF_INK_UNITS_CODEBOOK == 2u
  const uint x = s * 0x83DCD12Du;
  const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
  return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
#else
  uint x = s * (TF_INK_UNITS_CODEBOOK == 1u ? 0xCBAC1FEDu : 89226354u);
  if (TF_INK_UNITS_CODEBOOK == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  const half2 p = as_type<half2>(x);
  return p.x + p.y;
#endif
#else
  return lut[cb + s];
#endif
}

inline void exl3_v3_reduce8(threadgroup float* part, uint pair, bool live, uint w0, uint hx,
                            uint sg, uint lane, device float* sums, uint n) {
  if (live) {
    float v = part[sg * 32u + lane];
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    sums[ulong(pair) * n + w0 + 16u * (sg >> 2) + hx + (sg & 3u)] = v;
  }
}

inline void exl3_v3_reduce4(threadgroup float* part, uint pair, bool live, uint w0, uint hx,
                            uint sg, uint lane, device float* sums, uint n) {
  if (live) {
    const uint e0 = 2u * sg;
    float v0 = part[e0 * 32u + lane];
    float v1 = part[(e0 + 1u) * 32u + lane];
    for (uint o = 1u; o < 4u; ++o) {
      v0 += part[(o * 8u + e0) * 32u + lane];
      v1 += part[(o * 8u + e0 + 1u) * 32u + lane];
    }
    device float* dst = sums + ulong(pair) * n + w0 + 16u * (sg >> 1) + hx + 2u * (sg & 1u);
    *(device float2*)dst = float2(v0, v1);
  }
}

template <uint SK>
inline void exl3_v3_body(
    device const half* X, device const half* lut,
    const device TfExl3Expert* descriptors,
    device const uint* counts, device const uint* members,
    device const uint* active, device float* sums,
    constant Exl3UnitsArgs& a,
    uint2 tg, uint sg, uint lane, threadgroup float* part) {
  const uint experts_n = a.experts & 0xffffu;
  const uint x_div = a.experts >> 16;
  const uint expert = active[tg.y];
  if (expert >= experts_n) return;
  const uint w0 = 32u * tg.x;
  const uint count = counts[expert];
  if (count == 0u || w0 >= a.n) return;
  const uint K = a.k;
  device const TfExl3Expert* d = descriptors + expert;
  const uint steps = K / (16u * SK);
  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const uint tn0 = w0 / 16u;
#ifdef TF_INK_UNITS_CODEBOOK
  const uint cb = 0u;
#else
  const uint cb = d->codebook * 65536u;
#endif
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const ulong mbase = ulong(expert) * a.cap;
  const uint k_sg = (SK == 1u) ? 0u : (sg * steps);
  device const uchar* base0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
  device const uchar* base1 = base0 + ns;
#if defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 4)
  const uint s = (2u * hy + (lane & 1u) + 15u) & 15u;
  const uint s1 = (s + 1u) & 15u;
  const uint sl = (lane & 8u) >> 1;
#elif defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 6)
  const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
  const uint s1 = s == 23u ? 0u : s + 1u;
  const uint s2 = s1 == 23u ? 0u : s1 + 1u;
  const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
#elif defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 8)
  const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
  const uint s1 = (s + 1u) & 31u;
  const uint s2 = (s + 2u) & 31u;
  const uint sl = lane & 8u;
#else
#ifdef TF_INK_UNITS_HALVES
  const uint h_v3 = TF_INK_UNITS_HALVES;
#else
  const uint h_v3 = d->halves;
#endif
  uint maps[8];
  exl3_units_maps(h_v3, ushort(lane), &maps[0]);
#endif
  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();

  auto load_right = [&](device const uint* t0, device const uint* t1) {
#if defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 4)
    const uint a0 = t0[s], a1 = t0[s1];
    const uint c0 = t1[s], c1 = t1[s1];
    const ulong p = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong q = ((ulong(c0) << 32) | ulong(c1)) << sl;
    right[0] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 30u))); right[8]  = exl3_v3_lutv(lut, cb, uint(ushort(q >> 30u)));
    right[1] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 28u))); right[9]  = exl3_v3_lutv(lut, cb, uint(ushort(q >> 28u)));
    right[2] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 14u))); right[10] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 14u)));
    right[3] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 12u))); right[11] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 12u)));
    right[4] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 22u))); right[12] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 22u)));
    right[5] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 20u))); right[13] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 20u)));
    right[6] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 6u)));  right[14] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 6u)));
    right[7] = exl3_v3_lutv(lut, cb, uint(ushort(p >> 4u)));  right[15] = exl3_v3_lutv(lut, cb, uint(ushort(q >> 4u)));
#elif defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 6)
    const uint a0 = t0[s], a1 = t0[s1];
    const uint c0 = t1[s], c1 = t1[s1];
    const uint a2 = t0[s2], c2 = t1[s2];
    const ulong p6 = (((ulong(a0) << 32) | ulong(a1)) << sl) | ((ulong(a2) << sl) >> 32);
    const ulong q6 = (((ulong(c0) << 32) | ulong(c1)) << sl) | ((ulong(c2) << sl) >> 32);
    right[0] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 45u))); right[8]  = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 45u)));
    right[1] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 42u))); right[9]  = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 42u)));
    right[2] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 21u))); right[10] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 21u)));
    right[3] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 18u))); right[11] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 18u)));
    right[4] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 33u))); right[12] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 33u)));
    right[5] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 30u))); right[13] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 30u)));
    right[6] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 9u)));  right[14] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 9u)));
    right[7] = exl3_v3_lutv(lut, cb, uint(ushort(p6 >> 6u)));  right[15] = exl3_v3_lutv(lut, cb, uint(ushort(q6 >> 6u)));
#elif defined(EXL3_V3_STATIC_FAST) && (EXL3_V3_STATIC_FAST == 8)
    const uint a0 = t0[s], a1 = t0[s1], a2 = t0[s2];
    const uint c0 = t1[s], c1 = t1[s1], c2 = t1[s2];
    const ulong p0 = ((ulong(a0) << 32) | ulong(a1)) << sl;
    const ulong p1 = ((ulong(a1) << 32) | ulong(a2)) << sl;
    const ulong q0 = ((ulong(c0) << 32) | ulong(c1)) << sl;
    const ulong q1 = ((ulong(c1) << 32) | ulong(c2)) << sl;
    right[0] = exl3_v3_lutv(lut, cb, uint(ushort(p0 >> 28u))); right[8]  = exl3_v3_lutv(lut, cb, uint(ushort(q0 >> 28u)));
    right[1] = exl3_v3_lutv(lut, cb, uint(ushort(p0 >> 24u))); right[9]  = exl3_v3_lutv(lut, cb, uint(ushort(q0 >> 24u)));
    right[2] = exl3_v3_lutv(lut, cb, uint(ushort(p1 >> 28u))); right[10] = exl3_v3_lutv(lut, cb, uint(ushort(q1 >> 28u)));
    right[3] = exl3_v3_lutv(lut, cb, uint(ushort(p1 >> 24u))); right[11] = exl3_v3_lutv(lut, cb, uint(ushort(q1 >> 24u)));
    right[4] = exl3_v3_lutv(lut, cb, uint(ushort(p0 >> 12u))); right[12] = exl3_v3_lutv(lut, cb, uint(ushort(q0 >> 12u)));
    right[5] = exl3_v3_lutv(lut, cb, uint(ushort(p0 >> 8u)));  right[13] = exl3_v3_lutv(lut, cb, uint(ushort(q0 >> 8u)));
    right[6] = exl3_v3_lutv(lut, cb, uint(ushort(p1 >> 12u))); right[14] = exl3_v3_lutv(lut, cb, uint(ushort(q1 >> 12u)));
    right[7] = exl3_v3_lutv(lut, cb, uint(ushort(p1 >> 8u)));  right[15] = exl3_v3_lutv(lut, cb, uint(ushort(q1 >> 8u)));
#else
    tfp::frag<half> b0, b1;
#if TF_INK_K2_FAST
    if (h_v3 == 4u) exl3_units_decode4_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K6_FAST
    if (h_v3 == 6u) exl3_units_decode6_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K3_FAST
    if (h_v3 == 6u) exl3_units_decode6(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
#if TF_INK_K4_FAST
    if (h_v3 == 8u) exl3_units_decode8_fast(cb, lut, t0, t1, &maps[0], b0, b1); else
#endif
    if (h_v3 == 4u) exl3_units_decode4(cb, lut, t0, t1, &maps[0], b0, b1);
    else exl3_units_decode(cb, lut, t0, t1, &maps[0], b0, b1);
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      right[e] = b0[e];
      right[8 + e] = b1[e];
    }
#endif
  };

  if (count <= 8u) {
    const bool live0 = hy < count;
    const uint p0 = live0 ? members[mbase + hy] : 0u;
    device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx + 16u * k_sg;
    device const uchar* r0 = base0;
    device const uchar* r1 = base1;
    auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                              metal::remove_addrspace_t<decltype(right)>, float>();
    TF_UNROLL
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0);
    for (uint step = 0u; step < steps; ++step) {
      const half4 lx0 = live0 ? *(device const half4*)x0 : half4(half(0.0));
      x0 += 16u;
      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
      r0 += ks;
      r1 += ks;
      load_right(t0, t1);
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      op.run(left, right, acc);
    }
    if (SK == 1u) {
      if (live0) {
        device float* dst = sums + ulong(p0) * a.n + w0 + hx;
        *(device float4*)dst = float4(acc[0], acc[1], acc[2], acc[3]);
        *(device float4*)(dst + 16u) = float4(acc[8], acc[9], acc[10], acc[11]);
      }
    } else {
      if (SK == 8u) {
        if (live0) {
          const uint base = (sg * 8u + hy) * 32u + hx;
          TF_UNROLL
          for (short e = 0; e < 4; ++e) {
            part[base + uint(e)] = acc[e];
            part[base + 16u + uint(e)] = acc[8 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < count) {
          const uint pair = members[mbase + sg];
          float v = part[sg * 32u + lane];
          TF_UNROLL
          for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
          sums[ulong(pair) * a.n + w0 + lane] = v;
        }
      } else {
        if (live0) {
          TF_UNROLL
          for (short e = 0; e < 4; ++e) {
            part[(sg * 8u + uint(e)) * 32u + lane] = acc[e];
            part[(sg * 8u + 4u + uint(e)) * 32u + lane] = acc[8 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        exl3_v3_reduce4(part, p0, live0, w0, hx, sg, lane, sums, a.n);
      }
    }
    return;
  }

  auto finish_band = [&](thread auto& acc_b, uint b_off, uint bp0, uint bp1, bool bl0, bool bl1) {
    if (SK == 1u) {
      if (bl0) {
        device float* dst = sums + ulong(bp0) * a.n + w0 + hx;
        *(device float4*)dst = float4(acc_b[0], acc_b[1], acc_b[2], acc_b[3]);
        *(device float4*)(dst + 16u) = float4(acc_b[8], acc_b[9], acc_b[10], acc_b[11]);
      }
      if (bl1) {
        device float* dst = sums + ulong(bp1) * a.n + w0 + hx;
        *(device float4*)dst = float4(acc_b[4], acc_b[5], acc_b[6], acc_b[7]);
        *(device float4*)(dst + 16u) = float4(acc_b[12], acc_b[13], acc_b[14], acc_b[15]);
      }
    } else if (SK == 8u) {
      const uint n_lo = min(8u, count - b_off);
      if (bl0) {
        const uint base = (sg * 8u + hy) * 32u + hx;
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[base + uint(e)] = acc_b[e];
          part[base + 16u + uint(e)] = acc_b[8 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < n_lo) {
        const uint pair = members[mbase + b_off + sg];
        float v = part[sg * 32u + lane];
        TF_UNROLL
        for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
        sums[ulong(pair) * a.n + w0 + lane] = v;
      }
      if (b_off + 8u < count) {
        const uint n_hi = min(8u, count - (b_off + 8u));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bl1) {
          const uint base = (sg * 8u + hy) * 32u + hx;
          TF_UNROLL
          for (short e = 0; e < 4; ++e) {
            part[base + uint(e)] = acc_b[4 + e];
            part[base + 16u + uint(e)] = acc_b[12 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < n_hi) {
          const uint pair = members[mbase + b_off + 8u + sg];
          float v = part[sg * 32u + lane];
          TF_UNROLL
          for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
          sums[ulong(pair) * a.n + w0 + lane] = v;
        }
      }
    } else {
      if (bl0) {
        TF_UNROLL
        for (short e = 0; e < 4; ++e) {
          part[(sg * 8u + uint(e)) * 32u + lane] = acc_b[e];
          part[(sg * 8u + 4u + uint(e)) * 32u + lane] = acc_b[8 + e];
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      exl3_v3_reduce4(part, bp0, bl0, w0, hx, sg, lane, sums, a.n);
      if (b_off + 8u < count) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (bl1) {
          TF_UNROLL
          for (short e = 0; e < 4; ++e) {
            part[(sg * 8u + uint(e)) * 32u + lane] = acc_b[4 + e];
            part[(sg * 8u + 4u + uint(e)) * 32u + lane] = acc_b[12 + e];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        exl3_v3_reduce4(part, bp1, bl1, w0, hx, sg, lane, sums, a.n);
      }
    }
  };

  for (uint band = 0u; band < count; ) {
    const half4 z = half4(half(0.0));
    if (band + 16u < count) {
      const uint p0 = members[mbase + band + hy];
      const uint p1 = members[mbase + band + hy + 8u];
      const uint m2 = band + 16u + hy, m3 = band + 24u + hy;
      const bool live2 = m2 < count, live3 = m3 < count;
      const uint p2 = live2 ? members[mbase + m2] : 0u;
      const uint p3 = live3 ? members[mbase + m3] : 0u;
      device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx + 16u * k_sg;
      device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx + 16u * k_sg;
      device const half* x2 = X + ulong(exl3_x_row(p2, x_div)) * K + hx + 16u * k_sg;
      device const half* x3 = X + ulong(exl3_x_row(p3, x_div)) * K + hx + 16u * k_sg;
      device const uchar* r0 = base0;
      device const uchar* r1 = base1;
      auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                                 metal::remove_addrspace_t<decltype(right)>, float>();
      auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                                 metal::remove_addrspace_t<decltype(right)>, float>();
      TF_UNROLL
      for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
      for (uint step = 0u; step < steps; ++step) {
        const half4 lx0 = *(device const half4*)x0;
        const half4 lx1 = *(device const half4*)x1;
        x0 += 16u;
        x1 += 16u;
        device const uint* t0 = reinterpret_cast<const device uint*>(r0);
        device const uint* t1 = reinterpret_cast<const device uint*>(r1);
        r0 += ks;
        r1 += ks;
        load_right(t0, t1);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc0);
        const half4 lx2 = live2 ? *(device const half4*)x2 : z;
        const half4 lx3 = live3 ? *(device const half4*)x3 : z;
        x2 += 16u;
        x3 += 16u;
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
      finish_band(acc0, band, p0, p1, true, true);
      if (SK != 1u) threadgroup_barrier(mem_flags::mem_threadgroup);
      finish_band(acc1, band + 16u, p2, p3, live2, live3);
      band += 32u;
      if (SK != 1u && band < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      const uint m0 = band + hy, m1 = band + hy + 8u;
      const bool live0 = m0 < count, live1 = m1 < count;
      const uint p0 = live0 ? members[mbase + m0] : 0u;
      const uint p1 = live1 ? members[mbase + m1] : 0u;
      device const half* x0 = X + ulong(exl3_x_row(p0, x_div)) * K + hx + 16u * k_sg;
      device const half* x1 = X + ulong(exl3_x_row(p1, x_div)) * K + hx + 16u * k_sg;
      device const uchar* r0 = base0;
      device const uchar* r1 = base1;
      auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                                metal::remove_addrspace_t<decltype(right)>, float>();
      TF_UNROLL
      for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
      for (uint step = 0u; step < steps; ++step) {
        const half4 lx0 = live0 ? *(device const half4*)x0 : z;
        const half4 lx1 = live1 ? *(device const half4*)x1 : z;
        x0 += 16u;
        x1 += 16u;
        device const uint* t0 = reinterpret_cast<const device uint*>(r0);
        device const uint* t1 = reinterpret_cast<const device uint*>(r1);
        r0 += ks;
        r1 += ks;
        load_right(t0, t1);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc);
      }
      finish_band(acc, band, p0, p1, live0, live1);
      band += 16u;
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_units_v3_8kb(
    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    const device TfExl3Expert* descriptors [[buffer(2)]],
    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    constant Exl3UnitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  exl3_v3_body<8u>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part);
}

#undef EXL3_V3_STATIC_FAST
#endif
