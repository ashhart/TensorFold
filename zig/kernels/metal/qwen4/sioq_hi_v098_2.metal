  // rw == 128 (per-row) or rw > 128 (HWIDE up to 4096)
  const uint nblk = K / rw;
  const float inv_sq = rsqrt(float(rw));
  if (K <= 4096u) {
    for (uint b = 0u; b < nblk; ++b) {
      const uint c0 = b * rw;
      for (uint i = tid; i < rw; i += 128u) {
        float v = float(x_row[c0 + i]);
        tg[c0 + i] = use_rs ? (v * rot_signs[c0 + i]) : v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint half_w = rw >> 1u;
      for (uint len = 1u; len < rw; len <<= 1u) {
        const uint mask = len - 1u;
        for (uint p = tid; p < half_w; p += 128u) {
          const uint g = p / len;
          const uint o = p & mask;
          const uint i0 = c0 + (g * (len << 1u)) + o;
          const uint i1 = i0 + len;
          const float x0 = tg[i0], x1 = tg[i1];
          tg[i0] = x0 + x1;
          tg[i1] = x0 - x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint i = tid; i < rw; i += 128u) {
        const float v = tg[c0 + i] * inv_sq;
        tg[c0 + i] = v;
        local_max = metal::max(local_max, metal::abs(v));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (blk128) {
      device float* s_row = act_scales + size_t(row) * nb;
      for (uint kb = sg; kb < nb; kb += 4u) {
        const uint off = (kb << 7u) + (lane << 2u);
        const float4 v = float4(tg[off], tg[off + 1u], tg[off + 2u], tg[off + 3u]);
        float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                metal::max(metal::abs(v.z), metal::abs(v.w)));
        amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
        amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0u) s_row[kb] = sc;
        *(device char4*)(q_row + off) = char4(
            int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
            int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
      }
    } else {
      const float sm = simd_max(local_max);
      if (lane == 0u) sg_max[sg] = sm;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
      const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
      const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      if (tid == 0u) act_scales[row] = sc;
      for (uint i = tid; i < K; i += 128u) q_row[i] = int8_t(metal::clamp(int(metal::rint(tg[i] * inv_sc)), -127, 127));
    }
  } else {
    // K > 4096 fallback (two-pass per rot_width block)
    for (uint pass = 0u; pass < (blk128 ? 1u : 2u); ++pass) {
      float inv_sc_row = 0.0f;
      if (!blk128 && pass == 1u) {
        const float sm = simd_max(local_max);
        if (lane == 0u) sg_max[sg] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        inv_sc_row = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (tid == 0u) act_scales[row] = sc;
      }
      for (uint b = 0u; b < nblk; ++b) {
        const uint c0 = b * rw;
        for (uint i = tid; i < rw; i += 128u) {
          float v = float(x_row[c0 + i]);
          tg[i] = use_rs ? (v * rot_signs[c0 + i]) : v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_w = rw >> 1u;
        for (uint len = 1u; len < rw; len <<= 1u) {
          const uint mask = len - 1u;
          for (uint p = tid; p < half_w; p += 128u) {
            const uint g = p / len;
            const uint o = p & mask;
            const uint i0 = (g * (len << 1u)) + o;
            const uint i1 = i0 + len;
            const float x0 = tg[i0], x1 = tg[i1];
            tg[i0] = x0 + x1;
            tg[i1] = x0 - x1;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (blk128) {
          device float* s_row = act_scales + size_t(row) * nb;
          const uint sub_nb = rw >> 7u;
          for (uint sb = sg; sb < sub_nb; sb += 4u) {
            const uint loc = (sb << 7u) + (lane << 2u);
            const float4 v = float4(tg[loc], tg[loc + 1u], tg[loc + 2u], tg[loc + 3u]) * inv_sq;
            float amax = metal::max(metal::max(metal::abs(v.x), metal::abs(v.y)),
                                    metal::max(metal::abs(v.z), metal::abs(v.w)));
            amax = metal::max(amax, simd_shuffle_xor(amax, 16u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 8u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 4u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 2u));
            amax = metal::max(amax, simd_shuffle_xor(amax, 1u));
            const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
            const float inv_sc = 1.0f / sc;
            if (lane == 0u) s_row[(c0 >> 7u) + sb] = sc;
            *(device char4*)(q_row + c0 + loc) = char4(
                int8_t(metal::clamp(int(metal::rint(v.x * inv_sc)), -127, 127)),
                int8_t(metal::clamp(int(metal::rint(v.y * inv_sc)), -127, 127)),
                int8_t(metal::clamp(int(metal::rint(v.z * inv_sc)), -127, 127)),
                int8_t(metal::clamp(int(metal::rint(v.w * inv_sc)), -127, 127)));
          }
        } else if (pass == 0u) {
          for (uint i = tid; i < rw; i += 128u) local_max = metal::max(local_max, metal::abs(tg[i] * inv_sq));
        } else {
          for (uint i = tid; i < rw; i += 128u) {
            q_row[c0 + i] = int8_t(metal::clamp(int(metal::rint((tg[i] * inv_sq) * inv_sc_row)), -127, 127));
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

[[kernel]] void q4_sioq_f32_to_bf16(
    const device float*     src [[buffer(0)]],
    device bfloat*          dst [[buffer(1)]],
    constant Q4SioqCastArgs& a  [[buffer(2)]],
    uint2                   gid [[thread_position_in_grid]]) {
  if (gid.x >= a.N || gid.y >= a.M) return;
  dst[ulong(a.row_off + gid.y) * ulong(a.ldy) + ulong(a.col_off) + gid.x] = bfloat(src[ulong(gid.y) * ulong(a.N) + gid.x]);
}

// Left inverse FWHT-128 unrotation (D_L*H_128*y_rot) for tier=19 SoftWater lm_head (1 sg/slab-row).
[[kernel]] void q4_sioq_fwht128_left_unrot_bf16(
    const device float*     src     [[buffer(0)]],
    const device float*     signs_l [[buffer(1)]],
    device bfloat*          dst     [[buffer(2)]],
    constant Q4SioqCastArgs& a      [[buffer(3)]],
    uint3                   tgid    [[threadgroup_position_in_grid]],
    uint                    lane    [[thread_index_in_simdgroup]]) {
  const uint col0 = tgid.x << 7u;
  const uint m = tgid.y;
  if (m >= a.M || col0 + 128u > a.N) return;
  const uint off = col0 + (lane << 2u);
  float4 v = *(const device float4*)(src + ulong(m) * ulong(a.N) + off);
  sioq_fwht128_exact_simd4(v, lane);
  const float4 sl = *(const device float4*)(signs_l + off);
  v *= sl;
  device bfloat* out = dst + ulong(a.row_off + m) * ulong(a.ldy) + ulong(a.col_off) + off;
  out[0] = bfloat(v.x);
  out[1] = bfloat(v.y);
  out[2] = bfloat(v.z);
  out[3] = bfloat(v.w);
}
