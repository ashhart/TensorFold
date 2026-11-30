// GPU-Grouped 6-Bucket (m16..m256) Metal 4 TFQ5 MoE Prefill.

struct TfTfq5PromptTile {
  uint eid;
  uint start;
  uint count;
  uint pad;
};

#ifndef TF_SIMD_FRAGS
struct TfTfq5MoeSmI8 {
  int8_t ws[2][64 * 144];  // 18.4 KB bank-conflict-free (144B stride) double-buffered TG
  int8_t lut[2048];        // 2 KB TG LUT
  float xs[2][256];        // 2 KB double-buffered pre-multiplied row_sc[bc] * lsc * xs_blk[bc, r] (22.5 KB total)
};
#else
union TfTfq5MoeSm64 {
  struct {
    half xs[32 * 136];
    half ws[8 * 16 * 24];
  } mm;
  float zs[32 * 128];
};
typedef TfTfq5MoeSm64 TfTfq5MoeSmI8;
#endif

// Bins prompt picks into 6 buckets (m16..m256) and quantizes lut2048 -> dispatch_buf+64.
kernel void tf_tfq5_moe_bin_prompt(
    const device int* picks [[buffer(0)]], device uint* meta_buf [[buffer(1)]],
    device TfTfq5PromptTile* tiles [[buffer(2)]], device uint* dispatch_buf [[buffer(3)]],
    constant TfTfq5FastParams& p [[buffer(4)]], constant half* lut2048 [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint tg_cnt[512];
  threadgroup atomic_uint tg_cur[512];
  threadgroup uint tg_sc[512];
  threadgroup uint tg_sb[512];
  threadgroup uint tg_bb[512];
  threadgroup float tg_lmax[8];
  const uint n_slots = p.rows * p.top_k;

  // Pre-quantize constant half lut2048 -> int8_t[2048] at dispatch_buf+64 (constant cache in nax kernels; 0 TG SRAM!).
  float lmax = 0.0f;
  for (uint i = tid; i < 2048u; i += 256u) lmax = max(lmax, fabs(float(lut2048[i])));
  lmax = simd_max(lmax);
  if ((tid & 31u) == 0u) tg_lmax[tid >> 5] = lmax;
  for (uint e = tid; e < p.experts; e += 256u) {
    atomic_store_explicit(&tg_cnt[e], 0u, memory_order_relaxed);
    atomic_store_explicit(&tg_cur[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = 0.0f;
  for (uint s = 0u; s < 8u; ++s) gmax = max(gmax, tg_lmax[s]);
  const float linv = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
  device int8_t* lut_i8 = reinterpret_cast<device int8_t*>(dispatch_buf + 64u);
  for (uint i = tid; i < 2048u; i += 256u) lut_i8[i] = int8_t(clamp(rint(float(lut2048[i]) * linv), -127.0f, 127.0f));
  if (tid == 0u) dispatch_buf[63] = as_type<uint>(gmax);

  for (uint sf = tid; sf < n_slots; sf += 256u) {
    const uint r = sf / p.top_k, s = sf - r * p.top_k;
    const int e = picks[ulong(r) * p.pick_stride + s];
    if (e >= 0 && uint(e) < p.experts) {
      atomic_fetch_add_explicit(&tg_cnt[uint(e)], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    uint nt[6] = {0u, 0u, 0u, 0u, 0u, 0u};
    uint total_small = 0u;
    for (uint e = 0u; e < p.experts; ++e) {
      const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
      uint sc = 0u;
#ifdef TF_SIMD_FRAGS
      sc = c;
#endif
      tg_sc[e] = sc;
      tg_sb[e] = total_small;
      uint off = total_small;
      uint rem = sc;
      while (rem > 0u) {
        const uint take = min(rem, 32u);
        const uint b = (take <= 16u) ? 0u : 1u;
        const uint idx = b * 512u + nt[b];
        tiles[idx].eid = e;
        tiles[idx].start = off;
        tiles[idx].count = take;
        tiles[idx].pad = 0u;
        nt[b] += 1u;
        off += take;
        rem -= take;
      }
      total_small = off;
    }
    uint total = total_small;
    for (uint e = 0u; e < p.experts; ++e) {
      const uint c = atomic_load_explicit(&tg_cnt[e], memory_order_relaxed);
      const uint bc = c - tg_sc[e];
      tg_bb[e] = total;
      uint off = total;
      uint rem = bc;
      while (rem > 0u) {
        uint take, b;
        if (rem >= 161u) { take = min(rem, 256u); b = 5u; }
        else if (rem > 128u) { take = 128u; b = 4u; }
        else if (rem > 96u) { take = rem; b = 4u; }
        else if (rem > 64u) { take = rem; b = 3u; }
        else if (rem > 32u) { take = rem; b = 2u; }
        else if (rem > 16u) { take = rem; b = 1u; }
        else { take = rem; b = 0u; }
        const uint idx = b * 512u + nt[b];
        tiles[idx].eid = e;
        tiles[idx].start = off;
        tiles[idx].count = take;
        tiles[idx].pad = 0u;
        nt[b] += 1u;
        off += take;
        rem -= take;
      }
      total = off;
    }
    TF_UNROLL
    for (uint b = 0u; b < 6u; ++b) {
#ifndef TF_SIMD_FRAGS
      const uint sh_bn = 6u;
#else
      const uint sh_bn = 7u;
#endif
      dispatch_buf[b * 8u + 0u] = p.inter >> sh_bn;
      dispatch_buf[b * 8u + 1u] = nt[b];
      dispatch_buf[b * 8u + 2u] = 2u;
      dispatch_buf[b * 8u + 3u] = total;
      dispatch_buf[b * 8u + 4u] = p.dims >> sh_bn;
      dispatch_buf[b * 8u + 5u] = nt[b];
      dispatch_buf[b * 8u + 6u] = 1u;
      dispatch_buf[b * 8u + 7u] = nt[b];
    }
    dispatch_buf[11] = total_small;
    dispatch_buf[19] = total - total_small;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device uint* sorted_rows = meta_buf;
  device uint* sorted_eids = meta_buf + n_slots;
  device int* slot_to_pos = reinterpret_cast<device int*>(meta_buf + 2u * n_slots);
  for (uint sf = tid; sf < n_slots; sf += 256u) {
    const uint r = sf / p.top_k, s = sf - r * p.top_k;
    const int e = picks[ulong(r) * p.pick_stride + s];
    if (e >= 0 && uint(e) < p.experts) {
      const uint k = atomic_fetch_add_explicit(&tg_cur[uint(e)], 1u, memory_order_relaxed);
      const uint sc = tg_sc[uint(e)];
      const uint pos = (k < sc) ? (tg_sb[uint(e)] + k) : (tg_bb[uint(e)] + (k - sc));
      sorted_rows[pos] = r;
      sorted_eids[pos] = uint(e);
      slot_to_pos[sf] = int(pos);
    } else {
      slot_to_pos[sf] = -1;
    }
  }
}

// Small-bucket (m16/m32) fused gate+up gather + su + FWHT-128 -> contiguous half x_rot [0..total_small).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gather_fwht_prompt(
    const device uchar* X [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device uint* meta_buf [[buffer(3)]],
    const device uint* dispatch_buf [[buffer(4)]], device half* x_rot [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint bc = tg.x, pos = tg.y * 8u + sg;
  if (pos >= dispatch_buf[11]) return;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const uint row = meta_buf[pos];
  const uint eid = meta_buf[n_slots + pos];
  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = bc * 128u + lane * 4u;
  const float4 vx = tfq5mf_load4(X, ulong(row) * p.x_stride + col, p.flags & 1u);
  float4 vg = tfq5mf_mul_h4(vx, su_sv, em.gate_su_off, col, (em.flags & 1u) != 0u);
  tfq5mf_fwht128_simd4(vg, lane);
  *reinterpret_cast<device half4*>(x_rot + ulong(pos) * p.dims + col) = half4(vg);
  float4 vu = tfq5mf_mul_h4(vx, su_sv, em.up_su_off, col, (em.flags & 4u) != 0u);
  tfq5mf_fwht128_simd4(vu, lane);
  *reinterpret_cast<device half4*>(x_rot + n_slots * ulong(p.dims) + ulong(pos) * p.dims + col) = half4(vu);
}

// 1-pass zero-barrier fused gate+up gather + su + FWHT-128 -> per-128-block int8 x_rot + float xs_blk[bc, bi].
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_tfq5_moe_gather_fwht_i8_prompt(
    const device uchar* X [[buffer(0)]], const device half* su_sv [[buffer(1)]],
    const device TfTfq5ExpertMeta* metas [[buffer(2)]], const device uint* meta_buf [[buffer(3)]],
    const device uint* dispatch_buf [[buffer(4)]], device uchar* x_rot_raw [[buffer(5)]],
    constant TfTfq5FastParams& p [[buffer(6)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint total_small = dispatch_buf[11];
  const uint n_big = dispatch_buf[19];
  const uint bc = tg.x, bi = tg.y * 8u + sg;
  if (bi >= n_big) return;
  const uint pos = total_small + bi;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const uint row = meta_buf[pos];
  const uint eid = meta_buf[n_slots + pos];
  const TfTfq5ExpertMeta em = metas[eid];
  const uint col = bc * 128u + lane * 4u;

  const float4 vx = tfq5mf_load4(X, ulong(row) * p.x_stride + col, p.flags & 1u);
  float4 vg = tfq5mf_mul_h4(vx, su_sv, em.gate_su_off, col, (em.flags & 1u) != 0u);
  tfq5mf_fwht128_simd4(vg, lane);
  const float4 ag = fabs(vg);
  const float rmax_g = simd_max(max(max(ag.x, ag.y), max(ag.z, ag.w)));
  const float inv_g = (rmax_g > 0.0f) ? (127.0f / rmax_g) : 0.0f;
  const float4 qg = clamp(rint(vg * inv_g), -127.0f, 127.0f);

  float4 vu = tfq5mf_mul_h4(vx, su_sv, em.up_su_off, col, (em.flags & 4u) != 0u);
  tfq5mf_fwht128_simd4(vu, lane);
  const float4 au = fabs(vu);
  const float rmax_u = simd_max(max(max(au.x, au.y), max(au.z, au.w)));
  const float inv_u = (rmax_u > 0.0f) ? (127.0f / rmax_u) : 0.0f;
  const float4 qu = clamp(rint(vu * inv_u), -127.0f, 127.0f);

  const ulong small_bytes = (ulong(total_small) * ulong(p.dims) * 2ul + 15ul) & ~15ul;
  const ulong i8_bytes = (ulong(n_big) * ulong(p.dims) + 15ul) & ~15ul;
  const ulong s1 = n_slots * ulong(p.dims) * 2ul;
  device int8_t* xg_i8 = reinterpret_cast<device int8_t*>(x_rot_raw + small_bytes);
  device float* xg_sc = reinterpret_cast<device float*>(x_rot_raw + small_bytes + i8_bytes);
  device int8_t* xu_i8 = reinterpret_cast<device int8_t*>(x_rot_raw + s1 + small_bytes);
  device float* xu_sc = reinterpret_cast<device float*>(x_rot_raw + s1 + small_bytes + i8_bytes);
  *reinterpret_cast<device char4*>(xg_i8 + ulong(bi) * p.dims + col) = char4(int8_t(qg.x), int8_t(qg.y), int8_t(qg.z), int8_t(qg.w));
  *reinterpret_cast<device char4*>(xu_i8 + ulong(bi) * p.dims + col) = char4(int8_t(qu.x), int8_t(qu.y), int8_t(qu.z), int8_t(qu.w));
  if (lane == 0u) {
    xg_sc[ulong(bc) * n_big + bi] = rmax_g * (1.0f / 127.0f);
    xu_sc[ulong(bc) * n_big + bi] = rmax_u * (1.0f / 127.0f);
  }
}

#ifdef TF_SIMD_FRAGS
// Simdgroup-matrix fallback for pre-M5 GPUs (m16/m32 FP16).
template <uint RATE_X2, uint BM, uint NSG, bool IS_DOWN>
inline void tfq5mf_nax_prompt_impl(
    const device uint* words, const device half* scales, const device half* su_sv,
    const device TfTfq5ExpertMeta* metas, constant half* lut2048,
    const device half* x_rot, const device TfTfq5PromptTile* tiles, device half* Y,
    constant TfTfq5FastParams& p, threadgroup TfTfq5MoeSm64& sm,
    uint sg, uint lane, uint tid, uint3 tg) {
  (void)su_sv;
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint bw = 64u * tw;
  constexpr uint k_even = RATE_X2 >> 1;
  const uint br = tg.x, proj = IS_DOWN ? 0u : tg.z;
  const TfTfq5PromptTile tile = tiles[p.tile_base + tg.y];
  const uint m0 = tile.start, m_cnt = tile.count;
  const TfTfq5ExpertMeta em = metas[tile.eid];
  const uint N = IS_DOWN ? p.dims : p.inter, C = IS_DOWN ? p.inter : p.dims, nbc = C >> 7;
  const ulong n_slots = ulong(p.rows) * ulong(p.top_k);
  const ulong w_off = IS_DOWN ? em.down_word_off : (proj ? em.up_word_off : em.gate_word_off);
  const uint sc_off = IS_DOWN ? em.down_sc_off : (proj ? em.up_sc_off : em.gate_sc_off);
  const device uint* row_w = words + w_off + ulong(br) * nbc * bw;
  const device half* row_sc = scales + sc_off + ulong(br) * nbc;
  const device half* x_src = x_rot + ((!IS_DOWN && proj) ? (n_slots * ulong(p.dims)) : 0ul);
  device half* y_dst = Y + ((!IS_DOWN && proj) ? (n_slots * ulong(p.inter)) : 0ul);
  const short2 home = tfp::frag_home(ushort(lane));
  constexpr int PLD = 136, WLD = 24;
  const uint b0 = 16u + 4u * lane * RATE_X2 + k_even;
  const uint widx = b0 >> 5, off = b0 & 31u;
  const bool fast_w = (widx > 0u && widx + 2u <= tw);
  threadgroup half* w16 = sm.mm.ws + sg * 16 * WLD;
  tfp::frag<float> total[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  for (uint bc = 0u; bc < nbc; ++bc) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint i = 0u; i < 4u; ++i) {
      const uint chunk = tid + i * 256u, r = chunk >> 5, c4 = (chunk & 31u) << 2;
      half4 v = (r < m_cnt) ? *reinterpret_cast<const device half4*>(x_src + ulong(m0 + r) * C + bc * 128u + c4) : half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(sm.mm.xs + r * PLD + c4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint* blk_w = row_w + ulong(bc) * bw;
    tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    uint3 next_w = tfq5mf_load_words<RATE_X2>(blk_w + sg * tw, widx, fast_w);
    TF_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5mf_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, widx, fast_w);
      half w[8];
      tfq5mf_unpack_lut<RATE_X2>(cur_w, off, lut2048, w);
      TF_UNROLL
      for (uint n = 0; n < 8u; ++n) {
        const uint in = 2u * (lane & 3u) + (n & 1u) + 8u * ((n >> 1) & 1u);
        const uint out = (lane >> 2) + 8u * (n >> 2);
        w16[out * WLD + in] = w[n];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<half> wt, x0, x1;
      tfp::frag_get(wt, w16, WLD, 0, 0, home);
      tfp::frag_get_t(x0, sm.mm.xs, PLD, 0, int(16u * tc8), home);
      tfp::frag_get_t(x1, sm.mm.xs, PLD, 16, int(16u * tc8), home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sc = float(row_sc[bc]);
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      total[0][e] = fma(part[0][e], sc, total[0][e]);
      total[1][e] = fma(part[1][e], sc, total[1][e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  TF_UNROLL
  for (uint b = 0u; b < 2u; ++b) {
    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const uint oo = sg * 16u + uint(home.y) + uint(e >> 2) * 8u;
      const uint rr = 16u * b + uint(home.x) + uint(TF_COL(e));
      sm.zs[rr * 128u + oo] = total[b][e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < m_cnt; r += 8u) {
    const float4 vy = *reinterpret_cast<const threadgroup float4*>(sm.zs + r * 128u + lane * 4u);
    *reinterpret_cast<device half4*>(y_dst + ulong(m0 + r) * N + br * 128u + lane * 4u) = half4(vy);
  }
}
#endif
