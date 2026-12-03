//! M5+ NAX 0-ULP global prompt attention (4-SG 13.7KB-TG cooperative matmul2d, exact 64-key/1024-fold).

// 1024-key sub-chunk fold helper shared by global far and near loops (0-ULP exact).
template <typename AccT>
inline void ink_pnax_global_fold(
    thread float (&top)[2], thread float (&mass)[2], thread float (&om)[2], thread float (&ol)[2],
    thread bool (&has_out)[2], const thread uint (&loc_r)[2], const thread uint (&acc_rs)[4],
    const thread uint (&cols)[2], uint m0, uint total, uint group, uint kvh, uint c,
    const thread InkPromptSegNax& s, constant InkPromptArgsNax& a, uint hx, uint f0,
    threadgroup uchar* tg_has, threadgroup float* tg_fa, threadgroup float* tg_fb,
    device float* part_o, thread AccT& acc) {
  if (hx == 0u && f0 == 0u) {
    PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
      const uint r = loc_r[h];
      const bool curr = (top[h] != -INFINITY);
      tg_has[r] = has_out[h] ? (curr ? 3u : 1u) : (curr ? 2u : 0u);
      if (curr) {
        if (!has_out[h]) {
          om[h] = top[h]; ol[h] = mass[h]; has_out[h] = true;
          tg_fa[r] = 0.0f; tg_fb[r] = 1.0f;
        } else {
          float fa, fb;
          ink_pnax_fold(om[h], ol[h], top[h], mass[h], fa, fb);
          tg_fa[r] = fa; tg_fb[r] = fb;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  PNAX_UNROLL for (uint ri = 0u; ri < 4u; ++ri) {
    const uint r = acc_rs[ri];
    const uint pair = m0 + r;
    const uchar st = tg_has[r];
    if (pair < total && (st & 2u)) {
      const size_t prow = ink_pnax_rh(s, a.heads, group, kvh, pair);
      device float* po = part_o + (prow * a.chunks + c) * PNAX_D;
      const uint bi_base = (ri & 2u), h_off = (ri & 1u) * 4u;
      PNAX_UNROLL for (uint ci = 0u; ci < 2u; ++ci) {
        const uint idx = 8u * (bi_base + ci) + h_off;
        const float4 av = float4(acc[idx], acc[idx + 1u], acc[idx + 2u], acc[idx + 3u]);
        if (st == 2u) *(device float4*)(po + cols[ci]) = av;
        else *(device float4*)(po + cols[ci]) = (*(device float4*)(po + cols[ci])) * tg_fa[r] + av * tg_fb[r];
      }
    }
  }
  PNAX_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
  top[0] = -INFINITY; top[1] = -INFINITY;
  mass[0] = 0.0f; mass[1] = 0.0f;
}

// 4-SG 13.7KB-TG global prompt attention: FINISH=true fuses sink+gate, FINISH=false emits part_o/part_ml (0-ULP).
template <bool FINISH, bool OTF>
inline void ink_pnax_global_impl(
    const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
    const device bfloat* tab, const device bfloat* rel_prep, const device bfloat* rel_proj,
    const device InkPromptSegNax* segs, device float* part_o, device float2* part_ml,
    const device bfloat* sink, const device bfloat* gate, device bfloat* att_out,
    threadgroup bfloat* q_tg, threadgroup bfloat* p_tg, threadgroup bfloat* sr_tg,
    threadgroup float* tg_max, threadgroup float* tg_sum,
    threadgroup float* tg_keep, threadgroup float* tg_fa, threadgroup float* tg_fb,
    threadgroup float* tg_top, threadgroup float* tg_mass, threadgroup uchar* tg_has,
    constant InkPromptArgsNax& a, uint3 tg, uint sg, uint lane) {
  const InkPromptSegNax s = segs[0];
  const uint group = a.heads / a.kv_heads, total = uint(s.n) * group;
  const uint m0 = tg.x * PNAX_PAIRS;
  if (m0 >= total) return;
  const uint kvh = tg.y, c = a.c0 + tg.z;
  const uint tg_lo_pos = uint(s.p0) + m0 / group;
  const uint tg_hi_pos = uint(s.p0) + min(m0 + PNAX_PAIRS - 1u, total - 1u) / group;
  const uint b_lo = c * a.chunk;
  if (b_lo > tg_hi_pos) return;
  const uint k_hi = min(b_lo + a.chunk - 1u, tg_hi_pos);
  const bool tg_all_live = (m0 + PNAX_PAIRS <= total);

  const bfloat4 zb = bfloat4(bfloat(0.0f));
  PNAX_UNROLL for (uint r = sg; r < PNAX_PAIRS; r += 4u) {
    const uint pair = m0 + r;
    const bfloat4 v = (pair < total)
        ? *(const device bfloat4*)(q + ink_pnax_rh(s, a.heads, group, kvh, pair) * PNAX_D + lane * 4u)
        : zb;
    *(threadgroup bfloat4*)(q_tg + r * PNAX_D + lane * 4u) = v;
  }
  if (OTF) {
    const uint t = sg * 32u + lane;
    const uint sr_r = t >> 2, sr_c = (t & 3u) * 4u;
    const uint sr_pair = m0 + sr_r;
    *(threadgroup bfloat4*)(sr_tg + sr_r * PNAX_REL + sr_c) = (sr_pair < total)
        ? *(const device bfloat4*)(rel_prep + ink_pnax_rh(s, a.heads, group, kvh, sr_pair) * PNAX_REL + sr_c)
        : zb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto d_qk = matmul2d_descriptor(32, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d_pv = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d_qk, execution_simdgroups<4>> op_qk;
  matmul2d<d_pv, execution_simdgroups<4>> op_pv;
  tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline> tq(q_tg, extents<int32_t, 128, 32>());
  tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline> tp(p_tg, extents<int32_t, 64, 32>());

  const size_t head_off = size_t(s.off) + size_t(kvh) * a.ring * PNAX_D;
  const device bfloat* k_head = kc + head_off;
  const device bfloat* v_head = vc + head_off;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_d(
      const_cast<device bfloat*>(v_head), dextents<int32_t, 2>(128, 64));
  auto acc = op_pv.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(tp)>, metal::remove_addrspace_t<decltype(tv_d)>, float>();
  PNAX_UNROLL for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const short2 home = ink_pnax_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint sc_rb = (sg >> 1) * 16u;
  const uint f0 = sg & 1u, f1 = f0 + 2u;
  const uint loc_r[2] = { sc_rb + hy, sc_rb + hy + 8u };
  const uint acc_c0 = sg * 16u + hx, acc_c1 = acc_c0 + 64u;
  const uint cols[2] = { acc_c0, acc_c1 };
  const uint acc_rs[4] = { hy, hy + 8u, hy + 16u, hy + 24u };

  bool row_live[2];
  uint pos_h[2];
  const device bfloat* tab_h[2];
  PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
    const uint pair = m0 + loc_r[h];
    row_live[h] = (pair < total);
    const uint cp = min(pair, total - 1u);
    pos_h[h] = uint(s.p0) + cp / group;
    tab_h[h] = OTF ? nullptr : (tab + ink_pnax_rh(s, a.heads, group, kvh, cp) * PNAX_EXTENT);
  }

  float top[2] = { -INFINITY, -INFINITY }, mass[2] = { 0.0f, 0.0f };
  float om[2] = { -INFINITY, -INFINITY }, ol[2] = { 0.0f, 0.0f };
  bool has_out[2] = { false, false };

  const uint tile_end_all = k_hi + 1u;
  const uint far_limit = (tg_all_live && tg_lo_pos >= PNAX_EXTENT + PNAX_KEYS - 1u)
                             ? min(tg_lo_pos + 1u - PNAX_EXTENT, tile_end_all)
                             : 0u;

  uint kt = b_lo;
  for (; kt + PNAX_KEYS <= far_limit && (kt % a.ring) + PNAX_KEYS <= a.ring; kt += PNAX_KEYS) {
    const uint phys0 = kt % a.ring;
    tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tk_full(
        const_cast<device bfloat*>(k_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
    auto score = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(tq)>, metal::remove_addrspace_t<decltype(tk_full)>, float>();
    op_qk.run(tq, tk_full, score);
    PNAX_UNROLL for (ushort i = 0; i < 16; ++i) score[i] = (score[i] * a.scale) * PNAX_LOG2E;
    ink_pnax_softmax_rescale(score, top, mass, loc_r, f0, f1, hx, hy, p_tg, tg_max, tg_sum, tg_keep, acc);
    tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tv_full(
        const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
    op_pv.run(tp, tv_full, acc);
    const uint next_kt = kt + PNAX_KEYS;
    if (next_kt <= k_hi && ((next_kt - b_lo) & 1023u) == 0u) {
      ink_pnax_global_fold(top, mass, om, ol, has_out, loc_r, acc_rs, cols, m0, total, group, kvh, c,
                           s, a, hx, f0, tg_has, tg_fa, tg_fb, part_o, acc);
    }
  }

  for (; kt <= k_hi; kt += PNAX_KEYS) {
    const uint phys0 = kt % a.ring;
    const uint avail = min(PNAX_KEYS, tile_end_all - kt);
    const bool contig_full = (avail == PNAX_KEYS) && (phys0 + PNAX_KEYS <= a.ring);
    const bool contig_part = (avail < PNAX_KEYS) && (phys0 + avail <= a.ring);
    tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tk_full(
        const_cast<device bfloat*>(k_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
    auto score = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(tq)>, metal::remove_addrspace_t<decltype(tk_full)>, float>();
    if (contig_full) {
      op_qk.run(tq, tk_full, score);
    } else if (contig_part) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tk_p(
          const_cast<device bfloat*>(k_head + size_t(phys0) * PNAX_D), dextents<int32_t, 2>(128, int(avail)));
      op_qk.run(tq, tk_p, score);
    } else {
      ink_pnax_qk_wrap(q_tg, k_head, loc_r, f0, f1, kt, tile_end_all, a.ring, hx, hy, score);
    }
    PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
      const bool r_ok = row_live[h];
      const uint pos = pos_h[h];
      const device bfloat* tab_row = tab_h[h];
      const uint b0 = 4u * h, b1 = 8u + 4u * h;
      if (r_ok && kt + (PNAX_KEYS - 1u) <= pos) {
        if (pos >= kt + (PNAX_KEYS - 1u) + PNAX_EXTENT) {
          score[b0 + 0u] = (score[b0 + 0u] * a.scale) * PNAX_LOG2E;
          score[b0 + 1u] = (score[b0 + 1u] * a.scale) * PNAX_LOG2E;
          score[b0 + 2u] = (score[b0 + 2u] * a.scale) * PNAX_LOG2E;
          score[b0 + 3u] = (score[b0 + 3u] * a.scale) * PNAX_LOG2E;
          score[b1 + 0u] = (score[b1 + 0u] * a.scale) * PNAX_LOG2E;
          score[b1 + 1u] = (score[b1 + 1u] * a.scale) * PNAX_LOG2E;
          score[b1 + 2u] = (score[b1 + 2u] * a.scale) * PNAX_LOG2E;
          score[b1 + 3u] = (score[b1 + 3u] * a.scale) * PNAX_LOG2E;
        } else if (pos < kt + PNAX_EXTENT) {
          bfloat4 tv0, tv1;
          if (OTF) {
            ink_pnax_eval_rel4_pair(sr_tg + loc_r[h] * PNAX_REL, rel_proj, pos - (kt + 16u * f0 + hx), pos - (kt + 16u * f1 + hx), tv0, tv1);
          } else {
            tv0 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f0 + hx));
            tv1 = ink_pnax_load_tab4(tab_row, pos - (kt + 16u * f1 + hx));
          }
          score[b0 + 0u] = (score[b0 + 0u] * a.scale + float(tv0[0])) * PNAX_LOG2E;
          score[b0 + 1u] = (score[b0 + 1u] * a.scale + float(tv0[1])) * PNAX_LOG2E;
          score[b0 + 2u] = (score[b0 + 2u] * a.scale + float(tv0[2])) * PNAX_LOG2E;
          score[b0 + 3u] = (score[b0 + 3u] * a.scale + float(tv0[3])) * PNAX_LOG2E;
          score[b1 + 0u] = (score[b1 + 0u] * a.scale + float(tv1[0])) * PNAX_LOG2E;
          score[b1 + 1u] = (score[b1 + 1u] * a.scale + float(tv1[1])) * PNAX_LOG2E;
          score[b1 + 2u] = (score[b1 + 2u] * a.scale + float(tv1[2])) * PNAX_LOG2E;
          score[b1 + 3u] = (score[b1 + 3u] * a.scale + float(tv1[3])) * PNAX_LOG2E;
        } else {
          const uint fs[2] = { f0, f1 };
          PNAX_UNROLL for (uint bi = 0u; bi < 2u; ++bi) {
            PNAX_UNROLL for (uint c4 = 0u; c4 < 4u; ++c4) {
              const uint dist = pos - (kt + 16u * fs[bi] + hx + c4);
              const float bias = dist < PNAX_EXTENT
                  ? (OTF ? ink_pnax_eval_rel1(sr_tg + loc_r[h] * PNAX_REL, rel_proj, dist) : float(tab_row[dist]))
                  : 0.0f;
              const uint si = 8u * bi + 4u * h + c4;
              score[si] = (score[si] * a.scale + bias) * PNAX_LOG2E;
            }
          }
        }
      } else {
        const uint fs[2] = { f0, f1 };
        PNAX_UNROLL for (uint bi = 0u; bi < 2u; ++bi) {
          PNAX_UNROLL for (uint c4 = 0u; c4 < 4u; ++c4) {
            const uint kp = kt + 16u * fs[bi] + hx + c4;
            const bool live = r_ok && kp <= pos;
            const uint dist = live ? pos - kp : 0u;
            const float bias = live && dist < PNAX_EXTENT
                ? (OTF ? ink_pnax_eval_rel1(sr_tg + loc_r[h] * PNAX_REL, rel_proj, dist) : float(tab_row[dist]))
                : 0.0f;
            const uint si = 8u * bi + 4u * h + c4;
            score[si] = live ? (score[si] * a.scale + bias) * PNAX_LOG2E : -INFINITY;
          }
        }
      }
    }
    ink_pnax_softmax_rescale(score, top, mass, loc_r, f0, f1, hx, hy, p_tg, tg_max, tg_sum, tg_keep, acc);
    if (contig_full) {
      tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline> tv_full(
          const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), extents<int32_t, 128, 64>());
      op_pv.run(tp, tv_full, acc);
    } else if (contig_part) {
      tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tv_p(
          const_cast<device bfloat*>(v_head + size_t(phys0) * PNAX_D), dextents<int32_t, 2>(128, int(avail)));
      op_pv.run(tp, tv_p, acc);
    } else {
      ink_pnax_pv_wrap(p_tg, v_head, acc_c0, acc_c1, kt, tile_end_all, a.ring, hx, hy, acc);
    }
    const uint next_kt = kt + PNAX_KEYS;
    if (next_kt <= k_hi && ((next_kt - b_lo) & 1023u) == 0u) {
      ink_pnax_global_fold(top, mass, om, ol, has_out, loc_r, acc_rs, cols, m0, total, group, kvh, c,
                           s, a, hx, f0, tg_has, tg_fa, tg_fb, part_o, acc);
    }
  }

  if (hx == 0u && f0 == 0u) {
    PNAX_UNROLL for (uint h = 0u; h < 2u; ++h) {
      const uint r = loc_r[h];
      const bool prev = has_out[h], curr = (top[h] != -INFINITY);
      float fm, fl, fa = 0.0f, fb = 1.0f;
      if (prev && curr) { fm = om[h]; fl = ol[h]; ink_pnax_fold(fm, fl, top[h], mass[h], fa, fb); }
      else if (prev) { fm = om[h]; fl = ol[h]; fa = 1.0f; fb = 0.0f; }
      else { fm = top[h]; fl = mass[h]; }
      tg_has[r] = (prev ? 1u : 0u) | (curr ? 2u : 0u);
      tg_top[r] = fm; tg_mass[r] = fl; tg_fa[r] = fa; tg_fb[r] = fb;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  PNAX_UNROLL for (uint ri = 0u; ri < 4u; ++ri) {
    const uint r = acc_rs[ri];
    const uint pair = m0 + r;
    if (pair >= total) continue;
    const uint pos = uint(s.p0) + pair / group;
    if (b_lo > pos) continue;
    const size_t prow = ink_pnax_rh(s, a.heads, group, kvh, pair);
    device float* po = part_o + (prow * a.chunks + c) * PNAX_D;
    const uint bi_base = (ri & 2u), h_off = (ri & 1u) * 4u;
    const uchar st = tg_has[r];
    const bool prev = (st & 1u) != 0u, curr = (st & 2u) != 0u;
    if (FINISH) {
      const float fm = tg_top[r], fl = tg_mass[r], fa = tg_fa[r], fb = tg_fb[r];
      const float sk = float(sink[prow]) * PNAX_LOG2E;
      const float mf = max(fm, sk), a0 = precise::exp2(fm - mf);
      const float den = fl * a0 + precise::exp2(sk - mf);
      PNAX_UNROLL for (uint ci = 0u; ci < 2u; ++ci) {
        const uint col = cols[ci];
        const uint idx = 8u * (bi_base + ci) + h_off;
        const float4 av = float4(acc[idx], acc[idx + 1u], acc[idx + 2u], acc[idx + 3u]);
        float4 fv;
        if (prev && curr) fv = (*(device float4*)(po + col)) * fa + av * fb;
        else if (prev) fv = *(device float4*)(po + col);
        else fv = av;
        const size_t at = prow * PNAX_D + col;
        const float4 gv = float4(*(const device bfloat4*)(gate + at));
        *(device bfloat4*)(att_out + at) = bfloat4(
            bfloat((fv.x * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.x)))),
            bfloat((fv.y * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.y)))),
            bfloat((fv.z * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.z)))),
            bfloat((fv.w * a0 / den) * (1.0f / (1.0f + precise::exp(-gv.w)))));
      }
    } else {
      if (prev && curr) {
        PNAX_UNROLL for (uint ci = 0u; ci < 2u; ++ci) {
          const uint col = cols[ci];
          const uint idx = 8u * (bi_base + ci) + h_off;
          *(device float4*)(po + col) =
              (*(device float4*)(po + col)) * tg_fa[r] +
              float4(acc[idx], acc[idx + 1u], acc[idx + 2u], acc[idx + 3u]) * tg_fb[r];
        }
      } else if (!prev) {
        PNAX_UNROLL for (uint ci = 0u; ci < 2u; ++ci) {
          const uint col = cols[ci];
          const uint idx = 8u * (bi_base + ci) + h_off;
          *(device float4*)(po + col) = float4(acc[idx], acc[idx + 1u], acc[idx + 2u], acc[idx + 3u]);
        }
      }
      if (sg == 0u && hx == 0u) part_ml[prow * a.chunks + c] = float2(tg_top[r], tg_mass[r]);
    }
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_global_direct_nax(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkPromptSegNax* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], device bfloat* att_out [[buffer(7)]],
    device float* part_o [[buffer(8)]], constant InkPromptArgsNax& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_fa[PNAX_PAIRS], tg_fb[PNAX_PAIRS];
  threadgroup float tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  threadgroup uchar tg_has[PNAX_PAIRS];
  ink_pnax_global_impl<true, false>(
      q, kc, vc, tab, nullptr, nullptr, segs, part_o, nullptr, sink, gate, att_out,
      q_tg, p_tg, nullptr, tg_max, tg_sum, tg_keep, tg_fa, tg_fb, tg_top, tg_mass, tg_has, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_global_direct_nax_otf(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSegNax* segs [[buffer(5)]],
    const device bfloat* sink [[buffer(6)]], const device bfloat* gate [[buffer(7)]],
    device bfloat* att_out [[buffer(8)]], device float* part_o [[buffer(9)]],
    constant InkPromptArgsNax& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup bfloat sr_tg[PNAX_PAIRS * PNAX_REL];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_fa[PNAX_PAIRS], tg_fb[PNAX_PAIRS];
  threadgroup float tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  threadgroup uchar tg_has[PNAX_PAIRS];
  ink_pnax_global_impl<true, true>(
      q, kc, vc, nullptr, rel_prep, rel_proj, segs, part_o, nullptr, sink, gate, att_out,
      q_tg, p_tg, sr_tg, tg_max, tg_sum, tg_keep, tg_fa, tg_fb, tg_top, tg_mass, tg_has, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_global_chunk_nax(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkPromptSegNax* segs [[buffer(4)]],
    device float* part_o [[buffer(5)]], device float2* part_ml [[buffer(6)]],
    constant InkPromptArgsNax& a [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_fa[PNAX_PAIRS], tg_fb[PNAX_PAIRS];
  threadgroup float tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  threadgroup uchar tg_has[PNAX_PAIRS];
  ink_pnax_global_impl<false, false>(
      q, kc, vc, tab, nullptr, nullptr, segs, part_o, part_ml, nullptr, nullptr, nullptr,
      q_tg, p_tg, nullptr, tg_max, tg_sum, tg_keep, tg_fa, tg_fb, tg_top, tg_mass, tg_has, a, tg, sg, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_prompt_global_chunk_nax_otf(
    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* rel_prep [[buffer(3)]],
    const device bfloat* rel_proj [[buffer(4)]], const device InkPromptSegNax* segs [[buffer(5)]],
    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    constant InkPromptArgsNax& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat q_tg[PNAX_PAIRS * PNAX_D];
  alignas(16) threadgroup bfloat p_tg[PNAX_PAIRS * PNAX_KEYS];
  alignas(16) threadgroup bfloat sr_tg[PNAX_PAIRS * PNAX_REL];
  alignas(16) threadgroup float tg_max[PNAX_PAIRS * 2u];
  alignas(16) threadgroup float tg_sum[PNAX_PAIRS * 4u];
  threadgroup float tg_keep[PNAX_PAIRS], tg_fa[PNAX_PAIRS], tg_fb[PNAX_PAIRS];
  threadgroup float tg_top[PNAX_PAIRS], tg_mass[PNAX_PAIRS];
  threadgroup uchar tg_has[PNAX_PAIRS];
  ink_pnax_global_impl<false, true>(
      q, kc, vc, nullptr, rel_prep, rel_proj, segs, part_o, part_ml, nullptr, nullptr, nullptr,
      q_tg, p_tg, sr_tg, tg_max, tg_sum, tg_keep, tg_fa, tg_fb, tg_top, tg_mass, tg_has, a, tg, sg, lane);
}
