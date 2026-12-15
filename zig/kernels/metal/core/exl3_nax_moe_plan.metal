// Chunked 4K prompt NAX MoE planning, fused rot_in/SwiGLU/p32_rot, and combine (appended to exl3_nax_moe.metal).
struct TfExl3NaxMoeSliceArgs {
  uint slice_idx;
  uint b_step;
  uint cap_slots;
  uint topk;
  uint num_experts;
  uint n_gu_tiles;
  uint n_dn_tiles;
  uint hidden;
  uint expert_width;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct TfExl3NaxMoeCombineArgs {
  uint rows;
  uint hidden;
  uint topk;
  uint num_experts;
  uint has_shared;
  uint pad0;
};

struct TfExl3NaxMoeRotInArgs {
  uint cap_slots;
  uint hidden;
  uint num_experts;
  uint pad0;
};

struct TfExl3NaxMoeSwigluArgs {
  uint cap_slots;
  uint expert_width;
  uint num_experts;
  float limit;
};

struct TfExl3NaxMoeP32RotArgs {
  uint slots;
  uint k;
  uint n;
  uint num_experts;
  uint scatter_out;
  uint pad0;
};

inline float tf_moe_bf(ushort x) { return as_type<float>(uint(x) << 16u); }

inline ushort tf_moe_round_bf16(float x) {
  uint u = as_type<uint>(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) return ushort((u >> 16u) | 0x40u);
  return ushort((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

inline float tf_moe_scale(const device ushort* p, uint i, uint signs) {
  if (signs != 0u) return ((p[i >> 4u] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline void tf_moe_hadamard128(thread float (&v)[4], uint lane) {
  #pragma clang loop unroll(full)
  for (uint d = 1u; d < 32u; d *= 2u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

inline float tf_moe_actq_val(float vq) {
  const float amax = simd_max(isfinite(vq) ? fabs(vq) : 0.0f);
  const float bad = simd_max(isfinite(vq) ? 0.0f : 1.0f);
  const uint eb = as_type<uint>(max(amax, 1e-4f) * (1.0f / 448.0f));
  const int e = int((eb >> 23u) & 0xFFu) - 127 + ((eb & 0x7FFFFFu) != 0u ? 1 : 0);
  const float p2neg = as_type<float>(uint(-e + 127) << 23u);
  const float p2pos = as_type<float>(uint(e + 127) << 23u);
  const float aa = min(fabs(vq) * p2neg, 448.0f);
  uint b = as_type<uint>(aa);
  b += 0x7FFFFu + ((b >> 20u) & 1u);
  uint c = aa < 0.015625f ? uint(rint(aa * 512.0f)) : (((b >> 23u) - 120u) << 3u) | ((b >> 20u) & 7u);
  if (signbit(vq)) c |= 0x80u;
  const float q = float(as_type<half>(ushort(((c & 0x7Fu) << 7u) | ((c & 0x80u) << 8u)))) * 256.0f * p2pos;
  return tf_moe_bf(tf_moe_round_bf16(bad != 0.0f ? NAN : q));
}

// Buckets all prompt slots [0..slots) by expert id (bmax=32) and records total bucket count.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_moe_bucket_all(
    const device uint* picks [[buffer(0)]],
    device TfExl3NaxMoeBucket* buckets [[buffer(1)]],
    device uint* bucket_pairs [[buffer(2)]],
    device uint* total_buckets [[buffer(3)]],
    constant TfExl3NaxMoeBucketArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint sg_cnt[8];
  threadgroup uint sg_bkt[8];
  const uint ne = min(a.num_experts, 512u);
  for (uint e = tid; e < ne; e += 256u) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint e0 = tid, e1 = tid + 256u;
  const uint c0 = e0 < ne ? atomic_load_explicit(&counts[e0], memory_order_relaxed) : 0u;
  const uint c1 = e1 < ne ? atomic_load_explicit(&counts[e1], memory_order_relaxed) : 0u;
  const uint c_sum = c0 + c1;
  const uint nb0 = (c0 + a.bmax - 1u) >> a.bsh;
  const uint nb1 = (c1 + a.bmax - 1u) >> a.bsh;
  const uint nb_sum = nb0 + nb1;
  const uint pc = simd_prefix_exclusive_sum(c_sum);
  const uint pb = simd_prefix_exclusive_sum(nb_sum);
  if (lane == 31u) { sg_cnt[sg] = pc + c_sum; sg_bkt[sg] = pb + nb_sum; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint tc = sg_cnt[lane], tb = sg_bkt[lane];
    sg_cnt[lane] = simd_prefix_exclusive_sum(tc);
    const uint pb_sg = simd_prefix_exclusive_sum(tb);
    sg_bkt[lane] = pb_sg;
    if (lane == 7u) total_buckets[0] = pb_sg + tb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint off0 = sg_cnt[sg] + pc;
  const uint bo0 = sg_bkt[sg] + pb;
  if (e0 < ne) {
    atomic_store_explicit(&cursors[e0], off0, memory_order_relaxed);
    uint rem = c0, cur = off0, bi = bo0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e0, cur, take, 0u }; cur += take; rem -= take; }
  }
  if (e1 < ne) {
    const uint off1 = off0 + c0;
    atomic_store_explicit(&cursors[e1], off1, memory_order_relaxed);
    uint rem = c1, cur = off1, bi = bo0 + nb0;
    while (rem > 0u) { const uint take = min(rem, a.bmax); buckets[bi++] = { e1, cur, take, 0u }; cur += take; rem -= take; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint p = tid; p < a.slots; p += 256u) {
    const uint e = picks[p];
    if (e < ne) {
      const uint slot = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      bucket_pairs[slot] = p;
    }
  }
}

// Prepares one slice of <=256 buckets into contiguous local slots + 4 indirect dispatch args.
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_moe_slice_prep(
    const device TfExl3NaxMoeBucket* all_buckets [[buffer(0)]],
    const device uint* all_pairs [[buffer(1)]],
    const device uint* total_buckets [[buffer(2)]],
    const device float* all_wts [[buffer(3)]],
    device TfExl3NaxMoeBucket* slice_buckets [[buffer(4)]],
    device uint* local_pairs [[buffer(5)]],
    device uint* slice_picks [[buffer(6)]],
    device float* slice_wts [[buffer(7)]],
    device uint* slice_rows [[buffer(8)]],
    device uint* ind [[buffer(9)]],
    constant TfExl3NaxMoeSliceArgs& a [[buffer(10)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tg_off[256];
  threadgroup uint tg_cnt[256];
  threadgroup uint tg_exp[256];
  threadgroup uint tg_src[256];
  threadgroup uint warp_tot[8];
  threadgroup uint warp_base[8];
  threadgroup uint tot_slots;
  const uint total_b = total_buckets[0];
  const uint b_start = a.slice_idx * a.b_step;
  const uint b_cnt = (b_start < total_b) ? min(a.b_step, total_b - b_start) : 0u;
  uint cnt = 0u;
  if (tid < b_cnt) {
    const TfExl3NaxMoeBucket b = all_buckets[b_start + tid];
    cnt = b.count;
    tg_cnt[tid] = cnt;
    tg_exp[tid] = b.expert;
    tg_src[tid] = b.offset;
  } else {
    tg_cnt[tid] = 0u;
  }
  const uint px = simd_prefix_exclusive_sum(cnt);
  if (lane == 31u) warp_tot[sg] = px + cnt;
  tg_off[tid] = px;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    const uint wt = warp_tot[lane];
    const uint wb = simd_prefix_exclusive_sum(wt);
    warp_base[lane] = wb;
    if (lane == 7u) tot_slots = wb + wt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint slice_slots = tot_slots;
  if (tid < b_cnt) {
    const uint loff = warp_base[sg] + tg_off[tid];
    tg_off[tid] = loff;
    slice_buckets[tid] = { tg_exp[tid], loff, tg_cnt[tid], 0u };
  }
  if (tid == 0u) {
    const uint active = (b_cnt > 0u && slice_slots > 0u) ? 1u : 0u;
    const uint h_w = (a.hidden / 128u + 3u) / 4u;
    const uint w_w = (a.expert_width / 128u + 3u) / 4u;
    ind[0] = active ? h_w : 0u;           ind[1] = active ? slice_slots : 0u; ind[2] = active; ind[3] = 0u;
    ind[4] = active ? a.n_gu_tiles : 0u;  ind[5] = active ? b_cnt : 0u;       ind[6] = active ? 2u : 0u; ind[7] = 0u;
    ind[8] = active ? w_w : 0u;           ind[9] = active ? slice_slots : 0u; ind[10] = active; ind[11] = 0u;
    ind[12] = active ? a.n_dn_tiles : 0u; ind[13] = active ? b_cnt : 0u;      ind[14] = active; ind[15] = 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint bi = sg; bi < b_cnt; bi += 8u) {
    const uint bc = tg_cnt[bi];
    const uint ex = tg_exp[bi];
    const uint bo = tg_off[bi];
    const uint bs = tg_src[bi];
    for (uint j = lane; j < bc; j += 32u) {
      const uint li = bo + j;
      const uint p = all_pairs[bs + j];
      local_pairs[li] = p;
      slice_picks[li] = ex;
      slice_wts[li] = all_wts[p];
      slice_rows[li] = p / a.topk;
    }
  }
}

// Fused gate+up rotate_in: reads each token's hidden row ONCE and writes both x_rot_gate and x_rot_up.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_moe_rot_in_gu(
    const device ushort* x [[buffer(0)]],
    const device TfExl3NaxMoeExpert* gate_desc [[buffer(1)]],
    const device uint* slice_rows [[buffer(2)]],
    const device uint* slice_picks [[buffer(3)]],
    device half* x_rot_gate [[buffer(4)]],
    device half* x_rot_up [[buffer(5)]],
    constant TfExl3NaxMoeRotInArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint li = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (li >= a.cap_slots || base >= a.hidden) return;
  const uint row = slice_rows[li];
  const uint ex = slice_picks[li];
  if (ex >= a.num_experts) return;
  const device TfExl3NaxMoeExpert* gd = gate_desc + ex;
  const device TfExl3NaxMoeExpert* ud = gate_desc + ex + a.num_experts;
  const ulong src_base = ulong(row) * a.hidden + base + lane;
  const ulong dst_base = ulong(li) * a.hidden + base + lane;
  float xv[4], vg[4], vu[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    xv[j] = tf_moe_bf(x[src_base + 32u * j]);
    vg[j] = xv[j] * tf_moe_scale(gd->su, col, gd->su_signs);
    vu[j] = xv[j] * tf_moe_scale(ud->su, col, ud->su_signs);
  }
  tf_moe_hadamard128(vg, lane);
  tf_moe_hadamard128(vu, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    x_rot_gate[dst_base + 32u * j] = half(vg[j] * 0.08838834764831845f);
    x_rot_up[dst_base + 32u * j] = half(vu[j] * 0.08838834764831845f);
  }
}

// Clamped weighted SwiGLU + 32-value act_quant + down rotate_in from already-rotated BF16 gate/up outputs.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_moe_swiglu_prerot_bf(
    const device bfloat* gate_out [[buffer(0)]],
    const device bfloat* up_out [[buffer(1)]],
    const device float* slice_wts [[buffer(2)]],
    const device uint* slice_picks [[buffer(3)]],
    const device TfExl3NaxMoeExpert* down_desc [[buffer(4)]],
    device half* x_rot_down [[buffer(5)]],
    constant TfExl3NaxMoeSwigluArgs& a [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  #pragma clang fp contract(off)
  const uint li = tg.y;
  const uint base = (tg.x * 4u + sg) * 128u;
  if (li >= a.cap_slots || base >= a.expert_width) return;
  const uint ex = slice_picks[li];
  if (ex >= a.num_experts) return;
  const device TfExl3NaxMoeExpert* dd = down_desc + ex;
  const float wt = slice_wts[li];
  const float lim = (a.limit > 0.0f) ? a.limit : 10.0f;
  const ulong row_base = ulong(li) * a.expert_width + base + lane;
  float v[4];
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = base + lane + 32u * j;
    const float gf = float(gate_out[row_base + 32u * j]);
    const float uf = float(up_out[row_base + 32u * j]);
    const float g = gf != gf ? gf : clamp(gf, -INFINITY, lim);
    const float u = uf != uf ? uf : clamp(uf, -lim, lim);
    const float s = wt * ((g / (1.0f + precise::exp(-g))) * u);
    const float act_val = tf_moe_actq_val(float(bfloat(s)));
    v[j] = act_val * tf_moe_scale(dd->su, col, dd->su_signs);
  }
  tf_moe_hadamard128(v, lane);
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    x_rot_down[row_base + 32u * j] = half(v[j] * 0.08838834764831845f);
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Contiguous-bucket BN=128 SK=1 register-direct NAX MoE with cooperative 2-ahead TG-SRAM X + Hadamard128 epilogue.
template <uint HALVES, bool IS_MCG>
inline void tf_exl3_nax_moe_p32_rot_impl(
    const device half* X, const device TfExl3NaxMoeExpert* desc,
    const device TfExl3NaxMoeBucket* buckets, const device uint* local_pairs,
    device bfloat* y_out, constant TfExl3NaxMoeP32RotArgs& a,
    uint3 tg, ushort sg, ushort lane, threadgroup float* rot, threadgroup uint* smem, threadgroup half* xsm) {
  constexpr uint W32 = 4u * HALVES, TW = 8u * HALVES, U4S = 2u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1;
  constexpr uint LD_X = 40u;
  const TfExl3NaxMoeBucket bkt = buckets[tg.y];
  const uint count = bkt.count, b_off = bkt.offset;
  const uint desc_idx = tg.z == 0u ? bkt.expert : (bkt.expert + a.num_experts);
  const device TfExl3NaxMoeExpert* d = desc + desc_idx;
  const device half* x_plane = tg.z == 0u ? X : (X + ulong(a.slots) * a.k);
  device bfloat* y_plane = (a.scatter_out != 0u || tg.z == 0u) ? y_out : (y_out + ulong(a.slots) * a.n);

  const uint n0 = 128u * tg.x, K = a.k, steps = K >> 4;
  const short2 home = tf_moe_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING;
  const uint s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
  const uint s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
  const uint s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);

  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
  const device uchar* r0 = d->trellis + ulong(8u * tg.x + 2u * uint(sg)) * ns;
  const bool has_hi = count > 16u;
  const bool l0 = hy < count, l1 = (hy + 8u) < count, l2 = (hy + 16u) < count, l3 = (hy + 24u) < count;
  threadgroup uint* st = smem + uint(sg) * (4u * W32);

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
  #pragma clang loop unroll(full)
  for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }

  const bool fast_coop = (HALVES <= 6u) && (ns == 16ul * HALVES) && ((ks & 15ul) == 0ul) &&
                         ((ulong(r0) & 15ul) == 0ul) && ((steps & 1u) == 0u) && ((K & 31u) == 0u);
  if (fast_coop) {
    const uint tid = uint(sg) * 32u + uint(lane);
    const uint x_row = tid >> 2u;
    const uint x_col = (tid & 3u) * 8u;
    const bool x_live = x_row < count;
    const device half* x_src = x_plane + ulong(b_off + (x_live ? x_row : 0u)) * K + x_col;
    threadgroup uint4* x_dst = (threadgroup uint4*)(xsm + x_row * LD_X + x_col);
    const threadgroup half* xp0 = xsm + hy * LD_X + hx;

    const bool lane_hi = lane >= 16u;
    const uint ll = lane & 15u;
    const bool is_vec = ll < U4S;
    const uint st_vec = (lane_hi ? TW : 0u) + 4u * ll;

    const device uchar* rp = lane_hi ? (r0 + ks) : r0;
    uint4 vreg = is_vec ? reinterpret_cast<const device uint4*>(rp)[ll] : uint4(0u);
    uint4 xreg = x_live ? *(const device uint4*)(x_src) : uint4(0u);
    r0 += 2ul * ks;
    x_src += 32u;

    for (uint step = 0u; step < steps; step += 2u) {
      if (is_vec) { st[st_vec] = vreg.x; st[st_vec + 1u] = vreg.y; st[st_vec + 2u] = vreg.z; st[st_vec + 3u] = vreg.w; }
      *x_dst = xreg;
      if (step + 2u < steps) {
        const device uchar* nrp = lane_hi ? (r0 + ks) : r0;
        if (is_vec) vreg = reinterpret_cast<const device uint4*>(nrp)[ll];
        if (x_live) xreg = *(const device uint4*)(x_src);
        r0 += 2ul * ks;
        x_src += 32u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      tf_moe_nax_decode_st<HALVES, IS_MCG>(st, W32, s0, s1, s2, s3, rs, right);
      {
        const half4 lx0 = *(const threadgroup half4*)(xp0);
        const half4 lx1 = *(const threadgroup half4*)(xp0 + 8u * LD_X);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc0);
        if (has_hi) {
          const half4 lx2 = *(const threadgroup half4*)(xp0 + 16u * LD_X);
          const half4 lx3 = *(const threadgroup half4*)(xp0 + 24u * LD_X);
          left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
          left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
          op.run(left, right, acc1);
        }
      }
      tf_moe_nax_decode_st<HALVES, IS_MCG>(st + TW, W32, s0, s1, s2, s3, rs, right);
      {
        const half4 lx0 = *(const threadgroup half4*)(xp0 + 16u);
        const half4 lx1 = *(const threadgroup half4*)(xp0 + 8u * LD_X + 16u);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        op.run(left, right, acc0);
        if (has_hi) {
          const half4 lx2 = *(const threadgroup half4*)(xp0 + 16u * LD_X + 16u);
          const half4 lx3 = *(const threadgroup half4*)(xp0 + 24u * LD_X + 16u);
          left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
          left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
          op.run(left, right, acc1);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    const device half* xb = x_plane + ulong(b_off + hy) * K + hx;
    auto run_k = [&](uint k_off) {
      (void)k_off;
      const half4 lx0 = l0 ? *(const device half4*)(xb) : half4(half(0.0));
      const half4 lx1 = l1 ? *(const device half4*)(xb + 8ul * K) : half4(half(0.0));
      left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
      left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
      op.run(left, right, acc0);
      if (has_hi) {
        const half4 lx2 = l2 ? *(const device half4*)(xb + 16ul * K) : half4(half(0.0));
        const half4 lx3 = l3 ? *(const device half4*)(xb + 24ul * K) : half4(half(0.0));
        left[0] = lx2[0]; left[1] = lx2[1]; left[2] = lx2[2]; left[3] = lx2[3];
        left[4] = lx3[0]; left[5] = lx3[1]; left[6] = lx3[2]; left[7] = lx3[3];
        op.run(left, right, acc1);
      }
      xb += 16u;
    };
    tf_moe_nax_kloop<HALVES, IS_MCG>(r0, ks, ns, steps, st, lane, s0, s1, s2, s3, rs, right, run_k);
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sv_r[4], bv[4];
  const uint has_bias = d->has_bias;
  #pragma clang loop unroll(full)
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = n0 + lane + 32u * j;
    sv_r[j] = 0.08838834764831845f * tf_moe_scale(d->sv, col, d->sv_signs);
    bv[j] = has_bias != 0u ? float(d->bias[col]) : 0.0f;
  }
  auto rot8 = [&](bool live, uint row_off, uint n_rows, bool hi, short base_e) {
    if (live) {
      const uint b = hy * 128u + uint(sg) * 32u + hx;
      for (short e = 0; e < 4; ++e) {
        rot[b + uint(e)] = hi ? acc1[base_e + e] : acc0[base_e + e];
        rot[b + 16u + uint(e)] = hi ? acc1[base_e + 8 + e] : acc0[base_e + 8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < n_rows; r += 4u) {
      float v[4];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) v[j] = rot[r * 128u + lane + 32u * j];
      tf_moe_hadamard128(v, lane);
      const uint dst_row = a.scatter_out != 0u ? local_pairs[b_off + row_off + r] : (b_off + row_off + r);
      device bfloat* dst = y_plane + ulong(dst_row) * a.n + n0 + lane;
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) dst[32u * j] = bfloat(v[j] * sv_r[j] + bv[j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  };
  rot8(l0, 0u, min(8u, count), false, 0);
  if (count > 8u) rot8(l1, 8u, min(8u, count - 8u), false, 4);
  if (count > 16u) rot8(l2, 16u, min(8u, count - 16u), true, 0);
  if (count > 24u) rot8(l3, 24u, count - 24u, true, 4);
}

#define TF_EXL3_NAX_MOE_P32_ROT(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_nax_moe_##NAME##_p32_rot( \
      const device half* X [[buffer(0)]], const device TfExl3NaxMoeExpert* d [[buffer(1)]], \
      const device TfExl3NaxMoeBucket* b [[buffer(2)]], const device uint* lp [[buffer(3)]], \
      device bfloat* y [[buffer(4)]], constant TfExl3NaxMoeP32RotArgs& a [[buffer(5)]], \
      uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort ln [[thread_index_in_simdgroup]]) { \
    threadgroup union { float rot[8u * 128u]; struct { uint sm[4u * 16u * (H)]; alignas(16) half xsm[32u * 40u]; } k; } u; \
    tf_exl3_nax_moe_p32_rot_impl<(H),(MCG)>(X, d, b, lp, y, a, tg, sg, ln, u.rot, u.k.sm, u.k.xsm); \
  }

TF_EXL3_NAX_MOE_P32_ROT(mul1_4, 4u, false)
TF_EXL3_NAX_MOE_P32_ROT(mcg_4,  4u, true)
TF_EXL3_NAX_MOE_P32_ROT(mul1_5, 5u, false)
TF_EXL3_NAX_MOE_P32_ROT(mcg_5,  5u, true)
TF_EXL3_NAX_MOE_P32_ROT(mul1_6, 6u, false)
TF_EXL3_NAX_MOE_P32_ROT(mcg_6,  6u, true)
TF_EXL3_NAX_MOE_P32_ROT(mul1_7, 7u, false)
TF_EXL3_NAX_MOE_P32_ROT(mcg_7,  7u, true)
TF_EXL3_NAX_MOE_P32_ROT(mul1_8, 8u, false)
TF_EXL3_NAX_MOE_P32_ROT(mcg_8,  8u, true)
#undef TF_EXL3_NAX_MOE_P32_ROT
#endif

inline float4 tf_moe_combine_vec4(const device ushort* eout, const device ushort* shared_down,
                                  const device uint* picks, constant TfExl3NaxMoeCombineArgs& a,
                                  uint row, ulong col) {
  const ulong id_base = ulong(row) * a.topk;
  uint slots[8], exs[8];
  bool bad = false;
  for (uint i = 0u; i < a.topk; ++i) {
    slots[i] = i;
    exs[i] = picks[id_base + i];
    if (exs[i] >= a.num_experts) bad = true;
  }
  if (!bad) {
    for (uint i = 1u; i < a.topk; ++i) {
      const uint sc = slots[i], ec = exs[i];
      uint j = i;
      while (j > 0u && exs[j - 1u] > ec) { slots[j] = slots[j - 1u]; exs[j] = exs[j - 1u]; --j; }
      slots[j] = sc; exs[j] = ec;
    }
  }
  if (bad) return float4(NAN);
  float4 acc = float4(0.0f);
  for (uint r = 0u; r < a.topk; ++r) {
    const ushort4 ev = *(const device ushort4*)(eout + (id_base + slots[r]) * a.hidden + col);
    acc += float4(tf_moe_bf(ev.x), tf_moe_bf(ev.y), tf_moe_bf(ev.z), tf_moe_bf(ev.w));
  }
  if (a.has_shared != 0u) {
    const ushort4 sv = *(const device ushort4*)(shared_down + ulong(row) * a.hidden + col);
    acc += float4(tf_moe_bf(sv.x), tf_moe_bf(sv.y), tf_moe_bf(sv.z), tf_moe_bf(sv.w));
  }
  return acc;
}

// Deterministic expert-id-sorted combine of per-pair bf16 routed outputs + optional shared_down -> mout.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_moe_eout_combine(
    const device ushort* eout [[buffer(0)]], const device ushort* shared_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]], device ushort* mout [[buffer(3)]],
    constant TfExl3NaxMoeCombineArgs& a [[buffer(4)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const uint row = tg.y, base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.hidden) return;
  const ulong col = base + lane * 4u;
  const float4 acc = tf_moe_combine_vec4(eout, shared_down, picks, a, row, col);
  *(device ushort4*)(mout + ulong(row) * a.hidden + col) = ushort4(
      tf_moe_round_bf16(acc.x), tf_moe_round_bf16(acc.y), tf_moe_round_bf16(acc.z), tf_moe_round_bf16(acc.w));
}

// Deterministic expert-id-sorted combine + shared_down + fused 4-stream hc_post directly into x_out.
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_moe_eout_combine_hcpost(
    const device ushort* eout [[buffer(0)]], const device ushort* shared_down [[buffer(1)]],
    const device uint* picks [[buffer(2)]], const device ushort* res [[buffer(3)]],
    const device float* post [[buffer(4)]], const device float* comb [[buffer(5)]],
    device ushort* y_out [[buffer(6)]], constant TfExl3NaxMoeCombineArgs& a [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  #pragma clang fp contract(off)
  const uint row = tg.y, base = (tg.x * 4u + sg) * 128u;
  if (row >= a.rows || base >= a.hidden) return;
  const ulong col = base + lane * 4u;
  const float4 acc = tf_moe_combine_vec4(eout, shared_down, picks, a, row, col);
  const float4 br = float4(
      tf_moe_bf(tf_moe_round_bf16(acc.x)), tf_moe_bf(tf_moe_round_bf16(acc.y)),
      tf_moe_bf(tf_moe_round_bf16(acc.z)), tf_moe_bf(tf_moe_round_bf16(acc.w)));
  const ulong row_4h = ulong(row) * 4ul * a.hidden + col;
  const ushort4 u0 = *(const device ushort4*)(res + row_4h);
  const ushort4 u1 = *(const device ushort4*)(res + row_4h + a.hidden);
  const ushort4 u2 = *(const device ushort4*)(res + row_4h + 2ul * a.hidden);
  const ushort4 u3 = *(const device ushort4*)(res + row_4h + 3ul * a.hidden);
  const float4 r0 = float4(tf_moe_bf(u0.x), tf_moe_bf(u0.y), tf_moe_bf(u0.z), tf_moe_bf(u0.w));
  const float4 r1 = float4(tf_moe_bf(u1.x), tf_moe_bf(u1.y), tf_moe_bf(u1.z), tf_moe_bf(u1.w));
  const float4 r2 = float4(tf_moe_bf(u2.x), tf_moe_bf(u2.y), tf_moe_bf(u2.z), tf_moe_bf(u2.w));
  const float4 r3 = float4(tf_moe_bf(u3.x), tf_moe_bf(u3.y), tf_moe_bf(u3.z), tf_moe_bf(u3.w));
  const device float* c = comb + ulong(row) * 16ul;
  const device float* p = post + ulong(row) * 4ul;
  #pragma clang loop unroll(full)
  for (uint k = 0u; k < 4u; ++k) {
    float4 mm = c[k] * r0 + c[4u + k] * r1;
    mm = (mm + c[8u + k] * r2) + c[12u + k] * r3;
    const float4 v = p[k] * br + mm;
    *(device ushort4*)(y_out + row_4h + ulong(k) * a.hidden) = ushort4(
        tf_moe_round_bf16(v.x), tf_moe_round_bf16(v.y), tf_moe_round_bf16(v.z), tf_moe_round_bf16(v.w));
  }
}
