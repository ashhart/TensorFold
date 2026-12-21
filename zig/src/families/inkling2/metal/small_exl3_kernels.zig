//! Metal kernel sources for Inkling 2 Small M5+ NAX grouped EXL3 experts, NAX router, and logits.

pub const exl3_prefix =
    \\#define TF_INK_UNITS_CODEBOOK 2u
    \\#define TF_INK_K2_FAST 1
    \\#define TF_INK_K6_FAST 1
    \\#define TF_INK_K4_FAST 1
    \\#define TF_INK_PAR_REDUCE 1
    \\#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1
    \\#define TF_INK_EXL3_PREFILL_EPI_VEC4 1
    \\
;

pub const exl3_small_suffix =
    \\
    \\struct Ink2SmallGroupArgs { uint pairs, experts, cap, w13_tiles, w2_tiles, band_rows; };
    \\
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_exl3_group_compact(
    \\    const device uint* ids [[buffer(0)]], device uint* counts [[buffer(1)]],
    \\    device uint* members [[buffer(2)]], device uint* meta [[buffer(3)]],
    \\    constant Ink2SmallGroupArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]]) {
    \\  threadgroup atomic_uint tg_counts[384];
    \\  if (a.experts > 384u) return;
    \\  for (uint e = t; e < a.experts; e += 256u) {
    \\    atomic_store_explicit(&tg_counts[e], 0u, memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint p = t; p < a.pairs; p += 256u) {
    \\    const uint e = ids[p];
    \\    if (e < a.experts) {
    \\      const uint slot = atomic_fetch_add_explicit(&tg_counts[e], 1u, memory_order_relaxed);
    \\      if (slot < a.cap) members[ulong(e) * a.cap + slot] = p;
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint e = t; e < a.experts; e += 256u) {
    \\    counts[e] = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t < 32u) {
    \\    const uint chunk = (a.experts + 31u) / 32u;
    \\    const uint e0 = t * chunk;
    \\    const uint e1 = min(e0 + chunk, a.experts);
    \\    uint nh = 0u;
    \\    for (uint e = e0; e < e1; ++e) {
    \\      const uint cnt = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\      if (cnt != 0u) nh += (a.band_rows == 0u) ? 1u : ((cnt + a.band_rows - 1u) / a.band_rows);
    \\    }
    \\    const uint base = simd_prefix_exclusive_sum(nh);
    \\    const uint nwork = simd_sum(nh);
    \\    if (t == 0u) {
    \\      meta[0] = a.w13_tiles; meta[1] = nwork; meta[2] = 1u; meta[3] = 0u;
    \\      meta[4] = a.w2_tiles;  meta[5] = nwork; meta[6] = 1u; meta[7] = 0u;
    \\    }
    \\    uint pos = base;
    \\    for (uint e = e0; e < e1; ++e) {
    \\      const uint cnt = atomic_load_explicit(&tg_counts[e], memory_order_relaxed);
    \\      if (cnt != 0u) {
    \\        const uint nb = (a.band_rows == 0u) ? 1u : ((cnt + a.band_rows - 1u) / a.band_rows);
    \\        for (uint b = 0u; b < nb; ++b) {
    \\          meta[8u + pos] = (b << 16u) | e;
    \\          ++pos;
    \\        }
    \\      }
    \\    }
    \\  }
    \\}
    \\
    \\// 0-ULP paired mul1 codebook via packed ushort2 add + OR 0x6400 FP16 exponent bit-trick (0/65536 diffs).
    \\inline half2 small_mul1_h2(uint s0, uint s1) {
    \\  const uint x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    \\  const ushort2 t0 = as_type<ushort2>((x0 & 0x00FF00FFu) + ((x0 >> 8) & 0x00FF00FFu));
    \\  const ushort2 t1 = as_type<ushort2>((x1 & 0x00FF00FFu) + ((x1 >> 8) & 0x00FF00FFu));
    \\  const ushort2 h = (ushort2(t0.x, t1.x) + ushort2(t0.y, t1.y)) | ushort2(0x6400u);
    \\  return fma(as_type<half2>(h), half2(as_type<half>(ushort(0x1EEE))), half2(as_type<half>(ushort(0xC931))));
    \\}
    \\
    \\#define SMALL_EMIT_R(IDX, VAL) do { const half2 _h = (VAL); right[(IDX)] = _h.x; right[(IDX) + 1] = _h.y; } while (0)
    \\
    \\#define SMALL_DEC4(T0, T1, EMIT) \
    \\  do { \
    \\    const ulong p = ((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl; \
    \\    const ulong q = ((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl; \
    \\    EMIT(0,  small_mul1_h2(uint(ushort(p >> 30u)), uint(ushort(p >> 28u)))); \
    \\    EMIT(2,  small_mul1_h2(uint(ushort(p >> 14u)), uint(ushort(p >> 12u)))); \
    \\    EMIT(4,  small_mul1_h2(uint(ushort(p >> 22u)), uint(ushort(p >> 20u)))); \
    \\    EMIT(6,  small_mul1_h2(uint(ushort(p >> 6u)),  uint(ushort(p >> 4u)))); \
    \\    EMIT(8,  small_mul1_h2(uint(ushort(q >> 30u)), uint(ushort(q >> 28u)))); \
    \\    EMIT(10, small_mul1_h2(uint(ushort(q >> 14u)), uint(ushort(q >> 12u)))); \
    \\    EMIT(12, small_mul1_h2(uint(ushort(q >> 22u)), uint(ushort(q >> 20u)))); \
    \\    EMIT(14, small_mul1_h2(uint(ushort(q >> 6u)),  uint(ushort(q >> 4u)))); \
    \\  } while (0)
    \\
    \\#define SMALL_DEC6(T0, T1, EMIT) \
    \\  do { \
    \\    const ulong p6 = (((ulong((T0)[s]) << 32) | ulong((T0)[s1])) << sl) | ((ulong((T0)[s2]) << sl) >> 32); \
    \\    const ulong q6 = (((ulong((T1)[s]) << 32) | ulong((T1)[s1])) << sl) | ((ulong((T1)[s2]) << sl) >> 32); \
    \\    EMIT(0,  small_mul1_h2(uint(ushort(p6 >> 45u)), uint(ushort(p6 >> 42u)))); \
    \\    EMIT(2,  small_mul1_h2(uint(ushort(p6 >> 21u)), uint(ushort(p6 >> 18u)))); \
    \\    EMIT(4,  small_mul1_h2(uint(ushort(p6 >> 33u)), uint(ushort(p6 >> 30u)))); \
    \\    EMIT(6,  small_mul1_h2(uint(ushort(p6 >> 9u)),  uint(ushort(p6 >> 6u)))); \
    \\    EMIT(8,  small_mul1_h2(uint(ushort(q6 >> 45u)), uint(ushort(q6 >> 42u)))); \
    \\    EMIT(10, small_mul1_h2(uint(ushort(q6 >> 21u)), uint(ushort(q6 >> 18u)))); \
    \\    EMIT(12, small_mul1_h2(uint(ushort(q6 >> 33u)), uint(ushort(q6 >> 30u)))); \
    \\    EMIT(14, small_mul1_h2(uint(ushort(q6 >> 9u)),  uint(ushort(q6 >> 6u)))); \
    \\  } while (0)
    \\
    \\#define SMALL_DEC8(T0, T1, EMIT) \
    \\  do { \
    \\    const uint a0 = (T0)[s], a1 = (T0)[s1], a2 = (T0)[s2]; \
    \\    const uint c0 = (T1)[s], c1 = (T1)[s1], c2 = (T1)[s2]; \
    \\    const ulong p_0 = ((ulong(a0) << 32) | ulong(a1)) << sl; \
    \\    const ulong p_1 = ((ulong(a1) << 32) | ulong(a2)) << sl; \
    \\    const ulong q_0 = ((ulong(c0) << 32) | ulong(c1)) << sl; \
    \\    const ulong q_1 = ((ulong(c1) << 32) | ulong(c2)) << sl; \
    \\    EMIT(0,  small_mul1_h2(uint(ushort(p_0 >> 28u)), uint(ushort(p_0 >> 24u)))); \
    \\    EMIT(2,  small_mul1_h2(uint(ushort(p_1 >> 28u)), uint(ushort(p_1 >> 24u)))); \
    \\    EMIT(4,  small_mul1_h2(uint(ushort(p_0 >> 12u)), uint(ushort(p_0 >> 8u)))); \
    \\    EMIT(6,  small_mul1_h2(uint(ushort(p_1 >> 12u)), uint(ushort(p_1 >> 8u)))); \
    \\    EMIT(8,  small_mul1_h2(uint(ushort(q_0 >> 28u)), uint(ushort(q_0 >> 24u)))); \
    \\    EMIT(10, small_mul1_h2(uint(ushort(q_1 >> 28u)), uint(ushort(q_1 >> 24u)))); \
    \\    EMIT(12, small_mul1_h2(uint(ushort(q_0 >> 12u)), uint(ushort(q_0 >> 8u)))); \
    \\    EMIT(14, small_mul1_h2(uint(ushort(q_1 >> 12u)), uint(ushort(q_1 >> 8u)))); \
    \\  } while (0)
    \\
    \\// 2-ahead coalesced uint4 TG-SRAM trellis K-loop for packed 4B-aligned halves in {4, 6} (0-ULP).
    \\template <uint HALVES, typename RunStep>
    \\inline void small_kloop_2ahead(const device uchar* r0, ulong ks, uint steps,
    \\                               threadgroup uint* st, uint lane, RunStep run_st) {
    \\  constexpr uint TW = 8u * HALVES, U4S = 2u * HALVES;
    \\  const uint pairs = steps & ~1u;
    \\  const uint rem = uint((ulong(r0) & 15ul) >> 2);
    \\  const uint head = (rem == 0u) ? 0u : (4u - rem);
    \\  const uint n_vec = (rem == 0u) ? U4S : (U4S - 1u);
    \\  const bool lane_hi = lane >= 16u;
    \\  const uint ll = lane & 15u;
    \\  const bool is_vec = ll < n_vec;
    \\  const bool is_bnd = (rem != 0u) && (ll >= n_vec) && (ll < n_vec + 4u);
    \\  const uint bi = ll - n_vec;
    \\  const uint b_off_u = (bi < head) ? bi : (TW - rem + (bi - head));
    \\  const uint st_base = lane_hi ? TW : 0u;
    \\  const uint st_vec = st_base + head + 4u * ll;
    \\  const uint st_bnd = st_base + b_off_u;
    \\  if (pairs > 0u) {
    \\    const device uchar* rp = lane_hi ? (r0 + ks) : r0;
    \\    uint4 vreg = uint4(0u);
    \\    uint sreg = 0u;
    \\    if (is_vec) vreg = reinterpret_cast<const device uint4*>(rp + 4u * head)[ll];
    \\    else if (is_bnd) sreg = reinterpret_cast<const device uint*>(rp)[b_off_u];
    \\    r0 += 2ul * ks;
    \\    for (uint step = 0u; step < pairs; step += 2u) {
    \\      if (is_vec) { st[st_vec] = vreg.x; st[st_vec + 1u] = vreg.y; st[st_vec + 2u] = vreg.z; st[st_vec + 3u] = vreg.w; }
    \\      else if (is_bnd) { st[st_bnd] = sreg; }
    \\      if (step + 2u < pairs) {
    \\        const device uchar* nrp = lane_hi ? (r0 + ks) : r0;
    \\        if (is_vec) vreg = reinterpret_cast<const device uint4*>(nrp + 4u * head)[ll];
    \\        else if (is_bnd) sreg = reinterpret_cast<const device uint*>(nrp)[b_off_u];
    \\        r0 += 2ul * ks;
    \\      }
    \\      simdgroup_barrier(mem_flags::mem_threadgroup);
    \\      run_st(st);
    \\      run_st(st + TW);
    \\      simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\  }
    \\  if ((steps & 1u) != 0u) {
    \\    if (!lane_hi) {
    \\      if (is_vec) {
    \\        const uint4 vreg = reinterpret_cast<const device uint4*>(r0 + 4u * head)[ll];
    \\        st[st_vec] = vreg.x; st[st_vec + 1u] = vreg.y; st[st_vec + 2u] = vreg.z; st[st_vec + 3u] = vreg.w;
    \\      } else if (is_bnd) {
    \\        st[st_bnd] = reinterpret_cast<const device uint*>(r0)[b_off_u];
    \\      }
    \\    }
    \\    simdgroup_barrier(mem_flags::mem_threadgroup);
    \\    run_st(st);
    \\  }
    \\}
    \\
    \\// Branchless 2-ahead coalesced TG-SRAM NAX EXL3 decode/batch matmul (MAX_M <= 16, paired mul1_h2).
    \\template <uint MAX_M>
    \\inline void small_exl3_sm_body(
    \\    device const half* X, device const half* lut,
    \\    const device TfExl3Expert* descriptors,
    \\    device const uint* counts, device const uint* members,
    \\    device const uint* active, device float* sums,
    \\    constant Exl3UnitsArgs& a, uint2 tg, uint sg, uint lane,
    \\    threadgroup float* part, threadgroup uint* smem) {
    \\  const uint experts_n = a.experts & 0xffffu;
    \\  const uint item = active[tg.y];
    \\  const uint expert = (MAX_M == 16u) ? (item & 0xffffu) : item;
    \\  const uint band = (MAX_M == 16u) ? ((item >> 16u) * 16u) : 0u;
    \\  if (expert >= experts_n) return;
    \\  const uint w0 = 32u * tg.x;
    \\  const uint count = counts[expert];
    \\  if (band >= count || w0 >= a.n) return;
    \\  const uint K = a.k;
    \\  device const TfExl3Expert* d = descriptors + expert;
    \\  const uint steps = K / 128u;
    \\  const ulong ks = d->tile_k_stride, ns = d->tile_n_stride;
    \\  const uint tn0 = w0 / 16u;
    \\  const uint halves = d->halves;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  const ulong mbase = ulong(expert) * a.cap;
    \\  const uint k_sg = sg * steps;
    \\  device const uchar* r0 = d->trellis + ulong(k_sg) * ks + ulong(tn0) * ns;
    \\  device const uchar* r1 = r0 + ns;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                            metal::remove_addrspace_t<decltype(right)>, float>();
    \\  TF_UNROLL
    \\  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    \\  const bool live0 = (band + hy) < count;
    \\  const bool live1 = (MAX_M == 16u) && ((band + hy + 8u) < count);
    \\  const uint p0 = live0 ? members[mbase + band + hy] : 0u;
    \\  const uint p1 = live1 ? members[mbase + band + hy + 8u] : 0u;
    \\  device const half* x0 = X + ulong(p0) * K + hx + 16u * k_sg;
    \\  device const half* x1 = X + ulong(p1) * K + hx + 16u * k_sg;
    \\  if (MAX_M < 16u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
    \\  const bool packed4 = (ns == 16ul * halves) && ((ks & 15ul) == 0ul) && ((ulong(r0) & 3ul) == 0ul);
    \\#define SMALL_SM_RUN \
    \\  const half4 lx0 = live0 ? *(device const half4*)x0 : half4(half(0.0)); \
    \\  x0 += 16u; \
    \\  left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3]; \
    \\  if (MAX_M == 16u) { \
    \\    const half4 lx1 = live1 ? *(device const half4*)x1 : half4(half(0.0)); \
    \\    x1 += 16u; \
    \\    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3]; \
    \\  } \
    \\  op.run(left, right, acc)
    \\  if (halves == 4u) {
    \\    const uint s = (2u * hy + (lane & 1u) + 15u) & 15u, s1 = (s + 1u) & 15u, sl = (lane & 8u) >> 1;
    \\    if (packed4) {
    \\      small_kloop_2ahead<4u>(r0, ks, steps, smem + sg * 64u, lane, [&](const threadgroup uint* st) {
    \\        SMALL_DEC4(st, st + 16u, SMALL_EMIT_R);
    \\        SMALL_SM_RUN;
    \\      });
    \\    } else {
    \\      for (uint step = 0u; step < steps; ++step) {
    \\        device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\        device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\        r0 += ks; r1 += ks;
    \\        SMALL_DEC4(t0, t1, SMALL_EMIT_R);
    \\        SMALL_SM_RUN;
    \\      }
    \\    }
    \\  } else if (halves == 6u) {
    \\    const uint s = (lane & 1u) ? (3u * hy + 1u) : (hy == 0u ? 23u : 3u * hy - 1u);
    \\    const uint s1 = s == 23u ? 0u : s + 1u, s2 = s1 == 23u ? 0u : s1 + 1u;
    \\    const uint sl = ((lane & 1u) ? 0u : 16u) + ((lane & 8u) ? 6u : 0u);
    \\    if (packed4) {
    \\      small_kloop_2ahead<6u>(r0, ks, steps, smem + sg * 96u, lane, [&](const threadgroup uint* st) {
    \\        SMALL_DEC6(st, st + 24u, SMALL_EMIT_R);
    \\        SMALL_SM_RUN;
    \\      });
    \\    } else {
    \\      for (uint step = 0u; step < steps; ++step) {
    \\        device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\        device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\        r0 += ks; r1 += ks;
    \\        SMALL_DEC6(t0, t1, SMALL_EMIT_R);
    \\        SMALL_SM_RUN;
    \\      }
    \\    }
    \\  } else if (halves == 8u) {
    \\    const uint s = (4u * hy + 2u * (lane & 1u) + 31u) & 31u;
    \\    const uint s1 = (s + 1u) & 31u, s2 = (s + 2u) & 31u, sl = lane & 8u;
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      SMALL_DEC8(t0, t1, SMALL_EMIT_R);
    \\      SMALL_SM_RUN;
    \\    }
    \\  } else {
    \\    uint maps[8];
    \\    exl3_units_maps(halves, ushort(lane), &maps[0]);
    \\    for (uint step = 0u; step < steps; ++step) {
    \\      device const uint* t0 = reinterpret_cast<const device uint*>(r0);
    \\      device const uint* t1 = reinterpret_cast<const device uint*>(r1);
    \\      r0 += ks; r1 += ks;
    \\      tfp::frag<half> b0, b1;
    \\      exl3_units_decode(0u, lut, t0, t1, &maps[0], b0, b1);
    \\      TF_UNROLL for (short e = 0; e < 8; ++e) { right[e] = b0[e]; right[8 + e] = b1[e]; }
    \\      SMALL_SM_RUN;
    \\    }
    \\  }
    \\#undef SMALL_SM_RUN
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (live0) {
    \\    const uint base = (sg * MAX_M + hy) * 32u + hx;
    \\    TF_UNROLL
    \\    for (short e = 0; e < 4; ++e) {
    \\      part[base + uint(e)] = acc[e];
    \\      part[base + 16u + uint(e)] = acc[8 + e];
    \\    }
    \\  }
    \\  if (live1) {
    \\    const uint base = (sg * MAX_M + hy + 8u) * 32u + hx;
    \\    TF_UNROLL
    \\    for (short e = 0; e < 4; ++e) {
    \\      part[base + uint(e)] = acc[4 + e];
    \\      part[base + 16u + uint(e)] = acc[12 + e];
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (band + sg < count) {
    \\    const uint pair = members[mbase + band + sg];
    \\    float v = part[sg * 32u + lane];
    \\    TF_UNROLL
    \\    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    \\    sums[ulong(pair) * a.n + w0 + lane] = v;
    \\  }
    \\  if (MAX_M == 16u && (band + sg + 8u < count)) {
    \\    const uint pair = members[mbase + band + sg + 8u];
    \\    float v = part[(sg + 8u) * 32u + lane];
    \\    TF_UNROLL
    \\    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg + 8u) * 32u + lane];
    \\    sums[ulong(pair) * a.n + w0 + lane] = v;
    \\  }
    \\}
    \\
    \\#define SMALL_SM_K(NAME, MAX_M, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]], \
    \\    const device TfExl3Expert* descriptors [[buffer(2)]], \
    \\    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]], \
    \\    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]], \
    \\    constant Exl3UnitsArgs& a [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    \\  threadgroup union { float part[NP]; uint sm[768]; } u; \
    \\  small_exl3_sm_body<MAX_M>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, u.part, u.sm); \
    \\}
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m1, 1u, 256)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m2, 2u, 512)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m4, 4u, 1024)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m8, 8u, 2048)
    \\SMALL_SM_K(tf_ink2_small_exl3_sm_m16, 16u, 4096)
    \\#undef SMALL_SM_K
    \\
    \\#undef SMALL_DEC8
    \\#undef SMALL_DEC6
    \\#undef SMALL_DEC4
    \\#undef SMALL_EMIT_R
    \\
    \\// Fused 8-warp dynamic conv + tap staging (eliminates 2 copy_bf16 + barrier + 7 idle warps on dynamic KV layers).
    \\struct Ink2SmallConvDynFusedArgs { uint rows, channels; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_conv_dynamic_fused(
    \\    const device bfloat* old [[buffer(0)]], const device bfloat* fresh [[buffer(1)]],
    \\    const device bfloat* input [[buffer(2)]], const device bfloat* static_w [[buffer(3)]],
    \\    const device bfloat* projection [[buffer(4)]], device bfloat* out [[buffer(5)]],
    \\    device bfloat* staged [[buffer(6)]], constant Ink2SmallConvDynFusedArgs& a [[buffer(7)]],
    \\    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]], uint r [[threadgroup_position_in_grid]]) {
    \\  if (r >= a.rows) return;
    \\  threadgroup float projected[32];
    \\  const device bfloat* xr = input + ulong(r) * 4608u;
    \\  const uint p0 = sg * 4u;
    \\  const device bfloat* w0 = projection + ulong(p0 + 0u) * 4608u;
    \\  const device bfloat* w1 = projection + ulong(p0 + 1u) * 4608u;
    \\  const device bfloat* w2 = projection + ulong(p0 + 2u) * 4608u;
    \\  const device bfloat* w3 = projection + ulong(p0 + 3u) * 4608u;
    \\  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    \\  for (uint d = lane * 8u; d < 4608u; d += 256u) {
    \\    const float4 xa = float4(*(const device bfloat4*)(xr + d));
    \\    const float4 xb = float4(*(const device bfloat4*)(xr + d + 4u));
    \\    acc0 += dot(xa, float4(*(const device bfloat4*)(w0 + d))) + dot(xb, float4(*(const device bfloat4*)(w0 + d + 4u)));
    \\    acc1 += dot(xa, float4(*(const device bfloat4*)(w1 + d))) + dot(xb, float4(*(const device bfloat4*)(w1 + d + 4u)));
    \\    acc2 += dot(xa, float4(*(const device bfloat4*)(w2 + d))) + dot(xb, float4(*(const device bfloat4*)(w2 + d + 4u)));
    \\    acc3 += dot(xa, float4(*(const device bfloat4*)(w3 + d))) + dot(xb, float4(*(const device bfloat4*)(w3 + d + 4u)));
    \\  }
    \\  const float s0 = simd_sum(acc0), s1 = simd_sum(acc1), s2 = simd_sum(acc2), s3 = simd_sum(acc3);
    \\  if (lane == 0u) {
    \\    projected[p0 + 0u] = float(bfloat(s0));
    \\    projected[p0 + 1u] = float(bfloat(s1));
    \\    projected[p0 + 2u] = float(bfloat(s2));
    \\    projected[p0 + 3u] = float(bfloat(s3));
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const ulong C = a.channels;
    \\  for (uint c = t; c < a.channels; c += 256u) {
    \\    if (r == 0u) { staged[c] = old[c]; staged[C + c] = old[C + c]; staged[2u * C + c] = old[2u * C + c]; }
    \\    const bfloat f0b = fresh[ulong(r) * C + c];
    \\    staged[ulong(3u + r) * C + c] = f0b;
    \\    const float t0 = float(f0b);
    \\    const float t1 = float(r >= 1u ? fresh[ulong(r - 1u) * C + c] : old[ulong(2u + r) * C + c]);
    \\    const float t2 = float(r >= 2u ? fresh[ulong(r - 2u) * C + c] : old[ulong(1u + r) * C + c]);
    \\    const float t3 = float(r >= 3u ? fresh[ulong(r - 3u) * C + c] : old[ulong(r) * C + c]);
    \\    const uint pb = 4u * (c >> 7u);
    \\    float sum = t0;
    \\    sum += (float(static_w[0u * C + c]) + projected[pb + 0u]) * t0;
    \\    sum += (float(static_w[1u * C + c]) + projected[pb + 1u]) * t1;
    \\    sum += (float(static_w[2u * C + c]) + projected[pb + 2u]) * t2;
    \\    sum += (float(static_w[3u * C + c]) + projected[pb + 3u]) * t3;
    \\    out[ulong(r) * C + c] = bfloat(precise::divide(sum, 3.0f));
    \\  }
    \\}
    \\
    \\// Interleaved w13 rotate_out (2x128) + clamped SwiGLU (128) + w2 rotate_in (128).
    \\[[kernel, max_total_threads_per_threadgroup(64)]] void tf_ink2_small_exl3_swiglu_rot(
    \\    device const float* sums_w13 [[buffer(0)]], const device TfExl3Expert* desc_w13 [[buffer(1)]],
    \\    const device TfExl3Expert* desc_w2 [[buffer(2)]], const device uint* ids [[buffer(3)]],
    \\    device half* down_x [[buffer(4)]], constant Exl3EpiSwigluArgs& a [[buffer(5)]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    \\    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
    \\  const uint pair = tg.y;
    \\  const uint inter_base = tg.x * 128u;
    \\  const uint w13_base = (2u * tg.x + sg) * 128u;
    \\  const uint expert = ids[pair];
    \\  const device TfExl3Expert* d13 = desc_w13 + expert;
    \\  threadgroup float rot[256];
    \\  threadgroup ushort act_bf[128];
    \\  float v[4];
    \\  const ulong row_w13 = ulong(pair) * (2u * a.inter);
    \\  for (uint j = 0; j < 4; ++j) v[j] = sums_w13[row_w13 + w13_base + lane + 32u * j];
    \\  tf_exl3_hadamard(v, lane);
    \\  for (uint j = 0; j < 4; ++j) {
    \\    const uint n = w13_base + lane + 32u * j;
    \\    rot[sg * 128u + lane + 32u * j] = exl3_epi_term(v[j], d13->sv, n, d13->sv_signs, d13->bias, d13->has_bias);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  for (uint c = t; c < 128u; c += 64u) {
    \\    const float g = float(bfloat(rot[2u * c]));
    \\    const float u = float(bfloat(rot[2u * c + 1u]));
    \\    const bfloat bf = bfloat(exl3_epi_swiglu(g, u, a.gate_cap, a.up_cap));
    \\    act_bf[c] = as_type<ushort>(bf);
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg != 0u) return;
    \\  const device TfExl3Expert* d2 = desc_w2 + expert;
    \\  exl3_epi_rotate_in(act_bf, d2->su, d2->su_signs, down_x, ulong(pair) * a.inter, inter_base, lane);
    \\}
    \\
;
