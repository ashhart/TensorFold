// DeepSeek V4.1 M5+ lossless decode turbo: hcPart, LBF11 head, KS4 gatePlan, prenorm, combpost, BF16 mv.
#include <metal_stdlib>
using namespace metal;

struct TfDtHcArgs { uint dim, rows, iters; float eps, hc_eps, alpha; };

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_hcmix_part_turbo(
    const device bfloat* X [[buffer(0)]], const device float* FN [[buffer(1)]], device float* P [[buffer(2)]],
    constant TfDtHcArgs& a [[buffer(3)]], uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint blk = tg.x, ks = tg.y, r = tg.z, d8 = a.dim >> 3u, per = (d8 + 7u) >> 3u;
  if (r >= a.rows || blk >= 7u || ks >= 8u) return;
  const uint lo = ks * per, hi = min(lo + per, d8);
  const device uint4* xr = (const device uint4*)(X + ulong(r) * a.dim);
  threadgroup float red[4][4];
  if (blk < 6u) {
    const uint m0 = blk * 4u;
    const device float4* f0 = (const device float4*)(FN + ulong(m0) * a.dim);
    const device float4* f1 = (const device float4*)(FN + ulong(m0 + 1u) * a.dim);
    const device float4* f2 = (const device float4*)(FN + ulong(m0 + 2u) * a.dim);
    const device float4* f3 = (const device float4*)(FN + ulong(m0 + 3u) * a.dim);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      const uint4 xv = xr[i];
      const float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
      const float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
      const uint j = i * 2u;
      s0 += dot(x0, f0[j]) + dot(x1, f0[j + 1u]); s1 += dot(x0, f1[j]) + dot(x1, f1[j + 1u]);
      s2 += dot(x0, f2[j]) + dot(x1, f2[j + 1u]); s3 += dot(x0, f3[j]) + dot(x1, f3[j + 1u]);
    }
    s0 = simd_sum(s0); s1 = simd_sum(s1); s2 = simd_sum(s2); s3 = simd_sum(s3);
    if (lane == 0u) { red[0][sg] = s0; red[1][sg] = s1; red[2][sg] = s2; red[3][sg] = s3; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 4u)
      P[(ulong(r) * 25u + m0 + lane) * 8u + ks] = (red[lane][0] + red[lane][1]) + (red[lane][2] + red[lane][3]);
  } else {
    float sq = 0.0f;
    for (uint i = lo + sg * 32u + lane; i < hi; i += 128u) {
      const uint4 xv = xr[i];
      const float4 x0 = float4(float2(as_type<bfloat2>(xv[0])), float2(as_type<bfloat2>(xv[1])));
      const float4 x1 = float4(float2(as_type<bfloat2>(xv[2])), float2(as_type<bfloat2>(xv[3])));
      sq += dot(x0, x0) + dot(x1, x1);
    }
    sq = simd_sum(sq);
    if (lane == 0u) red[0][sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) P[(ulong(r) * 25u + 24u) * 8u + ks] = (red[0][0] + red[0][1]) + (red[0][2] + red[0][3]);
  }
}

struct TfDtLbfArgs { uint K, N, rows, base_pair; };

inline uint4 dt_lbf11_unpack8(uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) << 8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >> 11) + ((bits24 & 0xE00000u) << 2);
  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;
  if (simd_any(m7 != 0u)) {
    const uint my_esc = popcount(m7);
    const uint pfx = simd_prefix_exclusive_sum(my_esc);
    uint le = esc_cur + pfx;
    esc_cur += simd_broadcast(pfx + my_esc, 31u);
    if (m7 != 0u) {
      if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
      if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
      if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    }
  }
  return uint4(b01, b23, b45, b67);
}

// 8-SG SW-pipelined lossless LBF11 lm_head GEMV for R=1..8 (exact RB=1,2,4,5,6,8 f32 logits).
template <int RB>
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_lbf11_head_8sg(
    device const bfloat* X [[buffer(0)]], device const uchar* data [[buffer(1)]],
    device const uchar* esc [[buffer(2)]], device const uint4* row_esc [[buffer(3)]],
    device float* Y [[buffer(4)]], constant TfDtLbfArgs& a [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 8u + sg;
  if (n >= a.N) return;
  const uint blocks = a.K >> 3u, n_waves = (blocks + 31u) >> 5u;
  device const uchar* wp = data + ulong(n) * ulong(n_waves) * 352ul;
  device const uint4* X4 = (device const uint4*)X;
  const ulong xs4 = ulong(blocks);
  uint esc_cur = row_esc[n].x;
  float acc[RB]; _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
  uint2 sm2 = ((device const uint2*)wp)[lane];
  uint b24 = uint(((device const ushort*)(wp + 256u))[lane]) | (uint(wp[320u + lane]) << 16u);
  for (uint wv = 0u; wv < n_waves; ++wv) {
    wp += 352u;
    uint2 sm2_n = sm2; uint b24_n = b24;
    if (wv + 1u < n_waves) {
      sm2_n = ((device const uint2*)wp)[lane];
      b24_n = uint(((device const ushort*)(wp + 256u))[lane]) | (uint(wp[320u + lane]) << 16u);
    }
    const uint4 wv4 = dt_lbf11_unpack8(sm2, b24, esc, esc_cur, a.base_pair);
    const uint b = wv * 32u + lane;
    if (b < blocks) {
      const float4 w0 = float4(as_type<bfloat4>(wv4.xy)), w1 = float4(as_type<bfloat4>(wv4.zw));
      _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) {
        const uint rr = min(uint(r), a.rows - 1u);
        const uint4 xv = X4[ulong(rr) * xs4 + b];
        acc[r] += dot(float4(as_type<bfloat4>(xv.xy)), w0) + dot(float4(as_type<bfloat4>(xv.zw)), w1);
      }
    }
    sm2 = sm2_n; b24 = b24_n;
  }
  _Pragma("clang loop unroll(full)") for (int r = 0; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && uint(r) < a.rows) Y[ulong(r) * a.N + n] = v;
  }
}

template [[host_name("tf_dsv41_lbf11_head_r1")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<1>) tf_dsv41_lbf11_head_8sg<1>;
template [[host_name("tf_dsv41_lbf11_head_r2")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<2>) tf_dsv41_lbf11_head_8sg<2>;
template [[host_name("tf_dsv41_lbf11_head_r4")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<4>) tf_dsv41_lbf11_head_8sg<4>;
template [[host_name("tf_dsv41_lbf11_head_r5")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<5>) tf_dsv41_lbf11_head_8sg<5>;
template [[host_name("tf_dsv41_lbf11_head_r6")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<6>) tf_dsv41_lbf11_head_8sg<6>;
template [[host_name("tf_dsv41_lbf11_head_r7")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<7>) tf_dsv41_lbf11_head_8sg<7>;
template [[host_name("tf_dsv41_lbf11_head_r8")]] [[kernel]] decltype(tf_dsv41_lbf11_head_8sg<8>) tf_dsv41_lbf11_head_8sg<8>;

struct TfDtGateArgs { uint rows, k, experts, topk, rows_group; float scale, eps; };

inline void dt_route_row(const device atomic_uint* lr, const device float* b, uint experts, uint topk, uint lane,
                         thread int (&pk)[6], thread float (&pw)[6], thread float& sum) {
  float sc[12], scr[12];
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 12u; ++j) {
    const uint e = j * 32u + lane;
    if (e < experts) {
      const float x = as_type<float>(atomic_load_explicit(lr + e, memory_order_relaxed));
      const float sp = x > 20.0f ? x : (x < -20.0f ? precise::exp(x) : precise::log(1.0f + precise::exp(x)));
      const float s = precise::sqrt(sp);
      sc[j] = s; scr[j] = s + b[e];
    } else { sc[j] = 0.0f; scr[j] = -INFINITY; }
  }
  sum = 0.0f;
  for (uint k = 0u; k < topk; ++k) {
    float best = -INFINITY; int bi = 0; uint bj = 0u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 12u; ++j) {
      const float v = scr[j]; const int idx = int(j * 32u + lane);
      if (v > best || (v == best && idx < bi)) { best = v; bi = idx; bj = j; }
    }
    float wb = best, ws = sc[bj]; int wi = bi;
    _Pragma("clang loop unroll(full)") for (ushort sh = 16u; sh > 0u; sh >>= 1u) {
      const float ov = simd_shuffle_xor(wb, sh), os = simd_shuffle_xor(ws, sh);
      const int oi = simd_shuffle_xor(wi, sh);
      if (ov > wb || (ov == wb && oi < wi)) { wb = ov; wi = oi; ws = os; }
    }
    pk[k] = wi; pw[k] = ws; sum += ws;
    if ((wi & 31) == int(lane)) scr[uint(wi) >> 5u] = -INFINITY;
  }
}

template <uint NSG>
inline void dt_gate_route_plan(device float* LOGITS, const device float* BIAS, const device float* BIAS_VL,
                               const device uchar* IMAGE, device int* PICK, device float* WTS, device uint* slots,
                               device uint* nslots, device uint* pairs, device uint* where, device atomic_uint* SYNC,
                               constant TfDtGateArgs& a, uint ng, uint tid, uint sg, uint lane,
                               threadgroup uint* tg_cnt, threadgroup uint* tg_off, threadgroup uint* tg_pick,
                               threadgroup uint& is_last) {
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint done = atomic_fetch_add_explicit(SYNC, 1u, memory_order_relaxed);
    is_last = (done == ng - 1u) ? 1u : 0u;
    if (is_last != 0u) atomic_store_explicit(SYNC, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_last == 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  for (uint e = tid; e < a.experts; e += NSG * 32u) tg_cnt[e] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < a.rows; r += NSG) {
    const device float* b = (IMAGE[r] != 0u) ? BIAS_VL : BIAS;
    int pk[6]; float pw[6], sum;
    dt_route_row((const device atomic_uint*)(LOGITS + ulong(r) * a.experts), b, a.experts, a.topk, lane, pk, pw, sum);
    if (lane == 0u) {
      const float inv = a.scale / (sum + a.eps);
      for (uint k = 0u; k < a.topk; ++k) {
        const uint p = r * a.topk + k;
        PICK[p] = pk[k]; WTS[p] = pw[k] * inv;
        if (p < 384u) tg_pick[p] = uint(pk[k]);
        atomic_fetch_add_explicit((threadgroup atomic_uint*)(tg_cnt + uint(pk[k])), 1u, memory_order_relaxed);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    uint lc[12], lnz[12], sc = 0u, snz = 0u;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 12u; ++j) {
      const uint e = lane * 12u + j; const uint c = (e < a.experts) ? tg_cnt[e] : 0u;
      lc[j] = c; lnz[j] = c > 0u ? 1u : 0u; sc += c; snz += lnz[j];
    }
    uint oc = simd_prefix_exclusive_sum(sc), onz = simd_prefix_exclusive_sum(snz);
    if (lane == 31u) nslots[0] = onz + snz;
    _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 12u; ++j) {
      const uint e = lane * 12u + j;
      if (e < a.experts && lc[j] > 0u) {
        tg_off[e] = oc; slots[3u * onz] = e; slots[3u * onz + 1u] = oc; slots[3u * onz + 2u] = lc[j];
        oc += lc[j]; onz += 1u;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const uint np = a.rows * a.topk;
    for (uint p = 0u; p < np; ++p) {
      const uint at = tg_off[p < 384u ? tg_pick[p] : uint(PICK[p])]++;
      pairs[at] = p; where[p] = at;
    }
  }
}

// 4-SG K-split (1 col/TG, 128T) single-dispatch gatePlan for R=2..6 (and E<=128 up to R=16).
template <uint RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_gate_plan_turbo(
    device float* LOGITS [[buffer(0)]], const device float* BIAS [[buffer(1)]], const device float* BIAS_VL [[buffer(2)]],
    const device uchar* IMAGE [[buffer(3)]], device int* PICK [[buffer(4)]], device float* WTS [[buffer(5)]],
    device uint* slots [[buffer(6)]], device uint* nslots [[buffer(7)]], device uint* pairs [[buffer(8)]],
    device uint* where [[buffer(9)]], const device uint4* X4 [[buffer(10)]], const device uint4* GW4 [[buffer(11)]],
    device atomic_uint* SYNC [[buffer(12)]], constant TfDtGateArgs& a [[buffer(13)]], uint tg [[threadgroup_position_in_grid]],
    uint ng [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[RB][4];
  threadgroup uint tg_cnt[384], tg_off[384], tg_pick[384], is_last;
  const uint col = tg % a.experts, rlo = (tg / a.experts) * a.rows_group, rhi = min(a.rows, rlo + a.rows_group), k8 = a.k >> 3u;
  if (rlo < rhi) {
    const uint nr = rhi - rlo; const device uint4* Wn = GW4 + ulong(col) * k8;
    float acc[RB]; _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) acc[r] = 0.0f;
    for (uint i = sg * 32u + lane; i < k8; i += 128u) {
      const uint4 wv = Wn[i]; const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
      _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) {
        const uint4 xv = X4[ulong(rlo + min(r, nr - 1u)) * k8 + i];
        acc[r] += dot(float4(as_type<bfloat4>(xv.xy)), w0) + dot(float4(as_type<bfloat4>(xv.zw)), w1);
      }
    }
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) { const float v = simd_sum(acc[r]); if (lane == 0u) red[r][sg] = v; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < nr)
      atomic_store_explicit((device atomic_uint*)(LOGITS + ulong(rlo + lane) * a.experts + col),
                            as_type<uint>((red[lane][0] + red[lane][1]) + (red[lane][2] + red[lane][3])), memory_order_relaxed);
  }
  dt_gate_route_plan<4>(LOGITS, BIAS, BIAS_VL, IMAGE, PICK, WTS, slots, nslots, pairs, where, SYNC, a, ng, tid, sg, lane,
                        tg_cnt, tg_off, tg_pick, is_last);
}

template [[host_name("tf_dsv41_gate_plan_turbo_r2")]] [[kernel]] decltype(tf_dsv41_gate_plan_turbo<2>) tf_dsv41_gate_plan_turbo<2>;
template [[host_name("tf_dsv41_gate_plan_turbo_r4")]] [[kernel]] decltype(tf_dsv41_gate_plan_turbo<4>) tf_dsv41_gate_plan_turbo<4>;
template [[host_name("tf_dsv41_gate_plan_turbo_r6")]] [[kernel]] decltype(tf_dsv41_gate_plan_turbo<6>) tf_dsv41_gate_plan_turbo<6>;
template [[host_name("tf_dsv41_gate_plan_turbo_r8")]] [[kernel]] decltype(tf_dsv41_gate_plan_turbo<8>) tf_dsv41_gate_plan_turbo<8>;

// 4-SG K-split R=1 gate_plan (1 col/TG, 128T -> 384/128 TGs fill all cores, 6-elem register sort for slots).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_gate_plan_turbo_r1(
    device float* LOGITS [[buffer(0)]], const device float* BIAS [[buffer(1)]], const device float* BIAS_VL [[buffer(2)]],
    const device uchar* IMAGE [[buffer(3)]], device int* PICK [[buffer(4)]], device float* WTS [[buffer(5)]],
    device uint* slots [[buffer(6)]], device uint* nslots [[buffer(7)]], device uint* pairs [[buffer(8)]],
    device uint* where [[buffer(9)]], const device uint4* X4 [[buffer(10)]], const device uint4* GW4 [[buffer(11)]],
    device atomic_uint* SYNC [[buffer(12)]], constant TfDtGateArgs& a [[buffer(13)]], uint tg [[threadgroup_position_in_grid]],
    uint ng [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float red[4]; threadgroup uint is_last;
  const uint col = tg, k8 = a.k >> 3u;
  if (col < a.experts) {
    const device uint4* Wn = GW4 + ulong(col) * k8; float acc = 0.0f;
    for (uint i = sg * 32u + lane; i < k8; i += 128u) {
      const uint4 wv = Wn[i], xv = X4[i];
      acc += dot(float4(as_type<bfloat4>(xv.xy)), float4(as_type<bfloat4>(wv.xy))) +
             dot(float4(as_type<bfloat4>(xv.zw)), float4(as_type<bfloat4>(wv.zw)));
    }
    const float sv = simd_sum(acc); if (lane == 0u) red[sg] = sv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) atomic_store_explicit((device atomic_uint*)(LOGITS + col), as_type<uint>((red[0] + red[1]) + (red[2] + red[3])), memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (tid == 0u) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    const uint done = atomic_fetch_add_explicit(SYNC, 1u, memory_order_relaxed);
    is_last = (done == ng - 1u) ? 1u : 0u;
    if (is_last != 0u) atomic_store_explicit(SYNC, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_last == 0u || sg != 0u) return;
  atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
  int pk[6]; float pw[6], sum;
  dt_route_row((const device atomic_uint*)LOGITS, (IMAGE[0] != 0u) ? BIAS_VL : BIAS, a.experts, a.topk, lane, pk, pw, sum);
  if (lane == 0u) {
    const float inv = a.scale / (sum + a.eps); uint ek[6], op[6];
    for (uint k = 0u; k < a.topk; ++k) { PICK[k] = pk[k]; WTS[k] = pw[k] * inv; ek[k] = uint(pk[k]); op[k] = k; }
    for (uint i = 1u; i < a.topk; ++i) {
      const uint ke = ek[i], kp = op[i]; uint j = i;
      while (j > 0u && ek[j - 1u] > ke) { ek[j] = ek[j - 1u]; op[j] = op[j - 1u]; --j; }
      ek[j] = ke; op[j] = kp;
    }
    uint ns = 0u;
    for (uint i = 0u; i < a.topk; ) {
      uint j = i + 1u; while (j < a.topk && ek[j] == ek[i]) ++j;
      slots[3u * ns] = ek[i]; slots[3u * ns + 1u] = i; slots[3u * ns + 2u] = j - i;
      for (uint t = i; t < j; ++t) { pairs[t] = op[t]; where[op[t]] = t; }
      ++ns; i = j;
    }
    nslots[0] = ns;
  }
}

struct TfDtNormArgs { uint dim, rows; float eps; };
struct TfDtPostArgs { uint dim, rows, topk; };

inline float dt_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int dt_log2c(float v) { const uint b = as_type<uint>(v); return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0); }
inline uint dt_e4m3(float a) {
  uint b = as_type<uint>(a); b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float dt_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }
inline bfloat4 dt_actq4(float4 v) {
  float m = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
  m = max(m, simd_shuffle_xor(m, 1u)); m = max(m, simd_shuffle_xor(m, 2u)); m = max(m, simd_shuffle_xor(m, 4u));
  uint bad = uint(!isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w));
  bad |= simd_shuffle_xor(bad, 1u); bad |= simd_shuffle_xor(bad, 2u); bad |= simd_shuffle_xor(bad, 4u);
  if (bad != 0u) return bfloat4(bfloat(NAN));
  const int e = dt_log2c(max(m, 1e-4f) * (1.0f / 448.0f));
  const float inv = dt_pow2(-e), sc = dt_pow2(e); float4 r;
  r.x = dt_e4m3v(dt_e4m3(min(fabs(v.x) * inv, 448.0f))) * sc; r.x = signbit(v.x) ? -r.x : r.x;
  r.y = dt_e4m3v(dt_e4m3(min(fabs(v.y) * inv, 448.0f))) * sc; r.y = signbit(v.y) ? -r.y : r.y;
  r.z = dt_e4m3v(dt_e4m3(min(fabs(v.z) * inv, 448.0f))) * sc; r.z = signbit(v.z) ? -r.z : r.z;
  r.w = dt_e4m3v(dt_e4m3(min(fabs(v.w) * inv, 448.0f))) * sc; r.w = signbit(v.w) ? -r.w : r.w;
  return bfloat4(r);
}

// 1024T bfloat4-vectorized register-only prenorm (128B TGSM, 1 barrier, 2 iters for dim<=8192).
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_dsv41_prenorm_turbo(
    const device bfloat* X [[buffer(0)]], const device float* PRE [[buffer(1)]], const device float* Wt [[buffer(2)]],
    device bfloat* H [[buffer(3)]], device bfloat* HN [[buffer(4)]], device bfloat* HQ [[buffer(5)]],
    constant TfDtNormArgs& a [[buffer(6)]], uint r [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  if (r >= a.rows) return;
  threadgroup float part[32];
  const device bfloat* x = X + ulong(r) * 4u * a.dim; const device float* p = PRE + r * 4u;
  const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
  float4 ys[2]; float ss = 0.0f;
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint d4 = (j * 1024u + t) * 4u;
    if (d4 < a.dim) {
      const float4 x0 = float4(*(const device bfloat4*)(x + d4)), x1 = float4(*(const device bfloat4*)(x + a.dim + d4));
      const float4 x2 = float4(*(const device bfloat4*)(x + 2u * a.dim + d4)), x3 = float4(*(const device bfloat4*)(x + 3u * a.dim + d4));
      const bfloat4 yb = bfloat4(((p0 * x0 + p1 * x1) + p2 * x2) + p3 * x3);
      *(device bfloat4*)(H + ulong(r) * a.dim + d4) = yb;
      const float4 y = float4(yb); ys[j] = y; ss += dot(y, y);
    } else ys[j] = float4(0.0f);
  }
  ss = simd_sum(ss); if (lane == 0u) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::rsqrt(simd_sum(part[lane]) / float(a.dim) + a.eps);
  _Pragma("clang loop unroll(full)") for (uint j = 0u; j < 2u; ++j) {
    const uint d4 = (j * 1024u + t) * 4u;
    if (d4 < a.dim) {
      const bfloat4 hn = bfloat4(*(const device float4*)(Wt + d4) * (ys[j] * inv));
      *(device bfloat4*)(HN + ulong(r) * a.dim + d4) = hn; *(device bfloat4*)(HQ + ulong(r) * a.dim + d4) = dt_actq4(float4(hn));
    }
  }
}

// Vectorized bfloat4 combpost (routed sum + shared + hc_post, 4 elements/thread).
[[kernel, max_total_threads_per_threadgroup(64)]] void tf_dsv41_combpost_turbo(
    const device bfloat* OUT [[buffer(0)]], const device uint* WHERE [[buffer(1)]], const device float* WTS [[buffer(2)]],
    const device bfloat* SH [[buffer(3)]], device bfloat* B [[buffer(4)]], const device bfloat* RES [[buffer(5)]],
    const device float* POST [[buffer(6)]], const device float* COMB [[buffer(7)]], device bfloat* Y [[buffer(8)]],
    device float* YR [[buffer(9)]], constant TfDtPostArgs& a [[buffer(10)]], uint2 g [[thread_position_in_grid]]) {
  const uint d4 = g.x * 4u, r = g.y;
  if (d4 >= a.dim || r >= a.rows) return;
  float4 acc = float4(0.0f);
  for (uint k = 0u; k < a.topk; ++k) {
    const uint p = WHERE[r * a.topk + k];
    if (p != 0xFFFFFFFFu) acc = fma(float4(WTS[r * a.topk + k]), float4(*(const device bfloat4*)(OUT + ulong(p) * a.dim + d4)), acc);
  }
  const ulong at = ulong(r) * a.dim + d4; *(device float4*)(YR + at) = acc;
  const bfloat4 bv = bfloat4(acc + float4(*(const device bfloat4*)(SH + at))); *(device bfloat4*)(B + at) = bv;
  const float4 b = float4(bv);
  const device bfloat* res = RES + ulong(r) * 4u * a.dim + d4;
  const float4 r0 = float4(*(const device bfloat4*)(res)), r1 = float4(*(const device bfloat4*)(res + a.dim));
  const float4 r2 = float4(*(const device bfloat4*)(res + 2u * a.dim)), r3 = float4(*(const device bfloat4*)(res + 3u * a.dim));
  const device float* c = COMB + r * 16u;
  for (uint k = 0u; k < 4u; ++k) {
    const float4 mm = ((c[k] * r0 + c[4u + k] * r1) + c[8u + k] * r2) + c[12u + k] * r3;
    *(device bfloat4*)(Y + ulong(r) * 4u * a.dim + k * a.dim + d4) = bfloat4(POST[r * 4u + k] * b + mm);
  }
}

struct TfDtMvArgs { uint k, n, rows; };

// Coalesced uint4 BF16 decode matvec: 4 cols/TG (large N) and 4-SG K-split 1 col/TG (small N <= 1024).
template <typename T, uint RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_bf16_mv_turbo(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]], device T* Y [[buffer(2)]],
    constant TfDtMvArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 4u + sg, r0 = tg.y * RB;
  if (n >= a.n || r0 >= a.rows) return;
  const uint nr = min(RB, a.rows - r0), k8 = a.k >> 3u;
  const device uint4* Wn = W + ulong(n) * k8;
  float acc[RB]; _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) acc[r] = 0.0f;
  for (uint i = lane; i < k8; i += 32u) {
    const uint4 wv = Wn[i]; const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) {
      const uint4 xv = X[ulong(r0 + min(r, nr - 1u)) * k8 + i];
      acc[r] += dot(float4(as_type<bfloat4>(xv.xy)), w0) + dot(float4(as_type<bfloat4>(xv.zw)), w1);
    }
  }
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) {
    const float v = simd_sum(acc[r]);
    if (lane == 0u && r < nr) Y[ulong(r0 + r) * a.n + n] = T(v);
  }
}

template <typename T, uint RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_bf16_mv_ks4(
    const device uint4* X [[buffer(0)]], const device uint4* W [[buffer(1)]], device T* Y [[buffer(2)]],
    constant TfDtMvArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x, r0 = tg.y * RB;
  if (n >= a.n || r0 >= a.rows) return;
  const uint nr = min(RB, a.rows - r0), k8 = a.k >> 3u;
  const device uint4* Wn = W + ulong(n) * k8;
  float acc[RB]; _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) acc[r] = 0.0f;
  for (uint i = sg * 32u + lane; i < k8; i += 128u) {
    const uint4 wv = Wn[i]; const float4 w0 = float4(as_type<bfloat4>(wv.xy)), w1 = float4(as_type<bfloat4>(wv.zw));
    _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) {
      const uint4 xv = X[ulong(r0 + min(r, nr - 1u)) * k8 + i];
      acc[r] += dot(float4(as_type<bfloat4>(xv.xy)), w0) + dot(float4(as_type<bfloat4>(xv.zw)), w1);
    }
  }
  threadgroup float red[RB][4];
  _Pragma("clang loop unroll(full)") for (uint r = 0u; r < RB; ++r) { const float v = simd_sum(acc[r]); if (lane == 0u) red[r][sg] = v; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < nr) Y[ulong(r0 + lane) * a.n + n] = T((red[lane][0] + red[lane][1]) + (red[lane][2] + red[lane][3]));
}

#define TF_DT_MV(T, TN, RB) \
  template [[host_name("tf_dsv41_bf16_mv_" TN "_r" #RB)]] [[kernel]] decltype(tf_dsv41_bf16_mv_turbo<T, RB>) tf_dsv41_bf16_mv_turbo<T, RB>; \
  template [[host_name("tf_dsv41_bf16_mv_ks4_" TN "_r" #RB)]] [[kernel]] decltype(tf_dsv41_bf16_mv_ks4<T, RB>) tf_dsv41_bf16_mv_ks4<T, RB>;
TF_DT_MV(float, "f32", 1) TF_DT_MV(float, "f32", 2) TF_DT_MV(float, "f32", 4) TF_DT_MV(float, "f32", 8)
TF_DT_MV(bfloat, "bf16", 1) TF_DT_MV(bfloat, "bf16", 2) TF_DT_MV(bfloat, "bf16", 4) TF_DT_MV(bfloat, "bf16", 8)
