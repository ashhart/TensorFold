// Single-dispatch batched QSA attention + output gate (exact 16-part merge order in TG/regs, 0-ULP exact).
struct Q4AttnBatchStream {
  const device bfloat* q;
  const device bfloat* kc;
  const device bfloat* vc;
  const device int32_t* ids;
  device bfloat* out;
  const device bfloat* gp;
  int rows, row0, ids_stride, pad;
  uint nk_sparse[8];
};

inline bfloat q4_batch_output_gate(float x, float g, int round_mid) {
  const float e = metal::precise::exp(round_mid != 0 ? -metal::abs(g) : (g < 0.0f ? 0.5f * g : -g));
  const float res = (round_mid != 0) ? (x * float(bfloat((g < 0.0f ? e : 1.0f) / (1.0f + e))))
      : ((g < 0.0f) ? (((x * e) * e) / (1.0f + e * e)) : (x * (1.0f / (1.0f + e))));
  return bfloat(res);
}

template <int HG_T>
inline void q4_attn_batch_body(
    const constant Q4AttnBatchStream* STREAMS, uint N_STREAMS, const constant float* SCALE, constant int4& GATE,
    uint g, uint lane, uint t, uint2 tg, threadgroup float (*ms)[8], threadgroup float (*ls)[8],
    threadgroup float (*tile)[8][256], threadgroup float (*pm_m)[16], threadgroup float (*pm_l)[16]) {
  constexpr int H = Q4_BATCH_H, KVH = Q4_BATCH_KVH, D = 256, P = 16, PER = D / 32, GROUPS = H / KVH / HG_T;
  const int kvh = int(tg.x) / GROUPS, h0 = kvh * (H / KVH) + (int(tg.x) % GROUPS) * HG_T, gr = int(tg.y);
  uint s = 0u;
  while (s + 1u < N_STREAMS && gr >= STREAMS[s].row0 + STREAMS[s].rows) ++s;
  const constant Q4AttnBatchStream& st = STREAMS[s];
  const int r = gr - st.row0;
  const uint packed = st.nk_sparse[r];
  const int n = int(packed & 0x7fffffffu);
  const bool sparse = (packed >> 31u) != 0u;
  const device bfloat* kb = st.kc + size_t(kvh) * D + lane * PER;
  const device bfloat* vb = st.vc + size_t(kvh) * D + lane * PER;
  const device int32_t* ids = st.ids + size_t(r) * st.ids_stride;
  const float scale = SCALE[0];
  float q[HG_T][PER], po[HG_T][P];
  for (int hh = 0; hh < HG_T; hh++) {
    const device bfloat* qp = st.q + (size_t(r) * H + h0 + hh) * D + lane * PER;
    const float4 q0 = float4(*(const device bfloat4*)(qp));
    const float4 q1 = float4(*(const device bfloat4*)(qp + 4));
    q[hh][0] = scale * q0.x; q[hh][1] = scale * q0.y; q[hh][2] = scale * q0.z; q[hh][3] = scale * q0.w;
    q[hh][4] = scale * q1.x; q[hh][5] = scale * q1.y; q[hh][6] = scale * q1.z; q[hh][7] = scale * q1.w;
  }
  const int d = int(t);
  for (int part = 0; part < P; part++) {
    const int lo = int((long(part) * n) / P), hi = int((long(part + 1) * n) / P);
    if (lo >= hi) {
      for (int hh = 0; hh < HG_T; hh++) {
        po[hh][part] = 0.0f;
        if (t == 0) { pm_m[hh][part] = -INFINITY; pm_l[hh][part] = 0.0f; }
      }
      continue;
    }
    float o[HG_T][PER], m[HG_T], l[HG_T];
    for (int hh = 0; hh < HG_T; hh++) {
      for (int i = 0; i < PER; i++) o[hh][i] = 0.0f;
      m[hh] = -INFINITY;
      l[hh] = 0.0f;
    }
    if (sparse) {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(ids[j]) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        const float k[PER] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v[PER] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int hh = 0; hh < HG_T; hh++) {
          float sc = 0.0f;
          for (int i = 0; i < PER; i++) sc = fma(q[hh][i], k[i], sc);
          sc = simd_sum(sc);
          const float mn = metal::max(m[hh], sc), f = metal::exp(m[hh] - mn), e = metal::exp(sc - mn);
          l[hh] = fma(l[hh], f, e);
          for (int i = 0; i < PER; i++) o[hh][i] = fma(e, v[i], o[hh][i] * f);
          m[hh] = mn;
        }
      }
    } else {
      for (int j = lo + int(g); j < hi; j += 8) {
        const size_t key = size_t(j) * KVH * D;
        const float4 k0 = float4(*(const device bfloat4*)(kb + key));
        const float4 k1 = float4(*(const device bfloat4*)(kb + key + 4));
        const float4 v0 = float4(*(const device bfloat4*)(vb + key));
        const float4 v1 = float4(*(const device bfloat4*)(vb + key + 4));
        const float k[PER] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        const float v[PER] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        for (int hh = 0; hh < HG_T; hh++) {
          float sc = 0.0f;
          for (int i = 0; i < PER; i++) sc = fma(q[hh][i], k[i], sc);
          sc = simd_sum(sc);
          const float mn = metal::max(m[hh], sc), f = metal::exp(m[hh] - mn), e = metal::exp(sc - mn);
          l[hh] = fma(l[hh], f, e);
          for (int i = 0; i < PER; i++) o[hh][i] = fma(e, v[i], o[hh][i] * f);
          m[hh] = mn;
        }
      }
    }
    if (lane == 0) for (int hh = 0; hh < HG_T; hh++) { ms[hh][g] = m[hh]; ls[hh][g] = l[hh]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hh = 0; hh < HG_T; hh++) {
      const int tb = (HG_T > 1) ? (hh & 1) : 0;
      float top = -INFINITY;
      for (int k = 0; k < 8; k++) top = metal::max(top, ms[hh][k]);
      const float mine = m[hh] == -INFINITY ? 0.0f : metal::exp(m[hh] - top);
      for (int i = 0; i < PER; i++) tile[tb][g][lane * PER + i] = o[hh][i] * mine;
      if (t == 0) {
        float total = 0.0f;
        for (int k = 0; k < 8; k++) total += ms[hh][k] == -INFINITY ? 0.0f : ls[hh][k] * metal::exp(ms[hh][k] - top);
        pm_m[hh][part] = top;
        pm_l[hh][part] = total;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float acc = 0.0f;
      for (int k = 0; k < 8; k++) acc += tile[tb][k][d];
      po[hh][part] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int hh = 0; hh < HG_T; hh++) {
    float top = -INFINITY;
    for (int k = 0; k < P; k++) top = metal::max(top, pm_m[hh][k]);
    float total = 0.0f, acc = 0.0f;
    for (int k = 0; k < P; k++) {
      const float mk = pm_m[hh][k];
      const float w = mk == -INFINITY ? 0.0f : metal::exp(mk - top);
      total = fma(pm_l[hh][k], w, total);
      acc = fma(po[hh][k], w, acc);
    }
    const int h = h0 + hh;
    const size_t q4_at = (size_t(r) * H + h) * D + d;
    if (GATE.y != 0) {
      const float xv = float(bfloat(acc / total));
      const float gv = float(st.gp[size_t(r) * GATE.x + h * 2 * D + D + d]);
      st.out[q4_at] = q4_batch_output_gate(xv, gv, GATE.z);
    } else {
      st.out[q4_at] = bfloat(acc / total);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_batch_p16(
    const constant Q4AttnBatchStream* STREAMS [[buffer(0)]], constant uint& N_STREAMS [[buffer(1)]],
    const constant float* SCALE [[buffer(2)]], constant int4& GATE [[buffer(3)]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int HG = Q4_BATCH_HG;
  constexpr int TB = HG > 1 ? 2 : 1;
  threadgroup float ms[HG][8], ls[HG][8], tile[TB][8][256], pm_m[HG][16], pm_l[HG][16];
  q4_attn_batch_body<HG>(STREAMS, N_STREAMS, SCALE, GATE, g, lane, t, tg, ms, ls, tile, pm_m, pm_l);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_attn_batch_h1(
    const constant Q4AttnBatchStream* STREAMS [[buffer(0)]], constant uint& N_STREAMS [[buffer(1)]],
    const constant float* SCALE [[buffer(2)]], constant int4& GATE [[buffer(3)]],
    uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup float ms[1][8], ls[1][8], tile[1][8][256], pm_m[1][16], pm_l[1][16];
  q4_attn_batch_body<1>(STREAMS, N_STREAMS, SCALE, GATE, g, lane, t, tg, ms, ls, tile, pm_m, pm_l);
}
