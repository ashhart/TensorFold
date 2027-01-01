
// bf16(silu(g) * u): q27_mlp's fp32 math and one rounding, run where tf_sq_scalar stages an input.
inline float tf_sq_glu_act(float g, float u) { return float(bfloat(g / (1.0f + metal::exp(-g)) * u)); }

// tf_sq_scalar whose staged inputs are silu(gate) * up read from a fused gate|up row (row stride 2K).
template <int S, int NR, int XB, int RS>
[[kernel]] void tf_sq_glu(const device uint4* GATE [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          const device uint4* UP [[buffer(6)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int XP = 76;  // floats a staged group: 64 inputs, 8 word sums, pad (bank spread)
  constexpr int SLOTS = 32 / S;
  threadgroup float xs[RS * XB * XP];
  const int K = a.K, N = a.N, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int tid = int(sgi) * 32 + int(lane);
  const int c = int(lane) % S;
  const int n0 = (int(tg.x) * SGS + int(sgi)) * (SLOTS * NR) + int(lane) / S;
  const device uint4* wr[NR];
  const device bfloat* sr[NR];
  const device bfloat* br[NR];
  float acc[NR][RS];
  for (int u = 0; u < NR; u++) {
    const int nn = min(n0 + SLOTS * u, N - 1);
    wr[u] = (const device uint4*)(W + size_t(nn) * (K / 8));
    sr[u] = SC + size_t(nn) * G;
    br[u] = BI + size_t(nn) * G;
    for (int r = 0; r < RS; r++) acc[u][r] = 0.0f;
  }
  uint4 nw[NR][2];
  for (int u = 0; u < NR; u++)
    for (int h = 0; h < 2; h++) nw[u][h] = c < G ? wr[u][2 * c + h] : uint4(0);
  for (int b0 = 0; b0 < G; b0 += XB) {
    const int nbk = min(XB, G - b0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < RS * nbk * 8; idx += SGS * 32) {
      const int r = RS == 1 ? 0 : idx / (nbk * 8);
      const int gl = (RS == 1 ? idx : idx - r * (nbk * 8)) / 8, j = idx % 8;
      const uint4 vg = GATE[size_t(r) * (K / 4) + 8 * (b0 + gl) + j];
      const uint4 vu = UP[size_t(r) * (K / 4) + 8 * (b0 + gl) + j];
      threadgroup float* xr = xs + r * (XB * XP) + gl * XP;
      float hv[8];
      for (int e = 0; e < 8; e++) {
        hv[e] = tf_sq_glu_act(tf_sq_bf8(vg, e), tf_sq_bf8(vu, e));
        xr[8 * e + j] = hv[e] * tf_sq_pre(e);
      }
      float t = hv[0];
      for (int e = 1; e < 8; e++) t = fma(hv[e], one, t);
      xr[64 + j] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = b0 + c; g < b0 + nbk; g += S) {
      uint4 wv[NR][2];
      for (int u = 0; u < NR; u++)
        for (int h = 0; h < 2; h++) wv[u][h] = nw[u][h];
      if (g + S < G)
        for (int u = 0; u < NR; u++)
          for (int h = 0; h < 2; h++) nw[u][h] = wr[u][2 * (g + S) + h];
      float xsum[RS];
      float P[NR][RS];
      for (int r = 0; r < RS; r++) {
        const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP;
        const float4 p0 = *(const threadgroup float4*)(xg + 64);
        const float4 p1 = *(const threadgroup float4*)(xg + 68);
        xsum[r] = fma(fma(p0.w, one, p0.z), one, fma(p0.y, one, p0.x));
        xsum[r] = fma(fma(fma(p1.w, one, p1.z), one, fma(p1.y, one, p1.x)), one, xsum[r]);
        for (int u = 0; u < NR; u++) P[u][r] = 0.0f;
      }
      for (int s = 0; s < 8; s++) {
        float xq[RS][8];
        for (int r = 0; r < RS; r++) {
          const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP + 8 * s;
          const float4 lo = *(const threadgroup float4*)(xg), hi = *(const threadgroup float4*)(xg + 4);
          xq[r][0] = lo.x; xq[r][1] = lo.y; xq[r][2] = lo.z; xq[r][3] = lo.w;
          xq[r][4] = hi.x; xq[r][5] = hi.y; xq[r][6] = hi.z; xq[r][7] = hi.w;
        }
        for (int u = 0; u < NR; u++)
          for (int i = 0; i < 8; i++) {
            const float q = float(wv[u][i / 4][i % 4] & (0xFu << (4 * s)));
            for (int r = 0; r < RS; r++) P[u][r] = fma(xq[r][i], q, P[u][r]);
          }
      }
      for (int u = 0; u < NR; u++) {
        const float sc = float(sr[u][g]), bi = float(br[u][g]);
        for (int r = 0; r < RS; r++) {
          acc[u][r] = fma(sc, P[u][r], acc[u][r]);
          acc[u][r] = fma(bi, xsum[r], acc[u][r]);
        }
      }
    }
  }
  for (int u = 0; u < NR; u++)
    for (int r = 0; r < RS; r++) {
      float v = acc[u][r];
      for (int m = 1; m < S; m <<= 1) v = fma(simd_shuffle_xor(v, ushort(m)), one, v);
      const int n = n0 + SLOTS * u;
      if (n < N && c == 0) OUT[size_t(r) * N + n] = bfloat(v);
    }
}

#define TF_SQ_GLU(S, NR, XB, RS) template [[host_name("tf_sq_glu_" #S "_" #NR "_" #RS)]] [[kernel]] decltype(tf_sq_glu<S, NR, XB, RS>) tf_sq_glu<S, NR, XB, RS>;
TF_SQ_GLU(8, 1, 32, 1) TF_SQ_GLU(8, 2, 32, 1) TF_SQ_GLU(8, 1, 16, 2) TF_SQ_GLU(8, 2, 16, 2)
TF_SQ_GLU(16, 1, 32, 1) TF_SQ_GLU(16, 2, 32, 1) TF_SQ_GLU(16, 1, 16, 2) TF_SQ_GLU(16, 2, 16, 2)
TF_SQ_GLU(32, 1, 32, 1) TF_SQ_GLU(32, 2, 32, 1) TF_SQ_GLU(32, 1, 32, 2) TF_SQ_GLU(32, 2, 32, 2)

// tf_sq_scalar staging a norm_xs RMSNorm row in place of X: bf16(w * (bf16(H + R) * rsqrt(mean(h^2) + eps))).
struct TfSqNrmArgs { int K, N, R; float one; uint shift; uint has_r; uint yn; uint w_ho; };
// norm_xs's exact reduction order: 16-elem fma chains, one simd_sum per virtual simdgroup, sequential partials.

template <int S, int NR, int XB, int RS>
[[kernel]] void tf_sq_nrm(const device uint4* H [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device bfloat* SC [[buffer(2)]],
                          const device bfloat* BI [[buffer(3)]],
                          constant TfSqNrmArgs& a [[buffer(4)]],
                          device bfloat* OUT [[buffer(5)]],
                          const device uint4* R_ [[buffer(6)]],
                          const device bfloat* Wt [[buffer(7)]],
                          const device float* EPS [[buffer(8)]],
                          device bfloat* HO [[buffer(9)]],
                          uint sgi [[simdgroup_index_in_threadgroup]],
                          uint sgs [[simdgroups_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr int XP = 76;
  constexpr int SLOTS = 32 / S;
  constexpr int MAX_VSG = 32;  // K <= 16384
  threadgroup float xs[RS * XB * XP];
  threadgroup float red[MAX_VSG];
  const int K = a.K, N = a.N, G = K / 64, SGS = int(sgs);
  const float one = a.one;
  const int tid = int(sgi) * 32 + int(lane);
  const int c = int(lane) % S;
  const int n0 = (int(tg.x) * SGS + int(sgi)) * (SLOTS * NR) + int(lane) / S;
  const int VT = K / 16, VSG = VT / 32;
  float inv[RS];
  // norm_xs's row reduction, once a row: this thread's virtual threads are lane + 32*(sgi + SGS*j).
  for (int r = 0; r < RS; r++) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; int(sgi) + SGS * j < VSG; j++) {
      const int vt = (int(sgi) + SGS * j) * 32 + int(lane);
      const size_t w0 = size_t(r) * (K / 8) + size_t(vt) * 2;
      const uint4 vh0 = H[w0], vh1 = H[w0 + 1];
      const uint4 vr0 = a.has_r ? R_[w0] : uint4(0), vr1 = a.has_r ? R_[w0 + 1] : uint4(0);
      const bool write_ho = a.w_ho != 0 && tg.x == 0;
      float ss = 0.0f;
      for (int e = 0; e < 8; e++) {
        const bfloat h = a.has_r ? bfloat(tf_sq_bf8(vh0, e) + tf_sq_bf8(vr0, e)) : bfloat(tf_sq_bf8(vh0, e));
        if (write_ho) HO[r * K + vt * 16 + e] = h;
        const float hv = float(h);
        ss = fma(hv, hv, ss);
      }
      for (int e = 0; e < 8; e++) {
        const bfloat h = a.has_r ? bfloat(tf_sq_bf8(vh1, e) + tf_sq_bf8(vr1, e)) : bfloat(tf_sq_bf8(vh1, e));
        if (write_ho) HO[r * K + vt * 16 + 8 + e] = h;
        const float hv = float(h);
        ss = fma(hv, hv, ss);
      }
      ss = simd_sum(ss);
      if (lane == 0) red[sgi + SGS * j] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int i = 0; i < VSG; i++) total += red[i];
    inv[r] = metal::rsqrt(total / float(K) + EPS[0]);
  }
  const device uint4* wr[NR];
  const device bfloat* sr[NR];
  const device bfloat* br[NR];
  float acc[NR][RS];
  for (int u = 0; u < NR; u++) {
    const int nn = min(n0 + SLOTS * u, N - 1);
    wr[u] = (const device uint4*)(W + size_t(nn) * (K / 8));
    sr[u] = SC + size_t(nn) * G;
    br[u] = BI + size_t(nn) * G;
    for (int r = 0; r < RS; r++) acc[u][r] = 0.0f;
  }
  uint4 nw[NR][2];
  for (int u = 0; u < NR; u++)
    for (int h = 0; h < 2; h++) nw[u][h] = c < G ? wr[u][2 * c + h] : uint4(0);
  for (int b0 = 0; b0 < G; b0 += XB) {
    const int nbk = min(XB, G - b0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int idx = tid; idx < RS * nbk * 8; idx += SGS * 32) {
      const int r = RS == 1 ? 0 : idx / (nbk * 8);
      const int gl = (RS == 1 ? idx : idx - r * (nbk * 8)) / 8, j = idx % 8;
      const size_t w = size_t(r) * (K / 8) + 8 * (b0 + gl) + j;
      const uint4 vh = H[w], vr = a.has_r ? R_[w] : uint4(0), vw = ((const device uint4*)Wt)[8 * (b0 + gl) + j];
      threadgroup float* xr = xs + r * (XB * XP) + gl * XP;
      float xv[8];
      for (int e = 0; e < 8; e++) {
        const float hv = a.has_r ? float(bfloat(tf_sq_bf8(vh, e) + tf_sq_bf8(vr, e))) : tf_sq_bf8(vh, e);
        const float gw = a.shift ? (1.0f + tf_sq_bf8(vw, e)) : tf_sq_bf8(vw, e);
        xv[e] = float(bfloat(gw * (hv * inv[r])));
        xr[8 * e + j] = xv[e] * tf_sq_pre(e);
      }
      float t = xv[0];
      for (int e = 1; e < 8; e++) t = fma(xv[e], one, t);
      xr[64 + j] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int g = b0 + c; g < b0 + nbk; g += S) {
      uint4 wv[NR][2];
      for (int u = 0; u < NR; u++)
        for (int h = 0; h < 2; h++) wv[u][h] = nw[u][h];
      if (g + S < G)
        for (int u = 0; u < NR; u++)
          for (int h = 0; h < 2; h++) nw[u][h] = wr[u][2 * (g + S) + h];
      float xsum[RS];
      float P[NR][RS];
      for (int r = 0; r < RS; r++) {
        const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP;
        const float4 p0 = *(const threadgroup float4*)(xg + 64);
        const float4 p1 = *(const threadgroup float4*)(xg + 68);
        xsum[r] = fma(fma(p0.w, one, p0.z), one, fma(p0.y, one, p0.x));
        xsum[r] = fma(fma(fma(p1.w, one, p1.z), one, fma(p1.y, one, p1.x)), one, xsum[r]);
        for (int u = 0; u < NR; u++) P[u][r] = 0.0f;
      }
      for (int s = 0; s < 8; s++) {
        float xq[RS][8];
        for (int r = 0; r < RS; r++) {
          const threadgroup float* xg = xs + r * (XB * XP) + (g - b0) * XP + 8 * s;
          const float4 lo = *(const threadgroup float4*)(xg), hi = *(const threadgroup float4*)(xg + 4);
          xq[r][0] = lo.x; xq[r][1] = lo.y; xq[r][2] = lo.z; xq[r][3] = lo.w;
          xq[r][4] = hi.x; xq[r][5] = hi.y; xq[r][6] = hi.z; xq[r][7] = hi.w;
        }
        for (int u = 0; u < NR; u++)
          for (int i = 0; i < 8; i++) {
            const float q = float(wv[u][i / 4][i % 4] & (0xFu << (4 * s)));
            for (int r = 0; r < RS; r++) P[u][r] = fma(xq[r][i], q, P[u][r]);
          }
      }
      for (int u = 0; u < NR; u++) {
        const float sc = float(sr[u][g]), bi = float(br[u][g]);
        for (int r = 0; r < RS; r++) {
          acc[u][r] = fma(sc, P[u][r], acc[u][r]);
          acc[u][r] = fma(bi, xsum[r], acc[u][r]);
        }
      }
    }
  }
  for (int u = 0; u < NR; u++)
    for (int r = 0; r < RS; r++) {
      float v = acc[u][r];
      for (int m = 1; m < S; m <<= 1) v = fma(simd_shuffle_xor(v, ushort(m)), one, v);
      const int n = n0 + SLOTS * u;
      if (n < N && c == 0) OUT[size_t(r) * a.yn + n] = bfloat(v);
    }
}

#define TF_SQ_NRM(S, NR, XB, RS) template [[host_name("tf_sq_nrm_" #S "_" #NR "_" #RS)]] [[kernel]] decltype(tf_sq_nrm<S, NR, XB, RS>) tf_sq_nrm<S, NR, XB, RS>;
TF_SQ_NRM(8, 1, 32, 1) TF_SQ_NRM(8, 2, 32, 1) TF_SQ_NRM(8, 1, 16, 2) TF_SQ_NRM(8, 2, 16, 2)
TF_SQ_NRM(16, 1, 32, 1) TF_SQ_NRM(16, 2, 32, 1) TF_SQ_NRM(16, 1, 16, 2) TF_SQ_NRM(16, 2, 16, 2)
TF_SQ_NRM(32, 1, 32, 1) TF_SQ_NRM(32, 2, 32, 1) TF_SQ_NRM(32, 1, 32, 2) TF_SQ_NRM(32, 2, 32, 2)
