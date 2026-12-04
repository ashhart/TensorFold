// Chunk operand preparation for Thor GDN (included by thor_gdn.cu).
namespace tg {
#if TF_TG_TC
template <bool SERVED, bool TR, int NV_ = NV>
__device__ __forceinline__ void prep_chunk(const Args& A, unsigned char* sm, int s, int r0, int n, int hv, int p, const Ts<TR>& ts,
                                           uint32_t& gab, float ea, float dtb) {
  const int hk = hv / (NV_ / NK), warp = p >> 5, lane = p & 31;
  unsigned char* st = sm + s * STG;
  float* lam = reinterpret_cast<float*>(sm + SM);
  float* cum = lam + 64;
  float* bet = lam + 128;
  float* g63 = lam + 256;  // [2], a stage each
  // gates: lam = log g = -exp(A_log) softplus(a + dt_bias) (served) or log g (tests); beta = bf16(sigmoid(b))
  if (p < CH) {
    float l = 0.0f, b = 0.0f;
    if (p < n) {
      const int r = r0 + p;
      if constexpr (SERVED) {
        l = -ea * softplusf_(bhi(gab) + dtb);  // ea = expf(a_log), dtb = dt_bias: the head's, once a call
        b = bf(sigmoidf_(blo(gab)));
      } else {
        const float gg = A.g[(size_t)r * NV_ + hv];
        l = gg > 0.0f ? fmaxf(logf(gg), -80.0f) : -80.0f;
        b = A.beta[(size_t)r * NV_ + hv];
      }
    }
    lam[p] = l;
    bet[p] = b;
    if constexpr (SERVED) gab = gates_load<NV_>(A, r0 + CH, p, hv);  // the next chunk's, in flight until then
  }
  ts.at(2);
  if constexpr (SERVED) {
    if (p < CH) asm volatile("bar.sync 3, 64;\n" ::: "memory");  // warps 4-5's gates in lam / bet before their cumsum
  } else {
    prep_bar();
  }
  ts.at(3);
  if (p == 0) {
    float a = 0.0f;
    for (int j = 0; j < CH; ++j) {
      a += lam[j];
      cum[j] = a;
    }
    g63[s] = expf(a);
  }
  ts.at(4);
  // front: q, k (bf16 conv bits, normed below) in AM / KR rows, v into V^T (fp16)
  if constexpr (SERVED) {
    front_v(A, sm, st, p, n, hv, su32(sm + SM + 4 * 64 * 4 + 16 + 8 * (8 + s)), (uint32_t)(r0 / CH >> 1) & 1, ts);
    bar_wait(su32(sm + SM + 4 * 64 * 4 + 16 + 6 * 8), (uint32_t)(r0 / CH) & 1);  // q / k rows in AM / KR
    ts.at(18);
  } else {
    for (int t = p; t < CH * DV; t += NPREP) {  // v (tests): fp16 into V^T
      const int j = t / DV, dv = t % DV;
      const float x = j < n ? A.v[((size_t)(r0 + j) * NV_ + hv) * DV + dv] : 0.0f;
      *reinterpret_cast<__half*>(st + VT + off(128, dv, j)) = __float2half_rn(x);
    }
  }
  ts.at(5);
  prep_bar();
  ts.at(6);
  // norms, then fp16: q -> AM (unscaled, for Q K^T) and Q~ = gam_j q -> B1 rows 64 + j; k -> KR and
  // K~^T[dk][j] = exp(Lam_63 - Lam_j) k. Served: a warp an 8-row block (rows 8 warp ..), q then k, by ldmatrix / stmatrix
  // (lane l: row 8 warp + (l >> 2), channels 8 c + 2 (l & 3) and + 1 of the 16 chunks c); the sum is fn_gdn_front's, bit
  // for bit: lane L of its warp summed channels 4L..4L+3 in order (here the even lane l holds the first
  // pair of chunk c and its odd neighbour the second, L = 2c + ((l >> 1) & 1)), then the xor tree over L (16, 8, 4, 2:
  // over c inside the lane; 1: across lanes l ^ 2); odd lanes take the even lane's sum.
  if constexpr (SERVED) {
    const int jr = 8 * warp + (lane >> 2);
    const float gj = expf(cum[jr]), rj = expf(cum[CH - 1] - cum[jr]);
    const uint32_t b1 = su32(st + B1), kt = su32(st + KT);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {  // q, then k
      const uint32_t bb = su32(sm + (isk ? KR : AM));
      uint32_t r[16];
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * warp + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) r[4 * t4 + m] = q4[m];
      }
      float s[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, r[c], 1);
        float x = __fmul_rn(blo(r[c]), blo(r[c]));
        x = __fmaf_rn(bhi(r[c]), bhi(r[c]), x);
        x = __fmaf_rn(blo(o), blo(o), x);
        s[c] = __fmaf_rn(bhi(o), bhi(o), x);
      }
#pragma unroll
      for (int h = 8; h; h >>= 1)
#pragma unroll
        for (int c = 0; c < h; ++c) s[c] = __fadd_rn(s[c], s[c + h]);
      float ss = __fadd_rn(s[0], __shfl_xor_sync(0xffffffffu, s[0], 2));
      ss = __shfl_sync(0xffffffffu, ss, lane & ~1);
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));
      const float f = isk ? rj : gj;
      uint32_t pl[16], sc[16];
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        const float a = blo(r[c]) * inv, b = bhi(r[c]) * inv;
        pl[c] = h2(a, b);
        sc[c] = h2(a * f, b * f);
      }
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
        stsm4(bb + rsw(row, ch), pl[4 * t4], pl[4 * t4 + 1], pl[4 * t4 + 2], pl[4 * t4 + 3]);
        if (!isk) {
          stsm4(b1 + off(128, 64 + row, ch), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
        } else {  // stored transposed: row ch + (lane & 7) of K~^T gets the block's 8 rows j
          stsm4t(kt + off(128, ch + (lane & 7), 8 * warp), sc[4 * t4], sc[4 * t4 + 1], sc[4 * t4 + 2], sc[4 * t4 + 3]);
        }
      }
    }
  } else
  for (int task = warp; task < 2 * CH; task += NPREP / 32) {
    const int j = task >> 1, isk = task & 1;
    float v4[4];
    {
      const float* src = (isk ? A.k : A.q) + ((size_t)(r0 + j) * NK + hk) * DK + lane * 4;
#pragma unroll
      for (int i = 0; i < 4; ++i) v4[i] = j < n ? src[i] : 0.0f;
    }
    const uint2 plain = make_uint2(h2(v4[0], v4[1]), h2(v4[2], v4[3]));
    *reinterpret_cast<uint2*>(sm + (isk ? KR : AM) + rsw(j, lane * 4)) = plain;
    if (!isk) {
      const float gj = expf(cum[j]);
      *reinterpret_cast<uint2*>(st + B1 + off(128, 64 + j, lane * 4)) =
          make_uint2(h2(v4[0] * gj, v4[1] * gj), h2(v4[2] * gj, v4[3] * gj));
    } else {
      const float rj = expf(cum[CH - 1] - cum[j]);
#pragma unroll
      for (int i = 0; i < 4; ++i) *reinterpret_cast<__half*>(st + KT + off(128, lane * 4 + i, j)) = __float2half_rn(v4[i] * rj);
    }
  }
  ts.at(7);
  prep_bar();
  ts.at(8);
  // K K^T and Q K^T: rows 16 (warp & 3) .. + 15, columns 32 (warp >> 2) .. + 31, K = 128, both products a warp (A and P
  // then share each exp)
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int i = 0; i < 4; ++i) ack[nt][i] = acq[nt][i] = 0.0f;
  const int j0 = 16 * (warp & 3), i0 = 32 * (warp >> 2);
  const uint32_t qbase = su32(sm + AM), kbase = su32(sm + KR);
  const int mi = lane >> 3, mr = lane & 7;
#pragma unroll
  for (int ks = 0; ks < 8; ++ks) {
    uint32_t ak[4], aq[4];
    ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
    ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
    for (int np = 0; np < 2; ++np) {  // two n-tiles (i, i + 8) a load
      uint32_t b[4];
      ldsm4(b, kbase + rsw(i0 + 16 * np + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[2 * np], ak, b[0], b[1]);
      hmma(ack[2 * np + 1], ak, b[2], b[3]);
      hmma(acq[2 * np], aq, b[0], b[1]);
      hmma(acq[2 * np + 1], aq, b[2], b[3]);
    }
  }
  ts.at(9);
  prep_bar();  // every q / k read before A overwrites AM
  ts.at(10);
  {
    const int g = lane >> 2, t4 = lane & 3;
    float* am = reinterpret_cast<float*>(sm + AM);
    const float cj[2] = {cum[j0 + g], cum[j0 + g + 8]}, bj[2] = {bet[j0 + g], bet[j0 + g + 8]};
    float ci[8], av[4][4], pv[4][4];
#pragma unroll
    for (int m = 0; m < 8; ++m) ci[m] = cum[i0 + 8 * (m >> 1) + 2 * t4 + (m & 1)];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int j = j0 + g + (e >> 1) * 8, i = i0 + 8 * nt + 2 * t4 + (e & 1);
        const float ex = expf(fminf(cj[e >> 1] - ci[2 * nt + (e & 1)], 0.0f));  // Lam is non-increasing: the same input where i <= j
        const float rt = i <= j ? ex : 0.0f;
        av[nt][e] = i < j ? bj[e >> 1] * rt * ack[nt][e] : 0.0f;
        pv[nt][e] = rt * acq[nt][e];
      }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = j0 + g + 8 * h, i = i0 + 8 * nt + 2 * t4;
        *reinterpret_cast<float2*>(am + j * 64 + i) = make_float2(av[nt][2 * h], av[nt][2 * h + 1]);
        *reinterpret_cast<uint32_t*>(st + PM + off(64, j, i)) = h2(pv[nt][2 * h], pv[nt][2 * h + 1]);
      }
  }
  ts.at(11);
  prep_bar();
  ts.at(12);
  // T = (I + A)^-1 (fp32) in 16 x 16 blocks, in place over A: the diagonal blocks by forward substitution (thread p < 64:
  // column p & 15 of block p >> 4), then block rows I = 1..3 on all prep threads (element (p >> 4, p & 15) of a block):
  // M_IJ = sum_{J <= K < I} A_IK T_KJ (scratch in TG, written after T), T_IJ = -T_II M_IJ
  {
    float* am = reinterpret_cast<float*>(sm + AM);
    float* mt = reinterpret_cast<float*>(sm + TG);
    float x[16];
    const int ob = 16 * (p >> 4), ci = p & 15;
    if (p < CH) {
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = l == ci ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(am + (ob + j) * 64 + ob + l);
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(am[(ob + j) * 64 + ob + l], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
    }
    ts.at(19);
    prep_bar();
    if (p < CH) {
#pragma unroll
      for (int j = 0; j < 16; ++j) am[(ob + j) * 64 + ob + ci] = x[j];
    }
    prep_bar();
    ts.at(20);
    const int r = p >> 4, c = p & 15;
#pragma unroll
    for (int I = 1; I < 4; ++I) {
      float m[3];
#pragma unroll
      for (int J = 0; J < I; ++J) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int K = J; K < I; ++K)
#pragma unroll
          for (int k = 0; k < 16; k += 4) {
            const float4 a4 = *reinterpret_cast<const float4*>(am + (16 * I + r) * 64 + 16 * K + k);
            s0 = fmaf(a4.x, am[(16 * K + k) * 64 + 16 * J + c], s0);
            s1 = fmaf(a4.y, am[(16 * K + k + 1) * 64 + 16 * J + c], s1);
            s2 = fmaf(a4.z, am[(16 * K + k + 2) * 64 + 16 * J + c], s2);
            s3 = fmaf(a4.w, am[(16 * K + k + 3) * 64 + 16 * J + c], s3);
          }
        m[J] = (s0 + s1) + (s2 + s3);
      }
#pragma unroll
      for (int J = 0; J < I; ++J) mt[(16 * J + r) * 16 + c] = m[J];
      prep_bar();
#pragma unroll
      for (int J = 0; J < I; ++J) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; k += 4) {
          const float4 t4 = *reinterpret_cast<const float4*>(am + (16 * I + r) * 64 + 16 * I + k);
          s0 = fmaf(t4.x, mt[(16 * J + k) * 16 + c], s0);
          s1 = fmaf(t4.y, mt[(16 * J + k + 1) * 16 + c], s1);
          s2 = fmaf(t4.z, mt[(16 * J + k + 2) * 16 + c], s2);
          s3 = fmaf(t4.w, mt[(16 * J + k + 3) * 16 + c], s3);
        }
        m[J] = -((s0 + s1) + (s2 + s3));
      }
#pragma unroll
      for (int J = 0; J < I; ++J) am[(16 * I + r) * 64 + 16 * J + c] = m[J];
      prep_bar();
    }
    ts.at(21);
    // T diag(beta) -> TB, T diag(beta gam) -> TG (fp16): thread p: column p & 63, rows 16 (p >> 6) ..
    const int i = p & 63, jb = 16 * (p >> 6);
    const float bi = bet[i], bgi = bi * expf(cum[i]);
    float tv[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) tv[j] = am[(jb + j) * 64 + i];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      *reinterpret_cast<__half*>(st + TB + off(64, jb + j, i)) = __float2half_rn(tv[j] * bi);
      *reinterpret_cast<__half*>(sm + TG + off(64, jb + j, i)) = __float2half_rn(tv[j] * bgi);
    }
  }
  ts.at(13);
  prep_bar();
  ts.at(14);
  // W = T diag(beta gam) K (warp: rows 16 (warp & 3) .. + 15, dk 64 (warp >> 2) .. + 63, K = 64), -W into B1 rows 0-63
  {
    float w[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
    const int dk0 = 64 * (warp >> 2);
    const uint32_t tbase = su32(sm + TG);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint32_t a[4];
      ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
      for (int np = 0; np < 4; ++np) {
        uint32_t b[4];  // B[i][dk] = k rows: matrices (k, n) = (i 0-7, dk0), (i 8-15, dk0), (i 0-7, dk0 + 8), (i 8-15, dk0 + 8)
        ldsm4t(b, kbase + rsw(16 * ks + (mi & 1) * 8 + mr, dk0 + 16 * np + (mi >> 1) * 8));
        hmma(w[2 * np], a, b[0], b[1]);
        hmma(w[2 * np + 1], a, b[2], b[3]);
      }
    }
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int j = j0 + g + 8 * h, dk = dk0 + 8 * nt + 2 * t4;
        *reinterpret_cast<uint32_t*>(st + B1 + off(128, j, dk)) = h2(-w[nt][2 * h], -w[nt][2 * h + 1]);
      }
  }
  proxy_fence();
  ts.at(15);
  prep_bar();
  ts.at(16);
}
#endif
}  // namespace tg
