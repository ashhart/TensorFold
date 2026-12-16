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

// -----------------------------------------------------------------------------
// Stage 1: L2-Hot Macro-Strip WY Prep (tf_thor_gdn_wy_prep_strip_v32[_tf1])
// Grid = (strip_chunks, 16), Block = 256 (8 warps), SMEM = 55,808 B (4 CTAs/SM = 80 CTAs/wave!).
// Fuses Q/K/V 4-tap causal conv + SiLU + hardware bf2_pack + L2 norm, upper-tri-skipped K@K^T & Q@K^T,
// packed lower-tri A0/A1 (10 blocks each), 3-wave balanced TF32 mma.sync T = (I + A)^-1,
// bank-free STS.32 TB/TG, lower-tri W = TG @ K, emitting exact tcgen05 layouts to L2-hot strip scratch.
// -----------------------------------------------------------------------------
__device__ __forceinline__ constexpr int tri_blk(int I, int J) { return ((I * (I + 1)) >> 1) + J; }

// XOR-swizzled 16x16 f32 scratch addressing (256 floats = 1,024 B/slot):
// Preserves 8-byte float2 contiguity/alignment for even c AND gives 0 bank conflicts on both row STS.64 and col LDS.32!
__device__ __forceinline__ int m_off(int r, int c) { return (r << 4) + (c ^ ((r & 3) << 2)); }

template <bool TF32_1TERM>
__device__ __forceinline__ void matmul16x16_tf32_acc(float (&c)[2][4], const float* A, const float* B, int sA, int sB,
                                                     int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int k0 = 8 * ks;
    if constexpr (TF32_1TERM) {
      const uint32_t a0 = to_tf32(A[g * sA + k0 + t4]);
      const uint32_t a1 = to_tf32(A[(g + 8) * sA + k0 + t4]);
      const uint32_t a2 = to_tf32(A[g * sA + k0 + t4 + 4]);
      const uint32_t a3 = to_tf32(A[(g + 8) * sA + k0 + t4 + 4]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        const uint32_t b0 = to_tf32(B[(k0 + t4) * sB + n0 + g]);
        const uint32_t b1 = to_tf32(B[(k0 + t4 + 4) * sB + n0 + g]);
        mma_tf32(c[nt], a0, a1, a2, a3, b0, b1);
      }
    } else {
      uint32_t ah[4], al[4];
      split_tf32(A[g * sA + k0 + t4], ah[0], al[0]);
      split_tf32(A[(g + 8) * sA + k0 + t4], ah[1], al[1]);
      split_tf32(A[g * sA + k0 + t4 + 4], ah[2], al[2]);
      split_tf32(A[(g + 8) * sA + k0 + t4 + 4], ah[3], al[3]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        uint32_t bh0, bl0, bh1, bl1;
        split_tf32(B[(k0 + t4) * sB + n0 + g], bh0, bl0);
        split_tf32(B[(k0 + t4 + 4) * sB + n0 + g], bh1, bl1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bh0, bh1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bl0, bl1);
        mma_tf32(c[nt], al[0], al[1], al[2], al[3], bh0, bh1);
      }
    }
  }
}

// Same 16x16 TF32 GEMM with B read from bank-free swizzled 16x16 scratch M (or M0 + M1 summed on the fly).
template <bool TF32_1TERM, bool ADD_M1 = false>
__device__ __forceinline__ void matmul16x16_tf32_m(float (&c)[2][4], const float* A, int sA, const float* M0,
                                                   const float* M1, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int k0 = 8 * ks;
    if constexpr (TF32_1TERM) {
      const uint32_t a0 = to_tf32(A[g * sA + k0 + t4]);
      const uint32_t a1 = to_tf32(A[(g + 8) * sA + k0 + t4]);
      const uint32_t a2 = to_tf32(A[g * sA + k0 + t4 + 4]);
      const uint32_t a3 = to_tf32(A[(g + 8) * sA + k0 + t4 + 4]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        const int o0 = m_off(k0 + t4, n0 + g), o1 = m_off(k0 + t4 + 4, n0 + g);
        const float bv0 = ADD_M1 ? (M0[o0] + M1[o0]) : M0[o0];
        const float bv1 = ADD_M1 ? (M0[o1] + M1[o1]) : M0[o1];
        mma_tf32(c[nt], a0, a1, a2, a3, to_tf32(bv0), to_tf32(bv1));
      }
    } else {
      uint32_t ah[4], al[4];
      split_tf32(A[g * sA + k0 + t4], ah[0], al[0]);
      split_tf32(A[(g + 8) * sA + k0 + t4], ah[1], al[1]);
      split_tf32(A[g * sA + k0 + t4 + 4], ah[2], al[2]);
      split_tf32(A[(g + 8) * sA + k0 + t4 + 4], ah[3], al[3]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        const int o0 = m_off(k0 + t4, n0 + g), o1 = m_off(k0 + t4 + 4, n0 + g);
        const float bv0 = ADD_M1 ? (M0[o0] + M1[o0]) : M0[o0];
        const float bv1 = ADD_M1 ? (M0[o1] + M1[o1]) : M0[o1];
        uint32_t bh0, bl0, bh1, bl1;
        split_tf32(bv0, bh0, bl0);
        split_tf32(bv1, bh1, bl1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bh0, bh1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bl0, bl1);
        mma_tf32(c[nt], al[0], al[1], al[2], al[3], bh0, bh1);
      }
    }
  }
}

__device__ __forceinline__ void store16x16_f32(float* D, int sD, const float (&c)[2][4], float sign, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    *reinterpret_cast<float2*>(D + g * sD + n0 + 2 * t4) = make_float2(sign * c[nt][0], sign * c[nt][1]);
    *reinterpret_cast<float2*>(D + (g + 8) * sD + n0 + 2 * t4) = make_float2(sign * c[nt][2], sign * c[nt][3]);
  }
}

__device__ __forceinline__ void store16x16_m(float* M, const float (&c)[2][4], float sign, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    *reinterpret_cast<float2*>(M + m_off(g, n0 + 2 * t4)) = make_float2(sign * c[nt][0], sign * c[nt][1]);
    *reinterpret_cast<float2*>(M + m_off(g + 8, n0 + 2 * t4)) = make_float2(sign * c[nt][2], sign * c[nt][3]);
  }
}

__device__ __forceinline__ void load16x16_m(float (&c)[2][4], const float* M, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    const float2 v0 = *reinterpret_cast<const float2*>(M + m_off(g, n0 + 2 * t4));
    const float2 v1 = *reinterpret_cast<const float2*>(M + m_off(g + 8, n0 + 2 * t4));
    c[nt][0] = v0.x;
    c[nt][1] = v0.y;
    c[nt][2] = v1.x;
    c[nt][3] = v1.y;
  }
}

__device__ __forceinline__ void copy_m_to_f32(float* D, int sD, const float* M, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    *reinterpret_cast<float2*>(D + g * sD + n0 + 2 * t4) = *reinterpret_cast<const float2*>(M + m_off(g, n0 + 2 * t4));
    *reinterpret_cast<float2*>(D + (g + 8) * sD + n0 + 2 * t4) =
        *reinterpret_cast<const float2*>(M + m_off(g + 8, n0 + 2 * t4));
  }
}

template <bool TF32_1TERM = false, bool DISCARD_P = false>
__device__ __forceinline__ void wy_prep_strip_body(const __nv_bfloat16* __restrict__ P,
                                                   const __nv_bfloat16* __restrict__ cs,
                                                   const __nv_bfloat16* __restrict__ cw,
                                                   const float* __restrict__ a_log,
                                                   const float* __restrict__ dt_bias, int rows, int strip_c0,
                                                   int strip_chunks, unsigned char* __restrict__ strip_buf,
                                                   float* __restrict__ strip_g63) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  extern __shared__ __align__(1024) unsigned char sm[];

  const int c_local = blockIdx.x, hk = blockIdx.y;
  const int hv0 = 2 * hk, hv1 = hv0 + 1;
  const int r0 = (strip_c0 + c_local) * CH;
  const int n = min(CH, rows - r0);
  if (n <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto slot_dst = [&](int hd) -> unsigned char* {
    return strip_buf + ((size_t)(hv0 + hd) * strip_chunks + c_local) * S_SLOT_BYTES;
  };
  const uint64_t pol_last = l2_policy_evict_last();

  constexpr int O_LAM0 = S1_META;
  constexpr int O_CUM0 = S1_META + 64 * 4;
  constexpr int O_BET0 = S1_META + 128 * 4;
  constexpr int O_BG0 = S1_META + 192 * 4;
  constexpr int O_LAM1 = S1_META + 256 * 4;
  constexpr int O_CUM1 = S1_META + 320 * 4;
  constexpr int O_BET1 = S1_META + 384 * 4;
  constexpr int O_BG1 = S1_META + 448 * 4;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  // Phase 1: Parallel gates (coalesced 32-bit pair loads) + 2-warp Hillis-Steele parallel prefix sum (1 bar.sync,
  // 5x lower cumsum latency -> cuts Phase-2 barrier skew!), L2-pinned exact g63 store, and fast bg = bet * exp(cum).
  if (tid < 64) {
    float l0 = 0.0f, b0 = 0.0f, l1 = 0.0f, b1 = 0.0f;
    if (tid < n) {
      const unsigned short* pr =
          reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + tid) * PW_ + C_ + NV_ * DV + hv0;
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(pr));        // b[hv0] (low), b[hv1] (high)
      const uint32_t aa = __ldg(reinterpret_cast<const uint32_t*>(pr + NV_));  // a[hv0] (low), a[hv1] (high)
      const float2 al2 = __ldg(reinterpret_cast<const float2*>(a_log + hv0));
      const float2 dt2 = __ldg(reinterpret_cast<const float2*>(dt_bias + hv0));
      l0 = -expf(al2.x) * softplusf_(blo(aa) + dt2.x);
      l1 = -expf(al2.y) * softplusf_(bhi(aa) + dt2.y);
      const uint32_t bp = bf2_pack(sigmoidf_(blo(bb)), sigmoidf_(bhi(bb)));
      b0 = blo(bp);
      b1 = bhi(bp);
    }
    float c0 = l0, c1 = l1;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      const float u1 = __shfl_up_sync(0xffffffffu, c1, step);
      if (lane >= step) {
        c0 += u0;
        c1 += u1;
      }
    }
    if (tid == 31) {
      sm_f(O_LAM0)[0] = c0;
      sm_f(O_LAM1)[0] = c1;
    }
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (tid >= 32) {
      c0 += sm_f(O_LAM0)[0];
      c1 += sm_f(O_LAM1)[0];
    }
    sm_f(O_CUM0)[tid] = c0;
    sm_f(O_CUM1)[tid] = c1;
    sm_f(O_BET0)[tid] = b0;
    sm_f(O_BET1)[tid] = b1;
    sm_f(O_BG0)[tid] = b0 * fast_expf_(c0);
    sm_f(O_BG1)[tid] = b1 * fast_expf_(c1);
    if (tid == 63) {
      st_l2_last_u32(strip_g63 + (size_t)hv0 * strip_chunks + c_local, __float_as_uint(expf(c0)), pol_last);
      st_l2_last_u32(strip_g63 + (size_t)hv1 * strip_chunks + c_local, __float_as_uint(expf(c1)), pol_last);
    }
  }

  auto load_conv_u16 = [&](int row_abs, int ch) -> unsigned short {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u16(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u16(P + (size_t)row_abs * PW_ + ch);
  };
  auto load_conv_pair = [&](int row_abs, int ch) -> uint32_t {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u32(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u32(P + (size_t)row_abs * PW_ + ch);
  };

  // Phase 2a: Direct V0 & V1 4-tap causal conv + SiLU + hardware bf2_pack -> FP16 VT (32/32 B/sector coalesced!).
  {
    const int dv = tid & 127, rh = tid >> 7, j0 = 32 * rh;
#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const int ch = 2 * NK * DK + hv * DV + dv;
      unsigned char* dst_vt = slot_dst(hd) + S_VT;
      const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(cw + ch * TAPS));
      const float w0 = blo(w2.x), w1 = bhi(w2.x), w2_ = blo(w2.y), w3 = bhi(w2.y);
      if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
        const unsigned short* pr = reinterpret_cast<const unsigned short*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
        unsigned short raw[11];
#pragma unroll
        for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u16(pr + (size_t)k * PW_);
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
          unsigned short nxt[8];
          if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u16(pr + (size_t)(3 + 8 * (b + 1) + j) * PW_);
          }
          uint32_t out4[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int j = 2 * k;
            const float y0 =
                conv4_silu_f32(__uint_as_float((uint32_t)raw[j] << 16), __uint_as_float((uint32_t)raw[j + 1] << 16),
                               __uint_as_float((uint32_t)raw[j + 2] << 16),
                               __uint_as_float((uint32_t)raw[j + 3] << 16), w0, w1, w2_, w3, true);
            const float y1 =
                conv4_silu_f32(__uint_as_float((uint32_t)raw[j + 1] << 16), __uint_as_float((uint32_t)raw[j + 2] << 16),
                               __uint_as_float((uint32_t)raw[j + 3] << 16),
                               __uint_as_float((uint32_t)raw[j + 4] << 16), w0, w1, w2_, w3, true);
            const uint32_t bp = bf2_pack(y0, y1);
            out4[k] = h2(blo(bp), bhi(bp));
          }
          st_l2_last_u4(dst_vt + off(128, dv, j0 + 8 * b), make_uint4(out4[0], out4[1], out4[2], out4[3]), pol_last);
          if (b < 3) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      } else {
        unsigned short raw[11];
        raw[0] = (j0 - 3 < n) ? load_conv_u16(r0 + j0 - 3, ch) : 0u;
        raw[1] = (j0 - 2 < n) ? load_conv_u16(r0 + j0 - 2, ch) : 0u;
        raw[2] = (j0 - 1 < n) ? load_conv_u16(r0 + j0 - 1, ch) : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_u16(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
          unsigned short nxt[8];
          if (b < 3) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              const int at_nxt = j0 + 8 * (b + 1) + j;
              nxt[j] = (at_nxt < n) ? load_conv_u16(r0 + at_nxt, ch) : 0u;
            }
          }
          uint32_t out4[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int j = 2 * k;
            const bool ok0 = (j0 + 8 * b + j) < n;
            const bool ok1 = (j0 + 8 * b + j + 1) < n;
            const float y0 =
                conv4_silu_f32(__uint_as_float((uint32_t)raw[j] << 16), __uint_as_float((uint32_t)raw[j + 1] << 16),
                               __uint_as_float((uint32_t)raw[j + 2] << 16),
                               __uint_as_float((uint32_t)raw[j + 3] << 16), w0, w1, w2_, w3, ok0);
            const float y1 =
                conv4_silu_f32(__uint_as_float((uint32_t)raw[j + 1] << 16), __uint_as_float((uint32_t)raw[j + 2] << 16),
                               __uint_as_float((uint32_t)raw[j + 3] << 16),
                               __uint_as_float((uint32_t)raw[j + 4] << 16), w0, w1, w2_, w3, ok1);
            const uint32_t bp = bf2_pack(y0, y1);
            out4[k] = h2(blo(bp), bhi(bp));
          }
          st_l2_last_u4(dst_vt + off(128, dv, j0 + 8 * b), make_uint4(out4[0], out4[1], out4[2], out4[3]), pol_last);
          if (b < 3) {
            raw[0] = raw[8];
            raw[1] = raw[9];
            raw[2] = raw[10];
#pragma unroll
            for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
          }
        }
      }
    }
  }

  // Phase 2b: Direct Q & K 4-tap causal conv + SiLU + 1-inst hardware bf2_pack -> bank-free STS.32 (rsw).
  {
    const int isk = tid >> 7, rh = (tid >> 6) & 1, j0 = 32 * rh, c_idx = tid & 63, c2 = 2 * c_idx;
    const int ch = isk * NK * DK + hk * DK + c2;
    unsigned char* qk_dst = sm + (isk ? S1_K : S1_Q);
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
    const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
    const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
    if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
      const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
      uint32_t raw[11];
#pragma unroll
      for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(3 + 8 * (b + 1) + j) * (PW_ / 2));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, true);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, true);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + 8 * b + j, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    } else {
      uint32_t raw[11];
      raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
      raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
      raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at_nxt = j0 + 8 * (b + 1) + j;
            nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = at < n;
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, ok);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    }
  }
  __syncthreads();
  if constexpr (DISCARD_P) {
    // Discard strictly exclusive Q/K/V rows [r0 .. min(r0+60, rows-4)] owned solely by chunk c (zero cross-chunk race).
    if ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u) {
      const int r_end = min(r0 + 61, rows - (TAPS - 1));
      const int n_disc = r_end - r0;
      if (n_disc > 0) {
        const int row_sub = tid >> 3, line_k = tid & 7;
        const int col_off = (line_k < 2) ? (hk * DK + line_k * 64)
                          : (line_k < 4) ? (NK * DK + hk * DK + (line_k - 2) * 64)
                          : (line_k < 6) ? (2 * NK * DK + hv0 * DV + (line_k - 4) * 64)
                                         : (2 * NK * DK + hv1 * DV + (line_k - 6) * 64);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int j = row_sub + 32 * s;
          if (j < n_disc) v17c_l2_discard_128(P + (size_t)(r0 + j) * PW_ + col_off);
        }
      }
    }
  }

  // Phase 3: Register-lean Q/K L2 norm once (saves 26 live regs for <= 64 regs -> 4 CTAs/SM!);
  // emits plain FP16 -> S1_Q/S1_K, Q~ -> B1[64:128], K~^T -> KT for both heads.
  {
    const int jr = 8 * warp + (lane >> 2);
    const float gj0 = fast_expf_(sm_f(O_CUM0)[jr]), rj0 = fast_expf_(sm_f(O_CUM0)[CH - 1] - sm_f(O_CUM0)[jr]);
    const float gj1 = fast_expf_(sm_f(O_CUM1)[jr]), rj1 = fast_expf_(sm_f(O_CUM1)[CH - 1] - sm_f(O_CUM1)[jr]);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {
      const uint32_t bb = su32(sm + (isk ? S1_K : S1_Q));
      uint32_t r[16];
      float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * warp + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          r[4 * t4 + m] = q4[m];
          const float a = blo(q4[m]), b = bhi(q4[m]);
          if (m & 1) {
            ss1 = __fmaf_rn(a, a, ss1);
            ss1 = __fmaf_rn(b, b, ss1);
          } else {
            ss0 = __fmaf_rn(a, a, ss0);
            ss0 = __fmaf_rn(b, b, ss0);
          }
        }
      }
      float ss = __fadd_rn(ss0, ss1);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));

      if (!isk) {
        unsigned char* d0 = slot_dst(0) + S_B1;
        unsigned char* d1 = slot_dst(1) + S_B1;
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int ci = 4 * t4 + m;
            const float a = blo(r[ci]) * inv, b = bhi(r[ci]) * inv;
            pl4[m] = h2(a, b);
            const uint32_t off_q = (uint32_t)(ci * 2048 + (8 + warp) * 128 + lane * 4);
            st_l2_last_u32(d0 + off_q, h2(a * gj0, b * gj0), pol_last);
            st_l2_last_u32(d1 + off_q, h2(a * gj1, b * gj1), pol_last);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
      } else {
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const uint32_t rv = r[4 * t4 + m];
            pl4[m] = h2(blo(rv) * inv, bhi(rv) * inv);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
        // Transpose K~^T in 512 B/warp S1_TG staging via stsm4t -> coalesced STG.128 (L2::evict_last).
        const uint32_t stage_w = su32(sm + S1_TG) + (uint32_t)(warp * 512);
        const uint32_t st_addr = stage_w + (uint32_t)((lane >> 3) * 128 + (lane & 7) * 16);
#pragma unroll 1
        for (int hd = 0; hd < 2; ++hd) {
          const float rf = (hd ? rj1 : rj0) * inv;
          unsigned char* dst_kt = slot_dst(hd) + S_KT;
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            uint32_t sc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const uint32_t rv = r[4 * t4 + m];
              sc[m] = h2(blo(rv) * rf, bhi(rv) * rf);
            }
            stsm4t(st_addr, sc[0], sc[1], sc[2], sc[3]);
            __syncwarp();
            const uint4 v = *reinterpret_cast<const uint4*>(sm + S1_TG + warp * 512 + lane * 16);
            st_l2_last_u4(dst_kt + warp * 2048 + (4 * t4) * 128 + lane * 16, v, pol_last);
            __syncwarp();
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 4: Shared K@K^T and Q@K^T HMMA with 37.5% warp-uniform upper-triangle skip.
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
  const int blk_I = warp & 3, blk_J0 = 2 * (warp >> 2);
  const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
  const bool act0 = blk_J0 <= blk_I;
  const bool act1 = (blk_J0 + 1) <= blk_I;
  const uint32_t qbase = su32(sm + S1_Q), kbase = su32(sm + S1_K);
  const int mi = lane >> 3, mr = lane & 7;
  if (act0) {
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], b[4];
      ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[0], ak, b[0], b[1]);
      hmma(ack[1], ak, b[2], b[3]);
      hmma(acq[0], aq, b[0], b[1]);
      hmma(acq[1], aq, b[2], b[3]);
      if (act1) {
        ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
        hmma(ack[2], ak, b[0], b[1]);
        hmma(ack[3], ak, b[2], b[3]);
        hmma(acq[2], aq, b[0], b[1]);
        hmma(acq[3], aq, b[2], b[3]);
      }
    }
  }
  __syncthreads();  // every S1_Q read finished before packed A0 overwrites S1_Q

  // Phase 5: Emit packed lower-tri (A0 -> S1_Q, A1 -> S1_A1) with ZERO upper-tri SMEM writes, and P0/P1 -> dst+S_PM.
  {
    const int g = lane >> 2, t4 = lane & 3;
    if (!act0) {
      unsigned char* pm0 = slot_dst(0) + S_PM;
      unsigned char* pm1 = slot_dst(1) + S_PM;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
          const uint32_t poff = off(64, j, i);
          st_l2_last_u32(pm0 + poff, 0u, pol_last);
          st_l2_last_u32(pm1 + poff, 0u, pol_last);
        }
    } else {
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const float* cumh = sm_f(hd ? O_CUM1 : O_CUM0);
        const float* beth = sm_f(hd ? O_BET1 : O_BET0);
        float* amh = reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q));
        unsigned char* pm_dst = slot_dst(hd) + S_PM;
        const float cj0 = cumh[j0 + g], bj0 = beth[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g, i), 0u, pol_last);
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_BLK_FLOATS;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + g * S1_BLK_STRIDE + c_loc) = make_float2(a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][0], rt1 * acq[nt][1]), pol_last);
          }
        }
        const float cj1 = cumh[j0 + g + 8], bj1 = beth[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g + 8, i), 0u, pol_last);
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_BLK_FLOATS;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + (g + 8) * S1_BLK_STRIDE + c_loc) = make_float2(a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][2], rt1 * acq[nt][3]), pol_last);
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 6: Dual-head parallel T = (I + A)^-1 on packed lower-triangular blocks!
  // 6a: 8 diagonal 16x16 blocks (4 for A0, 4 for A1) in exact FP32 simultaneously across 128 threads.
  {
    if (tid < 128) {
      const int hd = tid >> 6, p64 = tid & 63;
      const int I = p64 >> 4, ci = p64 & 15;
      float* blk = reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, I) * S1_BLK_FLOATS;
      float x[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(blk + j * S1_BLK_STRIDE + l);
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[j * S1_BLK_STRIDE + l], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
      asm volatile("bar.sync 3, 128;\n" ::: "memory");
#pragma unroll
      for (int j = 0; j < 16; ++j) blk[j * S1_BLK_STRIDE + ci] = x[j];
    }
    __syncthreads();

    // 6b: 3-Wave Balanced Pipelined Off-Diagonal T = (I + A)^-1 (6 warps active/wave, 2 matmuls max/wave -> cuts
    // critical path from 9 -> 6 matmuls and eliminates Row 2/3 load imbalance!).
    // 10 swizzled 16x16 f32 slots (1,024 B each): slots 0..7 in S1_TG (8 KiB), slots 8..9 in S1_Q tail (2 KiB).
    auto m_slot = [&](int s) -> float* {
      return (s < 8) ? (reinterpret_cast<float*>(sm + S1_TG) + s * 256)
                     : (reinterpret_cast<float*>(sm + S1_Q + S1_TRI_BYTES) + (s - 8) * 256);
    };
    auto blk_ptr = [&](int hd, int I, int J) -> float* {
      return reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, J) * S1_BLK_FLOATS;
    };

    // Wave 1 (all 6 warps do EXACTLY 2 matmuls, zero cross-warp races):
    //   Warps 0..1: T_10 = -T_11 @ (A_10 @ T_00) -> blk(1,0)
    //   Warps 2..3: T_21 = -T_22 @ (A_21 @ T_11) -> slot[4+hd] (staged so A_21 stays intact for Wave 2!)
    //   Warps 4..5: P_20a = A_20 @ T_00 -> slot[6+hd], P_30a = A_30 @ T_00 -> slot[8+hd]
    if (warp < 2) {
      const int hd = warp;
      float* m_tmp = m_slot(hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 1, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 1, 1), S1_BLK_STRIDE, m_tmp, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 1, 0), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* m_tmp = m_slot(2 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 1), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 2, 2), S1_BLK_STRIDE, m_tmp, nullptr, lane);
      store16x16_m(m_slot(4 + hd), t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c0, blk_ptr(hd, 2, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(6 + hd), c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c1, blk_ptr(hd, 3, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(8 + hd), c1, 1.0f, lane);
    }
    __syncthreads();

    // Wave 2 (6 warps active, 2 matmuls max, zero races):
    //   Warps 0..1: M_20 = slot[6+hd] + A_21@T_10; T_20 = -T_22@M_20 -> blk(2,0); copy T_21(slot[4+hd]) -> blk(2,1)
    //   Warps 2..3: P_30ab = slot[8+hd] + A_31@T_10 -> slot[8+hd]; P_31a = A_31@T_11 -> slot[2+hd]
    //   Warps 4..5: P_31b = A_32 @ T_21(slot[4+hd]) -> slot[0+hd]
    if (warp < 2) {
      const int hd = warp;
      float* m20 = m_slot(6 + hd);
      float c[2][4];
      load16x16_m(c, m20, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m20, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 2, 2), S1_BLK_STRIDE, m20, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 2, 0), S1_BLK_STRIDE, t, -1.0f, lane);
      copy_m_to_f32(blk_ptr(hd, 2, 1), S1_BLK_STRIDE, m_slot(4 + hd), lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* p30 = m_slot(8 + hd);
      float c0[2][4];
      load16x16_m(c0, p30, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c0, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(p30, c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c1, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 1), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(2 + hd), c1, 1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(c, blk_ptr(hd, 3, 2), S1_BLK_STRIDE, m_slot(4 + hd), nullptr, lane);
      store16x16_m(m_slot(hd), c, 1.0f, lane);
    }
    __syncthreads();

    // Wave 3 (6 warps active, 2 matmuls max):
    //   Warps 0..1: M_30 = slot[8+hd] + A_32@T_20; T_30 = -T_33@M_30 -> blk(3,0)
    //   Warps 2..3: T_31 = -T_33 @ (slot[2+hd] + slot[0+hd]) -> blk(3,1)
    //   Warps 4..5: T_32 = -T_33 @ (A_32@T_22) held in regs, written to blk(3,2) after __syncthreads() (no WAR race!).
    float t32[2][4];
    if (warp < 2) {
      const int hd = warp;
      float* m30 = m_slot(8 + hd);
      float c[2][4];
      load16x16_m(c, m30, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m30, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m30, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 3, 0), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM, true>(t, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m_slot(2 + hd), m_slot(hd), lane);
      store16x16_f32(blk_ptr(hd, 3, 1), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float* m32 = m_slot(4 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 2), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m32, c, 1.0f, lane);
      __syncwarp();
      t32[0][0] = t32[0][1] = t32[0][2] = t32[0][3] = 0.0f;
      t32[1][0] = t32[1][1] = t32[1][2] = t32[1][3] = 0.0f;
      matmul16x16_tf32_m<TF32_1TERM>(t32, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m32, nullptr, lane);
    }
    __syncthreads();  // guarantees Warps 0..1 finished reading A_32 before T_32 overwrites blk(3,2)
    if (warp == 4 || warp == 5) {
      const int hd = warp - 4;
      store16x16_f32(blk_ptr(hd, 3, 2), S1_BLK_STRIDE, t32, -1.0f, lane);
    }
    __syncthreads();
  }

  // Phase 7: Emit bank-free TG (S1_TG) + coalesced TB (dst+S_TB) from packed lower-tri T, then lower-tri W = TG @ K.
#pragma unroll 1
  for (int hd = 0; hd < 2; ++hd) {
    const float* am = reinterpret_cast<const float*>(sm + (hd ? S1_A1 : S1_Q));
    const float* beth = sm_f(hd ? O_BET1 : O_BET0);
    const float* bgh = sm_f(hd ? O_BG1 : O_BG0);
    unsigned char* dst = slot_dst(hd);
    {
      const int I = warp >> 1, r_in = ((warp & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(warp * 128 + lane * 4);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= warp) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * S1_BLK_FLOATS;
          const float2 tv = *reinterpret_cast<const float2*>(blk + r_in * S1_BLK_STRIDE + c_in);
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        st_l2_last_u32(dst + S_TB + dst_off, tb_u32, pol_last);
        *reinterpret_cast<uint32_t*>(sm + S1_TG + dst_off) = tg_u32;
      }
    }
    __syncthreads();
    {
      const int dk0 = 64 * (warp >> 2);
      const uint32_t tbase = su32(sm + S1_TG);
      float w[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
      const int ks_max = (warp & 3) + 1;
#pragma unroll 1
      for (int ks = 0; ks < ks_max; ++ks) {
        uint32_t a[4];
        ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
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
          st_l2_last_u32(dst + S_B1 + off(128, j, dk), h2(-w[nt][2 * h], -w[nt][2 * h + 1]), pol_last);
        }
    }
    if (hd == 0) __syncthreads();
  }
}

template <bool TF32_1TERM = false, int V19_GROUPS = 0>
__device__ __forceinline__ void wy_prep_strip_v18_body(const __nv_bfloat16* __restrict__ P,
                                                   const __nv_bfloat16* __restrict__ cs,
                                                   const __nv_bfloat16* __restrict__ cw,
                                                   const float* __restrict__ a_log,
                                                   const float* __restrict__ dt_bias, int rows, int strip_c0,
                                                   int strip_chunks, unsigned char* __restrict__ strip_buf,
                                                   float* __restrict__ strip_g63,
                                                   const __nv_bfloat16* __restrict__ P_ab = nullptr,
                                                   __nv_bfloat16* __restrict__ conv_g_out = nullptr,
                                                   int group_g = 0, int strip_r0 = 0, int ab_stride = 0,
                                                   int cs_is_global = 1) {
  constexpr bool G4_MODE = (V19_GROUPS > 0);
  constexpr int GNK = (V19_GROUPS == 2) ? V19_G2_NK : V19_G4_NK;
  constexpr int GNV = (V19_GROUPS == 2) ? V19_G2_NV : V19_G4_NV;
  constexpr int CG_ = (V19_GROUPS == 2) ? V19_G2_CG : V19_G4_CG;
  constexpr int GPW = (V19_GROUPS == 2) ? V19_G2_PW : V19_G4_PW;
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C;
  constexpr int PW_ = G4_MODE ? GPW : Dim<NV_>::PW;
  extern __shared__ __align__(1024) unsigned char sm[];

  const int c_local = blockIdx.x;
  const int hk_loc = blockIdx.y;
  const int hv_loc0 = 2 * hk_loc, hv_loc1 = hv_loc0 + 1;
  const int hk = G4_MODE ? (GNK * group_g + hk_loc) : hk_loc;
  const int hv0 = G4_MODE ? (GNV * group_g + hv_loc0) : hv_loc0;
  const int hv1 = hv0 + 1;
  const int r0 = (strip_c0 + c_local) * CH;
  const int n = min(CH, rows - r0);
  if (n <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto slot_dst = [&](int hd) -> unsigned char* {
    const int hv_s = G4_MODE ? (hv_loc0 + hd) : (hv0 + hd);
    return strip_buf + ((size_t)hv_s * strip_chunks + c_local) * S_SLOT_BYTES;
  };
  const uint64_t pol_last = l2_policy_evict_last();

  constexpr int O_LAM0 = S1_META;
  constexpr int O_CUM0 = S1_META + 64 * 4;
  constexpr int O_BET0 = S1_META + 128 * 4;
  constexpr int O_BG0 = S1_META + 192 * 4;
  constexpr int O_LAM1 = S1_META + 256 * 4;
  constexpr int O_CUM1 = S1_META + 320 * 4;
  constexpr int O_BET1 = S1_META + 384 * 4;
  constexpr int O_BG1 = S1_META + 448 * 4;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  // Phase 1: Parallel gates (coalesced 32-bit pair loads) + 2-warp Hillis-Steele parallel prefix sum (1 bar.sync,
  // 5x lower cumsum latency -> cuts Phase-2 barrier skew!), L2-pinned exact g63 store, and fast bg = bet * exp(cum).
  if (tid < 64) {
    float l0 = 0.0f, b0 = 0.0f, l1 = 0.0f, b1 = 0.0f;
    if (tid < n) {
      const unsigned short* pr = G4_MODE
          ? (reinterpret_cast<const unsigned short*>(P_ab) + (size_t)(strip_r0 + r0 + tid) * ab_stride + hv0)
          : (reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + tid) * PW_ + C_ + NV_ * DV + hv0);
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(pr));        // b[hv0] (low), b[hv1] (high)
      const uint32_t aa = __ldg(reinterpret_cast<const uint32_t*>(pr + NV_));  // a[hv0] (low), a[hv1] (high)
      const float2 al2 = __ldg(reinterpret_cast<const float2*>(a_log + hv0));
      const float2 dt2 = __ldg(reinterpret_cast<const float2*>(dt_bias + hv0));
      l0 = -expf(al2.x) * softplusf_(blo(aa) + dt2.x);
      l1 = -expf(al2.y) * softplusf_(bhi(aa) + dt2.y);
      const uint32_t bp = bf2_pack(sigmoidf_(blo(bb)), sigmoidf_(bhi(bb)));
      b0 = blo(bp);
      b1 = bhi(bp);
    }
    float c0 = l0, c1 = l1;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      const float u1 = __shfl_up_sync(0xffffffffu, c1, step);
      if (lane >= step) {
        c0 += u0;
        c1 += u1;
      }
    }
    if (tid == 31) {
      sm_f(O_LAM0)[0] = c0;
      sm_f(O_LAM1)[0] = c1;
    }
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (tid >= 32) {
      c0 += sm_f(O_LAM0)[0];
      c1 += sm_f(O_LAM1)[0];
    }
    sm_f(O_CUM0)[tid] = c0;
    sm_f(O_CUM1)[tid] = c1;
    sm_f(O_BET0)[tid] = b0;
    sm_f(O_BET1)[tid] = b1;
    sm_f(O_BG0)[tid] = b0 * fast_expf_(c0);
    sm_f(O_BG1)[tid] = b1 * fast_expf_(c1);
    if (tid == 63) {
      const int hv_g0 = G4_MODE ? hv_loc0 : hv0;
      const int hv_g1 = G4_MODE ? hv_loc1 : hv1;
      st_l2_last_u32(strip_g63 + (size_t)hv_g0 * strip_chunks + c_local, __float_as_uint(expf(c0)), pol_last);
      st_l2_last_u32(strip_g63 + (size_t)hv_g1 * strip_chunks + c_local, __float_as_uint(expf(c1)), pol_last);
    }
  }

  auto load_conv_u16 = [&](int row_abs, int ch) -> unsigned short {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u16(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u16(P + (size_t)row_abs * PW_ + ch);
  };
  auto load_conv_pair = [&](int row_abs, int ch) -> uint32_t {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u32(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u32(P + (size_t)row_abs * PW_ + ch);
  };

  auto load_conv_u2 = [&](int row_abs, int ch_loc, int ch_glob) -> uint2 {
    if (row_abs >= rows) return make_uint2(0u, 0u);
    if (row_abs < 0) {
      if constexpr (G4_MODE) {
        return cs_is_global ? ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch_glob)
                            : ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * CG_ + ch_loc);
      } else {
        return ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch_glob);
      }
    }
    return ld_cs_u2(P + (size_t)row_abs * PW_ + ch_loc);
  };

  // V18 Phase 2a: 4x-vectorized 8B ld_cs_u2 V0 & V1 conv4+SiLU -> FP16 VT (256B/warp coalesced, 0 B spills!).
  // Compile-time half_c (0 -> .x, 1 -> .y) & lane_sub (0 -> lo, 1 -> hi) keeps raw[11] 100% in registers (~42 regs peak).
  {
    const int j0 = 8 * warp;
    const int dv0 = 4 * lane;
#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const int ch_glob = 2 * NK * DK + hv * DV + dv0;
      const int ch_loc = G4_MODE ? (2 * GNK * DK + (hv_loc0 + hd) * DV + dv0) : ch_glob;
      unsigned char* dst_vt = slot_dst(hd) + S_VT;
      uint32_t rx[11], ry[11];
      const bool fast_in = (r0 + j0 >= TAPS - 1) && (j0 + 8 <= n);
      if (fast_in) {
        const uint2* pr = reinterpret_cast<const uint2*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch_loc);
#pragma unroll
        for (int k = 0; k < 11; ++k) {
          const uint2 u = ld_cs_u2(pr + (size_t)k * (PW_ / 4));
          rx[k] = u.x;
          ry[k] = u.y;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 11; ++k) {
          const int rel = j0 + k - (TAPS - 1);
          const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
          rx[k] = u.x;
          ry[k] = u.y;
        }
      }
      auto emit_ch = [&](const uint32_t (&arr)[11], int c_off, bool is_hi) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(cw + (ch_glob + c_off) * TAPS));
        const float w0 = blo(w2.x), w1 = bhi(w2.x), w2_ = blo(w2.y), w3 = bhi(w2.y);
        uint32_t out4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const bool ok0 = fast_in || ((j0 + j) < n);
          const bool ok1 = fast_in || ((j0 + j + 1) < n);
          const float f0 = is_hi ? bhi(arr[j]) : blo(arr[j]);
          const float f1 = is_hi ? bhi(arr[j + 1]) : blo(arr[j + 1]);
          const float f2 = is_hi ? bhi(arr[j + 2]) : blo(arr[j + 2]);
          const float f3 = is_hi ? bhi(arr[j + 3]) : blo(arr[j + 3]);
          const float f4 = is_hi ? bhi(arr[j + 4]) : blo(arr[j + 4]);
          const float y0 = conv4_silu_f32(f0, f1, f2, f3, w0, w1, w2_, w3, ok0);
          const float y1 = conv4_silu_f32(f1, f2, f3, f4, w0, w1, w2_, w3, ok1);
          const uint32_t bp = bf2_pack(y0, y1);
          out4[k] = h2(blo(bp), bhi(bp));
        }
        st_l2_last_u4(dst_vt + off(128, dv0 + c_off, j0), make_uint4(out4[0], out4[1], out4[2], out4[3]), pol_last);
      };
      emit_ch(rx, 0, false);
      emit_ch(rx, 1, true);
      emit_ch(ry, 2, false);
      emit_ch(ry, 3, true);
    }
  }

  // V18 Phase 2b: 2x-vectorized 8B ld_cs_u2 Q & K conv4+SiLU -> SMEM (256B/warp coalesced, 0 B spills!).
  // Slides raw in-place across b=0,1 and loads 2 channels of weights at a time -> <= 44 regs peak!
  {
    const int isk = warp >> 2;
    const int rw = warp & 3;
    const int j0 = 16 * rw;
    const int c4 = 4 * lane;
    const int ch_glob = isk * NK * DK + hk * DK + c4;
    const int ch_loc = G4_MODE ? (isk * GNK * DK + hk_loc * DK + c4) : ch_glob;
    unsigned char* qk_dst = sm + (isk ? S1_K : S1_Q);
    const bool fast_in = (r0 + j0 >= TAPS - 1) && (j0 + 16 <= n);
    const uint2* pr = reinterpret_cast<const uint2*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch_loc);
    uint32_t rx[11], ry[11];
    if (fast_in) {
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        const uint2 u = ld_cs_u2(pr + (size_t)k * (PW_ / 4));
        rx[k] = u.x;
        ry[k] = u.y;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        const int rel = j0 + k - (TAPS - 1);
        const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
        rx[k] = u.x;
        ry[k] = u.y;
      }
    }
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      if (b == 1) {
        rx[0] = rx[8];  rx[1] = rx[9];  rx[2] = rx[10];
        ry[0] = ry[8];  ry[1] = ry[9];  ry[2] = ry[10];
        if (fast_in) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint2 u = ld_cs_u2(pr + (size_t)(11 + j) * (PW_ / 4));
            rx[3 + j] = u.x;
            ry[3 + j] = u.y;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int rel = j0 + 8 + j;
            const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
            rx[3 + j] = u.x;
            ry[3 + j] = u.y;
          }
        }
      }
      {
        const uint4 wa = __ldg(reinterpret_cast<const uint4*>(cw + ch_glob * TAPS));
        const float w00 = blo(wa.x), w01 = bhi(wa.x), w02 = blo(wa.y), w03 = bhi(wa.y);
        const float w10 = blo(wa.z), w11 = bhi(wa.z), w12 = blo(wa.w), w13 = bhi(wa.w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = fast_in || (at < n);
          const float y0 = conv4_silu_f32(blo(rx[j]), blo(rx[j + 1]), blo(rx[j + 2]), blo(rx[j + 3]), w00, w01, w02, w03, ok);
          const float y1 = conv4_silu_f32(bhi(rx[j]), bhi(rx[j + 1]), bhi(rx[j + 2]), bhi(rx[j + 3]), w10, w11, w12, w13, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c4)) = bf2_pack(y0, y1);
        }
      }
      {
        const uint4 wb = __ldg(reinterpret_cast<const uint4*>(cw + (ch_glob + 2) * TAPS));
        const float w20 = blo(wb.x), w21 = bhi(wb.x), w22 = blo(wb.y), w23 = bhi(wb.y);
        const float w30 = blo(wb.z), w31 = bhi(wb.z), w32 = blo(wb.w), w33 = bhi(wb.w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = fast_in || (at < n);
          const float y2 = conv4_silu_f32(blo(ry[j]), blo(ry[j + 1]), blo(ry[j + 2]), blo(ry[j + 3]), w20, w21, w22, w23, ok);
          const float y3 = conv4_silu_f32(bhi(ry[j]), bhi(ry[j + 1]), bhi(ry[j + 2]), bhi(ry[j + 3]), w30, w31, w32, w33, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c4 + 2)) = bf2_pack(y2, y3);
        }
      }
    }
  }

  __syncthreads();
  if constexpr (G4_MODE) {
    // 1. Fused 3-row causal conv tail save: last chunk of P_tile writes [rows-3 .. rows-1] Q_g|K_g|V_g -> conv_g_out (12 KiB L2-hot).
    if (conv_g_out != nullptr && (r0 + CH >= rows) && rows >= (TAPS - 1) && tid < 64) {
      const int kind = tid >> 4;
      const int d_off = (tid & 15) * 8;
      const int ch_l = (kind == 0) ? (hk_loc * DK + d_off)
                     : (kind == 1) ? (GNK * DK + hk_loc * DK + d_off)
                     : (kind == 2) ? (2 * GNK * DK + hv_loc0 * DV + d_off)
                                   : (2 * GNK * DK + hv_loc1 * DV + d_off);
#pragma unroll
      for (int t = 0; t < TAPS - 1; ++t) {
        const uint4 v4 = ld_cs_u4(P + (size_t)(rows - (TAPS - 1) + t) * PW_ + ch_l);
        st_l2_last_u4(conv_g_out + (size_t)t * CG_ + ch_l, v4, pol_last);
      }
    }
    // 2. Discard strictly exclusive Q_g/K_g/V_g rows [r0 .. min(r0+61, rows-3)) plus prior sub-strip 3-row boundary (zero race).
    if ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u) {
      const int row_sub = tid >> 3, line_k = tid & 7;
      const int col_off = (line_k < 2) ? (hk_loc * DK + line_k * 64)
                        : (line_k < 4) ? (GNK * DK + hk_loc * DK + (line_k - 2) * 64)
                        : (line_k < 6) ? (2 * GNK * DK + hv_loc0 * DV + (line_k - 4) * 64)
                                       : (2 * GNK * DK + hv_loc1 * DV + (line_k - 6) * 64);
      const int r_end = min(r0 + 61, rows - (TAPS - 1));
      const int n_disc = r_end - r0;
      if (n_disc > 0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int j = row_sub + 32 * s;
          if (j < n_disc) v17c_l2_discard_128(P + (size_t)(r0 + j) * PW_ + col_off);
        }
      }
      if (c_local == 0 && strip_c0 > 0 && row_sub < (TAPS - 1)) {
        const int r_prev = r0 - (TAPS - 1) + row_sub;
        if (r_prev >= 0 && r_prev < rows - (TAPS - 1)) {
          v17c_l2_discard_128(P + (size_t)r_prev * PW_ + col_off);
        }
      }
    }
  }

  // Phase 3: Register-lean Q/K L2 norm once (saves 26 live regs for <= 64 regs -> 4 CTAs/SM!);
  // emits plain FP16 -> S1_Q/S1_K, Q~ -> B1[64:128], K~^T -> KT for both heads.
  {
    const int jr = 8 * warp + (lane >> 2);
    const float gj0 = fast_expf_(sm_f(O_CUM0)[jr]), rj0 = fast_expf_(sm_f(O_CUM0)[CH - 1] - sm_f(O_CUM0)[jr]);
    const float gj1 = fast_expf_(sm_f(O_CUM1)[jr]), rj1 = fast_expf_(sm_f(O_CUM1)[CH - 1] - sm_f(O_CUM1)[jr]);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {
      const uint32_t bb = su32(sm + (isk ? S1_K : S1_Q));
      uint32_t r[16];
      float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * warp + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          r[4 * t4 + m] = q4[m];
          const float a = blo(q4[m]), b = bhi(q4[m]);
          if (m & 1) {
            ss1 = __fmaf_rn(a, a, ss1);
            ss1 = __fmaf_rn(b, b, ss1);
          } else {
            ss0 = __fmaf_rn(a, a, ss0);
            ss0 = __fmaf_rn(b, b, ss0);
          }
        }
      }
      float ss = __fadd_rn(ss0, ss1);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));

      if (!isk) {
        unsigned char* d0 = slot_dst(0) + S_B1;
        unsigned char* d1 = slot_dst(1) + S_B1;
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int ci = 4 * t4 + m;
            const float a = blo(r[ci]) * inv, b = bhi(r[ci]) * inv;
            pl4[m] = h2(a, b);
            const uint32_t off_q = (uint32_t)(ci * 2048 + (8 + warp) * 128 + lane * 4);
            st_l2_last_u32(d0 + off_q, h2(a * gj0, b * gj0), pol_last);
            st_l2_last_u32(d1 + off_q, h2(a * gj1, b * gj1), pol_last);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
      } else {
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const uint32_t rv = r[4 * t4 + m];
            pl4[m] = h2(blo(rv) * inv, bhi(rv) * inv);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
        // Transpose K~^T in 512 B/warp S1_TG staging via stsm4t -> coalesced STG.128 (L2::evict_last).
        const uint32_t stage_w = su32(sm + S1_TG) + (uint32_t)(warp * 512);
        const uint32_t st_addr = stage_w + (uint32_t)((lane >> 3) * 128 + (lane & 7) * 16);
#pragma unroll 1
        for (int hd = 0; hd < 2; ++hd) {
          const float rf = (hd ? rj1 : rj0) * inv;
          unsigned char* dst_kt = slot_dst(hd) + S_KT;
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            uint32_t sc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const uint32_t rv = r[4 * t4 + m];
              sc[m] = h2(blo(rv) * rf, bhi(rv) * rf);
            }
            stsm4t(st_addr, sc[0], sc[1], sc[2], sc[3]);
            __syncwarp();
            const uint4 v = *reinterpret_cast<const uint4*>(sm + S1_TG + warp * 512 + lane * 16);
            st_l2_last_u4(dst_kt + warp * 2048 + (4 * t4) * 128 + lane * 16, v, pol_last);
            __syncwarp();
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 4: Shared K@K^T and Q@K^T HMMA with 37.5% warp-uniform upper-triangle skip.
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
  const int blk_I = warp & 3, blk_J0 = 2 * (warp >> 2);
  const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
  const bool act0 = blk_J0 <= blk_I;
  const bool act1 = (blk_J0 + 1) <= blk_I;
  const uint32_t qbase = su32(sm + S1_Q), kbase = su32(sm + S1_K);
  const int mi = lane >> 3, mr = lane & 7;
  if (act0) {
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], b[4];
      ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[0], ak, b[0], b[1]);
      hmma(ack[1], ak, b[2], b[3]);
      hmma(acq[0], aq, b[0], b[1]);
      hmma(acq[1], aq, b[2], b[3]);
      if (act1) {
        ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
        hmma(ack[2], ak, b[0], b[1]);
        hmma(ack[3], ak, b[2], b[3]);
        hmma(acq[2], aq, b[0], b[1]);
        hmma(acq[3], aq, b[2], b[3]);
      }
    }
  }
  __syncthreads();  // every S1_Q read finished before packed A0 overwrites S1_Q

  // Phase 5: Emit packed lower-tri (A0 -> S1_Q, A1 -> S1_A1) with ZERO upper-tri SMEM writes, and P0/P1 -> dst+S_PM.
  {
    const int g = lane >> 2, t4 = lane & 3;
    if (!act0) {
      unsigned char* pm0 = slot_dst(0) + S_PM;
      unsigned char* pm1 = slot_dst(1) + S_PM;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
          const uint32_t poff = off(64, j, i);
          st_l2_last_u32(pm0 + poff, 0u, pol_last);
          st_l2_last_u32(pm1 + poff, 0u, pol_last);
        }
    } else {
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const float* cumh = sm_f(hd ? O_CUM1 : O_CUM0);
        const float* beth = sm_f(hd ? O_BET1 : O_BET0);
        float* amh = reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q));
        unsigned char* pm_dst = slot_dst(hd) + S_PM;
        const float cj0 = cumh[j0 + g], bj0 = beth[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g, i), 0u, pol_last);
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_BLK_FLOATS;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + g * S1_BLK_STRIDE + c_loc) = make_float2(a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][0], rt1 * acq[nt][1]), pol_last);
          }
        }
        const float cj1 = cumh[j0 + g + 8], bj1 = beth[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g + 8, i), 0u, pol_last);
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_BLK_FLOATS;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + (g + 8) * S1_BLK_STRIDE + c_loc) = make_float2(a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][2], rt1 * acq[nt][3]), pol_last);
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 6: Dual-head parallel T = (I + A)^-1 on packed lower-triangular blocks!
  // 6a: 8 diagonal 16x16 blocks (4 for A0, 4 for A1) in exact FP32 simultaneously across 128 threads.
  {
    if (tid < 128) {
      const int hd = tid >> 6, p64 = tid & 63;
      const int I = p64 >> 4, ci = p64 & 15;
      float* blk = reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, I) * S1_BLK_FLOATS;
      float x[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(blk + j * S1_BLK_STRIDE + l);
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[j * S1_BLK_STRIDE + l], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
      asm volatile("bar.sync 3, 128;\n" ::: "memory");
#pragma unroll
      for (int j = 0; j < 16; ++j) blk[j * S1_BLK_STRIDE + ci] = x[j];
    }
    __syncthreads();

    // 6b: 3-Wave Balanced Pipelined Off-Diagonal T = (I + A)^-1 (6 warps active/wave, 2 matmuls max/wave -> cuts
    // critical path from 9 -> 6 matmuls and eliminates Row 2/3 load imbalance!).
    // 10 swizzled 16x16 f32 slots (1,024 B each): slots 0..7 in S1_TG (8 KiB), slots 8..9 in S1_Q tail (2 KiB).
    auto m_slot = [&](int s) -> float* {
      return (s < 8) ? (reinterpret_cast<float*>(sm + S1_TG) + s * 256)
                     : (reinterpret_cast<float*>(sm + S1_Q + S1_TRI_BYTES) + (s - 8) * 256);
    };
    auto blk_ptr = [&](int hd, int I, int J) -> float* {
      return reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, J) * S1_BLK_FLOATS;
    };

    // Wave 1 (all 6 warps do EXACTLY 2 matmuls, zero cross-warp races):
    //   Warps 0..1: T_10 = -T_11 @ (A_10 @ T_00) -> blk(1,0)
    //   Warps 2..3: T_21 = -T_22 @ (A_21 @ T_11) -> slot[4+hd] (staged so A_21 stays intact for Wave 2!)
    //   Warps 4..5: P_20a = A_20 @ T_00 -> slot[6+hd], P_30a = A_30 @ T_00 -> slot[8+hd]
    if (warp < 2) {
      const int hd = warp;
      float* m_tmp = m_slot(hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 1, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 1, 1), S1_BLK_STRIDE, m_tmp, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 1, 0), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* m_tmp = m_slot(2 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 1), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 2, 2), S1_BLK_STRIDE, m_tmp, nullptr, lane);
      store16x16_m(m_slot(4 + hd), t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c0, blk_ptr(hd, 2, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(6 + hd), c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c1, blk_ptr(hd, 3, 0), blk_ptr(hd, 0, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(8 + hd), c1, 1.0f, lane);
    }
    __syncthreads();

    // Wave 2 (6 warps active, 2 matmuls max, zero races):
    //   Warps 0..1: M_20 = slot[6+hd] + A_21@T_10; T_20 = -T_22@M_20 -> blk(2,0); copy T_21(slot[4+hd]) -> blk(2,1)
    //   Warps 2..3: P_30ab = slot[8+hd] + A_31@T_10 -> slot[8+hd]; P_31a = A_31@T_11 -> slot[2+hd]
    //   Warps 4..5: P_31b = A_32 @ T_21(slot[4+hd]) -> slot[0+hd]
    if (warp < 2) {
      const int hd = warp;
      float* m20 = m_slot(6 + hd);
      float c[2][4];
      load16x16_m(c, m20, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m20, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 2, 2), S1_BLK_STRIDE, m20, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 2, 0), S1_BLK_STRIDE, t, -1.0f, lane);
      copy_m_to_f32(blk_ptr(hd, 2, 1), S1_BLK_STRIDE, m_slot(4 + hd), lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* p30 = m_slot(8 + hd);
      float c0[2][4];
      load16x16_m(c0, p30, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c0, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(p30, c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c1, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 1), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m_slot(2 + hd), c1, 1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(c, blk_ptr(hd, 3, 2), S1_BLK_STRIDE, m_slot(4 + hd), nullptr, lane);
      store16x16_m(m_slot(hd), c, 1.0f, lane);
    }
    __syncthreads();

    // Wave 3 (6 warps active, 2 matmuls max):
    //   Warps 0..1: M_30 = slot[8+hd] + A_32@T_20; T_30 = -T_33@M_30 -> blk(3,0)
    //   Warps 2..3: T_31 = -T_33 @ (slot[2+hd] + slot[0+hd]) -> blk(3,1)
    //   Warps 4..5: T_32 = -T_33 @ (A_32@T_22) held in regs, written to blk(3,2) after __syncthreads() (no WAR race!).
    float t32[2][4];
    if (warp < 2) {
      const int hd = warp;
      float* m30 = m_slot(8 + hd);
      float c[2][4];
      load16x16_m(c, m30, lane);
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 0), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m30, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM>(t, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m30, nullptr, lane);
      store16x16_f32(blk_ptr(hd, 3, 0), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m<TF32_1TERM, true>(t, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m_slot(2 + hd), m_slot(hd), lane);
      store16x16_f32(blk_ptr(hd, 3, 1), S1_BLK_STRIDE, t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float* m32 = m_slot(4 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_acc<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 2), S1_BLK_STRIDE, S1_BLK_STRIDE, lane);
      store16x16_m(m32, c, 1.0f, lane);
      __syncwarp();
      t32[0][0] = t32[0][1] = t32[0][2] = t32[0][3] = 0.0f;
      t32[1][0] = t32[1][1] = t32[1][2] = t32[1][3] = 0.0f;
      matmul16x16_tf32_m<TF32_1TERM>(t32, blk_ptr(hd, 3, 3), S1_BLK_STRIDE, m32, nullptr, lane);
    }
    __syncthreads();  // guarantees Warps 0..1 finished reading A_32 before T_32 overwrites blk(3,2)
    if (warp == 4 || warp == 5) {
      const int hd = warp - 4;
      store16x16_f32(blk_ptr(hd, 3, 2), S1_BLK_STRIDE, t32, -1.0f, lane);
    }
    __syncthreads();
  }

  // Phase 7: Emit bank-free TG (S1_TG) + coalesced TB (dst+S_TB) from packed lower-tri T, then lower-tri W = TG @ K.
#pragma unroll 1
  for (int hd = 0; hd < 2; ++hd) {
    const float* am = reinterpret_cast<const float*>(sm + (hd ? S1_A1 : S1_Q));
    const float* beth = sm_f(hd ? O_BET1 : O_BET0);
    const float* bgh = sm_f(hd ? O_BG1 : O_BG0);
    unsigned char* dst = slot_dst(hd);
    {
      const int I = warp >> 1, r_in = ((warp & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(warp * 128 + lane * 4);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= warp) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * S1_BLK_FLOATS;
          const float2 tv = *reinterpret_cast<const float2*>(blk + r_in * S1_BLK_STRIDE + c_in);
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        st_l2_last_u32(dst + S_TB + dst_off, tb_u32, pol_last);
        *reinterpret_cast<uint32_t*>(sm + S1_TG + dst_off) = tg_u32;
      }
    }
    __syncthreads();
    {
      const int dk0 = 64 * (warp >> 2);
      const uint32_t tbase = su32(sm + S1_TG);
      float w[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
      const int ks_max = (warp & 3) + 1;
#pragma unroll 1
      for (int ks = 0; ks < ks_max; ++ks) {
        uint32_t a[4];
        ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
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
          st_l2_last_u32(dst + S_B1 + off(128, j, dk), h2(-w[nt][2 * h], -w[nt][2 * h + 1]), pol_last);
        }
    }
    if (hd == 0) __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// V13-F2 Persistent 16-CTA Direct-to-SMEM WY Prep (8 Prep Warps = 256 Threads).
// Zero qk pre-pass, zero strip_buf DRAM/L2 writes, 0.0-way bank conflicts via m_off2!
// -----------------------------------------------------------------------------
// Bijective 16x16 f32 XOR swizzle (256 floats = 1,024 B/block):
//   - Preserves float2 (even c) and float4 (c % 4 == 0) contiguity/alignment
//   - 0.0-way bank conflicts on A (g=0..7, t4=0..3), B (t4=0..3, g=0..7),
//     float2 load/store half-warps, and Phase-5a diag column writes!
__device__ __forceinline__ int m_off2(int r, int c) {
  return (r << 4) + (c ^ (((r & 3) ^ ((r >> 2) & 1)) << 2));
}

template <bool TF32_1TERM, bool ADD_B1 = false>
__device__ __forceinline__ void matmul16x16_tf32_m2(float (&c)[2][4], const float* A, const float* B0, const float* B1,
                                                    int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int k0 = 8 * ks;
    const float af0 = A[m_off2(g, k0 + t4)];
    const float af1 = A[m_off2(g + 8, k0 + t4)];
    const float af2 = A[m_off2(g, k0 + t4 + 4)];
    const float af3 = A[m_off2(g + 8, k0 + t4 + 4)];
    if constexpr (TF32_1TERM) {
      const uint32_t a0 = to_tf32(af0);
      const uint32_t a1 = to_tf32(af1);
      const uint32_t a2 = to_tf32(af2);
      const uint32_t a3 = to_tf32(af3);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        const int o0 = m_off2(k0 + t4, n0 + g), o1 = m_off2(k0 + t4 + 4, n0 + g);
        const float bv0 = ADD_B1 ? (B0[o0] + B1[o0]) : B0[o0];
        const float bv1 = ADD_B1 ? (B0[o1] + B1[o1]) : B0[o1];
        mma_tf32(c[nt], a0, a1, a2, a3, to_tf32(bv0), to_tf32(bv1));
      }
    } else {
      uint32_t ah[4], al[4];
      split_tf32(af0, ah[0], al[0]);
      split_tf32(af1, ah[1], al[1]);
      split_tf32(af2, ah[2], al[2]);
      split_tf32(af3, ah[3], al[3]);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int n0 = 8 * nt;
        const int o0 = m_off2(k0 + t4, n0 + g), o1 = m_off2(k0 + t4 + 4, n0 + g);
        const float bv0 = ADD_B1 ? (B0[o0] + B1[o0]) : B0[o0];
        const float bv1 = ADD_B1 ? (B0[o1] + B1[o1]) : B0[o1];
        uint32_t bh0, bl0, bh1, bl1;
        split_tf32(bv0, bh0, bl0);
        split_tf32(bv1, bh1, bl1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bh0, bh1);
        mma_tf32(c[nt], ah[0], ah[1], ah[2], ah[3], bl0, bl1);
        mma_tf32(c[nt], al[0], al[1], al[2], al[3], bh0, bh1);
      }
    }
  }
}

__device__ __forceinline__ void store16x16_m2(float* M, const float (&c)[2][4], float sign, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    *reinterpret_cast<float2*>(M + m_off2(g, n0 + 2 * t4)) = make_float2(sign * c[nt][0], sign * c[nt][1]);
    *reinterpret_cast<float2*>(M + m_off2(g + 8, n0 + 2 * t4)) = make_float2(sign * c[nt][2], sign * c[nt][3]);
  }
}

__device__ __forceinline__ void load16x16_m2(float (&c)[2][4], const float* M, int lane) {
  const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int n0 = 8 * nt;
    const float2 v0 = *reinterpret_cast<const float2*>(M + m_off2(g, n0 + 2 * t4));
    const float2 v1 = *reinterpret_cast<const float2*>(M + m_off2(g + 8, n0 + 2 * t4));
    c[nt][0] = v0.x;
    c[nt][1] = v0.y;
    c[nt][2] = v1.x;
    c[nt][3] = v1.y;
  }
}

__device__ __forceinline__ void copy_m2(float* dst, const float* src, int lane) {
  float4* d4 = reinterpret_cast<float4*>(dst);
  const float4* s4 = reinterpret_cast<const float4*>(src);
  d4[lane] = s4[lane];
  d4[lane + 32] = s4[lane + 32];
}

// V19.1 Zero-Bank-Conflict, 1.0x-Coalesced S_VT Stage-1 Prep (`TF_THOR_V191_GDN_PREP_OPT=1`):
//   1. Stages V^T in free `S1_A1+S1_TG` (stride-34 uint4 -> 0.0-way bank conflicts) and emits 100% contiguous 512 B
//      `st_l2_last_u4` writes to `S_VT`, eliminating the 2.0x partial-sector L2 write amp (-2.62 MB/launch).
//   2. Replaces stride-20 `A0/A1/T0/T1` + old `m_off` with `m_off2` (16x16 swizzled, 1024 B/block) across Phases 5, 6a,
//      6b, and 7 (slashes ~96K SMEM bank conflicts/launch toward ~0 with bit-exact FP32/TF32 3-term arithmetic).
//   3. Strict <= 64 regs (4 CTAs/SM, 0 B stack / 0 B spills, `TF32_1TERM=false` -> +0.000000 dNLL).
template <bool TF32_1TERM = false, int V19_GROUPS = 2>
__device__ __forceinline__ void wy_prep_strip_v191_body(const __nv_bfloat16* __restrict__ P,
                                                        const __nv_bfloat16* __restrict__ cs,
                                                        const __nv_bfloat16* __restrict__ cw,
                                                        const float* __restrict__ a_log,
                                                        const float* __restrict__ dt_bias, int rows, int strip_c0,
                                                        int strip_chunks, unsigned char* __restrict__ strip_buf,
                                                        float* __restrict__ strip_g63,
                                                        const __nv_bfloat16* __restrict__ P_ab = nullptr,
                                                        __nv_bfloat16* __restrict__ conv_g_out = nullptr,
                                                        int group_g = 0, int strip_r0 = 0, int ab_stride = 0,
                                                        int cs_is_global = 1) {
  constexpr bool G4_MODE = (V19_GROUPS > 0);
  constexpr int GNK = (V19_GROUPS == 2) ? V19_G2_NK : V19_G4_NK;
  constexpr int GNV = (V19_GROUPS == 2) ? V19_G2_NV : V19_G4_NV;
  constexpr int CG_ = (V19_GROUPS == 2) ? V19_G2_CG : V19_G4_CG;
  constexpr int GPW = (V19_GROUPS == 2) ? V19_G2_PW : V19_G4_PW;
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C;
  constexpr int PW_ = G4_MODE ? GPW : Dim<NV_>::PW;
  extern __shared__ __align__(1024) unsigned char sm[];

  const int c_local = blockIdx.x;
  const int hk_loc = blockIdx.y;
  const int hv_loc0 = 2 * hk_loc, hv_loc1 = hv_loc0 + 1;
  const int hk = G4_MODE ? (GNK * group_g + hk_loc) : hk_loc;
  const int hv0 = G4_MODE ? (GNV * group_g + hv_loc0) : hv_loc0;
  const int hv1 = hv0 + 1;
  const int r0 = (strip_c0 + c_local) * CH;
  const int n = min(CH, rows - r0);
  if (n <= 0) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  auto slot_dst = [&](int hd) -> unsigned char* {
    const int hv_s = G4_MODE ? (hv_loc0 + hd) : (hv0 + hd);
    return strip_buf + ((size_t)hv_s * strip_chunks + c_local) * S_SLOT_BYTES;
  };
  const uint64_t pol_last = l2_policy_evict_last();

  constexpr int O_LAM0 = S1_META;
  constexpr int O_CUM0 = S1_META + 64 * 4;
  constexpr int O_BET0 = S1_META + 128 * 4;
  constexpr int O_BG0 = S1_META + 192 * 4;
  constexpr int O_LAM1 = S1_META + 256 * 4;
  constexpr int O_CUM1 = S1_META + 320 * 4;
  constexpr int O_BET1 = S1_META + 384 * 4;
  constexpr int O_BG1 = S1_META + 448 * 4;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  // Phase 1: Parallel gates + 2-warp Hillis-Steele prefix sum + L2-pinned g63.
  if (tid < 64) {
    float l0 = 0.0f, b0 = 0.0f, l1 = 0.0f, b1 = 0.0f;
    if (tid < n) {
      const unsigned short* pr = G4_MODE
          ? (reinterpret_cast<const unsigned short*>(P_ab) + (size_t)(strip_r0 + r0 + tid) * ab_stride + hv0)
          : (reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + tid) * PW_ + C_ + NV_ * DV + hv0);
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(pr));
      const uint32_t aa = __ldg(reinterpret_cast<const uint32_t*>(pr + NV_));
      const float2 al2 = __ldg(reinterpret_cast<const float2*>(a_log + hv0));
      const float2 dt2 = __ldg(reinterpret_cast<const float2*>(dt_bias + hv0));
      l0 = -expf(al2.x) * softplusf_(blo(aa) + dt2.x);
      l1 = -expf(al2.y) * softplusf_(bhi(aa) + dt2.y);
      const uint32_t bp = bf2_pack(sigmoidf_(blo(bb)), sigmoidf_(bhi(bb)));
      b0 = blo(bp);
      b1 = bhi(bp);
    }
    float c0 = l0, c1 = l1;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      const float u1 = __shfl_up_sync(0xffffffffu, c1, step);
      if (lane >= step) {
        c0 += u0;
        c1 += u1;
      }
    }
    if (tid == 31) {
      sm_f(O_LAM0)[0] = c0;
      sm_f(O_LAM1)[0] = c1;
    }
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (tid >= 32) {
      c0 += sm_f(O_LAM0)[0];
      c1 += sm_f(O_LAM1)[0];
    }
    sm_f(O_CUM0)[tid] = c0;
    sm_f(O_CUM1)[tid] = c1;
    sm_f(O_BET0)[tid] = b0;
    sm_f(O_BET1)[tid] = b1;
    sm_f(O_BG0)[tid] = b0 * fast_expf_(c0);
    sm_f(O_BG1)[tid] = b1 * fast_expf_(c1);
    if (tid == 63) {
      const int hv_g0 = G4_MODE ? hv_loc0 : hv0;
      const int hv_g1 = G4_MODE ? hv_loc1 : hv1;
      st_l2_last_u32(strip_g63 + (size_t)hv_g0 * strip_chunks + c_local, __float_as_uint(expf(c0)), pol_last);
      st_l2_last_u32(strip_g63 + (size_t)hv_g1 * strip_chunks + c_local, __float_as_uint(expf(c1)), pol_last);
    }
  }

  auto load_conv_u2 = [&](int row_abs, int ch_loc, int ch_glob) -> uint2 {
    if (row_abs >= rows) return make_uint2(0u, 0u);
    if (row_abs < 0) {
      if constexpr (G4_MODE) {
        return cs_is_global ? ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch_glob)
                            : ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * CG_ + ch_loc);
      } else {
        return ld_cs_u2(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch_glob);
      }
    }
    return ld_cs_u2(P + (size_t)row_abs * PW_ + ch_loc);
  };

  // V19.1 Phase 2a: 4x-vectorized V0 & V1 conv4+SiLU -> bank-free S1_A1+S1_TG staging (stride-34 uint4, 17,408 B <= 20,992 B)
  // -> 100% contiguous 512 B/warp STG.128 to S_VT (1.0x L2 write sectors, deletes 2.62 MB partial-sector RMW!).
  {
    const int j0 = 8 * warp;
    const int dv0 = 4 * lane;

#pragma unroll 1
    for (int hd = 0; hd < 2; ++hd) {
      const int hv = hv0 + hd;
      const int ch_glob = 2 * NK * DK + hv * DV + dv0;
      const int ch_loc = G4_MODE ? (2 * GNK * DK + (hv_loc0 + hd) * DV + dv0) : ch_glob;
      uint32_t rx[11], ry[11];
      const bool fast_in = (r0 + j0 >= TAPS - 1) && (j0 + 8 <= n);
      if (fast_in) {
        const uint2* pr = reinterpret_cast<const uint2*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch_loc);
#pragma unroll
        for (int k = 0; k < 11; ++k) {
          const uint2 u = ld_cs_u2(pr + (size_t)k * (PW_ / 4));
          rx[k] = u.x;
          ry[k] = u.y;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 11; ++k) {
          const int rel = j0 + k - (TAPS - 1);
          const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
          rx[k] = u.x;
          ry[k] = u.y;
        }
      }
      auto emit_ch = [&](const uint32_t (&arr)[11], int c_off, bool is_hi) {
        const uint2 w2 = __ldg(reinterpret_cast<const uint2*>(cw + (ch_glob + c_off) * TAPS));
        const float w0 = blo(w2.x), w1 = bhi(w2.x), w2_ = blo(w2.y), w3 = bhi(w2.y);
        uint32_t out4[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const bool ok0 = fast_in || ((j0 + j) < n);
          const bool ok1 = fast_in || ((j0 + j + 1) < n);
          const float f0 = is_hi ? bhi(arr[j]) : blo(arr[j]);
          const float f1 = is_hi ? bhi(arr[j + 1]) : blo(arr[j + 1]);
          const float f2 = is_hi ? bhi(arr[j + 2]) : blo(arr[j + 2]);
          const float f3 = is_hi ? bhi(arr[j + 3]) : blo(arr[j + 3]);
          const float f4 = is_hi ? bhi(arr[j + 4]) : blo(arr[j + 4]);
          const float y0 = conv4_silu_f32(f0, f1, f2, f3, w0, w1, w2_, w3, ok0);
          const float y1 = conv4_silu_f32(f1, f2, f3, f4, w0, w1, w2_, w3, ok1);
          const uint32_t bp = bf2_pack(y0, y1);
          out4[k] = h2(blo(bp), bhi(bp));
        }
        (reinterpret_cast<uint4*>(sm + S1_A1) + warp * (4 * 34))[c_off * 34 + lane] =
            make_uint4(out4[0], out4[1], out4[2], out4[3]);
      };
      emit_ch(rx, 0, false);
      emit_ch(rx, 1, true);
      emit_ch(ry, 2, false);
      emit_ch(ry, 3, true);
      __syncwarp();
#pragma unroll
      unsigned char* dst_vt = slot_dst(hd) + S_VT;
      uint4* sm_vt_w = reinterpret_cast<uint4*>(sm + S1_A1) + warp * (4 * 34);
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        const uint4 v = sm_vt_w[(lane & 3) * 34 + (8 * t + (lane >> 2))];
        st_l2_last_u4(dst_vt + warp * 2048 + t * 512 + lane * 16, v, pol_last);
      }
      __syncwarp();
    }
  }

  // Phase 2b: Q & K conv4+SiLU -> SMEM S1_Q / S1_K (untouched by Phase 2a's S1_A1+S1_TG staging!).
  {
    const int isk = warp >> 2;
    const int rw = warp & 3;
    const int j0 = 16 * rw;
    const int c4 = 4 * lane;
    const int ch_glob = isk * NK * DK + hk * DK + c4;
    const int ch_loc = G4_MODE ? (isk * GNK * DK + hk_loc * DK + c4) : ch_glob;
    unsigned char* qk_dst = sm + (isk ? S1_K : S1_Q);
    const bool fast_in = (r0 + j0 >= TAPS - 1) && (j0 + 16 <= n);
    const uint2* pr = reinterpret_cast<const uint2*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch_loc);
    uint32_t rx[11], ry[11];
    if (fast_in) {
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        const uint2 u = ld_cs_u2(pr + (size_t)k * (PW_ / 4));
        rx[k] = u.x;
        ry[k] = u.y;
      }
    } else {
#pragma unroll
      for (int k = 0; k < 11; ++k) {
        const int rel = j0 + k - (TAPS - 1);
        const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
        rx[k] = u.x;
        ry[k] = u.y;
      }
    }
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      if (b == 1) {
        rx[0] = rx[8]; rx[1] = rx[9]; rx[2] = rx[10];
        ry[0] = ry[8]; ry[1] = ry[9]; ry[2] = ry[10];
        if (fast_in) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint2 u = ld_cs_u2(pr + (size_t)(11 + j) * (PW_ / 4));
            rx[3 + j] = u.x;
            ry[3 + j] = u.y;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int rel = j0 + 8 + j;
            const uint2 u = (rel < n) ? load_conv_u2(r0 + rel, ch_loc, ch_glob) : make_uint2(0u, 0u);
            rx[3 + j] = u.x;
            ry[3 + j] = u.y;
          }
        }
      }
      {
        const uint4 wa = __ldg(reinterpret_cast<const uint4*>(cw + ch_glob * TAPS));
        const float w00 = blo(wa.x), w01 = bhi(wa.x), w02 = blo(wa.y), w03 = bhi(wa.y);
        const float w10 = blo(wa.z), w11 = bhi(wa.z), w12 = blo(wa.w), w13 = bhi(wa.w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = fast_in || (at < n);
          const float y0 = conv4_silu_f32(blo(rx[j]), blo(rx[j + 1]), blo(rx[j + 2]), blo(rx[j + 3]), w00, w01, w02, w03, ok);
          const float y1 = conv4_silu_f32(bhi(rx[j]), bhi(rx[j + 1]), bhi(rx[j + 2]), bhi(rx[j + 3]), w10, w11, w12, w13, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c4)) = bf2_pack(y0, y1);
        }
      }
      {
        const uint4 wb = __ldg(reinterpret_cast<const uint4*>(cw + (ch_glob + 2) * TAPS));
        const float w20 = blo(wb.x), w21 = bhi(wb.x), w22 = blo(wb.y), w23 = bhi(wb.y);
        const float w30 = blo(wb.z), w31 = bhi(wb.z), w32 = blo(wb.w), w33 = bhi(wb.w);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = fast_in || (at < n);
          const float y2 = conv4_silu_f32(blo(ry[j]), blo(ry[j + 1]), blo(ry[j + 2]), blo(ry[j + 3]), w20, w21, w22, w23, ok);
          const float y3 = conv4_silu_f32(bhi(ry[j]), bhi(ry[j + 1]), bhi(ry[j + 2]), bhi(ry[j + 3]), w30, w31, w32, w33, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c4 + 2)) = bf2_pack(y2, y3);
        }
      }
    }
  }

  __syncthreads();
  if constexpr (G4_MODE) {
    if (conv_g_out != nullptr && (r0 + CH >= rows) && rows >= (TAPS - 1) && tid < 64) {
      const int kind = tid >> 4;
      const int d_off = (tid & 15) * 8;
      const int ch_l = (kind == 0) ? (hk_loc * DK + d_off)
                     : (kind == 1) ? (GNK * DK + hk_loc * DK + d_off)
                     : (kind == 2) ? (2 * GNK * DK + hv_loc0 * DV + d_off)
                                   : (2 * GNK * DK + hv_loc1 * DV + d_off);
#pragma unroll
      for (int t = 0; t < TAPS - 1; ++t) {
        const uint4 v4 = ld_cs_u4(P + (size_t)(rows - (TAPS - 1) + t) * PW_ + ch_l);
        st_l2_last_u4(conv_g_out + (size_t)t * CG_ + ch_l, v4, pol_last);
      }
    }
    if ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u) {
      const int row_sub = tid >> 3, line_k = tid & 7;
      const int col_off = (line_k < 2) ? (hk_loc * DK + line_k * 64)
                        : (line_k < 4) ? (GNK * DK + hk_loc * DK + (line_k - 2) * 64)
                        : (line_k < 6) ? (2 * GNK * DK + hv_loc0 * DV + (line_k - 4) * 64)
                                       : (2 * GNK * DK + hv_loc1 * DV + (line_k - 6) * 64);
      const int r_end = min(r0 + 61, rows - (TAPS - 1));
      const int n_disc = r_end - r0;
      if (n_disc > 0) {
#pragma unroll
        for (int s = 0; s < 2; ++s) {
          const int j = row_sub + 32 * s;
          if (j < n_disc) v17c_l2_discard_128(P + (size_t)(r0 + j) * PW_ + col_off);
        }
      }
      if (c_local == 0 && strip_c0 > 0 && row_sub < (TAPS - 1)) {
        const int r_prev = r0 - (TAPS - 1) + row_sub;
        if (r_prev >= 0 && r_prev < rows - (TAPS - 1)) {
          v17c_l2_discard_128(P + (size_t)r_prev * PW_ + col_off);
        }
      }
    }
  }

  // Phase 3: Q/K L2 norm + Q~ -> B1[64:128], K~^T -> KT.
  {
    const int jr = 8 * warp + (lane >> 2);
    const float gj0 = fast_expf_(sm_f(O_CUM0)[jr]), rj0 = fast_expf_(sm_f(O_CUM0)[CH - 1] - sm_f(O_CUM0)[jr]);
    const float gj1 = fast_expf_(sm_f(O_CUM1)[jr]), rj1 = fast_expf_(sm_f(O_CUM1)[CH - 1] - sm_f(O_CUM1)[jr]);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {
      const uint32_t bb = su32(sm + (isk ? S1_K : S1_Q));
      uint32_t r[16];
      float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * warp + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          r[4 * t4 + m] = q4[m];
          const float a = blo(q4[m]), b = bhi(q4[m]);
          if (m & 1) {
            ss1 = __fmaf_rn(a, a, ss1);
            ss1 = __fmaf_rn(b, b, ss1);
          } else {
            ss0 = __fmaf_rn(a, a, ss0);
            ss0 = __fmaf_rn(b, b, ss0);
          }
        }
      }
      float ss = __fadd_rn(ss0, ss1);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));

      if (!isk) {
        unsigned char* d0 = slot_dst(0) + S_B1;
        unsigned char* d1 = slot_dst(1) + S_B1;
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const int ci = 4 * t4 + m;
            const float a = blo(r[ci]) * inv, b = bhi(r[ci]) * inv;
            pl4[m] = h2(a, b);
            const uint32_t off_q = (uint32_t)(ci * 2048 + (8 + warp) * 128 + lane * 4);
            st_l2_last_u32(d0 + off_q, h2(a * gj0, b * gj0), pol_last);
            st_l2_last_u32(d1 + off_q, h2(a * gj1, b * gj1), pol_last);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
      } else {
#pragma unroll
        for (int t4 = 0; t4 < 4; ++t4) {
          uint32_t pl4[4];
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            const uint32_t rv = r[4 * t4 + m];
            pl4[m] = h2(blo(rv) * inv, bhi(rv) * inv);
          }
          const int row = 8 * warp + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
          stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        }
        const uint32_t stage_w = su32(sm + S1_TG) + (uint32_t)(warp * 512);
        const uint32_t st_addr = stage_w + (uint32_t)((lane >> 3) * 128 + (lane & 7) * 16);
#pragma unroll 1
        for (int hd = 0; hd < 2; ++hd) {
          const float rf = (hd ? rj1 : rj0) * inv;
          unsigned char* dst_kt = slot_dst(hd) + S_KT;
#pragma unroll
          for (int t4 = 0; t4 < 4; ++t4) {
            uint32_t sc[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) {
              const uint32_t rv = r[4 * t4 + m];
              sc[m] = h2(blo(rv) * rf, bhi(rv) * rf);
            }
            stsm4t(st_addr, sc[0], sc[1], sc[2], sc[3]);
            __syncwarp();
            const uint4 v = *reinterpret_cast<const uint4*>(sm + S1_TG + warp * 512 + lane * 16);
            st_l2_last_u4(dst_kt + warp * 2048 + (4 * t4) * 128 + lane * 16, v, pol_last);
            __syncwarp();
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 4: Shared K@K^T and Q@K^T HMMA with 37.5% upper-triangle skip.
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
  const int blk_I = warp & 3, blk_J0 = 2 * (warp >> 2);
  const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
  const bool act0 = blk_J0 <= blk_I;
  const bool act1 = (blk_J0 + 1) <= blk_I;
  const uint32_t qbase = su32(sm + S1_Q), kbase = su32(sm + S1_K);
  const int mi = lane >> 3, mr = lane & 7;
  if (act0) {
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], b[4];
      ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[0], ak, b[0], b[1]);
      hmma(ack[1], ak, b[2], b[3]);
      hmma(acq[0], aq, b[0], b[1]);
      hmma(acq[1], aq, b[2], b[3]);
      if (act1) {
        ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
        hmma(ack[2], ak, b[0], b[1]);
        hmma(ack[3], ak, b[2], b[3]);
        hmma(acq[2], aq, b[0], b[1]);
        hmma(acq[3], aq, b[2], b[3]);
      }
    }
  }
  __syncthreads();

  // Phase 5 (V19.1 m_off2): Emit 0.0-way bank-free packed lower-tri A0 -> S1_Q, A1 -> S1_A1, and P -> S_PM.
  {
    const int g = lane >> 2, t4 = lane & 3;
    if (!act0) {
      unsigned char* pm0 = slot_dst(0) + S_PM;
      unsigned char* pm1 = slot_dst(1) + S_PM;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
          const uint32_t poff = off(64, j, i);
          st_l2_last_u32(pm0 + poff, 0u, pol_last);
          st_l2_last_u32(pm1 + poff, 0u, pol_last);
        }
    } else {
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const uint32_t cum_b = su32(sm + (hd ? O_CUM1 : O_CUM0));
        const uint32_t bet_b = su32(sm + (hd ? O_BET1 : O_BET0));
        const uint32_t am_b = su32(sm + (hd ? S1_A1 : S1_Q));
        unsigned char* pm_dst = slot_dst(hd) + S_PM;
        auto ld_s_f = [](uint32_t addr) -> float {
          float v;
          asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr));
          return v;
        };
        auto ld_s_f2 = [](uint32_t addr) -> float2 {
          float2 v;
          asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr));
          return v;
        };
        auto st_s_f2 = [](uint32_t addr, float a, float b) {
          asm volatile("st.shared.v2.f32 [%0], {%1, %2};\n" ::"r"(addr), "f"(a), "f"(b) : "memory");
        };
        const int m_g0 = m_off2(g, 2 * t4);
        const float cj0 = ld_s_f(cum_b + (uint32_t)(j0 + g) * 4u);
        const float bj0 = ld_s_f(bet_b + (uint32_t)(j0 + g) * 4u);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g, i), 0u, pol_last);
          } else {
            const float2 ci2 = ld_s_f2(cum_b + (uint32_t)i * 4u);
            const uint32_t blk_b = am_b + (uint32_t)(tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_M2_BLK_FLOATS * 4);
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            st_s_f2(blk_b + (uint32_t)((m_g0 ^ ((nt & 1) << 3)) * 4), a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][0], rt1 * acq[nt][1]), pol_last);
          }
        }
        const float cj1 = ld_s_f(cum_b + (uint32_t)(j0 + g + 8) * 4u);
        const float bj1 = ld_s_f(bet_b + (uint32_t)(j0 + g + 8) * 4u);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            st_l2_last_u32(pm_dst + off(64, j0 + g + 8, i), 0u, pol_last);
          } else {
            const float2 ci2 = ld_s_f2(cum_b + (uint32_t)i * 4u);
            const uint32_t blk_b = am_b + (uint32_t)(tri_blk(blk_I, blk_J0 + (nt >> 1)) * S1_M2_BLK_FLOATS * 4);
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            st_s_f2(blk_b + (uint32_t)((128 + (m_g0 ^ ((nt & 1) << 3))) * 4), a0, a1);
            st_l2_last_u32(pm_dst + off(64, j, i), h2(rt0 * acq[nt][2], rt1 * acq[nt][3]), pol_last);
          }
        }
      }
    }
  }
  __syncthreads();

  // Phase 6 (V19.1 m_off2): 0.0-way bank-free dual-head T = (I + A)^-1.
  {
    if (tid < 128) {
      const int hd = tid >> 6, p64 = tid & 63;
      const int I = p64 >> 4, ci = p64 & 15;
      float* blk = reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, I) * S1_M2_BLK_FLOATS;
      float x[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(blk + m_off2(j, l));
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[m_off2(j, l)], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
      asm volatile("bar.sync 3, 128;\n" ::: "memory");
      if (I & 1) {
#pragma unroll
        for (int j = 0; j < 16; ++j) blk[m_off2(j ^ 1, ci)] = x[j ^ 1];
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) blk[m_off2(j, ci)] = x[j];
      }
    }
    __syncthreads();

    auto m_slot = [&](int s) -> float* {
      return (s < 8) ? (reinterpret_cast<float*>(sm + S1_TG) + s * 256)
                     : (reinterpret_cast<float*>(sm + S1_Q + S1_M2_TRI_BYTES) + (s - 8) * 256);
    };
    auto blk_ptr = [&](int hd, int I, int J) -> float* {
      return reinterpret_cast<float*>(sm + (hd ? S1_A1 : S1_Q)) + tri_blk(I, J) * S1_M2_BLK_FLOATS;
    };

    // Wave 1 (6 warps active, 0.0-way bank conflicts via m_off2)
    if (warp < 2) {
      const int hd = warp;
      float* m_tmp = m_slot(hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 1, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 1, 1), m_tmp, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 1, 0), t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* m_tmp = m_slot(2 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 1), nullptr, lane);
      store16x16_m2(m_tmp, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 2, 2), m_tmp, nullptr, lane);
      store16x16_m2(m_slot(4 + hd), t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 2, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_slot(6 + hd), c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(hd, 3, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_slot(8 + hd), c1, 1.0f, lane);
    }
    __syncthreads();

    // Wave 2
    if (warp < 2) {
      const int hd = warp;
      float* m20 = m_slot(6 + hd);
      float c[2][4];
      load16x16_m2(c, m20, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 0), nullptr, lane);
      store16x16_m2(m20, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 2, 2), m20, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 2, 0), t, -1.0f, lane);
      copy_m2(blk_ptr(hd, 2, 1), m_slot(4 + hd), lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float* p30 = m_slot(8 + hd);
      float c0[2][4];
      load16x16_m2(c0, p30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 0), nullptr, lane);
      store16x16_m2(p30, c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 1), nullptr, lane);
      store16x16_m2(m_slot(2 + hd), c1, 1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 3, 2), m_slot(4 + hd), nullptr, lane);
      store16x16_m2(m_slot(hd), c, 1.0f, lane);
    }
    __syncthreads();

    // Wave 3
    if (warp < 2) {
      const int hd = warp;
      float* m30 = m_slot(8 + hd);
      float c[2][4];
      load16x16_m2(c, m30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 0), nullptr, lane);
      store16x16_m2(m30, c, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 3, 3), m30, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 3, 0), t, -1.0f, lane);
    } else if (warp < 4) {
      const int hd = warp - 2;
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM, true>(t, blk_ptr(hd, 3, 3), m_slot(2 + hd), m_slot(hd), lane);
      store16x16_m2(blk_ptr(hd, 3, 1), t, -1.0f, lane);
    } else if (warp < 6) {
      const int hd = warp - 4;
      float* m32 = m_slot(4 + hd);
      float c[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 2), nullptr, lane);
      store16x16_m2(m32, c, 1.0f, lane);
      __syncwarp();
      float t32[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t32, blk_ptr(hd, 3, 3), m32, nullptr, lane);
      __syncwarp();
      store16x16_m2(m32, t32, -1.0f, lane);
    }
    __syncthreads();
    if (warp == 4 || warp == 5) {
      const int hd = warp - 4;
      copy_m2(blk_ptr(hd, 3, 2), m_slot(4 + hd), lane);
    }
    __syncthreads();
  }

  // Phase 7 (V19.1 m_off2): Bank-free TG (S1_TG) + coalesced TB (dst+S_TB), then lower-tri W = TG @ K -> S_B1.
#pragma unroll 1
  for (int hd = 0; hd < 2; ++hd) {
    const float* am = reinterpret_cast<const float*>(sm + (hd ? S1_A1 : S1_Q));
    const float* beth = sm_f(hd ? O_BET1 : O_BET0);
    const float* bgh = sm_f(hd ? O_BG1 : O_BG0);
    unsigned char* dst = slot_dst(hd);
    {
      const int I = warp >> 1, r_in = ((warp & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(warp * 128 + lane * 4);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= warp) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * S1_M2_BLK_FLOATS;
          const float2 tv = *reinterpret_cast<const float2*>(blk + m_off2(r_in, c_in));
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        st_l2_last_u32(dst + S_TB + dst_off, tb_u32, pol_last);
        *reinterpret_cast<uint32_t*>(sm + S1_TG + dst_off) = tg_u32;
      }
    }
    __syncthreads();
    {
      const int dk0 = 64 * (warp >> 2);
      const uint32_t tbase = su32(sm + S1_TG);
      float w[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
      const int ks_max = (warp & 3) + 1;
#pragma unroll 1
      for (int ks = 0; ks < ks_max; ++ks) {
        uint32_t a[4];
        ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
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
          st_l2_last_u32(dst + S_B1 + off(128, j, dk), h2(-w[nt][2 * h], -w[nt][2 * h + 1]), pol_last);
        }
    }
    if (hd == 0) __syncthreads();
  }
}

template <bool TF32_1TERM>
__device__ __forceinline__ void prep_v13_chunk(const __nv_bfloat16* __restrict__ P,
                                               const __nv_bfloat16* __restrict__ cs,
                                               const __nv_bfloat16* __restrict__ cw, unsigned char* sm, int rows,
                                               int c, int hk, int p, float ea0, float ea1, float dtb0, float dtb1,
                                               uint32_t full0, uint32_t empty0) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int hv0 = 2 * hk, hv1 = hv0 + 1;
  const int r0 = c * CH, n = min(CH, rows - r0);
  const int pw = p >> 5, lane = p & 31;
  unsigned char* st0 = sm + V13_STG0;
  unsigned char* st1 = sm + V13_STG1;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };

  // Phase 1: Parallel gates + 2-warp Hillis-Steele cumsum (NO empty wait needed — Chain never reads CUM/BET/BG!).
  float g63_0 = 1.0f, g63_1 = 1.0f;
  if (p < 64) {
    float l0 = 0.0f, b0 = 0.0f, l1 = 0.0f, b1 = 0.0f;
    if (p < n) {
      const unsigned short* pr =
          reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + p) * PW_ + C_ + NV_ * DV + hv0;
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(pr));
      const uint32_t aa = __ldg(reinterpret_cast<const uint32_t*>(pr + NV_));
      l0 = -ea0 * softplusf_(blo(aa) + dtb0);
      l1 = -ea1 * softplusf_(bhi(aa) + dtb1);
      const uint32_t bp = bf2_pack(sigmoidf_(blo(bb)), sigmoidf_(bhi(bb)));
      b0 = blo(bp);
      b1 = bhi(bp);
    }
    float c0 = l0, c1 = l1;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      const float u1 = __shfl_up_sync(0xffffffffu, c1, step);
      if (lane >= step) {
        c0 += u0;
        c1 += u1;
      }
    }
    if (p == 31) {
      sm_f(V13_O_CARRY)[0] = c0;
      sm_f(V13_O_CARRY)[1] = c1;
    }
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (p >= 32) {
      c0 += sm_f(V13_O_CARRY)[0];
      c1 += sm_f(V13_O_CARRY)[1];
    }
    sm_f(V13_O_CUM0)[p] = c0;
    sm_f(V13_O_CUM1)[p] = c1;
    sm_f(V13_O_BET0)[p] = b0;
    sm_f(V13_O_BET1)[p] = b1;
    sm_f(V13_O_BG0)[p] = b0 * fast_expf_(c0);
    sm_f(V13_O_BG1)[p] = b1 * fast_expf_(c1);
    if (p == 63) {
      g63_0 = expf(c0);
      g63_1 = expf(c1);
    }
  }

  auto load_conv_pair = [&](int row_abs, int ch) -> uint32_t {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u32(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u32(P + (size_t)row_abs * PW_ + ch);
  };

  // Phase 2a: Direct Q & K 4-tap causal conv + SiLU + bf2_pack -> V13_PQ / V13_PK (rsw; ZERO qk pre-pass, NO empty wait!).
  {
    const int isk = p >> 7, rh = (p >> 6) & 1, j0 = 32 * rh, c_idx = p & 63, c2 = 2 * c_idx;
    const int ch = isk * NK * DK + hk * DK + c2;
    unsigned char* qk_dst = sm + (isk ? V13_PK : V13_PQ);
    if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
      uint32_t raw[11];
#pragma unroll
      for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(3 + 8 * (b + 1) + j) * (PW_ / 2));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, true);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, true);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + 8 * b + j, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    } else if (j0 >= n) {
#pragma unroll
      for (int j = 0; j < 32; ++j) *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + j, c2)) = 0u;
    } else {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      uint32_t raw[11];
      raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
      raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
      raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at_nxt = j0 + 8 * (b + 1) + j;
            nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = at < n;
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, ok);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    }
  }

  // Phase 2b/2c helper: Paired-channel LDG.32 (32/32 B/sector) V 4-tap conv + SiLU + bf2_pack -> SMEM st+V13_VT.
  auto conv_v_to_smem = [&](int hv, unsigned char* st) {
    const int c_idx = p & 63, dv0 = 2 * c_idx, dv1 = dv0 + 1;
    const int rq = p >> 6, j0 = 16 * rq;
    const int ch = 2 * NK * DK + hv * DV + dv0;
    unsigned char* dst_vt = st + V13_VT;
    if (r0 + j0 >= TAPS - 1 && j0 + 16 <= n) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
      uint32_t raw[11];
#pragma unroll
      for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
      for (int b = 0; b < 2; ++b) {
        uint32_t nxt[8];
        if (b == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(11 + j) * (PW_ / 2));
        }
        uint32_t out0[4], out1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const float y0a =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, true);
          const float y1a =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, true);
          const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00, w01,
                                           w02, w03, true);
          const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10, w11,
                                           w12, w13, true);
          const uint32_t bpa = bf2_pack(y0a, y1a);
          const uint32_t bpb = bf2_pack(y0b, y1b);
          out0[k] = h2(blo(bpa), blo(bpb));
          out1[k] = h2(bhi(bpa), bhi(bpb));
        }
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8 * b)) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8 * b)) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
        if (b == 0) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    } else if (j0 >= n) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8)) = z4;
    } else {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      uint32_t raw[11];
      raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
      raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
      raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
      for (int b = 0; b < 2; ++b) {
        uint32_t nxt[8];
        if (b == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at_nxt = j0 + 8 + j;
            nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
          }
        }
        uint32_t out0[4], out1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const bool oka = (j0 + 8 * b + j) < n;
          const bool okb = (j0 + 8 * b + j + 1) < n;
          const float y0a =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, oka);
          const float y1a =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, oka);
          const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00, w01,
                                           w02, w03, okb);
          const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10, w11,
                                           w12, w13, okb);
          const uint32_t bpa = bf2_pack(y0a, y1a);
          const uint32_t bpb = bf2_pack(y0b, y1b);
          out0[k] = h2(blo(bpa), blo(bpb));
          out1[k] = h2(bhi(bpa), bhi(bpb));
        }
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv0, j0 + 8 * b)) = make_uint4(out0[0], out0[1], out0[2], out0[3]);
        *reinterpret_cast<uint4*>(dst_vt + off(128, dv1, j0 + 8 * b)) = make_uint4(out1[0], out1[1], out1[2], out1[3]);
        if (b == 0) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    }
  };

  // Phase 2b: Wait empty0 (usually already free while Chain runs c-1 hv1!) -> write g63[0] & st0.VT.
  if (c >= 1) bar_wait(empty0, (uint32_t)(c - 1) & 1u);
  if (p == 63) sm_f(V13_O_G63)[0] = g63_0;
  conv_v_to_smem(hv0, st0);

  // Phase 2c: Wait empty1 -> write g63[1] & st1.VT.
  if (c >= 1) bar_wait(empty0 + 8, (uint32_t)(c - 1) & 1u);
  if (p == 63) sm_f(V13_O_G63)[1] = g63_1;
  conv_v_to_smem(hv1, st1);
  prep_bar();

  // Phase 3: Shared Q & K L2 norm ONCE -> plain FP16 (V13_PQ/V13_PK), Q~ -> st0/st1 B1[64:128], K~^T -> st0/st1 KT!
  {
    const int jr = 8 * pw + (lane >> 2);
    const float gj0 = fast_expf_(sm_f(V13_O_CUM0)[jr]), rj0 = fast_expf_(sm_f(V13_O_CUM0)[CH - 1] - sm_f(V13_O_CUM0)[jr]);
    const float gj1 = fast_expf_(sm_f(V13_O_CUM1)[jr]), rj1 = fast_expf_(sm_f(V13_O_CUM1)[CH - 1] - sm_f(V13_O_CUM1)[jr]);
    const uint32_t b1_0 = su32(st0 + V13_B1), kt_0 = su32(st0 + V13_KT);
    const uint32_t b1_1 = su32(st1 + V13_B1), kt_1 = su32(st1 + V13_KT);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {
      const uint32_t bb = su32(sm + (isk ? V13_PK : V13_PQ));
      uint32_t r[16];
      float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * pw + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          r[4 * t4 + m] = q4[m];
          const float a = blo(q4[m]), b = bhi(q4[m]);
          if (m & 1) {
            ss1 = __fmaf_rn(a, a, ss1);
            ss1 = __fmaf_rn(b, b, ss1);
          } else {
            ss0 = __fmaf_rn(a, a, ss0);
            ss0 = __fmaf_rn(b, b, ss0);
          }
        }
      }
      float ss = __fadd_rn(ss0, ss1);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));
      const float f0 = isk ? rj0 : gj0;
      const float f1 = isk ? rj1 : gj1;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t pl4[4], sc0[4], sc1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t rv = r[4 * t4 + m];
          const float a = blo(rv) * inv, b = bhi(rv) * inv;
          pl4[m] = h2(a, b);
          sc0[m] = h2(a * f0, b * f0);
          sc1[m] = h2(a * f1, b * f1);
        }
        const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
        stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        if (!isk) {
          stsm4(b1_0 + off(128, 64 + row, ch), sc0[0], sc0[1], sc0[2], sc0[3]);
          stsm4(b1_1 + off(128, 64 + row, ch), sc1[0], sc1[1], sc1[2], sc1[3]);
        } else {
          stsm4t(kt_0 + off(128, ch + (lane & 7), 8 * pw), sc0[0], sc0[1], sc0[2], sc0[3]);
          stsm4t(kt_1 + off(128, ch + (lane & 7), 8 * pw), sc1[0], sc1[1], sc1[2], sc1[3]);
        }
      }
    }
  }
  prep_bar();

  // Phase 4: Shared K@K^T & Q@K^T HMMA with 37.5% warp-uniform upper-triangle skip.
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
  const int blk_I = pw & 3, blk_J0 = 2 * (pw >> 2);
  const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
  const bool act0 = blk_J0 <= blk_I;
  const bool act1 = (blk_J0 + 1) <= blk_I;
  const uint32_t qbase = su32(sm + V13_PQ), kbase = su32(sm + V13_PK);
  const int mi = lane >> 3, mr = lane & 7;
  if (act0) {
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], b[4];
      ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[0], ak, b[0], b[1]);
      hmma(ack[1], ak, b[2], b[3]);
      hmma(acq[0], aq, b[0], b[1]);
      hmma(acq[1], aq, b[2], b[3]);
      if (act1) {
        ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
        hmma(ack[2], ak, b[0], b[1]);
        hmma(ack[3], ak, b[2], b[3]);
        hmma(acq[2], aq, b[0], b[1]);
        hmma(acq[3], aq, b[2], b[3]);
      }
    }
  }
  prep_bar();  // all V13_PQ reads done before packed A0 overwrites V13_PQ

  // Phase 4b: Emit packed lower-tri A0/A1 (m_off2, 0 bank conflicts) and P0/P1 directly into st0/st1 V13_PM!
  {
    const int g = lane >> 2, t4 = lane & 3;
    if (!act0) {
      unsigned char* pm0 = st0 + V13_PM;
      unsigned char* pm1 = st1 + V13_PM;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
          const uint32_t poff = off(64, j, i);
          *reinterpret_cast<uint32_t*>(pm0 + poff) = 0u;
          *reinterpret_cast<uint32_t*>(pm1 + poff) = 0u;
        }
    } else {
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const float* cumh = sm_f(hd ? V13_O_CUM1 : V13_O_CUM0);
        const float* beth = sm_f(hd ? V13_O_BET1 : V13_O_BET0);
        float* amh = reinterpret_cast<float*>(sm + (hd ? V13_PA1 : V13_PQ));
        unsigned char* pm_dst = (hd ? st1 : st0) + V13_PM;
        const float cj0 = cumh[j0 + g], bj0 = beth[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g, c_loc)) = make_float2(a0, a1);
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][0], rt1 * acq[nt][1]);
          }
        }
        const float cj1 = cumh[j0 + g + 8], bj1 = beth[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g + 8, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g + 8, c_loc)) = make_float2(a0, a1);
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][2], rt1 * acq[nt][3]);
          }
        }
      }
    }
  }
  prep_bar();

  // Phase 5: Dual-head parallel T = (I + A)^-1 on packed lower-tri m_off2 blocks (0.0-way bank conflicts!).
  // 5a: 8 diagonal 16x16 blocks in exact FP32 simultaneously across p < 128.
  {
    if (p < 128) {
      const int hd = p >> 6, p64 = p & 63;
      const int I = p64 >> 4, ci = p64 & 15;
      float* blk = reinterpret_cast<float*>(sm + (hd ? V13_PA1 : V13_PQ)) + tri_blk(I, I) * 256;
      float x[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(blk + m_off2(j, l));
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[m_off2(j, l)], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
      asm volatile("bar.sync 3, 128;\n" ::: "memory");
#pragma unroll
      for (int j = 0; j < 16; ++j) blk[m_off2(j, ci)] = x[j];
    }
    prep_bar();

    // 5b: 3-Wave balanced TF32 off-diagonal solve (6 prep warps active, 2 matmuls max/wave, m_off2 everywhere!).
    auto m_slot = [&](int s) -> float* {
      return (s < 8) ? (reinterpret_cast<float*>(sm + V13_PTG) + s * 256)
                     : (reinterpret_cast<float*>(sm + V13_PQ + V13_TRI_BYTES) + (s - 8) * 256);
    };
    auto blk_ptr = [&](int hd, int I, int J) -> float* {
      return reinterpret_cast<float*>(sm + (hd ? V13_PA1 : V13_PQ)) + tri_blk(I, J) * 256;
    };

    // Wave 1:
    if (pw < 2) {
      const int hd = pw;
      float* m_tmp = m_slot(hd);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 1, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_tmp, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 1, 1), m_tmp, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 1, 0), t, -1.0f, lane);
    } else if (pw < 4) {
      const int hd = pw - 2;
      float* m_tmp = m_slot(2 + hd);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 1), nullptr, lane);
      store16x16_m2(m_tmp, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 2, 2), m_tmp, nullptr, lane);
      store16x16_m2(m_slot(4 + hd), t, -1.0f, lane);
    } else if (pw < 6) {
      const int hd = pw - 4;
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 2, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_slot(6 + hd), c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(hd, 3, 0), blk_ptr(hd, 0, 0), nullptr, lane);
      store16x16_m2(m_slot(8 + hd), c1, 1.0f, lane);
    }
    prep_bar();

    // Wave 2:
    if (pw < 2) {
      const int hd = pw;
      float* m20 = m_slot(6 + hd);
      float c0[2][4];
      load16x16_m2(c0, m20, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 2, 1), blk_ptr(hd, 1, 0), nullptr, lane);
      store16x16_m2(m20, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 2, 2), m20, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 2, 0), t, -1.0f, lane);
      copy_m2(blk_ptr(hd, 2, 1), m_slot(4 + hd), lane);
    } else if (pw < 4) {
      const int hd = pw - 2;
      float* p30 = m_slot(8 + hd);
      float c0[2][4];
      load16x16_m2(c0, p30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 0), nullptr, lane);
      store16x16_m2(p30, c0, 1.0f, lane);
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(hd, 3, 1), blk_ptr(hd, 1, 1), nullptr, lane);
      store16x16_m2(m_slot(2 + hd), c1, 1.0f, lane);
    } else if (pw < 6) {
      const int hd = pw - 4;
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 3, 2), m_slot(4 + hd), nullptr, lane);
      store16x16_m2(m_slot(hd), c0, 1.0f, lane);
    }
    prep_bar();

    // Wave 3:
    float t32[2][4];
    if (pw < 2) {
      const int hd = pw;
      float* m30 = m_slot(8 + hd);
      float c0[2][4];
      load16x16_m2(c0, m30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 0), nullptr, lane);
      store16x16_m2(m30, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(hd, 3, 3), m30, nullptr, lane);
      store16x16_m2(blk_ptr(hd, 3, 0), t, -1.0f, lane);
    } else if (pw < 4) {
      const int hd = pw - 2;
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM, true>(t, blk_ptr(hd, 3, 3), m_slot(2 + hd), m_slot(hd), lane);
      store16x16_m2(blk_ptr(hd, 3, 1), t, -1.0f, lane);
    } else if (pw < 6) {
      const int hd = pw - 4;
      float* m32 = m_slot(4 + hd);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(hd, 3, 2), blk_ptr(hd, 2, 2), nullptr, lane);
      store16x16_m2(m32, c0, 1.0f, lane);
      __syncwarp();
      t32[0][0] = t32[0][1] = t32[0][2] = t32[0][3] = 0.0f;
      t32[1][0] = t32[1][1] = t32[1][2] = t32[1][3] = 0.0f;
      matmul16x16_tf32_m2<TF32_1TERM>(t32, blk_ptr(hd, 3, 3), m32, nullptr, lane);
    }
    prep_bar();  // guarantees pw 0..1 finished reading A_32 before T_32 overwrites blk(3,2)
    if (pw == 4 || pw == 5) {
      const int hd = pw - 4;
      store16x16_m2(blk_ptr(hd, 3, 2), t32, -1.0f, lane);
    }
    prep_bar();
  }

  // Phase 6: Emit TB -> st[hd].TB & TG -> V13_PTG, lower-tri W = TG @ K -> st[hd].B1[0:64], signal full[hd]!
#pragma unroll 1
  for (int hd = 0; hd < 2; ++hd) {
    const float* am = reinterpret_cast<const float*>(sm + (hd ? V13_PA1 : V13_PQ));
    const float* beth = sm_f(hd ? V13_O_BET1 : V13_O_BET0);
    const float* bgh = sm_f(hd ? V13_O_BG1 : V13_O_BG0);
    unsigned char* sth = hd ? st1 : st0;
    {
      const int I = pw >> 1, r_in = ((pw & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(pw * 128 + lane * 4);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= pw) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * 256;
          const float2 tv = *reinterpret_cast<const float2*>(blk + m_off2(r_in, c_in));
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        *reinterpret_cast<uint32_t*>(sth + V13_TB + dst_off) = tb_u32;
        *reinterpret_cast<uint32_t*>(sm + V13_PTG + dst_off) = tg_u32;
      }
    }
    prep_bar();
    {
      const int dk0 = 64 * (pw >> 2);
      const uint32_t tbase = su32(sm + V13_PTG);
      float w[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
      const int ks_max = (pw & 3) + 1;
#pragma unroll 1
      for (int ks = 0; ks < ks_max; ++ks) {
        uint32_t a[4];
        ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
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
          *reinterpret_cast<uint32_t*>(sth + V13_B1 + off(128, j, dk)) = h2(-w[nt][2 * h], -w[nt][2 * h + 1]);
        }
    }
    proxy_fence();
    prep_bar();
    if (p == 0) bar_arrive(full0 + 8 * hd);
  }
}

// -----------------------------------------------------------------------------
// V17 Interleaved Bank-Free Dual-Head Prep (`prep_v17_chunk`):
//   1. Defers `bar_wait(empty1)` until AFTER Q/K conv + hv0 V-conv + Q/K norm + K@K^T & Q@K^T HMMA
//      (kills the 18,883-sample Rank-0 `empty0+8` stall!).
//   2. Solves T0 + emits TB0/W0 + signals `full0` BEFORE `hv1` V-conv / T1 / W1
//      (kills the 10,899-sample Rank-3 Chain `full0` stall!).
//   3. Bank-free `conv_v_to_smem` (`swap_st = (c_idx & 4) != 0` -> kills 2.096M excessive SMEM wavefronts!).
//   4. Bank-free diagonal T-solve (`jj = j ^ (I & 1)` -> kills 524K excessive SMEM wavefronts!).
//   5. Optional `DISCARD_P`: `v17c_l2_discard_128()` on dead Q/K/V lines of P (99.5% of P, 100% race-free!).
// 100% bit-identical math to `prep_v13_chunk` (+0.000000 dNLL!).
// -----------------------------------------------------------------------------
template <bool TF32_1TERM, bool DISCARD_P = false>
__device__ __forceinline__ void prep_v17_chunk(const __nv_bfloat16* __restrict__ P,
                                               const __nv_bfloat16* __restrict__ cs,
                                               const __nv_bfloat16* __restrict__ cw, unsigned char* sm, int rows,
                                               int c, int hk, int p, float ea0, float ea1, float dtb0, float dtb1,
                                               uint32_t full0, uint32_t empty0) {
  constexpr int NV_ = 32;
  constexpr int C_ = Dim<NV_>::C, PW_ = Dim<NV_>::PW;
  const int hv0 = 2 * hk, hv1 = hv0 + 1;
  const int r0 = c * CH, n = min(CH, rows - r0);
  const int pw = p >> 5, lane = p & 31;
  unsigned char* st0 = sm + V13_STG0;
  unsigned char* st1 = sm + V13_STG1;
  auto sm_f = [&](int byte_off) -> float* { return reinterpret_cast<float*>(sm + byte_off); };
  const bool p_aligned128 = DISCARD_P && ((reinterpret_cast<uintptr_t>(P) & 127u) == 0u);

  // Phase 1: Dual-head gates (a, b -> lam, cum, bet, bg, g63_0/1) in p < 64.
  float g63_0 = 1.0f, g63_1 = 1.0f;
  if (p < 64) {
    float l0 = 0.0f, b0 = 0.0f, l1 = 0.0f, b1 = 0.0f;
    if (p < n) {
      const unsigned short* pr =
          reinterpret_cast<const unsigned short*>(P) + (size_t)(r0 + p) * PW_ + C_ + NV_ * DV + hv0;
      const uint32_t bb = __ldg(reinterpret_cast<const uint32_t*>(pr));
      const uint32_t aa = __ldg(reinterpret_cast<const uint32_t*>(pr + NV_));
      l0 = -ea0 * softplusf_(blo(aa) + dtb0);
      l1 = -ea1 * softplusf_(bhi(aa) + dtb1);
      const uint32_t bp = bf2_pack(sigmoidf_(blo(bb)), sigmoidf_(bhi(bb)));
      b0 = blo(bp);
      b1 = bhi(bp);
    }
    float c0 = l0, c1 = l1;
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
      const float u0 = __shfl_up_sync(0xffffffffu, c0, step);
      const float u1 = __shfl_up_sync(0xffffffffu, c1, step);
      if (lane >= step) {
        c0 += u0;
        c1 += u1;
      }
    }
    if (p == 31) {
      sm_f(V13_O_CARRY)[0] = c0;
      sm_f(V13_O_CARRY)[1] = c1;
    }
    asm volatile("bar.sync 3, 64;\n" ::: "memory");
    if (p >= 32) {
      c0 += sm_f(V13_O_CARRY)[0];
      c1 += sm_f(V13_O_CARRY)[1];
    }
    sm_f(V13_O_CUM0)[p] = c0;
    sm_f(V13_O_CUM1)[p] = c1;
    sm_f(V13_O_BET0)[p] = b0;
    sm_f(V13_O_BET1)[p] = b1;
    sm_f(V13_O_BG0)[p] = b0 * fast_expf_(c0);
    sm_f(V13_O_BG1)[p] = b1 * fast_expf_(c1);
    if (p == 63) {
      g63_0 = expf(c0);
      g63_1 = expf(c1);
    }
  }

  auto load_conv_pair = [&](int row_abs, int ch) -> uint32_t {
    if (row_abs >= rows) return 0u;
    if (row_abs < 0) return ld_cs_u32(cs + (size_t)(row_abs + TAPS - 1) * C_ + ch);
    return ld_cs_u32(P + (size_t)row_abs * PW_ + ch);
  };

  // Phase 2a: Direct Q & K 4-tap causal conv + SiLU -> V13_PQ / V13_PK.
  {
    const int isk = p >> 7, rh = (p >> 6) & 1, j0 = 32 * rh, c_idx = p & 63, c2 = 2 * c_idx;
    const int ch = isk * NK * DK + hk * DK + c2;
    unsigned char* qk_dst = sm + (isk ? V13_PK : V13_PQ);
    if (r0 + j0 >= TAPS - 1 && j0 + 32 <= n) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
      uint32_t raw[11];
#pragma unroll
      for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(3 + 8 * (b + 1) + j) * (PW_ / 2));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, true);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, true);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + 8 * b + j, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    } else if (j0 >= n) {
#pragma unroll
      for (int j = 0; j < 32; ++j) *reinterpret_cast<uint32_t*>(qk_dst + rsw(j0 + j, c2)) = 0u;
    } else {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      uint32_t raw[11];
      raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
      raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
      raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        uint32_t nxt[8];
        if (b < 3) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at_nxt = j0 + 8 * (b + 1) + j;
            nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int at = j0 + 8 * b + j;
          const bool ok = at < n;
          const float y0 =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, ok);
          const float y1 =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, ok);
          *reinterpret_cast<uint32_t*>(qk_dst + rsw(at, c2)) = bf2_pack(y0, y1);
        }
        if (b < 3) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    }
    if constexpr (DISCARD_P) {
      prep_bar();
      if (p_aligned128) {
        const int row_abs = r0 - (TAPS - 1) + (p & 63);
        const int line_k = p >> 6;
        if (row_abs >= 0 && row_abs < rows - (TAPS - 1)) {
          const int col_d = (line_k < 2) ? (hk * DK + line_k * 64) : (NK * DK + hk * DK + (line_k - 2) * 64);
          v17c_l2_discard_128(P + (size_t)row_abs * PW_ + col_d);
        }
      }
    }
  }

  // Bank-free V 4-tap conv + SiLU -> st+V13_VT (swap_st = (c_idx & 4) != 0 eliminates 2-way STS.128 bank conflicts!).
  auto conv_v_to_smem_bf = [&](int hv, unsigned char* st) {
    const int c_idx = p & 63, dv0 = 2 * c_idx, dv1 = dv0 + 1;
    const bool swap_st = (c_idx & 4) != 0;
    const int rq = p >> 6, j0 = 16 * rq;
    const int ch = 2 * NK * DK + hv * DV + dv0;
    unsigned char* dst_vt = st + V13_VT;
    if (r0 + j0 >= TAPS - 1 && j0 + 16 <= n) {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      const uint32_t* pr = reinterpret_cast<const uint32_t*>(P + (size_t)(r0 + j0 - (TAPS - 1)) * PW_ + ch);
      uint32_t raw[11];
#pragma unroll
      for (int k = 0; k < 11; ++k) raw[k] = ld_cs_u32(pr + (size_t)k * (PW_ / 2));
#pragma unroll 1
      for (int b = 0; b < 2; ++b) {
        uint32_t nxt[8];
        if (b == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) nxt[j] = ld_cs_u32(pr + (size_t)(11 + j) * (PW_ / 2));
        }
        uint32_t out0[4], out1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const float y0a =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, true);
          const float y1a =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, true);
          const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00, w01,
                                           w02, w03, true);
          const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10, w11,
                                           w12, w13, true);
          const uint32_t bpa = bf2_pack(y0a, y1a);
          const uint32_t bpb = bf2_pack(y0b, y1b);
          out0[k] = h2(blo(bpa), blo(bpb));
          out1[k] = h2(bhi(bpa), bhi(bpb));
        }
        const uint4 u0 = make_uint4(out0[0], out0[1], out0[2], out0[3]);
        const uint4 u1 = make_uint4(out1[0], out1[1], out1[2], out1[3]);
        *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv1 : dv0, j0 + 8 * b)) = swap_st ? u1 : u0;
        *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv0 : dv1, j0 + 8 * b)) = swap_st ? u0 : u1;
        if (b == 0) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    } else if (j0 >= n) {
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv1 : dv0, j0)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv0 : dv1, j0)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv1 : dv0, j0 + 8)) = z4;
      *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv0 : dv1, j0 + 8)) = z4;
    } else {
      const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(cw + ch * TAPS));
      const float w00 = blo(w4.x), w01 = bhi(w4.x), w02 = blo(w4.y), w03 = bhi(w4.y);
      const float w10 = blo(w4.z), w11 = bhi(w4.z), w12 = blo(w4.w), w13 = bhi(w4.w);
      uint32_t raw[11];
      raw[0] = (j0 - 3 < n) ? load_conv_pair(r0 + j0 - 3, ch) : 0u;
      raw[1] = (j0 - 2 < n) ? load_conv_pair(r0 + j0 - 2, ch) : 0u;
      raw[2] = (j0 - 1 < n) ? load_conv_pair(r0 + j0 - 1, ch) : 0u;
#pragma unroll
      for (int j = 0; j < 8; ++j) raw[3 + j] = (j0 + j < n) ? load_conv_pair(r0 + j0 + j, ch) : 0u;
#pragma unroll 1
      for (int b = 0; b < 2; ++b) {
        uint32_t nxt[8];
        if (b == 0) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int at_nxt = j0 + 8 + j;
            nxt[j] = (at_nxt < n) ? load_conv_pair(r0 + at_nxt, ch) : 0u;
          }
        }
        uint32_t out0[4], out1[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = 2 * k;
          const bool oka = (j0 + 8 * b + j) < n;
          const bool okb = (j0 + 8 * b + j + 1) < n;
          const float y0a =
              conv4_silu_f32(blo(raw[j]), blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), w00, w01, w02, w03, oka);
          const float y1a =
              conv4_silu_f32(bhi(raw[j]), bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), w10, w11, w12, w13, oka);
          const float y0b = conv4_silu_f32(blo(raw[j + 1]), blo(raw[j + 2]), blo(raw[j + 3]), blo(raw[j + 4]), w00, w01,
                                           w02, w03, okb);
          const float y1b = conv4_silu_f32(bhi(raw[j + 1]), bhi(raw[j + 2]), bhi(raw[j + 3]), bhi(raw[j + 4]), w10, w11,
                                           w12, w13, okb);
          const uint32_t bpa = bf2_pack(y0a, y1a);
          const uint32_t bpb = bf2_pack(y0b, y1b);
          out0[k] = h2(blo(bpa), blo(bpb));
          out1[k] = h2(bhi(bpa), bhi(bpb));
        }
        const uint4 u0 = make_uint4(out0[0], out0[1], out0[2], out0[3]);
        const uint4 u1 = make_uint4(out1[0], out1[1], out1[2], out1[3]);
        *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv1 : dv0, j0 + 8 * b)) = swap_st ? u1 : u0;
        *reinterpret_cast<uint4*>(dst_vt + off(128, swap_st ? dv0 : dv1, j0 + 8 * b)) = swap_st ? u0 : u1;
        if (b == 0) {
          raw[0] = raw[8];
          raw[1] = raw[9];
          raw[2] = raw[10];
#pragma unroll
          for (int j = 0; j < 8; ++j) raw[3 + j] = nxt[j];
        }
      }
    }
    if constexpr (DISCARD_P) {
      prep_bar();
      if (p_aligned128 && p < 128) {
        const int row_abs = r0 - (TAPS - 1) + (p & 63);
        const int line_v = p >> 6;
        if (row_abs >= 0 && row_abs < rows - (TAPS - 1)) {
          v17c_l2_discard_128(P + (size_t)row_abs * PW_ + 2 * NK * DK + hv * DV + line_v * 64);
        }
      }
    }
  };

  // Phase 2b: Wait empty0 ONLY (st0 is free while Chain runs c-1 hv1!) -> write g63[0] & st0.VT.
  if (c >= 1) bar_wait(empty0, (uint32_t)(c - 1) & 1u);
  if (p == 63) sm_f(V13_O_G63)[0] = g63_0;
  conv_v_to_smem_bf(hv0, st0);

  // Deferred Phase 2c wait: wait empty1 AFTER Q/K conv + hv0 V-conv (already free while DRAM loads ran!),
  // defer hv1 V-conv until AFTER hv0 full0 is signaled so Chain starts hv0 immediately!
  if (c >= 1) bar_wait(empty0 + 8, (uint32_t)(c - 1) & 1u);
  if (p == 63) sm_f(V13_O_G63)[1] = g63_1;
  prep_bar();

  // Phase 3: Shared Q & K L2 norm ONCE (100% bit-identical to prep_v13_chunk!) -> plain FP16 (V13_PQ/V13_PK),
  // exact single-round FP32->FP16 Q~ -> st0/st1 B1[64:128], K~^T -> st0/st1 KT!
  {
    const int jr_norm = 8 * pw + (lane >> 2);
    const float gj0 = fast_expf_(sm_f(V13_O_CUM0)[jr_norm]);
    const float rj0 = fast_expf_(sm_f(V13_O_CUM0)[CH - 1] - sm_f(V13_O_CUM0)[jr_norm]);
    const float gj1 = fast_expf_(sm_f(V13_O_CUM1)[jr_norm]);
    const float rj1 = fast_expf_(sm_f(V13_O_CUM1)[CH - 1] - sm_f(V13_O_CUM1)[jr_norm]);
    const uint32_t b1_0 = su32(st0 + V13_B1), kt_0 = su32(st0 + V13_KT);
    const uint32_t b1_1 = su32(st1 + V13_B1), kt_1 = su32(st1 + V13_KT);
#pragma unroll 1
    for (int isk = 0; isk < 2; ++isk) {
      const uint32_t bb = su32(sm + (isk ? V13_PK : V13_PQ));
      uint32_t r[16];
      float ss0 = 0.0f, ss1 = 0.0f;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t q4[4];
        ldsm4(q4, bb + rsw(8 * pw + (lane & 7), 8 * (4 * t4 + (lane >> 3))));
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          r[4 * t4 + m] = q4[m];
          const float a = blo(q4[m]), b = bhi(q4[m]);
          if (m & 1) {
            ss1 = __fmaf_rn(a, a, ss1);
            ss1 = __fmaf_rn(b, b, ss1);
          } else {
            ss0 = __fmaf_rn(a, a, ss0);
            ss0 = __fmaf_rn(b, b, ss0);
          }
        }
      }
      float ss = __fadd_rn(ss0, ss1);
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 1));
      ss = __fadd_rn(ss, __shfl_xor_sync(0xffffffffu, ss, 2));
      float inv = rcp_(sqrt_(ss + 1e-6f));
      if (!isk) inv = inv * (1.0f / sqrtf((float)DK));
      const float f0 = isk ? rj0 : gj0;
      const float f1 = isk ? rj1 : gj1;
#pragma unroll
      for (int t4 = 0; t4 < 4; ++t4) {
        uint32_t pl4[4], sc0[4], sc1[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          const uint32_t rv = r[4 * t4 + m];
          const float a = blo(rv) * inv, b = bhi(rv) * inv;
          pl4[m] = h2(a, b);
          sc0[m] = h2(a * f0, b * f0);
          sc1[m] = h2(a * f1, b * f1);
        }
        const int row = 8 * pw + (lane & 7), ch = 8 * (4 * t4 + (lane >> 3));
        stsm4(bb + rsw(row, ch), pl4[0], pl4[1], pl4[2], pl4[3]);
        if (!isk) {
          stsm4(b1_0 + off(128, 64 + row, ch), sc0[0], sc0[1], sc0[2], sc0[3]);
          stsm4(b1_1 + off(128, 64 + row, ch), sc1[0], sc1[1], sc1[2], sc1[3]);
        } else {
          stsm4t(kt_0 + off(128, ch + (lane & 7), 8 * pw), sc0[0], sc0[1], sc0[2], sc0[3]);
          stsm4t(kt_1 + off(128, ch + (lane & 7), 8 * pw), sc1[0], sc1[1], sc1[2], sc1[3]);
        }
      }
    }
  }
  prep_bar();

  // Phase 4a: Shared K@K^T & Q@K^T HMMA.
  float ack[4][4], acq[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) ack[nt][e] = acq[nt][e] = 0.0f;
  const int blk_I = pw & 3, blk_J0 = 2 * (pw >> 2);
  const int j0 = 16 * blk_I, i0 = 16 * blk_J0;
  const bool act0 = blk_J0 <= blk_I;
  const bool act1 = (blk_J0 + 1) <= blk_I;
  const uint32_t qbase = su32(sm + V13_PQ), kbase = su32(sm + V13_PK);
  const int mi = lane >> 3, mr = lane & 7;
  if (act0) {
#pragma unroll 1
    for (int ks = 0; ks < 8; ++ks) {
      uint32_t ak[4], aq[4], b[4];
      ldsm4(ak, kbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(aq, qbase + rsw(j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
      ldsm4(b, kbase + rsw(i0 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
      hmma(ack[0], ak, b[0], b[1]);
      hmma(ack[1], ak, b[2], b[3]);
      hmma(acq[0], aq, b[0], b[1]);
      hmma(acq[1], aq, b[2], b[3]);
      if (act1) {
        ldsm4(b, kbase + rsw(i0 + 16 + (mi >> 1) * 8 + mr, 16 * ks + (mi & 1) * 8));
        hmma(ack[2], ak, b[0], b[1]);
        hmma(ack[3], ak, b[2], b[3]);
        hmma(acq[2], aq, b[0], b[1]);
        hmma(acq[3], aq, b[2], b[3]);
      }
    }
  }
  prep_bar();  // finish all V13_PQ reads before Phase 4b writes packed A0 into V13_PQ

  // Phase 4b: Emit packed lower-tri A0/A1 (m_off2) and P0/P1 directly into st0/st1 V13_PM!
  {
    const int g = lane >> 2, t4 = lane & 3;
    if (!act0) {
      unsigned char* pm0 = st0 + V13_PM;
      unsigned char* pm1 = st1 + V13_PM;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
          const int j = j0 + g + 8 * hl, i = i0 + 8 * nt + 2 * t4;
          const uint32_t poff = off(64, j, i);
          *reinterpret_cast<uint32_t*>(pm0 + poff) = 0u;
          *reinterpret_cast<uint32_t*>(pm1 + poff) = 0u;
        }
    } else {
#pragma unroll 1
      for (int hd = 0; hd < 2; ++hd) {
        const float* cumh = sm_f(hd ? V13_O_CUM1 : V13_O_CUM0);
        const float* beth = sm_f(hd ? V13_O_BET1 : V13_O_BET0);
        float* amh = reinterpret_cast<float*>(sm + (hd ? V13_PA1 : V13_PQ));
        unsigned char* pm_dst = (hd ? st1 : st0) + V13_PM;
        const float cj0 = cumh[j0 + g], bj0 = beth[j0 + g];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj0 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj0 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj0 * rt0 * ack[nt][0] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj0 * rt1 * ack[nt][1] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g, c_loc)) = make_float2(a0, a1);
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][0], rt1 * acq[nt][1]);
          }
        }
        const float cj1 = cumh[j0 + g + 8], bj1 = beth[j0 + g + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int i = i0 + 8 * nt + 2 * t4;
          if (nt >= 2 && !act1) {
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j0 + g + 8, i)) = 0u;
          } else {
            const float2 ci2 = *reinterpret_cast<const float2*>(cumh + i);
            float* blk_a = amh + tri_blk(blk_I, blk_J0 + (nt >> 1)) * 256;
            const int c_loc = 8 * (nt & 1) + 2 * t4;
            const int j = j0 + g + 8;
            const float rt0 = (i <= j) ? fast_expf_(fminf(cj1 - ci2.x, 0.0f)) : 0.0f;
            const float rt1 = ((i + 1) <= j) ? fast_expf_(fminf(cj1 - ci2.y, 0.0f)) : 0.0f;
            const float a0 = (i < j) ? bj1 * rt0 * ack[nt][2] : 0.0f;
            const float a1 = ((i + 1) < j) ? bj1 * rt1 * ack[nt][3] : 0.0f;
            *reinterpret_cast<float2*>(blk_a + m_off2(g + 8, c_loc)) = make_float2(a0, a1);
            *reinterpret_cast<uint32_t*>(pm_dst + off(64, j, i)) = h2(rt0 * acq[nt][2], rt1 * acq[nt][3]);
          }
        }
      }
    }
  }
  prep_bar();

  auto m_slot = [&](int s) -> float* {
    return (s < 8) ? (reinterpret_cast<float*>(sm + V13_PTG) + s * 256)
                   : (reinterpret_cast<float*>(sm + V13_PQ + V13_TRI_BYTES) + (s - 8) * 256);
  };
  auto solve_and_emit_head = [&](int hd) {
    auto blk_ptr = [&](int I, int J) -> float* {
      return reinterpret_cast<float*>(sm + (hd ? V13_PA1 : V13_PQ)) + tri_blk(I, J) * 256;
    };
    if (p < 64) {
      const int I = p >> 4, ci = p & 15;
      float* blk = blk_ptr(I, I);
      float x[16];
#pragma unroll
      for (int l = 0; l < 16; ++l) x[l] = (l == ci) ? 1.0f : 0.0f;
#pragma unroll
      for (int j = 1; j < 16; ++j) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int l = 0; l + 3 < j; l += 4) {
          const float4 a4 = *reinterpret_cast<const float4*>(blk + m_off2(j, l));
          s0 = fmaf(a4.x, x[l], s0);
          s1 = fmaf(a4.y, x[l + 1], s1);
          s2 = fmaf(a4.z, x[l + 2], s2);
          s3 = fmaf(a4.w, x[l + 3], s3);
        }
#pragma unroll
        for (int l = j & ~3; l < j; ++l) s0 = fmaf(blk[m_off2(j, l)], x[l], s0);
        const float sum = (s0 + s1) + (s2 + s3);
        if (j > ci) x[j] = -sum;
      }
      asm volatile("bar.sync 3, 64;\n" ::: "memory");
      if (I & 1) {
#pragma unroll
        for (int j = 0; j < 16; ++j) blk[m_off2(j ^ 1, ci)] = x[j ^ 1];
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) blk[m_off2(j, ci)] = x[j];
      }
    }
    prep_bar();

    // Wave 1:
    if (pw == 0) {
      float* m_tmp = m_slot(0);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(1, 0), blk_ptr(0, 0), nullptr, lane);
      store16x16_m2(m_tmp, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(1, 1), m_tmp, nullptr, lane);
      store16x16_m2(blk_ptr(1, 0), t, -1.0f, lane);
    } else if (pw == 1) {
      float* m_tmp = m_slot(2);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(2, 1), blk_ptr(1, 1), nullptr, lane);
      store16x16_m2(m_tmp, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(2, 2), m_tmp, nullptr, lane);
      store16x16_m2(m_slot(4), t, -1.0f, lane);
    } else if (pw == 2) {
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(2, 0), blk_ptr(0, 0), nullptr, lane);
      store16x16_m2(m_slot(6), c0, 1.0f, lane);
    } else if (pw == 3) {
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(3, 0), blk_ptr(0, 0), nullptr, lane);
      store16x16_m2(m_slot(8), c1, 1.0f, lane);
    }
    prep_bar();

    // Wave 2:
    if (pw == 0) {
      float* m20 = m_slot(6);
      float c0[2][4];
      load16x16_m2(c0, m20, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(2, 1), blk_ptr(1, 0), nullptr, lane);
      store16x16_m2(m20, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(2, 2), m20, nullptr, lane);
      store16x16_m2(blk_ptr(2, 0), t, -1.0f, lane);
      copy_m2(blk_ptr(2, 1), m_slot(4), lane);
    } else if (pw == 1) {
      float* p30 = m_slot(8);
      float c0[2][4];
      load16x16_m2(c0, p30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(3, 1), blk_ptr(1, 0), nullptr, lane);
      store16x16_m2(p30, c0, 1.0f, lane);
    } else if (pw == 2) {
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(3, 2), m_slot(4), nullptr, lane);
      store16x16_m2(m_slot(0), c0, 1.0f, lane);
    } else if (pw == 3) {
      float c1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c1, blk_ptr(3, 1), blk_ptr(1, 1), nullptr, lane);
      store16x16_m2(m_slot(2), c1, 1.0f, lane);
    }
    prep_bar();

    // Wave 3:
    float t32[2][4];
    if (pw == 0) {
      float* m30 = m_slot(8);
      float c0[2][4];
      load16x16_m2(c0, m30, lane);
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(3, 2), blk_ptr(2, 0), nullptr, lane);
      store16x16_m2(m30, c0, 1.0f, lane);
      __syncwarp();
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(t, blk_ptr(3, 3), m30, nullptr, lane);
      store16x16_m2(blk_ptr(3, 0), t, -1.0f, lane);
    } else if (pw == 1) {
      float t[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM, true>(t, blk_ptr(3, 3), m_slot(2), m_slot(0), lane);
      store16x16_m2(blk_ptr(3, 1), t, -1.0f, lane);
    } else if (pw == 2) {
      float* m32 = m_slot(4);
      float c0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      matmul16x16_tf32_m2<TF32_1TERM>(c0, blk_ptr(3, 2), blk_ptr(2, 2), nullptr, lane);
      store16x16_m2(m32, c0, 1.0f, lane);
      __syncwarp();
      t32[0][0] = t32[0][1] = t32[0][2] = t32[0][3] = 0.0f;
      t32[1][0] = t32[1][1] = t32[1][2] = t32[1][3] = 0.0f;
      matmul16x16_tf32_m2<TF32_1TERM>(t32, blk_ptr(3, 3), m32, nullptr, lane);
    }
    prep_bar();
    if (pw == 2) store16x16_m2(blk_ptr(3, 2), t32, -1.0f, lane);
    prep_bar();

    // Phase 6: Emit TB -> st[hd].TB & TG -> V13_PTG, lower-tri W = TG @ K -> st[hd].B1[0:64], signal full[hd]!
    const float* am = reinterpret_cast<const float*>(sm + (hd ? V13_PA1 : V13_PQ));
    const float* beth = sm_f(hd ? V13_O_BET1 : V13_O_BET0);
    const float* bgh = sm_f(hd ? V13_O_BG1 : V13_O_BG0);
    unsigned char* sth = hd ? st1 : st0;
    {
      const int I = pw >> 1, r_in = ((pw & 1) << 3) + (lane >> 2), i_sub = 2 * (lane & 3);
      const uint32_t lane_off_b = (uint32_t)(pw * 128 + lane * 4);
#pragma unroll
      for (int kb = 0; kb < 8; ++kb) {
        const uint32_t dst_off = (uint32_t)(kb * 1024) + lane_off_b;
        uint32_t tb_u32 = 0u, tg_u32 = 0u;
        if (kb <= pw) {
          const int J = kb >> 1, c_in = ((kb & 1) << 3) + i_sub, i = 8 * kb + i_sub;
          const float* blk = am + tri_blk(I, J) * 256;
          const float2 tv = *reinterpret_cast<const float2*>(blk + m_off2(r_in, c_in));
          const float2 b2 = *reinterpret_cast<const float2*>(beth + i);
          const float2 bg2 = *reinterpret_cast<const float2*>(bgh + i);
          tb_u32 = h2(tv.x * b2.x, tv.y * b2.y);
          tg_u32 = h2(tv.x * bg2.x, tv.y * bg2.y);
        }
        *reinterpret_cast<uint32_t*>(sth + V13_TB + dst_off) = tb_u32;
        *reinterpret_cast<uint32_t*>(sm + V13_PTG + dst_off) = tg_u32;
      }
    }
    prep_bar();
    {
      const int dk0 = 64 * (pw >> 2);
      const uint32_t tbase = su32(sm + V13_PTG);
      float w[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) w[nt][e] = 0.0f;
      const int ks_max = (pw & 3) + 1;
#pragma unroll 1
      for (int ks = 0; ks < ks_max; ++ks) {
        uint32_t a[4];
        ldsm4(a, tbase + off(64, j0 + (mi & 1) * 8 + mr, 16 * ks + (mi >> 1) * 8));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          uint32_t b[4];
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
          *reinterpret_cast<uint32_t*>(sth + V13_B1 + off(128, j, dk)) = h2(-w[nt][2 * h], -w[nt][2 * h + 1]);
        }
    }
    proxy_fence();
    prep_bar();
    if (p == 0) bar_arrive(full0 + 8 * hd);
  };

  solve_and_emit_head(0);
  conv_v_to_smem_bf(hv1, st1);
  solve_and_emit_head(1);
}

#endif
}  // namespace tg
