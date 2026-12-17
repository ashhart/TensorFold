// Volta (sm_70) opt-in FP16 Tensor Core (mma.m8n8k4) path for qmmf_body.cuh (TF_CUDA_VOLTA_FP16=1).
{
    using namespace tf_volta_tc;
    auto tc_umax = [](uint32_t a, uint32_t b) { return a > b ? a : b; };
    constexpr int BM_W = BM / WM;
    constexpr int BN_W = BN / WN;
    constexpr int M8 = BM_W / 8;
    constexpr int N8 = BN_W / 8;
    constexpr int QN = N8 >= 4 ? 4 : N8;
    constexpr int QM = QN == 4 ? 1 : 2;
    constexpr int QK = 4 / (QN * QM);
    constexpr int M_IT = M8 / QM;
    constexpr int XSTRIDE = 72;
    constexpr int X_BYTES = BM * XSTRIDE * 2;
    constexpr int STAGE_TC = ((X_BYTES + BM * 4 + 127) / 128) * 128;
    static_assert(N8 == 1 || N8 == 2 || N8 == 4, "Volta TC qmmf expects 1, 2 or 4 n8 tiles per warp");
    static_assert(M8 % QM == 0 && (QK == 1 || QK == 2), "Volta TC qmmf quadpair decomposition");
    static_assert(2 * STAGE_TC <= T::SMEM, "Volta TC qmmf double-buffered X stage fits in T::SMEM");

    const int KG_tc = K / GS;
    const int slice_groups_tc = KG_tc / SK;
    const int per_tc = FUSE ? KG_tc : slice_groups_tc;
    const int g0_tc = slice * per_tc;
    const int q = (lane >> 2) & 3;
    const int qn = QN == 4 ? q : (QN == 2 ? (q & 1) : 0);
    const int qm = QM == 1 ? 0 : (q >> 1);
    const int qk = QK == 1 ? 0 : (q & 1);
    const int idx = (lane & 3) + (lane >= 16 ? 4 : 0);
    const int col_n8 = (n0 >> 3) + wn * N8 + qn;
    const int t64 = col_n8 >> 3;
    const int j8 = col_n8 & 7;
    const int col_in_64 = j8 * 8 + idx;
    const int col_base = col_n8 * 8;
    constexpr int TILE_BYTES = MODE == FP4 ? 64 * GS / 2 : 64 * GS * 2;
    constexpr int SCALE_TILE = 64 * 4;
    const int row0_in_8 = (lane & 1) + (lane >= 16 ? 4 : 0);

    // Zero-SMEM, zero-barrier, 2x qm-K-parallel D=2 prefetched M==1 fast path: bit-identical to M>1 mma884.
    if constexpr (BM == 16 && QM == 2) {
        if (M - m0 == 1) {
            const int rc = lane & 7;
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            [[maybe_unused]] float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            auto load_x1 = [&](int grp) {
                return lane < 8 ? __ldg(reinterpret_cast<const uint4*>(
                                      x + static_cast<size_t>(m0) * ldx + static_cast<size_t>(grp) * GS + rc * 8))
                                : make_uint4(0u, 0u, 0u, 0u);
            };
            auto prep_x1 = [&](const uint4& raw, uint4& hx, float& rsv0) {
                uint32_t umax = bf2_umax(raw.x, bf2_umax(raw.y, bf2_umax(raw.z, bf2_umax(raw.w, 0u))));
                umax = tc_umax(umax, __shfl_xor_sync(0xffffffffu, umax, 1));
                umax = tc_umax(umax, __shfl_xor_sync(0xffffffffu, umax, 2));
                umax = tc_umax(umax, __shfl_xor_sync(0xffffffffu, umax, 4));
                const int er = row_exp_bf16_u(umax);
                const float inv_s = pow2f(-er);
                hx = make_uint4(bf2_to_h2_mul(raw.x, inv_s), bf2_to_h2_mul(raw.y, inv_s),
                                bf2_to_h2_mul(raw.z, inv_s), bf2_to_h2_mul(raw.w, inv_s));
                rsv0 = __shfl_sync(0xffffffffu, pow2f(er), 0);
            };
            if constexpr (MODE == FP4) {
                auto load_fp4 = [&](int grp, uint4& w01, uint4& w23, uint32_t& sw) {
                    const size_t ti = static_cast<size_t>(t64) * KG_tc + grp;
                    const unsigned char* pw = w + ti * TILE_BYTES;
                    const uint8_t* ps = bs + ti * SCALE_TILE;
                    const uint2* p_n8 = reinterpret_cast<const uint2*>(pw) + j8 * 32;
                    sw = __ldg(reinterpret_cast<const uint32_t*>(ps + col_in_64 * 4));
                    w01 = __ldg(reinterpret_cast<const uint4*>(p_n8 + 4 * idx + (QK == 2 ? qk * 2 : 0)));
                    w23 = QK == 1 ? __ldg(reinterpret_cast<const uint4*>(p_n8 + 4 * idx + 2))
                                  : make_uint4(0u, 0u, 0u, 0u);
                };
                uint4 xr_c = make_uint4(0u, 0u, 0u, 0u), w01_c = xr_c, w23_c = xr_c;
                uint32_t sw_c = 0u;
                if (per_tc > 0) {
                    xr_c = load_x1(g0_tc);
                    load_fp4(g0_tc, w01_c, w23_c, sw_c);
                }
                for (int it = 0; it < per_tc; ++it) {
                    if constexpr (FUSE) {
                        if (it > 0 && it % slice_groups_tc == 0) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                tot0[k] = it == slice_groups_tc ? acc0[k] : tot0[k] + acc0[k];
                                acc0[k] = 0.0f;
                            }
                        }
                    }
                    uint4 xr_n = make_uint4(0u, 0u, 0u, 0u), w01_n = xr_n, w23_n = xr_n;
                    uint32_t sw_n = 0u;
                    if (it + 1 < per_tc) {
                        xr_n = load_x1(g0_tc + it + 1);
                        load_fp4(g0_tc + it + 1, w01_n, w23_n, sw_n);
                    }
                    uint4 hx;
                    float rsv0;
                    prep_x1(xr_c, hx, rsv0);
                    const uint32_t hz_s = __shfl_sync(0xffffffffu, hx.z, rc);
                    const uint32_t hw_s = __shfl_sync(0xffffffffu, hx.w, rc);
                    const uint32_t hx_p0 = (lane < 8) ? hx.x : hz_s;
                    const uint32_t hx_p1 = (lane < 8) ? hx.y : hw_s;
                    // qm=0 computes kt=0,1 while qm=1 computes kt=2,3 in parallel; accumulate in exact kt=0..3 order.
                    const uint32_t ww0 = qm == 0 ? w01_c.x : w01_c.y;
                    const uint32_t ww1 = qm == 0 ? w01_c.z : w01_c.w;
                    const uint32_t ww2 = qm == 0 ? w23_c.x : w23_c.y;
                    const uint32_t ww3 = qm == 0 ? w23_c.z : w23_c.w;
                    float p_h[2][4], s_h[2][4];
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int kt = qm * 2 + kh;
                        const int sh = kh * 8;
                        const uint32_t b00 = fp4pair_h2(ww0, sh), b01 = fp4pair_h2(ww1, sh);
                        const uint32_t b10 = fp4pair_h2(ww0, sh + 4), b11 = fp4pair_h2(ww1, sh + 4);
                        const int sl0 = (QK == 2 ? qk * 8 : 0) + 2 * kt;
                        const uint32_t a0x = __shfl_sync(0xffffffffu, hx_p0, sl0);
                        const uint32_t a0y = __shfl_sync(0xffffffffu, hx_p1, sl0);
                        const uint32_t a2x = __shfl_sync(0xffffffffu, hx_p0, sl0 + 1);
                        const uint32_t a2y = __shfl_sync(0xffffffffu, hx_p1, sl0 + 1);
                        float d0[8] = {};
                        mma884(d0, a0x, a0y, b00, b01);
                        mma884(d0, a2x, a2y, b10, b11);
                        float dr[4];
                        if constexpr (QK == 1) {
                            const uint32_t a1x = __shfl_sync(0xffffffffu, hx_p0, 8 + 2 * kt);
                            const uint32_t a1y = __shfl_sync(0xffffffffu, hx_p1, 8 + 2 * kt);
                            const uint32_t a3x = __shfl_sync(0xffffffffu, hx_p0, 8 + 2 * kt + 1);
                            const uint32_t a3y = __shfl_sync(0xffffffffu, hx_p1, 8 + 2 * kt + 1);
                            float d1[8] = {};
                            mma884(d1, a1x, a1y, fp4pair_h2(ww2, sh), fp4pair_h2(ww3, sh));
                            mma884(d1, a3x, a3y, fp4pair_h2(ww2, sh + 4), fp4pair_h2(ww3, sh + 4));
                            dr[0] = d0[0] + d1[0]; dr[1] = d0[1] + d1[1];
                            dr[2] = d0[4] + d1[4]; dr[3] = d0[5] + d1[5];
                        } else {
                            dr[0] = d0[0] + __shfl_xor_sync(0xffffffffu, d0[0], 4);
                            dr[1] = d0[1] + __shfl_xor_sync(0xffffffffu, d0[1], 4);
                            dr[2] = d0[4] + __shfl_xor_sync(0xffffffffu, d0[4], 4);
                            dr[3] = d0[5] + __shfl_xor_sync(0xffffffffu, d0[5], 4);
                        }
                        quadpair_s(e4m3f((sw_c >> (8 * kt)) & 0xFFu), lane, s_h[kh]);
#pragma unroll
                        for (int k = 0; k < 4; ++k) p_h[kh][k] = dr[k] * rsv0;
                    }
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float p2 = __shfl_xor_sync(0xffffffffu, p_h[0][k], 8);
                        const float s2 = __shfl_xor_sync(0xffffffffu, s_h[0][k], 8);
                        const float p3 = __shfl_xor_sync(0xffffffffu, p_h[1][k], 8);
                        const float s3 = __shfl_xor_sync(0xffffffffu, s_h[1][k], 8);
                        acc0[k] = fmaf(p_h[0][k], s_h[0][k], acc0[k]);
                        acc0[k] = fmaf(p_h[1][k], s_h[1][k], acc0[k]);
                        acc0[k] = fmaf(p2, s2, acc0[k]);
                        acc0[k] = fmaf(p3, s3, acc0[k]);
                    }
                    xr_c = xr_n;
                    w01_c = w01_n;
                    w23_c = w23_n;
                    sw_c = sw_n;
                }
            } else {
                // qm=0 loads/computes kt=0,1 while qm=1 loads/computes kt=2,3 in parallel (halves F2F, HMMA, and regs).
                auto load_bf = [&](int grp, uint4 (&w01)[2], uint4 (&w23)[2]) {
                    const unsigned char* pw = w + (static_cast<size_t>(t64) * KG_tc + grp) * TILE_BYTES;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const uint2* p_k16 = reinterpret_cast<const uint2*>(pw) + (j8 * 4 + qm * 2 + kh) * 32;
                        w01[kh] = __ldg(reinterpret_cast<const uint4*>(p_k16 + 4 * idx + (QK == 2 ? qk * 2 : 0)));
                        if constexpr (QK == 1) w23[kh] = __ldg(reinterpret_cast<const uint4*>(p_k16 + 4 * idx + 2));
                    }
                };
                const uint32_t qm_mask = qm ? 0xFF00FF00u : 0x00FF00FFu;
                const uint32_t n8_qm_mask = (QN == 1 ? 0xFFFFFFFFu : (qn ? 0xF0F0F0F0u : 0x0F0F0F0Fu)) & qm_mask;
                uint4 xr_c = make_uint4(0u, 0u, 0u, 0u), w01_c[2], w23_c[2];
                if (per_tc > 0) {
                    xr_c = load_x1(g0_tc);
                    load_bf(g0_tc, w01_c, w23_c);
                }
                for (int it = 0; it < per_tc; ++it) {
                    if constexpr (FUSE) {
                        if (it > 0 && it % slice_groups_tc == 0) {
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                tot0[k] = it == slice_groups_tc ? acc0[k] : tot0[k] + acc0[k];
                                acc0[k] = 0.0f;
                            }
                        }
                    }
                    uint4 xr_n = make_uint4(0u, 0u, 0u, 0u), w01_n[2], w23_n[2];
                    if (it + 1 < per_tc) {
                        xr_n = load_x1(g0_tc + it + 1);
                        load_bf(g0_tc + it + 1, w01_n, w23_n);
                    }
                    uint4 hx;
                    float rsv0;
                    prep_x1(xr_c, hx, rsv0);
                    const uint32_t hz_s = __shfl_sync(0xffffffffu, hx.z, rc);
                    const uint32_t hw_s = __shfl_sync(0xffffffffu, hx.w, rc);
                    const uint32_t hx_p0 = (lane < 8) ? hx.x : hz_s;
                    const uint32_t hx_p1 = (lane < 8) ? hx.y : hw_s;
                    uint32_t wu_c[2];
                    bool any_ws = false;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t wu = bf2_umax(w01_c[kh].x, bf2_umax(w01_c[kh].y, bf2_umax(w01_c[kh].z, bf2_umax(w01_c[kh].w, 0u))));
                        if constexpr (QK == 1)
                            wu = bf2_umax(w23_c[kh].x, bf2_umax(w23_c[kh].y, bf2_umax(w23_c[kh].z, bf2_umax(w23_c[kh].w, wu))));
                        if constexpr (QK == 2) wu = tc_umax(wu, __shfl_xor_sync(0xffffffffu, wu, 4));
                        wu_c[kh] = wu;
                        any_ws = any_ws || umax_needs_scale(wu);
                    }
                    auto mma_bf1 = [&](int kt, uint32_t b00, uint32_t b01, uint32_t b10, uint32_t b11,
                                       uint32_t b20, uint32_t b21, uint32_t b30, uint32_t b31, float (&dr)[4]) {
                        const int sl0 = (QK == 2 ? qk * 8 : 0) + 2 * kt;
                        const uint32_t a0x = __shfl_sync(0xffffffffu, hx_p0, sl0);
                        const uint32_t a0y = __shfl_sync(0xffffffffu, hx_p1, sl0);
                        const uint32_t a2x = __shfl_sync(0xffffffffu, hx_p0, sl0 + 1);
                        const uint32_t a2y = __shfl_sync(0xffffffffu, hx_p1, sl0 + 1);
                        float d0[8] = {};
                        mma884(d0, a0x, a0y, b00, b01);
                        mma884(d0, a2x, a2y, b10, b11);
                        if constexpr (QK == 1) {
                            const uint32_t a1x = __shfl_sync(0xffffffffu, hx_p0, 8 + 2 * kt);
                            const uint32_t a1y = __shfl_sync(0xffffffffu, hx_p1, 8 + 2 * kt);
                            const uint32_t a3x = __shfl_sync(0xffffffffu, hx_p0, 8 + 2 * kt + 1);
                            const uint32_t a3y = __shfl_sync(0xffffffffu, hx_p1, 8 + 2 * kt + 1);
                            float d1[8] = {};
                            mma884(d1, a1x, a1y, b20, b21);
                            mma884(d1, a3x, a3y, b30, b31);
                            dr[0] = d0[0] + d1[0]; dr[1] = d0[1] + d1[1];
                            dr[2] = d0[4] + d1[4]; dr[3] = d0[5] + d1[5];
                        } else {
                            dr[0] = d0[0] + __shfl_xor_sync(0xffffffffu, d0[0], 4);
                            dr[1] = d0[1] + __shfl_xor_sync(0xffffffffu, d0[1], 4);
                            dr[2] = d0[4] + __shfl_xor_sync(0xffffffffu, d0[4], 4);
                            dr[3] = d0[5] + __shfl_xor_sync(0xffffffffu, d0[5], 4);
                        }
                    };
                    if (__ballot_sync(0xffffffffu, any_ws) == 0u) {
                        float dr_h[2][4];
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const uint4 w01 = w01_c[kh];
                            const uint4 w23 = QK == 1 ? w23_c[kh] : make_uint4(0u, 0u, 0u, 0u);
                            mma_bf1(qm * 2 + kh, bf2_to_h2_id(w01.x), bf2_to_h2_id(w01.z),
                                    bf2_to_h2_id(w01.y), bf2_to_h2_id(w01.w),
                                    QK == 1 ? bf2_to_h2_id(w23.x) : 0u, QK == 1 ? bf2_to_h2_id(w23.z) : 0u,
                                    QK == 1 ? bf2_to_h2_id(w23.y) : 0u, QK == 1 ? bf2_to_h2_id(w23.w) : 0u, dr_h[kh]);
                        }
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float d2 = __shfl_xor_sync(0xffffffffu, dr_h[0][k], 8);
                            const float d3 = __shfl_xor_sync(0xffffffffu, dr_h[1][k], 8);
                            acc0[k] = fmaf(dr_h[0][k], rsv0, acc0[k]);
                            acc0[k] = fmaf(dr_h[1][k], rsv0, acc0[k]);
                            acc0[k] = fmaf(d2, rsv0, acc0[k]);
                            acc0[k] = fmaf(d3, rsv0, acc0[k]);
                        }
                    } else {
                        float dr_h[2][4], sv_h[2][4];
                        int ws_h[2];
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const uint4 w01 = w01_c[kh];
                            const uint4 w23 = QK == 1 ? w23_c[kh] : make_uint4(0u, 0u, 0u, 0u);
                            const uint32_t m_ws = __ballot_sync(0xffffffffu, umax_needs_scale(wu_c[kh]));
                            const bool n8_ws = (m_ws & n8_qm_mask) != 0u;
                            ws_h[kh] = n8_ws ? 1 : 0;
                            uint32_t b00, b01, b10, b11, b20 = 0u, b21 = 0u, b30 = 0u, b31 = 0u;
                            sv_h[kh][0] = sv_h[kh][1] = sv_h[kh][2] = sv_h[kh][3] = 1.0f;
                            if (m_ws == 0u) {
                                b00 = bf2_to_h2_id(w01.x); b01 = bf2_to_h2_id(w01.z);
                                b10 = bf2_to_h2_id(w01.y); b11 = bf2_to_h2_id(w01.w);
                                if constexpr (QK == 1) {
                                    b20 = bf2_to_h2_id(w23.x); b21 = bf2_to_h2_id(w23.z);
                                    b30 = bf2_to_h2_id(w23.y); b31 = bf2_to_h2_id(w23.w);
                                }
                            } else {
                                const int we = n8_ws ? row_exp_bf16_u(wu_c[kh]) : 0;
                                const float winv = pow2f(-we);
                                b00 = bf2_to_h2_mul(w01.x, winv); b01 = bf2_to_h2_mul(w01.z, winv);
                                b10 = bf2_to_h2_mul(w01.y, winv); b11 = bf2_to_h2_mul(w01.w, winv);
                                if constexpr (QK == 1) {
                                    b20 = bf2_to_h2_mul(w23.x, winv); b21 = bf2_to_h2_mul(w23.z, winv);
                                    b30 = bf2_to_h2_mul(w23.y, winv); b31 = bf2_to_h2_mul(w23.w, winv);
                                }
                                quadpair_s(pow2f(we), lane, sv_h[kh]);
                            }
                            mma_bf1(qm * 2 + kh, b00, b01, b10, b11, b20, b21, b30, b31, dr_h[kh]);
                        }
                        const int ws2 = __shfl_xor_sync(0xffffffffu, ws_h[0], 8);
                        const int ws3 = __shfl_xor_sync(0xffffffffu, ws_h[1], 8);
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float d2 = __shfl_xor_sync(0xffffffffu, dr_h[0][k], 8);
                            const float s2 = __shfl_xor_sync(0xffffffffu, sv_h[0][k], 8);
                            const float d3 = __shfl_xor_sync(0xffffffffu, dr_h[1][k], 8);
                            const float s3 = __shfl_xor_sync(0xffffffffu, sv_h[1][k], 8);
                            acc0[k] = ws_h[0] ? fmaf(dr_h[0][k] * rsv0, sv_h[0][k], acc0[k]) : fmaf(dr_h[0][k], rsv0, acc0[k]);
                            acc0[k] = ws_h[1] ? fmaf(dr_h[1][k] * rsv0, sv_h[1][k], acc0[k]) : fmaf(dr_h[1][k], rsv0, acc0[k]);
                            acc0[k] = ws2 ? fmaf(d2 * rsv0, s2, acc0[k]) : fmaf(d2, rsv0, acc0[k]);
                            acc0[k] = ws3 ? fmaf(d3 * rsv0, s3, acc0[k]) : fmaf(d3, rsv0, acc0[k]);
                        }
                    }
                    xr_c = xr_n;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        w01_c[kh] = w01_n[kh];
                        if constexpr (QK == 1) w23_c[kh] = w23_n[kh];
                    }
                }
            }
            if constexpr (FUSE) {
                if (SK > 1) {
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc0[k] = tot0[k] + acc0[k];
                }
            }
            if (qm != 0 || (QK == 2 && qk != 0) || row0_in_8 != 0) return;
            const int n_pair = col_base + 2 * ((lane >> 1) & 1);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int col = n_pair + 4 * p;
                const float a0 = acc0[p * 2], a1 = acc0[p * 2 + 1];
                if (SK > 1 && !CLUSTER && !FUSE) {
                    float* dst = part + (static_cast<size_t>(slice) * M + m0) * N + col;
                    if (col < N) dst[0] = a0;
                    if (col + 1 < N) dst[1] = a1;
                    continue;
                }
                const float v0 = a0 * scale, v1 = a1 * scale;
                if (F32) {
#ifdef TF_QMMF_STRIDED
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(m0) * ldy + col;
#else
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(m0) * N + col;
#endif
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
#ifdef TF_QMMF_STRIDED
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(m0) * ldy + col;
#else
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(m0) * N + col;
#endif
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
            return;
        }
    }

    auto x_buf = [&](int st) { return reinterpret_cast<__half*>(buf + st * STAGE_TC); };
    auto s_buf = [&](int st) { return reinterpret_cast<float*>(buf + st * STAGE_TC + X_BYTES); };

    auto load_x = [&](int st, int grp) {
        __half* xs = x_buf(st);
        float* rs = s_buf(st);
        const int rg = tid >> 3, rc = tid & 7;
        constexpr int RSTEP = T::THREADS >> 3;
#pragma unroll
        for (int r = rg; r < BM; r += RSTEP) {
            const int grow = m0 + r;
            const __nv_bfloat16* src = x + static_cast<size_t>(grow < M ? grow : 0) * ldx + static_cast<size_t>(grp) * GS;
            load_row64_fp16(src, grow < M, true, rc, reinterpret_cast<uint4*>(xs + r * XSTRIDE + rc * 8), rs + r);
        }
    };

    float acc[M_IT][8];
    [[maybe_unused]] float tot[FUSE ? M_IT : 1][8];
#pragma unroll
    for (int t = 0; t < M_IT; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[t][i] = 0.0f;

    if (per_tc > 0) load_x(0, g0_tc);
    __syncthreads();

    for (int it = 0; it < per_tc; ++it) {
        if constexpr (FUSE) {
            if (it > 0 && it % slice_groups_tc == 0) {
#pragma unroll
                for (int t = 0; t < M_IT; ++t)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[t][i] = it == slice_groups_tc ? acc[t][i] : tot[t][i] + acc[t][i];
                        acc[t][i] = 0.0f;
                    }
            }
        }
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        if (it + 1 < per_tc) load_x(nxt, g0_tc + it + 1);
        const __half* xs = x_buf(cur);
        const float* rs = s_buf(cur);
        const int grp = g0_tc + it;
        const size_t tile_idx = static_cast<size_t>(t64) * KG_tc + grp;
        const unsigned char* pw = w + tile_idx * TILE_BYTES;

        float rsv[M_IT][2];
#pragma unroll
        for (int t = 0; t < M_IT; ++t) {
            const int r0 = wm * BM_W + (t * QM + qm) * 8 + row0_in_8;
            rsv[t][0] = rs[r0];
            rsv[t][1] = rs[r0 + 2];
        }

        if constexpr (MODE == FP4) {
            const uint8_t* ps = bs + tile_idx * SCALE_TILE;
            const uint32_t s_word = __ldg(reinterpret_cast<const uint32_t*>(ps + col_in_64 * 4));
            const uint2* p_n8 = reinterpret_cast<const uint2*>(pw) + j8 * 32;
            const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(p_n8 + 4 * idx + (QK == 2 ? qk * 2 : 0)));
            [[maybe_unused]] const uint4 w23 = QK == 1 ? __ldg(reinterpret_cast<const uint4*>(p_n8 + 4 * idx + 2))
                                                       : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int sh = (kt & 1) * 8;
                const uint32_t ww0 = kt < 2 ? w01.x : w01.y;
                const uint32_t ww1 = kt < 2 ? w01.z : w01.w;
                const uint32_t b00 = fp4pair_h2(ww0, sh), b01 = fp4pair_h2(ww1, sh);
                const uint32_t b10 = fp4pair_h2(ww0, sh + 4), b11 = fp4pair_h2(ww1, sh + 4);
                [[maybe_unused]] uint32_t b20 = 0u, b21 = 0u, b30 = 0u, b31 = 0u;
                if constexpr (QK == 1) {
                    const uint32_t ww2 = kt < 2 ? w23.x : w23.y;
                    const uint32_t ww3 = kt < 2 ? w23.z : w23.w;
                    b20 = fp4pair_h2(ww2, sh);
                    b21 = fp4pair_h2(ww3, sh);
                    b30 = fp4pair_h2(ww2, sh + 4);
                    b31 = fp4pair_h2(ww3, sh + 4);
                }
                float sv[4];
                quadpair_s(e4m3f((s_word >> (8 * kt)) & 0xFFu), lane, sv);
                const int kb = kt * 16 + (QK == 2 ? qk * 4 : 0);
#pragma unroll
                for (int t = 0; t < M_IT; ++t) {
                    const int r = wm * BM_W + (t * QM + qm) * 8 + idx;
                    const __half* xr = xs + r * XSTRIDE + kb;
                    float d0[8] = {};
                    const uint2 a0 = *reinterpret_cast<const uint2*>(xr);
                    const uint2 a2 = *reinterpret_cast<const uint2*>(xr + 8);
                    mma884(d0, a0.x, a0.y, b00, b01);
                    mma884(d0, a2.x, a2.y, b10, b11);
                    float d[8];
                    if constexpr (QK == 1) {
                        float d1[8] = {};
                        const uint2 a1 = *reinterpret_cast<const uint2*>(xr + 4);
                        const uint2 a3 = *reinterpret_cast<const uint2*>(xr + 12);
                        mma884(d1, a1.x, a1.y, b20, b21);
                        mma884(d1, a3.x, a3.y, b30, b31);
#pragma unroll
                        for (int i = 0; i < 8; ++i) d[i] = d0[i] + d1[i];
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) d[i] = d0[i] + __shfl_xor_sync(0xffffffffu, d0[i], 4);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int rb = (i >> 1) & 1;
                        const int ci = (i & 1) | ((i >> 1) & 2);
                        acc[t][i] = fmaf(d[i] * rsv[t][rb], sv[ci], acc[t][i]);
                    }
                }
            }
        } else {
            // MODE == BF16: keep exact dynamic range via fast ballot check; 99.99% of weights take unscaled path.
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const uint2* p_k16 = reinterpret_cast<const uint2*>(pw) + (j8 * 4 + kt) * 32;
                const uint4 w01 = __ldg(reinterpret_cast<const uint4*>(p_k16 + 4 * idx + (QK == 2 ? qk * 2 : 0)));
                [[maybe_unused]] const uint4 w23 = QK == 1 ? __ldg(reinterpret_cast<const uint4*>(p_k16 + 4 * idx + 2))
                                                           : make_uint4(0u, 0u, 0u, 0u);
                const uint32_t n8_mask = QN == 1 ? 0xFFFFFFFFu : (QN == 2 ? (qn ? 0xF0F0F0F0u : 0x0F0F0F0Fu) : (0x000F000Fu << (4 * qn)));
                uint32_t wu = bf2_umax(w01.x, bf2_umax(w01.y, bf2_umax(w01.z, bf2_umax(w01.w, 0u))));
                if constexpr (QK == 1)
                    wu = bf2_umax(w23.x, bf2_umax(w23.y, bf2_umax(w23.z, bf2_umax(w23.w, wu))));
                if constexpr (QK == 2) wu = tc_umax(wu, __shfl_xor_sync(0xffffffffu, wu, 4));
                const uint32_t m_ws = __ballot_sync(0xffffffffu, umax_needs_scale(wu));
                const bool need_ws = (m_ws & n8_mask) != 0u;
                uint32_t b00, b01, b10, b11, b20 = 0u, b21 = 0u, b30 = 0u, b31 = 0u;
                float sv[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                if (m_ws == 0u) {
                    b00 = bf2_to_h2_id(w01.x); b01 = bf2_to_h2_id(w01.z);
                    b10 = bf2_to_h2_id(w01.y); b11 = bf2_to_h2_id(w01.w);
                    if constexpr (QK == 1) {
                        b20 = bf2_to_h2_id(w23.x); b21 = bf2_to_h2_id(w23.z);
                        b30 = bf2_to_h2_id(w23.y); b31 = bf2_to_h2_id(w23.w);
                    }
                } else {
                    const int we = need_ws ? row_exp_bf16_u(wu) : 0;
                    const float winv = pow2f(-we);
                    b00 = bf2_to_h2_mul(w01.x, winv); b01 = bf2_to_h2_mul(w01.z, winv);
                    b10 = bf2_to_h2_mul(w01.y, winv); b11 = bf2_to_h2_mul(w01.w, winv);
                    if constexpr (QK == 1) {
                        b20 = bf2_to_h2_mul(w23.x, winv); b21 = bf2_to_h2_mul(w23.z, winv);
                        b30 = bf2_to_h2_mul(w23.y, winv); b31 = bf2_to_h2_mul(w23.w, winv);
                    }
                    quadpair_s(pow2f(we), lane, sv);
                }
                const int kb = kt * 16 + (QK == 2 ? qk * 4 : 0);
#pragma unroll
                for (int t = 0; t < M_IT; ++t) {
                    const int r = wm * BM_W + (t * QM + qm) * 8 + idx;
                    const __half* xr = xs + r * XSTRIDE + kb;
                    float d0[8] = {};
                    const uint2 a0 = *reinterpret_cast<const uint2*>(xr);
                    const uint2 a2 = *reinterpret_cast<const uint2*>(xr + 8);
                    mma884(d0, a0.x, a0.y, b00, b01);
                    mma884(d0, a2.x, a2.y, b10, b11);
                    float d[8];
                    if constexpr (QK == 1) {
                        float d1[8] = {};
                        const uint2 a1 = *reinterpret_cast<const uint2*>(xr + 4);
                        const uint2 a3 = *reinterpret_cast<const uint2*>(xr + 12);
                        mma884(d1, a1.x, a1.y, b20, b21);
                        mma884(d1, a3.x, a3.y, b30, b31);
#pragma unroll
                        for (int i = 0; i < 8; ++i) d[i] = d0[i] + d1[i];
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) d[i] = d0[i] + __shfl_xor_sync(0xffffffffu, d0[i], 4);
                    }
                    if (need_ws) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int rb = (i >> 1) & 1;
                            const int ci = (i & 1) | ((i >> 1) & 2);
                            acc[t][i] = fmaf(d[i] * rsv[t][rb], sv[ci], acc[t][i]);
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const int rb = (i >> 1) & 1;
                            acc[t][i] = fmaf(d[i], rsv[t][rb], acc[t][i]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (FUSE) {
        if (SK > 1) {
#pragma unroll
            for (int t = 0; t < M_IT; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[t][i] = tot[t][i] + acc[t][i];
        }
    }
    if constexpr (QK == 2) {
        if (qk != 0) return;
    }

    const int n_pair = col_base + 2 * ((lane >> 1) & 1);
#pragma unroll
    for (int t = 0; t < M_IT; ++t) {
        const int r_base = m0 + wm * BM_W + (t * QM + qm) * 8 + row0_in_8;
#pragma unroll
        for (int ip = 0; ip < 8; ip += 2) {
            const int row = r_base + 2 * ((ip >> 1) & 1);
            const int col = n_pair + 4 * (ip >> 2);
            if (row >= M) continue;
            if (SK > 1 && !CLUSTER && !FUSE) {
                float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                if (col < N) dst[0] = acc[t][ip];
                if (col + 1 < N) dst[1] = acc[t][ip + 1];
                continue;
            }
            const float v0 = acc[t][ip] * scale, v1 = acc[t][ip + 1] * scale;
            if (F32) {
#ifdef TF_QMMF_STRIDED
                float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * ldy + col;
#else
                float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
#endif
                if (col < N) dst[0] = v0;
                if (col + 1 < N) dst[1] = v1;
            } else {
#ifdef TF_QMMF_STRIDED
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * ldy + col;
#else
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
#endif
                if (col + 1 < N && (N & 1) == 0)
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                else {
                    if (col < N) dst[0] = __float2bfloat16_rn(v0);
                    if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
    return;
}
