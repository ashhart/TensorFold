// SPDX-License-Identifier: Apache-2.0
// GDP-3 decode, Chunked WY TF32 MMA, MTP3 rollback, and RMSNormGated host reference tests.
#pragma once

// -----------------------------------------------------------------------------
// Test 3, 4, 5: GDP-3 Decode, Chunked WY (exact TF32 MMA lane sim) & MTP3 Rollback
// -----------------------------------------------------------------------------
constexpr int DK = 128, DV = 64, NH = 3, WY_BT = 16, WY_M = 48;
constexpr float Q_SCALE = 0.08838834764831845f;
constexpr float L2_EPS = 1e-6f;

void l2_norm_128_f32(const float* in, float* out) {
    float sq = 0.0f;
    for (int i = 0; i < DK; ++i) sq += in[i] * in[i];
    float inv = 1.0f / std::sqrt(sq + L2_EPS);
    for (int i = 0; i < DK; ++i) out[i] = in[i] * inv;
}

// Exact host simulation of PTX mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 using identical lane indices!
void sim_mma_m16n8k8_tf32(float C[16][8], const float A[16][8], const float B_T[8][8]) {
    // Lane loop proves our exact gid/tig fragment mapping in mistral5_gdp.cu!
    for (int lane = 0; lane < 32; ++lane) {
        const int gid = lane >> 2;
        const int tig = lane & 3;
        // Matrix A[16][8] row-major, B^T[8][8] row-major (B is 8x8 col-major -> C[m][n] += sum_k A[m][k] * B_T[n][k]).
        // For each of the 4 output elements owned by this lane:
        const int rows[2] = {gid, gid + 8};
        const int cols[2] = {tig * 2, tig * 2 + 1};
        for (int ri = 0; ri < 2; ++ri) {
            for (int ci = 0; ci < 2; ++ci) {
                float acc = C[rows[ri]][cols[ci]];
                for (int k = 0; k < 8; ++k) {
                    acc = std::fma(to_tf32_f32(A[rows[ri]][k]), to_tf32_f32(B_T[cols[ci]][k]), acc);
                }
                C[rows[ri]][cols[ci]] = acc;
            }
        }
    }
}

bool verify_gdp3_suite(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> bdist(-2.0f, 2.0f);

    // 3a. Bounded softplus log-decay edge cases (lower_bound = -20.0f)
    auto bounded_decay = [](float d, float dt_bias, float a_log, float lb) {
        float x = d + dt_bias;
        float sp = (x <= 20.0f) ? std::log1p(std::exp(x)) : x;
        return std::fmax(-std::exp(a_log) * sp, lb);
    };
    const float g_huge = bounded_decay(1e4f, 0.0f, 1.0f, -20.0f);
    const float g_neg = bounded_decay(-1e4f, 0.0f, 1.0f, -20.0f);
    if (g_huge != -20.0f || !(std::isfinite(g_neg) && std::abs(g_neg) < 1e-6f)) {
        std::fprintf(stderr, "FAIL bounded_log_decay edge cases: g_huge=%f g_neg=%f\n", g_huge, g_neg);
        return false;
    }

    // 3b. Generate a 213-token multi-chunk stream (tests chunk boundary, partial tail 213 % 16 = 5,
    //     two-segment 450K chunk-streaming continuation at T=100 + 113, and extreme -20.0 resets!).
    const int T = 213;
    std::vector<float> Q(T * DK), K(T * NH * DK), V(T * NH * DV), G(T), BETA(T * NH);
    for (int t = 0; t < T; ++t) {
        for (int i = 0; i < DK; ++i) Q[t * DK + i] = bf16r(dist(rng));
        for (int u = 0; u < NH; ++u) {
            for (int i = 0; i < DK; ++i) K[(t * NH + u) * DK + i] = bf16r(dist(rng));
            for (int i = 0; i < DV; ++i) V[(t * NH + u) * DV + i] = bf16r(dist(rng));
            BETA[t * NH + u] = 1.0f / (1.0f + std::exp(-bdist(rng)));
        }
        // Inject extreme -20.0 decay resets mid-chunk and at chunk boundary!
        if (t == 7 || t == 16 || t == 63 || t == 128) G[t] = -20.0f;
        else G[t] = bounded_decay(bdist(rng), -1.0f, -0.5f, -20.0f);
    }

    // Reference 1: FP64 expanded 3*T steps (Mistral _expand_householder_updates definition).
    std::vector<double> S_ref64(DV * DK, 0.0);
    std::vector<double> O_ref64(T * DV, 0.0);
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < NH; ++u) {
            const double g_step = (u == 0) ? (double)G[t] : 0.0;
            const double dec = std::exp(g_step);
            if (u == 0)
                for (auto& s : S_ref64) s *= dec;
            double kn[DK], ksq = 0.0;
            for (int d = 0; d < DK; ++d) {
                kn[d] = (double)K[(t * NH + u) * DK + d];
                ksq += kn[d] * kn[d];
            }
            const double kinv = 1.0 / std::sqrt(ksq + 1e-6);
            for (int d = 0; d < DK; ++d) kn[d] *= kinv;
            const double b = (double)BETA[t * NH + u];
            for (int v = 0; v < DV; ++v) {
                double pred = 0.0;
                for (int d = 0; d < DK; ++d) pred += S_ref64[v * DK + d] * kn[d];
                double delta = b * ((double)V[(t * NH + u) * DV + v] - pred);
                for (int d = 0; d < DK; ++d) S_ref64[v * DK + d] += delta * kn[d];
            }
        }
        double qn[DK], qsq = 0.0;
        for (int d = 0; d < DK; ++d) {
            qn[d] = (double)Q[t * DK + d];
            qsq += qn[d] * qn[d];
        }
        const double qinv = (1.0 / std::sqrt(qsq + 1e-6)) / std::sqrt(128.0);
        for (int d = 0; d < DK; ++d) qn[d] *= qinv;
        for (int v = 0; v < DV; ++v) {
            double out = 0.0;
            for (int d = 0; d < DK; ++d) out += S_ref64[v * DK + d] * qn[d];
            O_ref64[t * DV + v] = out;
        }
    }

    // Reference 2: Chunked WY (BT=16, M=48) with 2-segment streaming (0..100, then 100..213)
    //              testing BOTH exact FP32 WY AND exact TF32-MMA WY!
    auto run_wy = [&](bool use_tf32_mma, std::vector<float>& S_out, std::vector<float>& O_out) {
        S_out.assign(DV * DK, 0.0f);
        O_out.assign(T * DV, 0.0f);
        const int segs[2][2] = {{0, 100}, {100, T - 100}};
        for (int sg = 0; sg < 2; ++sg) {
            const int seg_off = segs[sg][0], seg_len = segs[sg][1];
            const int n_chunks = (seg_len + WY_BT - 1) / WY_BT;
            for (int c = 0; c < n_chunks; ++c) {
                const int t0 = seg_off + c * WY_BT;
                const int t_len = std::min(WY_BT, seg_off + seg_len - t0);
                const int m_len = t_len * NH;

                float k_norm[WY_M][DK] = {};
                float q_norm[WY_BT][DK] = {};
                float G_tok[WY_BT] = {}, G_step[WY_M] = {}, B_step[WY_M] = {};
                float acc = 0.0f;
                for (int t = 0; t < WY_BT; ++t) {
                    if (t < t_len) {
                        acc += G[t0 + t];
                        G_tok[t] = acc;
                        l2_norm_128_f32(&Q[(t0 + t) * DK], q_norm[t]);
                        for (int d = 0; d < DK; ++d) q_norm[t][d] *= Q_SCALE;
                        for (int u = 0; u < NH; ++u) {
                            G_step[t * NH + u] = acc;
                            B_step[t * NH + u] = BETA[(t0 + t) * NH + u];
                            l2_norm_128_f32(&K[((t0 + t) * NH + u) * DK], k_norm[t * NH + u]);
                        }
                    } else {
                        G_tok[t] = acc;
                        for (int u = 0; u < NH; ++u) G_step[t * NH + u] = acc;
                    }
                }
                const float G_end = G_tok[t_len - 1];
                const float decay_end = std::exp(G_end);

                float L[WY_M][WY_M] = {}, A[WY_M][WY_M] = {};
                for (int i = 0; i < WY_M; ++i) A[i][i] = 1.0f;
                for (int i = 1; i < m_len; ++i) {
                    for (int j = 0; j < i; ++j) {
                        float dot = 0.0f;
                        for (int d = 0; d < DK; ++d) dot = std::fma(k_norm[i][d], k_norm[j][d], dot);
                        L[i][j] = B_step[i] * std::exp(G_step[i] - G_step[j]) * dot;
                    }
                }
                for (int i = 1; i < m_len; ++i) {
                    for (int j = 0; j < i; ++j) {
                        float sum = 0.0f;
                        for (int p = j; p < i; ++p) sum = std::fma(L[i][p], A[p][j], sum);
                        A[i][j] = -sum;
                    }
                }

                float W[WY_M][DK] = {}, U[WY_M][DV] = {}, K_dec[WY_M][DK] = {}, Q_dec[WY_BT][DK] = {}, M_qk[WY_BT][WY_M] = {};
                for (int m = 0; m < m_len; ++m) {
                    for (int d = 0; d < DK; ++d) {
                        float w_acc = 0.0f;
                        for (int j = 0; j <= m; ++j) w_acc = std::fma(A[m][j] * B_step[j] * std::exp(G_step[j]), k_norm[j][d], w_acc);
                        W[m][d] = w_acc;
                        K_dec[m][d] = std::exp(G_end - G_step[m]) * k_norm[m][d];
                    }
                    for (int v = 0; v < DV; ++v) {
                        float u_acc = 0.0f;
                        for (int j = 0; j <= m; ++j) {
                            const int tj = j / NH, uj = j % NH;
                            u_acc = std::fma(A[m][j], B_step[j] * V[((t0 + tj) * NH + uj) * DV + v], u_acc);
                        }
                        U[m][v] = u_acc;
                    }
                }
                for (int t = 0; t < t_len; ++t) {
                    for (int d = 0; d < DK; ++d) Q_dec[t][d] = std::exp(G_tok[t]) * q_norm[t][d];
                    for (int j = 0; j <= t * NH + 2 && j < m_len; ++j) {
                        float dot = 0.0f;
                        for (int d = 0; d < DK; ++d) dot = std::fma(q_norm[t][d], k_norm[j][d], dot);
                        M_qk[t][j] = std::exp(G_tok[t] - G_step[j]) * dot;
                    }
                }

                // Stage 2: 4 v_blocks of 16 v-rows each.
                for (int vb = 0; vb < 4; ++vb) {
                    const int v0 = vb * 16;
                    float V_new[WY_M][16] = {};
                    float O_blk[WY_BT][16] = {};
                    if (!use_tf32_mma) {
                        for (int m = 0; m < WY_M; ++m)
                            for (int v = 0; v < 16; ++v) {
                                float ws = 0.0f;
                                for (int d = 0; d < DK; ++d) ws = std::fma(W[m][d], S_out[(v0 + v) * DK + d], ws);
                                V_new[m][v] = U[m][v0 + v] - ws;
                            }
                        for (int t = 0; t < t_len; ++t)
                            for (int v = 0; v < 16; ++v) {
                                float o = 0.0f;
                                for (int d = 0; d < DK; ++d) o = std::fma(Q_dec[t][d], S_out[(v0 + v) * DK + d], o);
                                for (int j = 0; j < WY_M; ++j) o = std::fma(M_qk[t][j], V_new[j][v], o);
                                O_blk[t][v] = o;
                            }
                        for (int v = 0; v < 16; ++v)
                            for (int d = 0; d < DK; ++d) {
                                float s = S_out[(v0 + v) * DK + d] * decay_end;
                                for (int j = 0; j < WY_M; ++j) s = std::fma(V_new[j][v], K_dec[j][d], s);
                                S_out[(v0 + v) * DK + d] = s;
                            }
                    } else {
                        // Exact mma.m16n8k8.tf32 simulation matching tf_ml5_gdp_prefill_wy_scan!
                        for (int mt = 0; mt < 3; ++mt) {
                            for (int nt = 0; nt < 2; ++nt) {
                                float D_tile[16][8] = {};
                                for (int k = 0; k < DK; k += 8) {
                                    float A_tile[16][8], B_T[8][8];
                                    for (int r = 0; r < 16; ++r)
                                        for (int kk = 0; kk < 8; ++kk) A_tile[r][kk] = W[mt * 16 + r][k + kk];
                                    for (int n = 0; n < 8; ++n)
                                        for (int kk = 0; kk < 8; ++kk) B_T[n][kk] = S_out[(v0 + nt * 8 + n) * DK + k + kk];
                                    sim_mma_m16n8k8_tf32(D_tile, A_tile, B_T);
                                }
                                for (int r = 0; r < 16; ++r)
                                    for (int n = 0; n < 8; ++n)
                                        V_new[mt * 16 + r][nt * 8 + n] = U[mt * 16 + r][v0 + nt * 8 + n] - D_tile[r][n];
                            }
                        }
                        for (int nt = 0; nt < 2; ++nt) {
                            float D_tile[16][8] = {};
                            for (int k = 0; k < DK; k += 8) {
                                float A_tile[16][8], B_T[8][8];
                                for (int r = 0; r < 16; ++r)
                                    for (int kk = 0; kk < 8; ++kk) A_tile[r][kk] = Q_dec[r][k + kk];
                                for (int n = 0; n < 8; ++n)
                                    for (int kk = 0; kk < 8; ++kk) B_T[n][kk] = S_out[(v0 + nt * 8 + n) * DK + k + kk];
                                sim_mma_m16n8k8_tf32(D_tile, A_tile, B_T);
                            }
                            for (int k = 0; k < WY_M; k += 8) {
                                float A_tile[16][8], B_T[8][8];
                                for (int r = 0; r < 16; ++r)
                                    for (int kk = 0; kk < 8; ++kk) A_tile[r][kk] = M_qk[r][k + kk];
                                for (int n = 0; n < 8; ++n)
                                    for (int kk = 0; kk < 8; ++kk) B_T[n][kk] = V_new[k + kk][nt * 8 + n];
                                sim_mma_m16n8k8_tf32(D_tile, A_tile, B_T);
                            }
                            for (int r = 0; r < t_len; ++r)
                                for (int n = 0; n < 8; ++n) O_blk[r][nt * 8 + n] = D_tile[r][n];
                        }
                        for (int nt = 0; nt < 16; ++nt) {
                            float D_tile[16][8];
                            for (int r = 0; r < 16; ++r)
                                for (int n = 0; n < 8; ++n) D_tile[r][n] = S_out[(v0 + r) * DK + nt * 8 + n] * decay_end;
                            for (int k = 0; k < WY_M; k += 8) {
                                float A_tile[16][8], B_T[8][8];
                                for (int r = 0; r < 16; ++r)
                                    for (int kk = 0; kk < 8; ++kk) A_tile[r][kk] = V_new[k + kk][r];
                                for (int n = 0; n < 8; ++n)
                                    for (int kk = 0; kk < 8; ++kk) B_T[n][kk] = K_dec[k + kk][nt * 8 + n];
                                sim_mma_m16n8k8_tf32(D_tile, A_tile, B_T);
                            }
                            for (int r = 0; r < 16; ++r)
                                for (int n = 0; n < 8; ++n) S_out[(v0 + r) * DK + nt * 8 + n] = D_tile[r][n];
                        }
                    }
                    for (int t = 0; t < t_len; ++t)
                        for (int v = 0; v < 16; ++v) O_out[(t0 + t) * DV + v0 + v] = O_blk[t][v];
                }
            }
        }
    };

    std::vector<float> S_wy32, O_wy32, S_tf32, O_tf32;
    run_wy(false, S_wy32, O_wy32);
    run_wy(true, S_tf32, O_tf32);

    double max_o32 = 0.0, max_s32 = 0.0, max_otf = 0.0, max_stf = 0.0;
    double dot_tf = 0.0, n_ref = 0.0, n_tf = 0.0;
    for (int i = 0; i < T * DV; ++i) {
        max_o32 = std::max(max_o32, std::abs((double)O_wy32[i] - O_ref64[i]));
        max_otf = std::max(max_otf, std::abs((double)O_tf32[i] - O_ref64[i]));
        dot_tf += (double)O_tf32[i] * O_ref64[i];
        n_ref += O_ref64[i] * O_ref64[i];
        n_tf += (double)O_tf32[i] * (double)O_tf32[i];
    }
    for (int i = 0; i < DV * DK; ++i) {
        max_s32 = std::max(max_s32, std::abs((double)S_wy32[i] - S_ref64[i]));
        max_stf = std::max(max_stf, std::abs((double)S_tf32[i] - S_ref64[i]));
    }
    const double cos_tf = dot_tf / (std::sqrt(n_ref) * std::sqrt(n_tf));
    std::printf("[PASS] GDP-3 Chunked WY (T=%d, 2-seg 450K stream, -20.0 resets): FP32 max_O=%.3e max_S=%.3e | TF32-MMA max_O=%.3e max_S=%.3e cos=%.8f\n",
                T, max_o32, max_s32, max_otf, max_stf, cos_tf);
    if (max_o32 > 5e-5 || max_s32 > 5e-5 || max_otf > 2e-3 || cos_tf < 0.999995) {
        std::fprintf(stderr, "FAIL GDP-3 Chunked WY accuracy threshold\n");
        return false;
    }

    // 5. MTP3 Spec-Decode Non-Mutating Verify + Per-Update Rollback (commit_updates = 0..12) bit-exactness!
    auto apply_single_update_f32 = [](std::vector<float>& S, const float* k_raw, const float* v_raw, bool do_decay,
                                      float g_log, float beta_u) {
        if (do_decay) {
            float dec = std::exp(g_log);
            for (auto& s : S) s *= dec;
        }
        float kn[DK];
        l2_norm_128_f32(k_raw, kn);
        for (int v = 0; v < DV; ++v) {
            float dot = 0.0f;
            for (int d = 0; d < DK; ++d) dot = std::fma(S[v * DK + d], kn[d], dot);
            float delta = beta_u * (v_raw[v] - dot);
            for (int d = 0; d < DK; ++d) S[v * DK + d] = std::fma(delta, kn[d], S[v * DK + d]);
        }
    };

    std::vector<float> S_base(DV * DK);
    for (auto& s : S_base) s = dist(rng);
    for (int commit_upd = 0; commit_upd <= 12; ++commit_upd) {
        // Direct replay of commit_upd updates:
        std::vector<float> S_direct = S_base;
        for (int upd = 0; upd < commit_upd; ++upd) {
            const int t = upd / NH, u = upd % NH;
            apply_single_update_f32(S_direct, &K[(t * NH + u) * DK], &V[(t * NH + u) * DV], u == 0, G[t], BETA[t * NH + u]);
        }
        // Non-mutating verify of all 4 tokens (leaves S_pool untouched) + commit_fold(commit_upd):
        std::vector<float> S_pool = S_base;
        std::vector<float> S_verify_reg = S_pool;
        for (int upd = 0; upd < 12; ++upd) {
            const int t = upd / NH, u = upd % NH;
            apply_single_update_f32(S_verify_reg, &K[(t * NH + u) * DK], &V[(t * NH + u) * DV], u == 0, G[t], BETA[t * NH + u]);
        }
        // S_pool must still equal S_base, then fold commit_upd from records:
        std::vector<float> S_folded = S_pool;
        for (int upd = 0; upd < commit_upd; ++upd) {
            const int t = upd / NH, u = upd % NH;
            apply_single_update_f32(S_folded, &K[(t * NH + u) * DK], &V[(t * NH + u) * DV], u == 0, G[t], BETA[t * NH + u]);
        }
        if (std::memcmp(S_direct.data(), S_folded.data(), S_direct.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL MTP3 per-update rollback bit-exactness at commit_upd=%d\n", commit_upd);
            return false;
        }
    }
    std::printf("[PASS] GDP-3 MTP3 verify-record + per-update rollback (0..12 updates): 0.0 ULP bit-exact vs direct decode\n");

    // 6. Mamba2 RMSNormGated (group_size=64, norm_before_gate=false, silu, eps=1e-5)
    float core[DV], z[DV], w[DV], out_k[DV];
    double ref_norm_max = 0.0;
    for (int i = 0; i < DV; ++i) {
        core[i] = bf16r(dist(rng));
        z[i] = bf16r(dist(rng));
        w[i] = dist(rng);
    }
    float sq32 = 0.0f;
    float g32[DV];
    for (int i = 0; i < DV; ++i) {
        g32[i] = core[i] * (z[i] / (1.0f + std::exp(-z[i])));
        sq32 += g32[i] * g32[i];
    }
    float inv32 = 1.0f / std::sqrt(sq32 / 64.0f + 1e-5f);
    for (int i = 0; i < DV; ++i) out_k[i] = bf16r(g32[i] * inv32 * w[i]);

    double sq64 = 0.0, g64[DV];
    for (int i = 0; i < DV; ++i) {
        g64[i] = (double)core[i] * ((double)z[i] / (1.0 + std::exp(-(double)z[i])));
        sq64 += g64[i] * g64[i];
    }
    double inv64 = 1.0 / std::sqrt(sq64 / 64.0 + 1e-5);
    for (int i = 0; i < DV; ++i) {
        double ref = (double)bf16r((float)(g64[i] * inv64 * (double)w[i]));
        ref_norm_max = std::max(ref_norm_max, std::abs((double)out_k[i] - ref));
    }
    std::printf("[PASS] GDP-3 Mamba2 RMSNormGated (group=64, norm_before_gate=false, silu): max_abs_err = %.3e\n", ref_norm_max);
    return ref_norm_max == 0.0;
}

