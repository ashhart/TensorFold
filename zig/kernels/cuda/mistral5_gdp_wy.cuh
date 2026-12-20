// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) GDP-3 Chunked WY TF32 Tensor-Core prefill...
#pragma once

extern "C" {

// 5B. Chunked WY Tensor-Core GDP-3 Prefill (450K+ Context Per Stream). Stage 1: tf_ml5_gdp_prefill_wy_prep (exact FP...
__global__ void __launch_bounds__(128, 2) tf_ml5_gdp_prefill_wy_prep(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g, const float* __restrict__ beta,
    const tf_ml5_gdp::GdpPackedSeqDesc* __restrict__ seqs, const int32_t* __restrict__ seq_chunk_offsets,
    int32_t num_seqs, int32_t H, tf_ml5_gdp::GdpWyWorkspace ws) {
    using namespace tf_ml5_gdp;
    const int32_t c_local = (int32_t)blockIdx.x;
    const int32_t h = (int32_t)blockIdx.y;
    const int32_t s = (int32_t)blockIdx.z;
    if (s >= num_seqs || h >= H) return;

    const GdpPackedSeqDesc desc = seqs[s];
    const int32_t t_start = c_local * WY_BT;
    if (t_start >= desc.token_length) return;
    const int32_t t_len = min(WY_BT, desc.token_length - t_start);
    const int32_t m_len = t_len * NH;
    const int64_t chunk_id = (int64_t)seq_chunk_offsets[s] + c_local;
    const int64_t ch_head = chunk_id * H + h;

    __shared__ __align__(16) float k_norm[WY_M][DK];
    __shared__ __align__(16) float L_mat[WY_M][WY_M];
    __shared__ __align__(16) float A_mat[WY_M][WY_M];
    __shared__ float G_step[WY_M];
    __shared__ float B_step[WY_M];
    __shared__ float G_tok[WY_BT];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t q_dim = H * DK;
    const int32_t k_dim = H * NH * DK;
    const int32_t v_dim = H * NH * DV;
    const int32_t C = q_dim + k_dim + v_dim;

    if (tid == 0) {
        float acc = 0.0f;
        for (int t = 0; t < WY_BT; ++t) {
            if (t < t_len) {
                const int64_t row = desc.token_offset + t_start + t;
                acc += g[row * H + h];
                G_tok[t] = acc;
                const float* b3 = beta + row * (H * NH) + (int64_t)h * NH;
#pragma unroll
                for (int u = 0; u < NH; ++u) {
                    G_step[t * NH + u] = acc;
                    B_step[t * NH + u] = b3[u];
                }
            } else {
                G_tok[t] = acc;
#pragma unroll
                for (int u = 0; u < NH; ++u) {
                    G_step[t * NH + u] = acc;
                    B_step[t * NH + u] = 0.0f;
                }
            }
        }
        ws.decay_end[ch_head] = expf(acc);
    }

    for (int m = warp; m < WY_M; m += 4) {
        if (m < m_len) {
            const int t = m / NH;
            const int u = m % NH;
            const int64_t row = desc.token_offset + t_start + t;
            const __nv_bfloat16* k_p = conv_out + row * C + q_dim + (int64_t)(h * NH + u) * DK;
            load_norm_vec128_warp(k_p, k_norm[m], lane);
        } else {
            *reinterpret_cast<float4*>(k_norm[m] + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < WY_M * WY_M; idx += 128) {
        const int i = idx / WY_M;
        const int j = idx % WY_M;
        A_mat[i][j] = (i == j) ? 1.0f : 0.0f;
        float val = 0.0f;
        if (i < m_len && j < i) {
            float dot = 0.0f;
            const float4* ki = reinterpret_cast<const float4*>(k_norm[i]);
            const float4* kj = reinterpret_cast<const float4*>(k_norm[j]);
#pragma unroll 4
            for (int d = 0; d < DK / 4; ++d) {
                const float4 a4 = ki[d], b4 = kj[d];
                dot = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, fmaf(a4.z, b4.z, fmaf(a4.w, b4.w, dot))));
            }
            val = B_step[i] * expf(G_step[i] - G_step[j]) * dot;
        }
        L_mat[i][j] = val;
    }
    __syncthreads();

    for (int i = 1; i < m_len; ++i) {
        if (tid < i) {
            const int j = tid;
            float sum = 0.0f;
            for (int p = j; p < i; ++p) sum = fmaf(L_mat[i][p], A_mat[p][j], sum);
            A_mat[i][j] = -sum;
        }
        __syncthreads();
    }

    const float G_end = G_tok[t_len - 1];
    float* W_out = ws.W + ch_head * (WY_M * DK);
    float* K_out = ws.K_dec + ch_head * (WY_M * DK);
    for (int m = 0; m < WY_M; ++m) {
        const int d = tid;
        float w_acc = 0.0f;
        if (m < m_len) {
            for (int j = 0; j <= m; ++j) {
                const float scale = B_step[j] * expf(G_step[j]);
                w_acc = fmaf(A_mat[m][j] * scale, k_norm[j][d], w_acc);
            }
            K_out[m * DK + d] = expf(G_end - G_step[m]) * k_norm[m][d];
        } else {
            K_out[m * DK + d] = 0.0f;
        }
        W_out[m * DK + d] = w_acc;
    }

    float* Q_out = ws.Q_dec + ch_head * (WY_BT * DK);
    float* M_out = ws.M_qk + ch_head * (WY_BT * WY_M);
    float* q_norm_flat = &L_mat[0][0];  // [16][128] aliases L_mat (2048 <= 2304 floats)
    __syncthreads();
    for (int t = warp; t < WY_BT; t += 4) {
        float* q_dst = q_norm_flat + t * DK;
        if (t < t_len) {
            const int64_t row = desc.token_offset + t_start + t;
            const __nv_bfloat16* q_p = conv_out + row * C + (int64_t)h * DK;
            load_norm_vec128_warp(q_p, q_dst, lane);
            const float qs = Q_SCALE;
            const float qd = qs * expf(G_tok[t]);
            float4 qv = *reinterpret_cast<float4*>(q_dst + lane * 4);
            *reinterpret_cast<float4*>(q_dst + lane * 4) = make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs);
            *reinterpret_cast<float4*>(Q_out + t * DK + lane * 4) =
                make_float4(qv.x * qd, qv.y * qd, qv.z * qd, qv.w * qd);
        } else {
            *reinterpret_cast<float4*>(q_dst + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4*>(Q_out + t * DK + lane * 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
    __syncthreads();

    for (int idx = tid; idx < WY_BT * WY_M; idx += 128) {
        const int t = idx / WY_M;
        const int j = idx % WY_M;
        float val = 0.0f;
        if (t < t_len && j <= t * NH + (NH - 1) && j < m_len) {
            float dot = 0.0f;
            const float4* qt = reinterpret_cast<const float4*>(q_norm_flat + t * DK);
            const float4* kj = reinterpret_cast<const float4*>(k_norm[j]);
#pragma unroll 4
            for (int d = 0; d < DK / 4; ++d) {
                const float4 a4 = qt[d], b4 = kj[d];
                dot = fmaf(a4.x, b4.x, fmaf(a4.y, b4.y, fmaf(a4.z, b4.z, fmaf(a4.w, b4.w, dot))));
            }
            val = expf(G_tok[t] - G_step[j]) * dot;
        }
        M_out[idx] = val;
    }
    __syncthreads();

    float* v_scaled = &k_norm[0][0];  // [48][64] aliases k_norm (3072 <= 6144 floats)
    for (int idx = tid; idx < WY_M * DV; idx += 128) {
        const int m = idx / DV;
        const int d = idx % DV;
        float val = 0.0f;
        if (m < m_len) {
            const int t = m / NH;
            const int u = m % NH;
            const int64_t row = desc.token_offset + t_start + t;
            const __nv_bfloat16* v_p = conv_out + row * C + q_dim + k_dim + (int64_t)(h * NH + u) * DV;
            val = B_step[m] * __bfloat162float(v_p[d]);
        }
        v_scaled[idx] = val;
    }
    __syncthreads();

    float* U_out = ws.U + ch_head * (WY_M * DV);
    for (int idx = tid; idx < WY_M * DV; idx += 128) {
        const int m = idx / DV;
        const int d = idx % DV;
        float acc = 0.0f;
        if (m < m_len) {
            for (int j = 0; j <= m; ++j) acc = fmaf(A_mat[m][j], v_scaled[j * DV + d], acc);
        }
        U_out[idx] = acc;
    }
}

// Stage 2: tf_ml5_gdp_prefill_wy_scan (TF32 Tensor-Core inter-chunk state scan). Grid: (H * 4, num_seqs), Block: 128...
__global__ void __launch_bounds__(128, 3) tf_ml5_gdp_prefill_wy_scan(
    const tf_ml5_gdp::GdpWyWorkspace ws, float* __restrict__ rec_pool,
    const tf_ml5_gdp::GdpPackedSeqDesc* __restrict__ seqs, const int32_t* __restrict__ seq_chunk_offsets,
    int32_t num_seqs, __nv_bfloat16* __restrict__ core_out, int32_t layer, int32_t num_layers, int32_t H) {
    using namespace tf_ml5_gdp;
    const int hv = (int)blockIdx.x;
    const int h = hv >> 2;
    const int v_blk = hv & 3;
    const int s = (int)blockIdx.y;
    if (s >= num_seqs || h >= H) return;

    const GdpPackedSeqDesc desc = seqs[s];
    const int32_t n_chunks = (desc.token_length + WY_BT - 1) / WY_BT;
    const int64_t chunk_base = seq_chunk_offsets[s];
    const int v0 = v_blk * 16;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    __shared__ __align__(16) float S_tile[16][DK + 4];
    __shared__ __align__(16) float V_new[WY_M][16 + 4];
    __shared__ __align__(16) float M_sh[WY_BT][WY_M];

    const int64_t layer_elems = (int64_t)H * DV * DK;
    const int64_t slot_elems = (int64_t)num_layers * layer_elems;
    float* st_base = rec_pool + (int64_t)desc.active_slot * slot_elems + (int64_t)layer * layer_elems +
                     (int64_t)h * DV * DK + (int64_t)v0 * DK;

    for (int idx = tid; idx < 16 * (DK / 4); idx += 128) {
        const int r = idx / (DK / 4);
        const int c4 = (idx % (DK / 4)) * 4;
        float4 f = desc.cold_start ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                   : *reinterpret_cast<const float4*>(st_base + r * DK + c4);
        *reinterpret_cast<float4*>(&S_tile[r][c4]) = f;
    }
    __syncthreads();

    for (int32_t c = 0; c < n_chunks; ++c) {
        const int32_t t_start = c * WY_BT;
        const int32_t t_len = min(WY_BT, desc.token_length - t_start);
        const int64_t ch_head = (chunk_base + c) * H + h;

        const float* W_ptr = ws.W + ch_head * (WY_M * DK);
        const float* U_ptr = ws.U + ch_head * (WY_M * DV);
        const float* K_ptr = ws.K_dec + ch_head * (WY_M * DK);
        const float* Q_ptr = ws.Q_dec + ch_head * (WY_BT * DK);
        const float* M_ptr = ws.M_qk + ch_head * (WY_BT * WY_M);
        const float decay_end = ws.decay_end[ch_head];

        for (int idx = tid; idx < WY_BT * WY_M; idx += 128) M_sh[idx / WY_M][idx % WY_M] = M_ptr[idx];

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const float* A_src = (warp < 3) ? (W_ptr + (size_t)(warp * 16) * DK) : Q_ptr;

        for (int k = 0; k < DK; k += 8) {
            uint32_t a[4];
            a[0] = to_tf32(A_src[gid * DK + k + tig]);
            a[1] = to_tf32(A_src[(gid + 8) * DK + k + tig]);
            a[2] = to_tf32(A_src[gid * DK + k + tig + 4]);
            a[3] = to_tf32(A_src[(gid + 8) * DK + k + tig + 4]);

            uint32_t b0[2], b1[2];
            b0[0] = to_tf32(S_tile[gid][k + tig]);
            b0[1] = to_tf32(S_tile[gid][k + tig + 4]);
            b1[0] = to_tf32(S_tile[gid + 8][k + tig]);
            b1[1] = to_tf32(S_tile[gid + 8][k + tig + 4]);

            mma_m16n8k8_tf32(d0, a, b0);
            mma_m16n8k8_tf32(d1, a, b1);
        }

        if (warp < 3) {
            const int m0 = warp * 16 + gid;
            const int m1 = m0 + 8;
            const int c0 = tig * 2;
            V_new[m0][c0 + 0] = U_ptr[m0 * DV + v0 + c0 + 0] - d0[0];
            V_new[m0][c0 + 1] = U_ptr[m0 * DV + v0 + c0 + 1] - d0[1];
            V_new[m1][c0 + 0] = U_ptr[m1 * DV + v0 + c0 + 0] - d0[2];
            V_new[m1][c0 + 1] = U_ptr[m1 * DV + v0 + c0 + 1] - d0[3];

            V_new[m0][8 + c0 + 0] = U_ptr[m0 * DV + v0 + 8 + c0 + 0] - d1[0];
            V_new[m0][8 + c0 + 1] = U_ptr[m0 * DV + v0 + 8 + c0 + 1] - d1[1];
            V_new[m1][8 + c0 + 0] = U_ptr[m1 * DV + v0 + 8 + c0 + 0] - d1[2];
            V_new[m1][8 + c0 + 1] = U_ptr[m1 * DV + v0 + 8 + c0 + 1] - d1[3];
        }
        __syncthreads();

        if (warp == 3) {
#pragma unroll
            for (int k = 0; k < WY_M; k += 8) {
                uint32_t a[4];
                a[0] = to_tf32(M_sh[gid][k + tig]);
                a[1] = to_tf32(M_sh[gid + 8][k + tig]);
                a[2] = to_tf32(M_sh[gid][k + tig + 4]);
                a[3] = to_tf32(M_sh[gid + 8][k + tig + 4]);

                uint32_t b0[2], b1[2];
                b0[0] = to_tf32(V_new[k + tig][gid]);
                b0[1] = to_tf32(V_new[k + tig + 4][gid]);
                b1[0] = to_tf32(V_new[k + tig][gid + 8]);
                b1[1] = to_tf32(V_new[k + tig + 4][gid + 8]);

                mma_m16n8k8_tf32(d0, a, b0);
                mma_m16n8k8_tf32(d1, a, b1);
            }
            const int c0 = tig * 2;
            if (gid < t_len) {
                const int64_t row0 = desc.token_offset + t_start + gid;
                __nv_bfloat16* o0 = core_out + row0 * (H * DV) + (int64_t)h * DV + v0;
                o0[c0 + 0] = __float2bfloat16_rn(d0[0]);
                o0[c0 + 1] = __float2bfloat16_rn(d0[1]);
                o0[8 + c0 + 0] = __float2bfloat16_rn(d1[0]);
                o0[8 + c0 + 1] = __float2bfloat16_rn(d1[1]);
            }
            if (gid + 8 < t_len) {
                const int64_t row1 = desc.token_offset + t_start + gid + 8;
                __nv_bfloat16* o1 = core_out + row1 * (H * DV) + (int64_t)h * DV + v0;
                o1[c0 + 0] = __float2bfloat16_rn(d0[2]);
                o1[c0 + 1] = __float2bfloat16_rn(d0[3]);
                o1[8 + c0 + 0] = __float2bfloat16_rn(d1[2]);
                o1[8 + c0 + 1] = __float2bfloat16_rn(d1[3]);
            }
        }

        const int n_warp_base = warp * 32;
        float su[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc = n_warp_base + nt * 8 + tig * 2;
            su[nt][0] = S_tile[gid][nc + 0] * decay_end;
            su[nt][1] = S_tile[gid][nc + 1] * decay_end;
            su[nt][2] = S_tile[gid + 8][nc + 0] * decay_end;
            su[nt][3] = S_tile[gid + 8][nc + 1] * decay_end;
        }
#pragma unroll
        for (int k = 0; k < WY_M; k += 8) {
            uint32_t a[4];
            a[0] = to_tf32(V_new[k + tig][gid]);
            a[1] = to_tf32(V_new[k + tig][gid + 8]);
            a[2] = to_tf32(V_new[k + tig + 4][gid]);
            a[3] = to_tf32(V_new[k + tig + 4][gid + 8]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int nk = n_warp_base + nt * 8 + gid;
                uint32_t b[2];
                b[0] = to_tf32(K_ptr[(k + tig) * DK + nk]);
                b[1] = to_tf32(K_ptr[(k + tig + 4) * DK + nk]);
                mma_m16n8k8_tf32(su[nt], a, b);
            }
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int nc = n_warp_base + nt * 8 + tig * 2;
            S_tile[gid][nc + 0] = su[nt][0];
            S_tile[gid][nc + 1] = su[nt][1];
            S_tile[gid + 8][nc + 0] = su[nt][2];
            S_tile[gid + 8][nc + 1] = su[nt][3];
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 16 * (DK / 4); idx += 128) {
        const int r = idx / (DK / 4);
        const int c4 = (idx % (DK / 4)) * 4;
        *reinterpret_cast<float4*>(st_base + r * DK + c4) = *reinterpret_cast<const float4*>(&S_tile[r][c4]);
    }
}

// 6. Mamba2 Gated RMSNorm (group_size = 64, norm_before_gate = false, silu, eps = 1e-5).
__global__ void __launch_bounds__(256) tf_ml5_gdp_out_norm(const tf_ml5_gdp::GdpOutNormArgs a) {
    qmm_frag::grid_wait();
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int64_t th = (int64_t)blockIdx.x * 8 + warp;
    if (th >= a.num_tokens * a.heads) return;

    const int64_t t = th / a.heads;
    const int32_t h = (int32_t)(th % a.heads);
    const int64_t out_dim = (int64_t)a.heads * tf_ml5_gdp::DV;

    const __nv_bfloat16* c_ptr = a.core + t * out_dim + (int64_t)h * tf_ml5_gdp::DV;
    const __nv_bfloat16* z_ptr = a.z + t * a.z_ld + (int64_t)h * tf_ml5_gdp::DV;
    __nv_bfloat16* o_ptr = a.out + t * out_dim + (int64_t)h * tf_ml5_gdp::DV;

    const int d0 = lane * 2;
    const int d1 = d0 + 1;
    const float g0 = __bfloat162float(c_ptr[d0]) * tf_ml5_gdp::silu_f32(__bfloat162float(z_ptr[d0]));
    const float g1 = __bfloat162float(c_ptr[d1]) * tf_ml5_gdp::silu_f32(__bfloat162float(z_ptr[d1]));

    const float sq = tf_ml5_gdp::warp_sum(g0 * g0 + g1 * g1);
    const float inv_rms = rsqrtf(sq * (1.0f / (float)tf_ml5_gdp::DV) + a.eps);

    const float w0 = tf_ml5_gdp::load_scalar(a.norm_w, (int64_t)h * tf_ml5_gdp::DV + d0, a.weight_dtype);
    const float w1 = tf_ml5_gdp::load_scalar(a.norm_w, (int64_t)h * tf_ml5_gdp::DV + d1, a.weight_dtype);

    o_ptr[d0] = __float2bfloat16_rn(g0 * inv_rms * w0);
    o_ptr[d1] = __float2bfloat16_rn(g1 * inv_rms * w1);
    qmm_frag::grid_launch();
}

// 7. BF16 Prompt-Cache Checkpoint Save / Restore across all 40 GDP layers.
__global__ void __launch_bounds__(256) tf_ml5_gdp_ckpt_save_bf16(
    const float* __restrict__ rec_f32, __nv_bfloat16* __restrict__ rec_bf16, int64_t rec_elems,
    const __nv_bfloat16* __restrict__ conv_src, __nv_bfloat16* __restrict__ conv_dst, int64_t conv_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < rec_elems; i += stride) rec_bf16[i] = __float2bfloat16_rn(rec_f32[i]);
    for (int64_t i = idx; i < conv_elems; i += stride) conv_dst[i] = conv_src[i];
}

__global__ void __launch_bounds__(256) tf_ml5_gdp_ckpt_restore_bf16(
    const __nv_bfloat16* __restrict__ rec_bf16, float* __restrict__ rec_f32, int64_t rec_elems,
    const __nv_bfloat16* __restrict__ conv_src, __nv_bfloat16* __restrict__ conv_dst, int64_t conv_elems) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < rec_elems; i += stride) rec_f32[i] = __bfloat162float(rec_bf16[i]);
    for (int64_t i = idx; i < conv_elems; i += stride) conv_dst[i] = conv_src[i];
}


}  // extern "C"
