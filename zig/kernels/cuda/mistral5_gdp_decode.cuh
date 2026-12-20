// SPDX-License-Identifier: Apache-2.0 | NemoChonk-Flash-422B (Mistral 5) GDP-3 pool/slot decode, conv1d, MTP3 rollba...
#pragma once

extern "C" {


// 1. Gating: Flash softplus log-decay (lower_bound = -20.0f) + FP32 beta sigmoid. Grid: (ceil(num_tokens * heads / 2...
__global__ void __launch_bounds__(256) tf_ml5_gdp_gating(const tf_ml5_gdp::GdpGatingArgs a) {
    qmm_frag::grid_wait();
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = a.num_tokens * a.heads;
    if (idx >= total) return;
    const int64_t t = idx / a.heads;
    const int32_t h = (int32_t)(idx % a.heads);

    const float d = tf_ml5_gdp::load_scalar(a.decay_logits, t * a.decay_ld + h, a.input_dtype);
    const float sp = tf_ml5_gdp::softplus_f32(d + a.dt_bias[h]);
    const float g = fmaxf(-expf(a.a_log[h]) * sp, a.lower_bound);
    a.g_out[idx] = g;

    const int64_t b_in_base = t * a.beta_ld + (int64_t)h * tf_ml5_gdp::NH;
    float* b_out = a.beta_out + t * (int64_t)(a.heads * tf_ml5_gdp::NH) + (int64_t)h * tf_ml5_gdp::NH;
#pragma unroll
    for (int u = 0; u < tf_ml5_gdp::NH; ++u) {
        const float bl = tf_ml5_gdp::load_scalar(a.beta_logits, b_in_base + u, a.input_dtype);
        b_out[u] = tf_ml5_gdp::sigmoid_f32(bl);
    }
    qmm_frag::grid_launch();
}

// 2. Causal Depthwise Conv1d (width 4) + SiLU. - Decode / Batched Decode (record_mode = 0): mutates conv_pool in pla...
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv_step(
    const __nv_bfloat16* __restrict__ qkv, const void* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, const int32_t* __restrict__ active_slots,
    __nv_bfloat16* __restrict__ rec_conv, __nv_bfloat16* __restrict__ conv_out,
    int32_t layer, int32_t num_layers, int32_t B, int32_t T_per_seq, int32_t max_w,
    int32_t C, int32_t qkv_ld, int32_t weight_dtype, int32_t record_mode) {
    qmm_frag::grid_wait();
    const int32_t b = (int32_t)blockIdx.y;
    const int32_t c = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B || c >= C) return;

    const int32_t slot = active_slots[b];
    if (slot < 0) return;

    const int64_t layer_stride = (int64_t)tf_ml5_gdp::CONV_HIST * C;
    const int64_t slot_stride = (int64_t)num_layers * layer_stride;
    __nv_bfloat16* st = conv_pool + (int64_t)slot * slot_stride + (int64_t)layer * layer_stride;

    const float w0 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 0, weight_dtype);
    const float w1 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 1, weight_dtype);
    const float w2 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 2, weight_dtype);
    const float w3 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 3, weight_dtype);

    float h0 = __bfloat162float(st[0 * (int64_t)C + c]);
    float h1 = __bfloat162float(st[1 * (int64_t)C + c]);
    float h2 = __bfloat162float(st[2 * (int64_t)C + c]);

    const int32_t T = record_mode ? T_per_seq : 1;
    for (int32_t t = 0; t < T; ++t) {
        const int64_t row = (int64_t)b * T + t;
        const __nv_bfloat16 xb = qkv[row * qkv_ld + c];
        const float x = __bfloat162float(xb);
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[row * C + c] = __float2bfloat16_rn(tf_ml5_gdp::silu_f32(y));
        if (record_mode && rec_conv != nullptr) {
            const int64_t rec_col = ((int64_t)b * num_layers + layer) * max_w + t;
            rec_conv[rec_col * C + c] = xb;
        }
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    if (!record_mode) {
        st[0 * (int64_t)C + c] = __float2bfloat16_rn(h0);
        st[1 * (int64_t)C + c] = __float2bfloat16_rn(h1);
        st[2 * (int64_t)C + c] = __float2bfloat16_rn(h2);
    }
    qmm_frag::grid_launch();
}

// Chunked packed multi-sequence conv1d + SiLU prefill (64-bit offsets, scales to 450K+ context). Grid: (ceil(C / 256...
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv_prefill_packed(
    const __nv_bfloat16* __restrict__ qkv, const void* __restrict__ conv_w,
    __nv_bfloat16* __restrict__ conv_pool, const tf_ml5_gdp::GdpPackedSeqDesc* __restrict__ seqs,
    int32_t num_seqs, __nv_bfloat16* __restrict__ conv_out,
    int32_t layer, int32_t num_layers, int32_t C, int32_t qkv_ld, int32_t weight_dtype) {
    const int32_t s = (int32_t)blockIdx.y;
    const int32_t c = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= num_seqs || c >= C) return;

    const tf_ml5_gdp::GdpPackedSeqDesc d = seqs[s];
    const int64_t layer_stride = (int64_t)tf_ml5_gdp::CONV_HIST * C;
    const int64_t slot_stride = (int64_t)num_layers * layer_stride;
    __nv_bfloat16* st = conv_pool + (int64_t)d.active_slot * slot_stride + (int64_t)layer * layer_stride;

    const float w0 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 0, weight_dtype);
    const float w1 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 1, weight_dtype);
    const float w2 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 2, weight_dtype);
    const float w3 = tf_ml5_gdp::load_scalar(conv_w, (int64_t)c * 4 + 3, weight_dtype);

    float h0 = d.cold_start ? 0.0f : __bfloat162float(st[0 * (int64_t)C + c]);
    float h1 = d.cold_start ? 0.0f : __bfloat162float(st[1 * (int64_t)C + c]);
    float h2 = d.cold_start ? 0.0f : __bfloat162float(st[2 * (int64_t)C + c]);

    for (int32_t i = 0; i < d.token_length; ++i) {
        const int64_t t = d.token_offset + i;
        const float x = __bfloat162float(qkv[t * qkv_ld + c]);
        const float y = fmaf(w0, h0, fmaf(w1, h1, fmaf(w2, h2, w3 * x)));
        conv_out[t * C + c] = __float2bfloat16_rn(tf_ml5_gdp::silu_f32(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }

    st[0 * (int64_t)C + c] = __float2bfloat16_rn(h0);
    st[1 * (int64_t)C + c] = __float2bfloat16_rn(h1);
    st[2 * (int64_t)C + c] = __float2bfloat16_rn(h2);
}

// 3. Register-Resident 1-Warp Zero-Barrier GDP-3 Decode & Verify-Record. Block: 32 threads (1 warp = 8 v-rows x 4 k...
__global__ void __launch_bounds__(32) tf_ml5_gdp_decode_or_verify(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ rec_pool, const int32_t* __restrict__ active_slots,
    tf_ml5_gdp::GdpVerifyRecords records, __nv_bfloat16* __restrict__ core_out,
    int32_t layer, int32_t num_layers, int32_t B, int32_t T_per_seq, int32_t H, int32_t record_mode) {
    qmm_frag::grid_wait();
    const int hv = (int)blockIdx.x;
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int b = (int)blockIdx.y;
    if (b >= B || h >= H) return;

    const int32_t slot = active_slots[b];
    if (slot < 0) return;

    const int lane = (int)threadIdx.x;
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const int64_t layer_elems = (int64_t)H * tf_ml5_gdp::DV * tf_ml5_gdp::DK;
    const int64_t slot_elems = (int64_t)num_layers * layer_elems;
    const int64_t head_off = (int64_t)h * tf_ml5_gdp::DV * tf_ml5_gdp::DK + (int64_t)v_row * tf_ml5_gdp::DK + k_lane * 32;
    float* st = rec_pool + (int64_t)slot * slot_elems + (int64_t)layer * layer_elems + head_off;

    float S_reg[32];
    tf_ml5_gdp::load_state32(st, S_reg);

    const int32_t q_dim = H * tf_ml5_gdp::DK;
    const int32_t k_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DK;
    const int32_t v_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DV;
    const int32_t C = q_dim + k_dim + v_dim;
    const int32_t T = record_mode ? T_per_seq : 1;

    __shared__ __align__(16) float s_qk[tf_ml5_gdp::DK];

    for (int32_t t = 0; t < T; ++t) {
        const int64_t row = (int64_t)b * T + t;
        const __nv_bfloat16* r = conv_out + row * C;
        const __nv_bfloat16* q_p = r + (int64_t)h * tf_ml5_gdp::DK;
        const __nv_bfloat16* k_p = r + q_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DK);
        const __nv_bfloat16* v_p = r + q_dim + k_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DV);
        const float g_log = g[row * H + h];
        const float* b3 = beta + row * (H * tf_ml5_gdp::NH) + (int64_t)h * tf_ml5_gdp::NH;
        __nv_bfloat16* o_p = core_out + row * (H * tf_ml5_gdp::DV) + (int64_t)h * tf_ml5_gdp::DV;

        if (record_mode && v_blk == 0) {
            const int64_t col = ((int64_t)b * records.num_layers + layer) * records.max_w + t;
            uint4* rk4 = reinterpret_cast<uint4*>(records.key + col * k_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DK));
            const uint4* kp4 = reinterpret_cast<const uint4*>(k_p);
            rk4[lane] = kp4[lane];
            if (lane < 16) rk4[32 + lane] = kp4[32 + lane];
            uint4* rv4 = reinterpret_cast<uint4*>(records.value + col * v_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DV));
            const uint4* vp4 = reinterpret_cast<const uint4*>(v_p);
            if (lane < 24) rv4[lane] = vp4[lane];
            if (lane == 0) {
                float* rg = records.gate + (col * H + h) * 4;
                rg[0] = g_log;
                rg[1] = b3[0];
                rg[2] = b3[1];
                rg[3] = b3[2];
            }
        }

        tf_ml5_gdp::gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
    }

    if (!record_mode) {
        tf_ml5_gdp::store_state32(st, S_reg);
    }
    qmm_frag::grid_launch();
}

// 4. Per-Update Speculative Rollback / Commit Fold across ALL GDP layers in ONE launch. commit_updates[b] in [0, 3 *...
__global__ void __launch_bounds__(32) tf_ml5_gdp_commit_fold(
    float* __restrict__ rec_pool, tf_ml5_gdp::GdpVerifyRecords records,
    const int32_t* __restrict__ src_slots, const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ commit_updates, int32_t B, int32_t H) {
    const int hv = (int)blockIdx.x;
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int lb = (int)blockIdx.y;
    const int b = lb / records.num_layers;
    const int layer = lb % records.num_layers;
    if (b >= B || h >= H) return;

    const int32_t src_slot = src_slots[b];
    const int32_t dst_slot = dst_slots ? dst_slots[b] : src_slot;
    if (src_slot < 0 || dst_slot < 0) return;

    int32_t n_upd = commit_updates[b];
    const int32_t max_upd = records.max_w * tf_ml5_gdp::NH;
    if (n_upd < 0) n_upd = 0;
    if (n_upd > max_upd) n_upd = max_upd;
    if (n_upd == 0 && src_slot == dst_slot) return;

    const int lane = (int)threadIdx.x;
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const int64_t layer_elems = (int64_t)H * tf_ml5_gdp::DV * tf_ml5_gdp::DK;
    const int64_t slot_elems = (int64_t)records.num_layers * layer_elems;
    const int64_t head_off = (int64_t)h * tf_ml5_gdp::DV * tf_ml5_gdp::DK + (int64_t)v_row * tf_ml5_gdp::DK + k_lane * 32;

    const float* src = rec_pool + (int64_t)src_slot * slot_elems + (int64_t)layer * layer_elems + head_off;
    float* dst = rec_pool + (int64_t)dst_slot * slot_elems + (int64_t)layer * layer_elems + head_off;

    float S_reg[32];
    tf_ml5_gdp::load_state32(src, S_reg);

    const int32_t k_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DK;
    const int32_t v_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DV;
    __shared__ __align__(16) float s_qk[tf_ml5_gdp::DK];

    for (int32_t upd = 0; upd < n_upd; ++upd) {
        const int32_t t = upd / tf_ml5_gdp::NH;
        const int32_t u = upd % tf_ml5_gdp::NH;
        const int64_t col = ((int64_t)b * records.num_layers + layer) * records.max_w + t;
        const __nv_bfloat16* k_u = records.key + col * k_dim + (int64_t)(h * tf_ml5_gdp::NH + u) * tf_ml5_gdp::DK;
        const __nv_bfloat16* v_u = records.value + col * v_dim + (int64_t)(h * tf_ml5_gdp::NH + u) * tf_ml5_gdp::DV;
        const float* rg = records.gate + (col * H + h) * 4;
        tf_ml5_gdp::gdp_householder_update_warp(
            S_reg, k_u, v_u, u == 0, rg[0], rg[1 + u], s_qk, lane, v_row, k_lane);
    }

    tf_ml5_gdp::store_state32(dst, S_reg);
}

// Companion conv-state commit fold across all GDP layers in one launch. Grid: (ceil(C / 256), num_layers * B), Block...
__global__ void __launch_bounds__(256) tf_ml5_gdp_conv_commit_fold(
    __nv_bfloat16* __restrict__ conv_pool, const __nv_bfloat16* __restrict__ rec_conv,
    const int32_t* __restrict__ src_slots, const int32_t* __restrict__ dst_slots,
    const int32_t* __restrict__ commit_tokens, int32_t B, int32_t num_layers, int32_t C, int32_t max_w) {
    const int32_t c = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t lb = (int32_t)blockIdx.y;
    const int32_t b = lb / num_layers;
    const int32_t layer = lb % num_layers;
    if (b >= B || c >= C) return;

    const int32_t src_slot = src_slots[b];
    const int32_t dst_slot = dst_slots ? dst_slots[b] : src_slot;
    if (src_slot < 0 || dst_slot < 0) return;

    int32_t n_tok = commit_tokens[b];
    if (n_tok < 0) n_tok = 0;
    if (n_tok > max_w) n_tok = max_w;
    if (n_tok == 0 && src_slot == dst_slot) return;

    const int64_t layer_elems = (int64_t)tf_ml5_gdp::CONV_HIST * C;
    const int64_t slot_elems = (int64_t)num_layers * layer_elems;
    const __nv_bfloat16* src = conv_pool + (int64_t)src_slot * slot_elems + (int64_t)layer * layer_elems;
    __nv_bfloat16* dst = conv_pool + (int64_t)dst_slot * slot_elems + (int64_t)layer * layer_elems;

    __nv_bfloat16 h0 = src[0 * (int64_t)C + c];
    __nv_bfloat16 h1 = src[1 * (int64_t)C + c];
    __nv_bfloat16 h2 = src[2 * (int64_t)C + c];
    const int64_t base_col = ((int64_t)b * num_layers + layer) * max_w;
    for (int32_t t = 0; t < n_tok; ++t) {
        h0 = h1;
        h1 = h2;
        h2 = rec_conv[(base_col + t) * C + c];
    }
    dst[0 * (int64_t)C + c] = h0;
    dst[1 * (int64_t)C + c] = h1;
    dst[2 * (int64_t)C + c] = h2;
}

// Fused pending-commit + next decode/verify step (eliminates standalone fold launch on latency-bound sm_120). Grid...
__global__ void __launch_bounds__(32) tf_ml5_gdp_decode_with_pending(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ rec_pool, const int32_t* __restrict__ active_slots,
    const int32_t* __restrict__ pending_updates, tf_ml5_gdp::GdpVerifyRecords prev_records,
    tf_ml5_gdp::GdpVerifyRecords cur_records, __nv_bfloat16* __restrict__ core_out,
    int32_t layer, int32_t num_layers, int32_t B, int32_t T_per_seq, int32_t H, int32_t record_mode) {
    qmm_frag::grid_wait();
    const int hv = (int)blockIdx.x;
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int b = (int)blockIdx.y;
    if (b >= B || h >= H) return;

    const int32_t slot = active_slots[b];
    if (slot < 0) return;

    const int lane = (int)threadIdx.x;
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const int64_t layer_elems = (int64_t)H * tf_ml5_gdp::DV * tf_ml5_gdp::DK;
    const int64_t slot_elems = (int64_t)num_layers * layer_elems;
    const int64_t head_off = (int64_t)h * tf_ml5_gdp::DV * tf_ml5_gdp::DK + (int64_t)v_row * tf_ml5_gdp::DK + k_lane * 32;
    float* st = rec_pool + (int64_t)slot * slot_elems + (int64_t)layer * layer_elems + head_off;

    float S_reg[32];
    tf_ml5_gdp::load_state32(st, S_reg);

    const int32_t q_dim = H * tf_ml5_gdp::DK;
    const int32_t k_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DK;
    const int32_t v_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DV;
    const int32_t C = q_dim + k_dim + v_dim;
    __shared__ __align__(16) float s_qk[tf_ml5_gdp::DK];

    if (pending_updates != nullptr) {
        int32_t n_upd = pending_updates[b];
        const int32_t max_upd = prev_records.max_w * tf_ml5_gdp::NH;
        if (n_upd > max_upd) n_upd = max_upd;
        for (int32_t upd = 0; upd < n_upd; ++upd) {
            const int32_t t = upd / tf_ml5_gdp::NH;
            const int32_t u = upd % tf_ml5_gdp::NH;
            const int64_t col = ((int64_t)b * prev_records.num_layers + layer) * prev_records.max_w + t;
            const __nv_bfloat16* k_u = prev_records.key + col * k_dim + (int64_t)(h * tf_ml5_gdp::NH + u) * tf_ml5_gdp::DK;
            const __nv_bfloat16* v_u = prev_records.value + col * v_dim + (int64_t)(h * tf_ml5_gdp::NH + u) * tf_ml5_gdp::DV;
            const float* rg = prev_records.gate + (col * H + h) * 4;
            tf_ml5_gdp::gdp_householder_update_warp(
                S_reg, k_u, v_u, u == 0, rg[0], rg[1 + u], s_qk, lane, v_row, k_lane);
        }
        if (record_mode && n_upd > 0) tf_ml5_gdp::store_state32(st, S_reg);
    }

    const int32_t T = record_mode ? T_per_seq : 1;
    for (int32_t t = 0; t < T; ++t) {
        const int64_t row = (int64_t)b * T + t;
        const __nv_bfloat16* r = conv_out + row * C;
        const __nv_bfloat16* q_p = r + (int64_t)h * tf_ml5_gdp::DK;
        const __nv_bfloat16* k_p = r + q_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DK);
        const __nv_bfloat16* v_p = r + q_dim + k_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DV);
        const float g_log = g[row * H + h];
        const float* b3 = beta + row * (H * tf_ml5_gdp::NH) + (int64_t)h * tf_ml5_gdp::NH;
        __nv_bfloat16* o_p = core_out + row * (H * tf_ml5_gdp::DV) + (int64_t)h * tf_ml5_gdp::DV;

        if (record_mode && v_blk == 0) {
            const int64_t col = ((int64_t)b * cur_records.num_layers + layer) * cur_records.max_w + t;
            uint4* rk4 = reinterpret_cast<uint4*>(cur_records.key + col * k_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DK));
            const uint4* kp4 = reinterpret_cast<const uint4*>(k_p);
            rk4[lane] = kp4[lane];
            if (lane < 16) rk4[32 + lane] = kp4[32 + lane];
            uint4* rv4 = reinterpret_cast<uint4*>(cur_records.value + col * v_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DV));
            const uint4* vp4 = reinterpret_cast<const uint4*>(v_p);
            if (lane < 24) rv4[lane] = vp4[lane];
            if (lane == 0) {
                float* rg = cur_records.gate + (col * H + h) * 4;
                rg[0] = g_log;
                rg[1] = b3[0];
                rg[2] = b3[1];
                rg[3] = b3[2];
            }
        }
        tf_ml5_gdp::gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
    }

    if (!record_mode) tf_ml5_gdp::store_state32(st, S_reg);
    qmm_frag::grid_launch();
}

// 5A. Exact Register-Resident Chain Prefill (0 workspace, bit-exact to decode). Grid: (H * 8, num_seqs), Block: 32.
__global__ void __launch_bounds__(32) tf_ml5_gdp_prefill_chain_packed(
    const __nv_bfloat16* __restrict__ conv_out, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ rec_pool, const tf_ml5_gdp::GdpPackedSeqDesc* __restrict__ seqs, int32_t num_seqs,
    __nv_bfloat16* __restrict__ core_out, int32_t layer, int32_t num_layers, int32_t H) {
    const int hv = (int)blockIdx.x;
    const int h = hv >> 3;
    const int v_blk = hv & 7;
    const int s = (int)blockIdx.y;
    if (s >= num_seqs || h >= H) return;

    const tf_ml5_gdp::GdpPackedSeqDesc d = seqs[s];
    const int lane = (int)threadIdx.x;
    const int v_row = v_blk * 8 + (lane >> 2);
    const int k_lane = lane & 3;

    const int64_t layer_elems = (int64_t)H * tf_ml5_gdp::DV * tf_ml5_gdp::DK;
    const int64_t slot_elems = (int64_t)num_layers * layer_elems;
    const int64_t head_off = (int64_t)h * tf_ml5_gdp::DV * tf_ml5_gdp::DK + (int64_t)v_row * tf_ml5_gdp::DK + k_lane * 32;
    float* st = rec_pool + (int64_t)d.active_slot * slot_elems + (int64_t)layer * layer_elems + head_off;

    float S_reg[32];
    if (!d.cold_start) {
        tf_ml5_gdp::load_state32(st, S_reg);
    } else {
#pragma unroll
        for (int j = 0; j < 32; ++j) S_reg[j] = 0.0f;
    }

    const int32_t q_dim = H * tf_ml5_gdp::DK;
    const int32_t k_dim = H * tf_ml5_gdp::NH * tf_ml5_gdp::DK;
    const int32_t C = q_dim + k_dim + H * tf_ml5_gdp::NH * tf_ml5_gdp::DV;
    __shared__ __align__(16) float s_qk[tf_ml5_gdp::DK];

    for (int32_t i = 0; i < d.token_length; ++i) {
        const int64_t t = d.token_offset + i;
        const __nv_bfloat16* row = conv_out + t * C;
        const __nv_bfloat16* q_p = row + (int64_t)h * tf_ml5_gdp::DK;
        const __nv_bfloat16* k_p = row + q_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DK);
        const __nv_bfloat16* v_p = row + q_dim + k_dim + (int64_t)h * (tf_ml5_gdp::NH * tf_ml5_gdp::DV);
        const float g_log = g[t * H + h];
        const float* b3 = beta + t * (H * tf_ml5_gdp::NH) + (int64_t)h * tf_ml5_gdp::NH;
        __nv_bfloat16* o_p = core_out + t * (H * tf_ml5_gdp::DV) + (int64_t)h * tf_ml5_gdp::DV;
        tf_ml5_gdp::gdp_step_token_warp(S_reg, q_p, k_p, v_p, g_log, b3, o_p, s_qk, lane, v_row, k_lane);
    }

    tf_ml5_gdp::store_state32(st, S_reg);
}


}  // extern "C"
