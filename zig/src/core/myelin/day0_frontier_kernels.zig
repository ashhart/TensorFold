//! Standalone Metal and headerless CUDA kernel sources for MLA/DSA and Mamba-2/SSM Day-0 primitives.

/// Standalone Metal kernels for MLA RoPE/nope split and DSA top-K sparse index scoring + attention.
pub const mla_dsa_metal_source: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct MlaRopeArgs {
    \\    uint heads;
    \\    uint qk_nope;
    \\    uint qk_rope;
    \\    uint pos;
    \\    float mscale;
    \\};
    \\
    \\kernel void day0_mla_rope_split(
    \\    device bfloat* q_buf [[buffer(0)]],
    \\    device bfloat* k_pe [[buffer(1)]],
    \\    device const float* inv_freq [[buffer(2)]],
    \\    constant MlaRopeArgs& a [[buffer(3)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    const uint half_r = a.qk_rope >> 1;
    \\    if (gid.x >= half_r || gid.y > a.heads) return;
    \\    const float ang = float(a.pos) * inv_freq[gid.x];
    \\    const float c = cos(ang) * a.mscale;
    \\    const float s = sin(ang) * a.mscale;
    \\    if (gid.y == a.heads) {
    \\        const float x0 = float(k_pe[gid.x]);
    \\        const float x1 = float(k_pe[gid.x + half_r]);
    \\        k_pe[gid.x] = bfloat(x0 * c - x1 * s);
    \\        k_pe[gid.x + half_r] = bfloat(x0 * s + x1 * c);
    \\        return;
    \\    }
    \\    const uint qk_dim = a.qk_nope + a.qk_rope;
    \\    const uint off = gid.y * qk_dim + a.qk_nope;
    \\    const float x0 = float(q_buf[off + gid.x]);
    \\    const float x1 = float(q_buf[off + gid.x + half_r]);
    \\    q_buf[off + gid.x] = bfloat(x0 * c - x1 * s);
    \\    q_buf[off + gid.x + half_r] = bfloat(x0 * s + x1 * c);
    \\}
    \\
    \\struct DsaScoreArgs {
    \\    uint n_heads;
    \\    uint head_dim;
    \\    uint seq_len;
    \\};
    \\
    \\kernel void day0_dsa_index_score(
    \\    device const bfloat* q_idx [[buffer(0)]],
    \\    device const bfloat* k_idx_cache [[buffer(1)]],
    \\    device const float* head_w [[buffer(2)]],
    \\    device float* scores [[buffer(3)]],
    \\    constant DsaScoreArgs& a [[buffer(4)]],
    \\    uint gid [[thread_position_in_grid]]) {
    \\    if (gid >= a.seq_len) return;
    \\    device const bfloat* k_vec = k_idx_cache + size_t(gid) * a.head_dim;
    \\    float total = 0.0f;
    \\    for (uint h = 0; h < a.n_heads; ++h) {
    \\        device const bfloat* q_vec = q_idx + size_t(h) * a.head_dim;
    \\        float dot = 0.0f;
    \\        for (uint d = 0; d < a.head_dim; ++d) dot += float(q_vec[d]) * float(k_vec[d]);
    \\        total += head_w[h] * max(dot, 0.0f);
    \\    }
    \\    scores[gid] = total;
    \\}
;

/// Standalone Metal kernels for Mamba-2/SSM causal conv1d + SiLU and selective scan step.
pub const ssm_mamba2_metal_source: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct Mamba2ConvArgs {
    \\    uint conv_dim;
    \\    uint kernel_size;
    \\};
    \\
    \\kernel void day0_mamba2_conv1d_silu(
    \\    device const bfloat* x_in [[buffer(0)]],
    \\    device float* conv_state [[buffer(1)]],
    \\    device const bfloat* conv_w [[buffer(2)]],
    \\    device const bfloat* conv_b [[buffer(3)]],
    \\    device float* x_act [[buffer(4)]],
    \\    constant Mamba2ConvArgs& a [[buffer(5)]],
    \\    uint ch [[thread_position_in_grid]]) {
    \\    if (ch >= a.conv_dim || a.kernel_size < 2u) return;
    \\    const uint hist = a.kernel_size - 1u;
    \\    float acc = float(conv_b[ch]);
    \\    for (uint t = 0; t < hist; ++t) {
    \\        acc += conv_state[t * a.conv_dim + ch] * float(conv_w[ch * a.kernel_size + t]);
    \\    }
    \\    const float xin = float(x_in[ch]);
    \\    acc += xin * float(conv_w[ch * a.kernel_size + hist]);
    \\    for (uint t = 0; t + 1u < hist; ++t) {
    \\        conv_state[t * a.conv_dim + ch] = conv_state[(t + 1u) * a.conv_dim + ch];
    \\    }
    \\    conv_state[(hist - 1u) * a.conv_dim + ch] = xin;
    \\    const float c = clamp(acc, -15.0f, 15.0f);
    \\    x_act[ch] = acc / (1.0f + exp(-c));
    \\}
    \\
    \\struct Mamba2SsdArgs {
    \\    uint num_heads;
    \\    uint head_dim;
    \\    uint state_size;
    \\    uint n_groups;
    \\};
    \\
    \\kernel void day0_mamba2_ssd_step(
    \\    device const float* xbc_act [[buffer(0)]],
    \\    device const bfloat* z_gate [[buffer(1)]],
    \\    device const float* dt_in [[buffer(2)]],
    \\    device const float* dt_bias [[buffer(3)]],
    \\    device const float* a_log [[buffer(4)]],
    \\    device const float* d_skip [[buffer(5)]],
    \\    device float* ssm_state [[buffer(6)]],
    \\    device float* y_out [[buffer(7)]],
    \\    constant Mamba2SsdArgs& a [[buffer(8)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    const uint p = gid.x;
    \\    const uint hi = gid.y;
    \\    if (p >= a.head_dim || hi >= a.num_heads || a.n_groups == 0u || a.num_heads < a.n_groups) return;
    \\    const uint d_inner = a.num_heads * a.head_dim;
    \\    const uint g = hi / (a.num_heads / a.n_groups);
    \\    const float dt_raw = dt_in[hi] + dt_bias[hi];
    \\    const float dt = (dt_raw > 20.0f) ? dt_raw : ((dt_raw < -20.0f) ? metal::exp(dt_raw) : metal::log(1.0f + metal::exp(dt_raw)));
    \\    const float decay = exp(clamp(-exp(a_log[hi]) * dt, -30.0f, 0.0f));
    \\    const float x_val = xbc_act[hi * a.head_dim + p];
    \\    device const float* b_vec = xbc_act + d_inner + g * a.state_size;
    \\    device const float* c_vec = xbc_act + d_inner + (a.n_groups + g) * a.state_size;
    \\    device float* s_row = ssm_state + size_t(hi * a.head_dim + p) * a.state_size;
    \\    float y = d_skip[hi] * x_val;
    \\    for (uint n = 0; n < a.state_size; ++n) {
    \\        const float hn = decay * s_row[n] + dt * b_vec[n] * x_val;
    \\        s_row[n] = hn;
    \\        y += c_vec[n] * hn;
    \\    }
    \\    const float z = float(z_gate[hi * a.head_dim + p]);
    \\    const float zc = clamp(z, -15.0f, 15.0f);
    \\    y_out[hi * a.head_dim + p] = y * (z / (1.0f + exp(-zc)));
    \\}
;

/// Headerless clamped CUDA C++ source for MLA RoPE/nope split and DSA top-K sparse index scoring.
pub const mla_dsa_cuda_source: []const u8 =
    \\__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    \\    return x < lo ? lo : (x > hi ? hi : x);
    \\}
    \\__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    \\    return __uint_as_float(((unsigned int)h) << 16);
    \\}
    \\__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    \\    unsigned int u = __float_as_uint(f);
    \\    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (unsigned short)((u >> 16) | 0x0040u);
    \\    u += 0x7FFFu + ((u >> 16) & 1u);
    \\    return (unsigned short)(u >> 16);
    \\}
    \\extern "C" __global__ void day0_mla_rope_split(
    \\    unsigned short* q_buf, unsigned short* k_pe, const float* inv_freq,
    \\    unsigned int heads, unsigned int qk_nope, unsigned int qk_rope, unsigned int pos, float mscale) {
    \\    unsigned int half_r = qk_rope >> 1;
    \\    unsigned int d = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int h = blockIdx.y;
    \\    if (d >= half_r || h > heads) return;
    \\    float ang = (float)pos * inv_freq[d];
    \\    float c = cosf(ang) * mscale;
    \\    float s = sinf(ang) * mscale;
    \\    if (h == heads) {
    \\        float x0 = bf16_to_f32(k_pe[d]);
    \\        float x1 = bf16_to_f32(k_pe[d + half_r]);
    \\        k_pe[d] = f32_to_bf16(x0 * c - x1 * s);
    \\        k_pe[d + half_r] = f32_to_bf16(x0 * s + x1 * c);
    \\        return;
    \\    }
    \\    unsigned int off = h * (qk_nope + qk_rope) + qk_nope;
    \\    float x0 = bf16_to_f32(q_buf[off + d]);
    \\    float x1 = bf16_to_f32(q_buf[off + d + half_r]);
    \\    q_buf[off + d] = f32_to_bf16(x0 * c - x1 * s);
    \\    q_buf[off + d + half_r] = f32_to_bf16(x0 * s + x1 * c);
    \\}
    \\extern "C" __global__ void day0_dsa_index_score(
    \\    const unsigned short* q_idx, const unsigned short* k_idx_cache,
    \\    const float* head_w, float* scores,
    \\    unsigned int n_heads, unsigned int head_dim, unsigned int seq_len) {
    \\    unsigned int s = blockIdx.x * blockDim.x + threadIdx.x;
    \\    if (s >= seq_len) return;
    \\    const unsigned short* kv = k_idx_cache + (unsigned long long)s * head_dim;
    \\    float total = 0.0f;
    \\    for (unsigned int h = 0; h < n_heads; ++h) {
    \\        const unsigned short* qv = q_idx + (unsigned long long)h * head_dim;
    \\        float dot = 0.0f;
    \\        for (unsigned int d = 0; d < head_dim; ++d) dot += bf16_to_f32(qv[d]) * bf16_to_f32(kv[d]);
    \\        float relu = dot > 0.0f ? dot : 0.0f;
    \\        total += head_w[h] * relu;
    \\    }
    \\    scores[s] = total;
    \\}
;

/// Headerless clamped CUDA C++ source for Mamba-2/SSM causal conv1d + SiLU and selective scan step.
pub const ssm_mamba2_cuda_source: []const u8 =
    \\__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    \\    return x < lo ? lo : (x > hi ? hi : x);
    \\}
    \\__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    \\    return __uint_as_float(((unsigned int)h) << 16);
    \\}
    \\extern "C" __global__ void day0_mamba2_ssd_step(
    \\    const float* xbc_act, const unsigned short* z_gate, const float* dt_in,
    \\    const float* dt_bias, const float* a_log, const float* d_skip,
    \\    float* ssm_state, float* y_out,
    \\    unsigned int num_heads, unsigned int head_dim, unsigned int state_size, unsigned int n_groups) {
    \\    unsigned int p = blockIdx.x * blockDim.x + threadIdx.x;
    \\    unsigned int hi = blockIdx.y;
    \\    if (p >= head_dim || hi >= num_heads || n_groups == 0u || num_heads < n_groups) return;
    \\    unsigned int d_inner = num_heads * head_dim;
    \\    unsigned int g = hi / (num_heads / n_groups);
    \\    float dt_raw = dt_in[hi] + dt_bias[hi];
    \\    float dt = (dt_raw > 20.0f) ? dt_raw : ((dt_raw < -20.0f) ? expf(dt_raw) : log1pf(expf(dt_raw)));
    \\    float decay = expf(clamp_f(-expf(a_log[hi]) * dt, -30.0f, 0.0f));
    \\    float x_val = xbc_act[hi * head_dim + p];
    \\    const float* b_vec = xbc_act + d_inner + g * state_size;
    \\    const float* c_vec = xbc_act + d_inner + (n_groups + g) * state_size;
    \\    float* s_row = ssm_state + (unsigned long long)(hi * head_dim + p) * state_size;
    \\    float y = d_skip[hi] * x_val;
    \\    for (unsigned int n = 0; n < state_size; ++n) {
    \\        float hn = decay * s_row[n] + dt * b_vec[n] * x_val;
    \\        s_row[n] = hn;
    \\        y += c_vec[n] * hn;
    \\    }
    \\    float z = bf16_to_f32(z_gate[hi * head_dim + p]);
    \\    float zc = clamp_f(z, -15.0f, 15.0f);
    \\    y_out[hi * head_dim + p] = y * (z / (1.0f + expf(-zc)));
    \\}
;
