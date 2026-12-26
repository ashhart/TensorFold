// Multi-block M=1 GDN decode (NV x 8 blocks, float4 state I/O): 0-ULP bit-exact with qwen4_gdn_chain for rows=1.

static __device__ __forceinline__ float qwen4_m1_conv_act(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, int r, int c, int C, int PW, int weight_flags) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C + c])
                                      : __bfloat162float(P[(size_t)(at - (TAPS - 1)) * PW + c]);
        acc = acc + ((weight_flags & 1) ? static_cast<const float*>(cw)[c * TAPS + tap]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[c * TAPS + tap])) * x;
    }
    const float conv = (weight_flags & 8) ? bf(acc) : acc;
    return bf(siluf_(conv));
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_m1_step(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ y_tmp, float* state_out,
        int NK, int NV, int weight_flags) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = static_cast<int>(blockIdx.x), vb = static_cast<int>(blockIdx.y);
    const int hk = hv / (NV / NK), v0 = vb * 16;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float qs[DK], ks[DK], vs[16], gates[2];

    qs[t] = qwen4_m1_conv_act(P, cs, cw, 0, hk * DK + t, C, PW, weight_flags);
    ks[t] = qwen4_m1_conv_act(P, cs, cw, 0, NK * DK + hk * DK + t, C, PW, weight_flags);
    if (t < 16) vs[t] = qwen4_m1_conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + v0 + t, C, PW, weight_flags);
    __syncthreads();

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = bf(sigmoidf_(b));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = qs[lane * 4 + i];
    }
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r_v = v0 + warp * 4 + j;
        const size_t off = sbase + (size_t)r_v * DK + lane * 4;
        float4 sv = *reinterpret_cast<const float4*>(state_in + off);
        sv.x = sv.x * g;
        sv.y = sv.y * g;
        sv.z = sv.z * g;
        sv.w = sv.w * g;
        float kv = 0.0f;
        kv = kv + sv.x * kk[0];
        kv = kv + sv.y * kk[1];
        kv = kv + sv.z * kk[2];
        kv = kv + sv.w * kk[3];
        kv = warp_sum(kv);
        const float delta = (vs[warp * 4 + j] - kv) * beta;
        sv.x = sv.x + kk[0] * delta;
        sv.y = sv.y + kk[1] * delta;
        sv.z = sv.z + kk[2] * delta;
        sv.w = sv.w + kk[3] * delta;
        if (state_out != nullptr) *reinterpret_cast<float4*>(state_out + off) = sv;
        float o = 0.0f;
        o = o + sv.x * qq[0];
        o = o + sv.y * qq[1];
        o = o + sv.z * qq[2];
        o = o + sv.w * qq[3];
        o = warp_sum(o);
        if (lane == 0) y_tmp[(size_t)hv * DV + r_v] = __float2bfloat16_rn(o);
    }
}

// Same as qwen4_gdn_m1_step plus fused M=1 conv-tail save (vb == 0 blocks copy non-overlapping conv dest in parallel).
extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_m1_step_save(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, __nv_bfloat16* __restrict__ y_tmp, float* state_out,
        uint4* __restrict__ conv_dest, int NK, int NV, int weight_flags) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hv = static_cast<int>(blockIdx.x), vb = static_cast<int>(blockIdx.y);
    const int hk = hv / (NV / NK), v0 = vb * 16;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float qs[DK], ks[DK], vs[16], gates[2];

    qs[t] = qwen4_m1_conv_act(P, cs, cw, 0, hk * DK + t, C, PW, weight_flags);
    ks[t] = qwen4_m1_conv_act(P, cs, cw, 0, NK * DK + hk * DK + t, C, PW, weight_flags);
    if (t < 16) vs[t] = qwen4_m1_conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + v0 + t, C, PW, weight_flags);
    if (conv_dest != nullptr && vb == 0) {
        const unsigned width = static_cast<unsigned>(C >> 3);
        const unsigned idx = static_cast<unsigned>(hv) * 128u + static_cast<unsigned>(t);
        const uint4* cs4 = reinterpret_cast<const uint4*>(cs);
        const uint4* p4 = reinterpret_cast<const uint4*>(P);
        if (idx < width) {
            conv_dest[idx] = cs4[width + idx];
            conv_dest[width + idx] = cs4[2u * width + idx];
            conv_dest[2u * width + idx] = p4[idx];
        }
    }
    __syncthreads();

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = bf(sigmoidf_(b));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = qs[lane * 4 + i];
    }
    const size_t sbase = (size_t)hv * DV * DK;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r_v = v0 + warp * 4 + j;
        const size_t off = sbase + (size_t)r_v * DK + lane * 4;
        float4 sv = *reinterpret_cast<const float4*>(state_in + off);
        sv.x = sv.x * g;
        sv.y = sv.y * g;
        sv.z = sv.z * g;
        sv.w = sv.w * g;
        float kv = 0.0f;
        kv = kv + sv.x * kk[0];
        kv = kv + sv.y * kk[1];
        kv = kv + sv.z * kk[2];
        kv = kv + sv.w * kk[3];
        kv = warp_sum(kv);
        const float delta = (vs[warp * 4 + j] - kv) * beta;
        sv.x = sv.x + kk[0] * delta;
        sv.y = sv.y + kk[1] * delta;
        sv.z = sv.z + kk[2] * delta;
        sv.w = sv.w + kk[3] * delta;
        if (state_out != nullptr) *reinterpret_cast<float4*>(state_out + off) = sv;
        float o = 0.0f;
        o = o + sv.x * qq[0];
        o = o + sv.y * qq[1];
        o = o + sv.z * qq[2];
        o = o + sv.w * qq[3];
        o = warp_sum(o);
        if (lane == 0) y_tmp[(size_t)hv * DV + r_v] = __float2bfloat16_rn(o);
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_m1_norm(
        const __nv_bfloat16* __restrict__ P, const void* __restrict__ norm_w, float eps,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs, int NK, int NV, int gate, int weight_flags) {
    const int C = 2 * NK * DK + NV * DV;
    const int hv = static_cast<int>(blockIdx.x);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV], rinv;
    const float y_t = __bfloat162float(out[(size_t)hv * DV + t]);
    ys[t] = y_t;
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float nw = (weight_flags & 2) ? static_cast<const float*>(norm_w)[t]
                                        : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]);
    const float weighted = bf(y_t * rinv) * nw;
    const float yn = (weight_flags & 4) ? weighted : bf(weighted);
    const float z = __bfloat162float(P[C + hv * DV + t]);
    const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));
    out[(size_t)hv * DV + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[hv * (DV / 32) + warp] = gs;
}
