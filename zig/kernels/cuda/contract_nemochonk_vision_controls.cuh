// Planted CUDA contract controls for NemoChonk Pixtral vision kernels (non-finite and narrow-sum faults).

struct TfCtlNcScatterArgs {
    uint32_t count;
    uint32_t D;
    uint32_t dst_off;
    uint32_t src_off;
};

struct TfCtlNcNormArgs {
    uint32_t rows;
    uint32_t D;
    float eps;
};

struct TfCtlNcAttnArgs {
    uint32_t N;
    uint32_t H;
    float scale;
};

struct TfCtlNcSwigluArgs {
    uint32_t N;
    uint32_t I;
};

struct TfCtlNcGeluArgs {
    uint32_t total4;
};

// Gate 1 control: replaces non-finite BF16 values with 0 during wide residual scatter.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nc_vis_scatter_zero_nan(
    const __nv_bfloat16* __restrict__ vis,
    __nv_bfloat16* __restrict__ streams,
    TfCtlNcScatterArgs a) {
    const uint32_t d8 = a.D >> 3u;
    const uint32_t c8 = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c8 >= d8 || r >= a.count) return;
    const uint64_t src_row = static_cast<uint64_t>(a.src_off + r) * a.D + c8 * 8u;
    const uint64_t dst_base = static_cast<uint64_t>(a.dst_off + r) * 3u * a.D + c8 * 8u;
    for (uint32_t k = 0u; k < 8u; ++k) {
        float v = __bfloat162float(vis[src_row + k]);
        if (!isfinite(v)) v = 0.0f;
        const __nv_bfloat16 b = __float2bfloat16(v);
        streams[dst_base + k] = b;
        streams[dst_base + a.D + k] = b;
        streams[dst_base + 2u * a.D + k] = b;
    }
}

// Gate 1 control: drops non-finite elements before RMSNorm reduction and store.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nc_vis_rmsnorm_drop_nan(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    TfCtlNcNormArgs a) {
    __shared__ float part[8];
    const uint32_t r = blockIdx.x;
    if (r >= a.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;
    float sum2 = 0.0f;
    for (uint32_t d = tid; d < a.D; d += 256u) {
        float v = __bfloat162float(x[static_cast<uint64_t>(r) * a.D + d]);
        if (!isfinite(v)) v = 0.0f;
        sum2 += v * v;
    }
    const float ss = tf_ctl_warp(sum2);
    if (lane == 0u) part[sg] = ss;
    __syncthreads();
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float inv = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
    for (uint32_t d = tid; d < a.D; d += 256u) {
        float v = __bfloat162float(x[static_cast<uint64_t>(r) * a.D + d]);
        if (!isfinite(v)) v = 0.0f;
        y[static_cast<uint64_t>(r) * a.D + d] = __float2bfloat16(v * inv * __bfloat162float(w[d]));
    }
}

// Gate 4 control: accumulates RMSNorm sum of squares in FP16 instead of FP32.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nc_vis_rmsnorm_fp16_sum(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    TfCtlNcNormArgs a) {
    __shared__ float part[8];
    const uint32_t r = blockIdx.x;
    if (r >= a.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t sg = tid >> 5;
    const uint32_t lane = tid & 31u;
    __half sum2 = __float2half(0.0f);
    for (uint32_t d = tid; d < a.D; d += 256u) {
        const float v = __bfloat162float(x[static_cast<uint64_t>(r) * a.D + d]);
        sum2 = __hadd(sum2, __float2half(v * v));
    }
    const float ss = tf_ctl_warp(__half2float(sum2));
    if (lane == 0u) part[sg] = ss;
    __syncthreads();
    const float tot = (part[0] + part[1] + part[2] + part[3]) + (part[4] + part[5] + part[6] + part[7]);
    const float inv = rsqrtf(tot / static_cast<float>(a.D) + a.eps);
    for (uint32_t d = tid; d < a.D; d += 256u) {
        const float v = __bfloat162float(x[static_cast<uint64_t>(r) * a.D + d]);
        y[static_cast<uint64_t>(r) * a.D + d] = __float2bfloat16(v * inv * __bfloat162float(w[d]));
    }
}

// Gate 1 control: reproduces unguarded fmaxf + (l > 0 ? 1/l : 0) non-finite bug in vision attention.
extern "C" __global__ void __launch_bounds__(128) tf_ctl_nc_vis_attn_fmax_nan(
    const __nv_bfloat16* __restrict__ qh,
    const __nv_bfloat16* __restrict__ kh,
    const __nv_bfloat16* __restrict__ vh,
    __nv_bfloat16* __restrict__ out,
    TfCtlNcAttnArgs a) {
    const uint32_t sg = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + sg;
    const uint32_t r = blockIdx.y;
    if (h >= a.H || r >= a.N) return;
    const uint64_t hbase = static_cast<uint64_t>(h) * a.N * 128u;
    float q[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        q[i] = __bfloat162float(qh[hbase + static_cast<uint64_t>(r) * 128u + lane * 4u + i]) * a.scale;
    }
    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t j = 0u; j < a.N; ++j) {
        const uint64_t off = hbase + static_cast<uint64_t>(j) * 128u + lane * 4u;
        float dot = 0.0f;
        for (uint32_t i = 0u; i < 4u; ++i) dot += q[i] * __bfloat162float(kh[off + i]);
        const float sc = tf_ctl_warp(dot);
        const float nm = fmaxf(m, sc);
        const float al = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float pv = expf(sc - nm);
        l = fmaf(l, al, pv);
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] = fmaf(pv, __bfloat162float(vh[off + i]), acc[i] * al);
        m = nm;
    }
    const float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint32_t i = 0u; i < 4u; ++i) {
        out[(static_cast<uint64_t>(r) * a.H + h) * 128u + lane * 4u + i] = __float2bfloat16(acc[i] * inv);
    }
}

// Gate 4 control: sums vision attention Q.K score dot products in FP16 instead of FP32.
extern "C" __global__ void __launch_bounds__(128) tf_ctl_nc_vis_attn_fp16_dot(
    const __nv_bfloat16* __restrict__ qh,
    const __nv_bfloat16* __restrict__ kh,
    const __nv_bfloat16* __restrict__ vh,
    __nv_bfloat16* __restrict__ out,
    TfCtlNcAttnArgs a) {
    const uint32_t sg = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + sg;
    const uint32_t r = blockIdx.y;
    if (h >= a.H || r >= a.N) return;
    const uint64_t hbase = static_cast<uint64_t>(h) * a.N * 128u;
    float q[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        q[i] = __bfloat162float(qh[hbase + static_cast<uint64_t>(r) * 128u + lane * 4u + i]) * a.scale;
    }
    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t j = 0u; j < a.N; ++j) {
        const uint64_t off = hbase + static_cast<uint64_t>(j) * 128u + lane * 4u;
        __half dot = __float2half(0.0f);
        for (uint32_t i = 0u; i < 4u; ++i) dot = __hadd(dot, __float2half(q[i] * __bfloat162float(kh[off + i])));
        const float sc = tf_ctl_warp(__half2float(dot));
        const float nm = (isnan(m) || isnan(sc)) ? NAN : fmaxf(m, sc);
        const float al = (m == -INFINITY && !isnan(nm)) ? 0.0f : expf(m - nm);
        const float pv = (sc == -INFINITY && nm == -INFINITY) ? 0.0f : expf(sc - nm);
        l = fmaf(l, al, pv);
        for (uint32_t i = 0u; i < 4u; ++i) acc[i] = fmaf(pv, __bfloat162float(vh[off + i]), acc[i] * al);
        m = nm;
    }
    const float inv = 1.0f / l;
    for (uint32_t i = 0u; i < 4u; ++i) {
        out[(static_cast<uint64_t>(r) * a.H + h) * 128u + lane * 4u + i] = __float2bfloat16(acc[i] * inv);
    }
}

// Gate 1 control: drops non-finite SwiGLU outputs to zero.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nc_vis_swiglu_drop_nan(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    TfCtlNcSwigluArgs a) {
    const uint32_t i4 = a.I >> 2u;
    const uint32_t c4 = blockIdx.x * 256u + threadIdx.x;
    const uint32_t r = blockIdx.y;
    if (c4 >= i4 || r >= a.N) return;
    const uint64_t sb = static_cast<uint64_t>(r) * (2u * a.I);
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t c = c4 * 4u + k;
        const float g = __bfloat162float(gate_up[sb + c]);
        const float u = __bfloat162float(gate_up[sb + a.I + c]);
        float y = (g / (1.0f + expf(-g))) * u;
        if (!isfinite(y)) y = 0.0f;
        out[static_cast<uint64_t>(r) * a.I + c] = __float2bfloat16(y);
    }
}

// Gate 1 control: zeroes non-finite GELU tanh outputs.
extern "C" __global__ void __launch_bounds__(256) tf_ctl_nc_vis_gelu_zero_nan(
    __nv_bfloat16* __restrict__ x,
    TfCtlNcGeluArgs a) {
    const uint32_t i4 = blockIdx.x * 256u + threadIdx.x;
    if (i4 >= a.total4) return;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint32_t idx = i4 * 4u + k;
        const float z = __bfloat162float(x[idx]);
        const float inner = 0.7978845608028654f * (z + 0.044715f * z * z * z);
        float y = 0.5f * z * (1.0f + tanhf(inner));
        if (!isfinite(y)) y = 0.0f;
        x[idx] = __float2bfloat16(y);
    }
}
