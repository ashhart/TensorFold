// ReplaySSM DeltaNet helpers and pending-row chains: streaming float4 state I/O and 4-row / 2-row butterfly steps.
#pragma once

// Parallel 4-row butterfly reduction (identical bit order to four fn_gdn::warp_sum calls, 4x fewer stall hops).
static __device__ __forceinline__ void gdn_step_4(float (&s)[4][4], float4 k4, float4 v4, float g, float beta) {
    const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
    const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * g;
            acc = acc + s[j][i] * kk[i];
        }
        kv[j] = acc;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) kv[j] = kv[j] + __shfl_xor_sync(0xffffffffu, kv[j], o);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float delta = (vv[j] - kv[j]) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
}

static __device__ __forceinline__ float4 gdn_out_4(const float (&s)[4][4], float4 q4) {
    using namespace fn_gdn;
    const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc = acc + s[j][i] * qq[i];
        o[j] = acc;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = o[j] + __shfl_xor_sync(0xffffffffu, o[j], off);
    }
    return make_float4(bf(o[0]), bf(o[1]), bf(o[2]), bf(o[3]));
}

// Parallel 2-row butterfly reduction for high-occupancy ReplaySSM (half state regs, bit-exact to gdn_step_4/gdn_out_4).
static __device__ __forceinline__ void gdn_step_2(float (&s)[2][4], float4 k4, float2 v2, float g, float beta) {
    const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
    const float vv[2] = {v2.x, v2.y};
    float kv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = s[j][i] * g;
            acc = acc + s[j][i] * kk[i];
        }
        kv[j] = acc;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        kv[0] = kv[0] + __shfl_xor_sync(0xffffffffu, kv[0], o);
        kv[1] = kv[1] + __shfl_xor_sync(0xffffffffu, kv[1], o);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float delta = (vv[j] - kv[j]) * beta;
#pragma unroll
        for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
    }
}

static __device__ __forceinline__ float2 gdn_out_2(const float (&s)[2][4], float4 q4) {
    using namespace fn_gdn;
    const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
    float o[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) acc = acc + s[j][i] * qq[i];
        o[j] = acc;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        o[0] = o[0] + __shfl_xor_sync(0xffffffffu, o[0], off);
        o[1] = o[1] + __shfl_xor_sync(0xffffffffu, o[1], off);
    }
    return make_float2(bf(o[0]), bf(o[1]));
}

// ReplaySSM pending-row chain: skips state_out write when null and rows>1; drains rows==1 into state_in in place.
static __device__ __forceinline__ void gdn_rows_late(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (NV / NK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 16 + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* vl = fn_late::vs(log, log_rows);
    const float* gl = fn_late::gbs(log, log_rows);
    const unsigned first = *ctl & 0xffffu, np = *ctl >> 16;
    const unsigned ulog = (unsigned)log_rows;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 s4 = tf_common::ldcs_f4(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4);
        s[j][0] = s4.x; s[j][1] = s4.y; s[j][2] = s4.z; s[j][3] = s4.w;
    }
    auto load_kvg = [&](unsigned idx, float4& k4, float4& v4, float& g, float& beta) {
        k4 = *reinterpret_cast<const float4*>(log + ((size_t)idx * NK + hk) * DK + lane * 4);
        v4 = *reinterpret_cast<const float4*>(vl + (size_t)idx * NV * DV + hv * DV + row0);
        const float2 gb = *reinterpret_cast<const float2*>(gl + ((size_t)idx * NV + hv) * 2);
        g = gb.x;
        beta = gb.y;
    };
    unsigned lr = first;
    if (np > 0) {
        float4 k4, v4;
        float g, beta;
        load_kvg(lr, k4, v4, g, beta);
        if (++lr == ulog) lr = 0u;
        for (unsigned p = 0; p < np; ++p) {
            float4 nk4, nv4;
            float ng = 0.0f, nbeta = 0.0f;
            if (p + 1 < np) {
                load_kvg(lr, nk4, nv4, ng, nbeta);
                if (++lr == ulog) lr = 0u;
            }
            gdn_step_4(s, k4, v4, g, beta);
            k4 = nk4; v4 = nv4; g = ng; beta = nbeta;
        }
    }
    if ((state_out != nullptr || rows > 1) && (int)np > store_above) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            tf_common::stcs_f4(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4,
                               make_float4(s[j][0], s[j][1], s[j][2], s[j][3]));
    }
    if (rows > 0) {
        float4 k4, v4, q4;
        float g, beta;
        load_kvg(lr, k4, v4, g, beta);
        q4 = *reinterpret_cast<const float4*>(qn + (size_t)hk * DK + lane * 4);
        if (++lr == ulog) lr = 0u;
        for (int r = 0; r < rows; ++r) {
            float4 nk4, nv4, nq4;
            float ng = 0.0f, nbeta = 0.0f;
            if (r + 1 < rows) {
                load_kvg(lr, nk4, nv4, ng, nbeta);
                nq4 = *reinterpret_cast<const float4*>(qn + ((size_t)(r + 1) * NK + hk) * DK + lane * 4);
                if (++lr == ulog) lr = 0u;
            }
            gdn_step_4(s, k4, v4, g, beta);
            const float4 o4 = gdn_out_4(s, q4);
            if (lane == 0) *reinterpret_cast<float4*>(ys_out + ((size_t)r * NV + hv) * DV + row0) = o4;
            k4 = nk4; v4 = nv4; q4 = nq4; g = ng; beta = nbeta;
        }
    }
    float* dst = state_out ? state_out : (rows == 1 ? state_in : nullptr);
    if (dst != nullptr) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            tf_common::stcs_f4(dst + sbase + (size_t)(row0 + j) * DK + lane * 4,
                               make_float4(s[j][0], s[j][1], s[j][2], s[j][3]));
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows_late(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}

// 2-rows/warp ReplaySSM chain: grid (NV, DV/8), half state regs (2x occupancy), bit-exact to fn_gdn_rows_late.
static __device__ __forceinline__ void gdn_rows_late_2(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) {
    using namespace fn_gdn;
    const int hv = blockIdx.x, hk = hv / (NV / NK), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.y * 8 + warp * 2;
    const size_t sbase = (size_t)hv * DV * DK;
    const float* vl = fn_late::vs(log, log_rows);
    const float* gl = fn_late::gbs(log, log_rows);
    const unsigned first = *ctl & 0xffffu, np = *ctl >> 16;
    const unsigned ulog = (unsigned)log_rows;
    float s[2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float4 s4 = tf_common::ldcs_f4(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4);
        s[j][0] = s4.x; s[j][1] = s4.y; s[j][2] = s4.z; s[j][3] = s4.w;
    }
    auto load_kvg = [&](unsigned idx, float4& k4, float2& v2, float& g, float& beta) {
        k4 = *reinterpret_cast<const float4*>(log + ((size_t)idx * NK + hk) * DK + lane * 4);
        v2 = *reinterpret_cast<const float2*>(vl + (size_t)idx * NV * DV + hv * DV + row0);
        const float2 gb = *reinterpret_cast<const float2*>(gl + ((size_t)idx * NV + hv) * 2);
        g = gb.x;
        beta = gb.y;
    };
    unsigned lr = first;
    if (np > 0) {
        float4 k4;
        float2 v2;
        float g, beta;
        load_kvg(lr, k4, v2, g, beta);
        if (++lr == ulog) lr = 0u;
        for (unsigned p = 0; p < np; ++p) {
            float4 nk4;
            float2 nv2;
            float ng = 0.0f, nbeta = 0.0f;
            if (p + 1 < np) {
                load_kvg(lr, nk4, nv2, ng, nbeta);
                if (++lr == ulog) lr = 0u;
            }
            gdn_step_2(s, k4, v2, g, beta);
            k4 = nk4; v2 = nv2; g = ng; beta = nbeta;
        }
    }
    if ((state_out != nullptr || rows > 1) && (int)np > store_above) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            tf_common::stcs_f4(state_in + sbase + (size_t)(row0 + j) * DK + lane * 4,
                               make_float4(s[j][0], s[j][1], s[j][2], s[j][3]));
    }
    if (rows > 0) {
        float4 k4, q4;
        float2 v2;
        float g, beta;
        load_kvg(lr, k4, v2, g, beta);
        q4 = *reinterpret_cast<const float4*>(qn + (size_t)hk * DK + lane * 4);
        if (++lr == ulog) lr = 0u;
        for (int r = 0; r < rows; ++r) {
            float4 nk4, nq4;
            float2 nv2;
            float ng = 0.0f, nbeta = 0.0f;
            if (r + 1 < rows) {
                load_kvg(lr, nk4, nv2, ng, nbeta);
                nq4 = *reinterpret_cast<const float4*>(qn + ((size_t)(r + 1) * NK + hk) * DK + lane * 4);
                if (++lr == ulog) lr = 0u;
            }
            gdn_step_2(s, k4, v2, g, beta);
            const float2 o2 = gdn_out_2(s, q4);
            if (lane == 0) *reinterpret_cast<float2*>(ys_out + ((size_t)r * NV + hv) * DV + row0) = o2;
            k4 = nk4; v2 = nv2; q4 = nq4; g = ng; beta = nbeta;
        }
    }
    float* dst = state_out ? state_out : (rows == 1 ? state_in : nullptr);
    if (dst != nullptr) {
#pragma unroll
        for (int j = 0; j < 2; ++j)
            tf_common::stcs_f4(dst + sbase + (size_t)(row0 + j) * DK + lane * 4,
                               make_float4(s[j][0], s[j][1], s[j][2], s[j][3]));
    }
}

extern "C" __global__ void __launch_bounds__(128) fn_gdn_rows_late_2(
        const float* qn, const float* log, const unsigned* ctl, int log_rows,
        int store_above, float* state_in, float* state_out, int rows, float* ys_out) { flashnext_pdl::enter();
    gdn_rows_late_2(qn, log, ctl, log_rows, store_above, state_in, state_out, rows, ys_out);
}
