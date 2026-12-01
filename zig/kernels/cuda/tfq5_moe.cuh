// TensorFold TFQ5 (1.5..5.0 bpw Gaussian Trellis) fused CUDA MoE kernels with per-projection mixed rates.
#pragma once
#include "tfq5_common.cuh"

struct Tfq5ExpertMeta {
    uint64_t gate_word_off, up_word_off, down_word_off;
    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    uint32_t gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    uint32_t gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    uint32_t pad0;
};

__device__ __forceinline__ float4 tfq5m_mul_su(
    float4 v, const uint16_t* su_sv, uint32_t base_off, uint32_t col, bool enabled
) {
    if (!enabled || !su_sv) return v;
    return tfq5_mul_half4(v, su_sv + base_off, col);
}

template <uint32_t RATE_X2>
__device__ __forceinline__ void tfq5m_block_accum(
    const uint32_t* __restrict__ blk_w, float fsc, const uint16_t* __restrict__ s_lut,
    const float* __restrict__ s_xrot, uint32_t warp, uint32_t lane,
    float& acc_lo, float& acc_hi
) {
    constexpr uint32_t tw = 4u * RATE_X2;
    uint32_t t = lane & 3u;
    float blo = 0.0f, bhi = 0.0f;
    #pragma unroll
    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
        uint16_t w[8];
        tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, s_lut, w);
        float2 x01 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t);
        float2 x89 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t + 8u);
        float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
        float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
        float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
        float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
        blo = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo))));
        bhi = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi))));
    }
    acc_lo = fmaf(blo, fsc, acc_lo);
    acc_hi = fmaf(bhi, fsc, acc_hi);
}

__device__ __forceinline__ void tfq5m_block_dispatch(
    uint32_t rate_x2, const uint32_t* __restrict__ row_w, uint32_t bc, float fsc,
    const uint16_t* __restrict__ s_lut, const float* __restrict__ s_xrot,
    uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi
) {
    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (256ull * rate_x2);
    switch (rate_x2) {
        case 3u:  tfq5m_block_accum<3>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 4u:  tfq5m_block_accum<4>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 5u:  tfq5m_block_accum<5>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 6u:  tfq5m_block_accum<6>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 7u:  tfq5m_block_accum<7>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 8u:  tfq5m_block_accum<8>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 9u:  tfq5m_block_accum<9>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        case 10u: tfq5m_block_accum<10>(blk_w, fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
        default: break;
    }
}

__device__ __forceinline__ float tfq5m_activate(float g, float u, uint32_t mode, float p0, float p1) {
    if (mode == 2u) {
        float raw = __bfloat162float(__float2bfloat16_rn(g));
        float up = __bfloat162float(__float2bfloat16_rn(u));
        float gc = p0 * tanhf(raw / p0);
        float uc = p1 * tanhf(up / p1);
        float sig = 1.0f / (1.0f + expf(-raw));
        return (gc * sig) * uc;
    }
    float gv = g, uv = u;
    if (mode == 0u && p0 > 0.0f) {
        gv = fminf(gv, p0);
        uv = fminf(fmaxf(uv, -p0), p0);
    }
    return (gv / (1.0f + expf(-gv))) * uv;
}

// Fused MoE gate+up (independent gate_rate_x2, up_rate_x2) -> inv-FWHT -> sv -> SwiGLU -> act_out.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_moe_gu_swiglu(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t act_mode,
    float param0, float param1, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xg[128];
    __shared__ alignas(16) float s_xu[128];
    __shared__ alignas(16) float s_yg[128];
    __shared__ alignas(16) float s_yu[128];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7;
    uint32_t in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool g_has_su = (em.flags & 1u) != 0u, g_has_sv = (em.flags & 2u) != 0u;
    bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    bool same_su = (!g_has_su && !u_has_su) || (g_has_su && u_has_su && em.gate_su_off == em.up_su_off);

    const uint32_t* g_row_w = words + em.gate_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.gate_rate_x2);
    const uint32_t* u_row_w = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* g_row_sc = scales + em.gate_sc_off + static_cast<uint64_t>(br) * nbc;
    const uint16_t* u_row_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;

    float glo = 0.0f, ghi = 0.0f, ulo = 0.0f, uhi = 0.0f;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.gate_su_off, col, g_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xg + lane * 4u) = vx;
        } else if (!same_su && warp == 1u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xu + lane * 4u) = vx;
        }
        __syncthreads();

        float gsc = __half2float(*reinterpret_cast<const __half*>(&g_row_sc[bc]));
        float usc = __half2float(*reinterpret_cast<const __half*>(&u_row_sc[bc]));
        tfq5m_block_dispatch(em.gate_rate_x2, g_row_w, bc, gsc, s_lut, s_xg, warp, lane, glo, ghi);
        tfq5m_block_dispatch(em.up_rate_x2, u_row_w, bc, usc, s_lut, same_su ? s_xg : s_xu, warp, lane, ulo, uhi);
        __syncthreads();
    }

    glo += __shfl_xor_sync(0xFFFFFFFFu, glo, 1); glo += __shfl_xor_sync(0xFFFFFFFFu, glo, 2);
    ghi += __shfl_xor_sync(0xFFFFFFFFu, ghi, 1); ghi += __shfl_xor_sync(0xFFFFFFFFu, ghi, 2);
    ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 1); ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 2);
    uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 1); uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 2);

    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        s_yg[warp * 16u + g] = glo; s_yg[warp * 16u + g + 8u] = ghi;
        s_yu[warp * 16u + g] = ulo; s_yu[warp * 16u + g + 8u] = uhi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vg = *reinterpret_cast<const float4*>(s_yg + lane * 4u);
        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
        tfq5_fwht128_simd4(vg, lane);
        tfq5_fwht128_simd4(vu, lane);
        uint32_t col = br * 128u + lane * 4u;
        vg = tfq5m_mul_su(vg, su_sv, em.gate_sv_off, col, g_has_sv);
        vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
        float4 va = make_float4(
            tfq5m_activate(vg.x, vu.x, act_mode, param0, param1),
            tfq5m_activate(vg.y, vu.y, act_mode, param0, param1),
            tfq5m_activate(vg.z, vu.z, act_mode, param0, param1),
            tfq5m_activate(vg.w, vu.w, act_mode, param0, param1)
        );
        tfq5_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter + col, va, act_f32);
    }
}

// Fused MoE down (independent down_rate_x2) -> inv-FWHT -> sv -> ey[row, slot, dims]; zeros non-owned slots.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_moe_down(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ act_in,
    const int32_t* __restrict__ picks, void* __restrict__ ey,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t out_slot_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    uint32_t out_f32 = (flags >> 1) & 1u, act_f32 = (flags >> 2) & 1u;

    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) {
        if (warp == 0u) {
            uint32_t col = br * 128u + lane * 4u;
            tfq5_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + col,
                          make_float4(0.0f, 0.0f, 0.0f, 0.0f), out_f32);
        }
        return;
    }

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xrot[128];
    __shared__ alignas(16) float s_yrot[128];
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = inter >> 7;
    bool d_has_su = (em.flags & 16u) != 0u, d_has_sv = (em.flags & 32u) != 0u;
    const uint32_t* d_row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    const uint16_t* d_row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;

    float acc_lo = 0.0f, acc_hi = 0.0f;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(act_in, static_cast<uint64_t>(slot_flat) * inter + col, act_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xrot + lane * 4u) = vx;
        }
        __syncthreads();
        float dsc = __half2float(*reinterpret_cast<const __half*>(&d_row_sc[bc]));
        tfq5m_block_dispatch(em.down_rate_x2, d_row_w, bc, dsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi);
        __syncthreads();
    }

    acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);

    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        s_yrot[warp * 16u + g] = acc_lo;
        s_yrot[warp * 16u + g + 8u] = acc_hi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vy = *reinterpret_cast<const float4*>(s_yrot + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        uint32_t col = br * 128u + lane * 4u;
        vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
        tfq5_store4_y(ey, (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + col, vy, out_f32);
    }
}

// Remaps global routed expert ids into [0, count) for EP-in-TP ranks, setting non-owned ids to -1.
extern "C" __global__ __launch_bounds__(256) void tf_tfq5_moe_own_picks(
    const int32_t* __restrict__ picks_in, int32_t* __restrict__ picks_out,
    uint32_t total, uint32_t first, uint32_t count
) {
    uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= total) return;
    int32_t id = picks_in[i];
    picks_out[i] = (id >= static_cast<int32_t>(first) && id < static_cast<int32_t>(first + count))
        ? (id - static_cast<int32_t>(first)) : -1;
}

static __device__ __forceinline__ float tfq5m_relu2_bf16_f32(float v) {
    float r = (v > 0.0f) ? v : 0.0f;
    return __bfloat162float(__float2bfloat16_rn(r * r));
}

static __device__ __forceinline__ float tfq5m_load_norm_w(const void* w, uint64_t idx, bool is_bf16) {
    if (!w) return 1.0f;
    if (is_bf16) {
        uint16_t b = __ldg(reinterpret_cast<const uint16_t*>(w) + idx);
        return __uint_as_float(static_cast<uint32_t>(b) << 16);
    }
    return __ldg(reinterpret_cast<const float*>(w) + idx);
}

static __device__ __forceinline__ float tfq5m_block_sum_256(float v, float* s_red, uint32_t warp, uint32_t lane) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    if (lane == 0u) s_red[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float wv = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset >= 1; offset >>= 1) {
            wv += __shfl_xor_sync(0xFFFFFFFFu, wv, offset);
        }
        if (lane == 0u) s_red[0] = wv;
    }
    __syncthreads();
    float total = s_red[0];
    __syncthreads();
    return total;
}

// Ergo 2-projection TFQ5 MoE up_proj (no gate) -> inv-FWHT -> up_sv -> bf16(relu(f32(u))^2) -> act_out.
// grid = (inter >> 7, rows * top_k, 1), block = 256.
// flags: bit 0 = in_f32, bit 2 = act_f32 (BF16 rounded either way).
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_up_relu2_bf16_k(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    const int32_t* __restrict__ picks, void* __restrict__ act_out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
) {
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xu[128];
    __shared__ alignas(16) float s_yu[128];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5, lane = tid & 31u;
    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    Tfq5ExpertMeta em = metas[eid];
    uint32_t nbc = dims >> 7;
    uint32_t in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;

    const uint32_t* u_row_w = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    const uint16_t* u_row_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;

    float ulo = 0.0f, uhi = 0.0f;
    for (uint32_t bc = 0u; bc < nbc; ++bc) {
        if (warp == 0u) {
            uint32_t col = bc * 128u + lane * 4u;
            float4 vx = tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
            vx = tfq5m_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
            tfq5_fwht128_simd4(vx, lane);
            *reinterpret_cast<float4*>(s_xu + lane * 4u) = vx;
        }
        __syncthreads();
        float usc = __half2float(*reinterpret_cast<const __half*>(&u_row_sc[bc]));
        tfq5m_block_dispatch(em.up_rate_x2, u_row_w, bc, usc, s_lut, s_xu, warp, lane, ulo, uhi);
        __syncthreads();
    }

    ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 1); ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 2);
    uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 1); uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 2);

    uint32_t g = lane >> 2, t = lane & 3u;
    if (t == 0u) {
        s_yu[warp * 16u + g] = ulo;
        s_yu[warp * 16u + g + 8u] = uhi;
    }
    __syncthreads();
    if (warp == 0u) {
        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
        tfq5_fwht128_simd4(vu, lane);
        uint32_t col = br * 128u + lane * 4u;
        vu = tfq5m_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
        float4 va = make_float4(
            tfq5m_relu2_bf16_f32(vu.x),
            tfq5m_relu2_bf16_f32(vu.y),
            tfq5m_relu2_bf16_f32(vu.z),
            tfq5m_relu2_bf16_f32(vu.w)
        );
        tfq5_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter + col, va, act_f32);
    }
}

// Ergo 2-projection TFQ5 MoE down_proj + per-expert output RMSNorm (eps=1e-12, BF16 rounded) +
// FP32-accumulated weighted top-k sum across owned slots. Zero global scratch, deterministic order.
// grid = (rows, 1, 1), block = 256. Supports dims multiple of 128 up to 8192.
// flags: bit 1 = out_f32, bit 2 = act_f32, bit 3 = norm_w_bf16.
extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_down_rmsnorm_sum_bf16_k(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    const uint16_t* __restrict__ lut_f16, const void* __restrict__ act_in,
    const void* __restrict__ expert_norm_w, const int32_t* __restrict__ picks,
    const float* __restrict__ weights, void* __restrict__ out,
    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    uint32_t pick_stride, uint32_t weight_stride, uint32_t out_stride,
    float eps, uint32_t flags
) {
    if (dims == 0u || (dims & 127u) != 0u || dims > 8192u || inter == 0u || (inter & 127u) != 0u) return;
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5, lane = tid & 31u;
    const uint32_t g = lane >> 2, t = lane & 3u;
    const uint32_t half = tid >> 7;
    const uint32_t local_col = tid & 127u;

    const uint32_t nbr = dims >> 7;
    const uint32_t nbc = inter >> 7;
    const uint32_t n_owned = (half == 0u) ? ((nbr + 1u) >> 1) : (nbr >> 1);
    const bool out_f32 = ((flags >> 1) & 1u) != 0u;
    const uint32_t act_f32 = (flags >> 2) & 1u;
    const bool norm_bf16 = ((flags >> 3) & 1u) != 0u;

    __shared__ alignas(16) uint16_t s_lut[2048];
    __shared__ alignas(16) float s_xrot[128];
    __shared__ alignas(16) float s_yrot[128];
    __shared__ float s_red[8];

    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    __syncthreads();

    float reg_acc[32];
    for (uint32_t k = 0u; k < n_owned; ++k) reg_acc[k] = 0.0f;

    for (uint32_t s = 0u; s < top_k; ++s) {
        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;

        const Tfq5ExpertMeta em = metas[eid];
        const float w_s = weights[static_cast<uint64_t>(row) * weight_stride + s];
        const uint64_t slot_flat = static_cast<uint64_t>(row) * top_k + s;
        const bool d_has_su = (em.flags & 16u) != 0u;
        const bool d_has_sv = (em.flags & 32u) != 0u;

        float reg_y[32];
        float sum_sq = 0.0f;

        for (uint32_t br = 0u; br < nbr; ++br) {
            const uint32_t* d_row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
            const uint16_t* d_row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
            float acc_lo = 0.0f, acc_hi = 0.0f;

            for (uint32_t bc = 0u; bc < nbc; ++bc) {
                if (warp == 0u) {
                    uint32_t col = bc * 128u + lane * 4u;
                    float4 vx = tfq5_load4_x(act_in, slot_flat * inter + col, act_f32);
                    vx = tfq5m_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
                    tfq5_fwht128_simd4(vx, lane);
                    *reinterpret_cast<float4*>(s_xrot + lane * 4u) = vx;
                }
                __syncthreads();
                float dsc = __half2float(*reinterpret_cast<const __half*>(&d_row_sc[bc]));
                tfq5m_block_dispatch(em.down_rate_x2, d_row_w, bc, dsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi);
                __syncthreads();
            }

            acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
            acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
            if (t == 0u) {
                s_yrot[warp * 16u + g] = acc_lo;
                s_yrot[warp * 16u + g + 8u] = acc_hi;
            }
            __syncthreads();

            if (warp == 0u) {
                float4 vy = *reinterpret_cast<const float4*>(s_yrot + lane * 4u);
                tfq5_fwht128_simd4(vy, lane);
                uint32_t col = br * 128u + lane * 4u;
                vy = tfq5m_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
                *reinterpret_cast<float4*>(s_yrot + lane * 4u) = vy;
            }
            __syncthreads();

            if ((br & 1u) == half) {
                float val = s_yrot[local_col];
                reg_y[br >> 1] = val;
                sum_sq += val * val;
            }
            __syncthreads();
        }

        float tot_sq = tfq5m_block_sum_256(sum_sq, s_red, warp, lane);
        float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(dims)) + eps));

        for (uint32_t k = 0u; k < n_owned; ++k) {
            uint32_t col = ((k << 1) | half) * 128u + local_col;
            float nw = tfq5m_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + col, norm_bf16);
            float y_norm = __bfloat162float(__float2bfloat16_rn(reg_y[k] * inv_rms * nw));
            reg_acc[k] = fmaf(w_s, y_norm, reg_acc[k]);
        }
    }

    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    for (uint32_t k = 0u; k < n_owned; ++k) {
        uint32_t col = ((k << 1) | half) * 128u + local_col;
        if (out_f32) {
            reinterpret_cast<float*>(out)[out_base + col] = reg_acc[k];
        } else {
            __nv_bfloat16 b = __float2bfloat16_rn(reg_acc[k]);
            reinterpret_cast<uint16_t*>(out)[out_base + col] = *reinterpret_cast<const uint16_t*>(&b);
        }
    }
}
