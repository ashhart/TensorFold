//! Embedded Ergo CUDA source fragment, joined by the symbol registry.
pub const text =
    \\// 7 & 8. Self-Contained TFQ5 Weyl 16-bit Trellis + 2-Projection Ergo MoE Kernels
    \\//        (bit-identical to zig/kernels/cuda/tfq5_common.cuh + tfq5_moe.cuh)
    \\// ============================================================================
    \\#include <cuda_fp16.h>
    \\
    \\struct Tfq5ExpertMeta {
    \\    uint64_t gate_word_off, up_word_off, down_word_off;
    \\    uint32_t gate_sc_off, up_sc_off, down_sc_off;
    \\    uint32_t gate_su_off, gate_sv_off, up_su_off, up_sv_off, down_su_off, down_sv_off;
    \\    uint32_t gate_rate_x2, up_rate_x2, down_rate_x2, flags;
    \\    uint32_t pad0;
    \\};
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_fwht128_simd4(float4& v, uint32_t lane) {
    \\    #pragma unroll
    \\    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
    \\        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
    \\        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
    \\        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
    \\        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
    \\        bool lo = (lane & d) == 0u;
    \\        v.x = lo ? (v.x + ox) : (ox - v.x);
    \\        v.y = lo ? (v.y + oy) : (oy - v.y);
    \\        v.z = lo ? (v.z + oz) : (oz - v.z);
    \\        v.w = lo ? (v.w + ow) : (ow - v.w);
    \\    }
    \\    float a0 = v.x + v.y, b0 = v.x - v.y;
    \\    float a1 = v.z + v.w, b1 = v.z - v.w;
    \\    constexpr float inv = 0.08838834764831845f;
    \\    v = make_float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_load4_x(const void* x, uint64_t off, uint32_t in_f32) {
    \\    if (in_f32) {
    \\        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + off);
    \\    }
    \\    uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + off);
    \\    __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    \\    __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    \\    float2 fa = __bfloat1622float2(a);
    \\    float2 fb = __bfloat1622float2(b);
    \\    return make_float4(fa.x, fa.y, fb.x, fb.y);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_mul_half4(float4 v, const uint16_t* vec, uint32_t off) {
    \\    if (!vec) return v;
    \\    uint2 raw = *reinterpret_cast<const uint2*>(vec + off);
    \\    float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    \\    float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    \\    return make_float4(v.x * fa.x, v.y * fa.y, v.z * fb.x, v.w * fb.y);
    \\}
    \\
    \\static __device__ __forceinline__ float4 ergo_tfq5_mul_su(
    \\    float4 v, const uint16_t* su_sv, uint32_t base_off, uint32_t col, bool enabled
    \\) {
    \\    if (!enabled || !su_sv) return v;
    \\    return ergo_tfq5_mul_half4(v, su_sv + base_off, col);
    \\}
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_store4_y(void* out, uint64_t off, float4 v, uint32_t out_f32) {
    \\    if (out_f32) {
    \\        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + off) = v;
    \\        return;
    \\    }
    \\    __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
    \\    __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
    \\    uint2 raw = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
    \\    *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + off) = raw;
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ uint32_t ergo_tfq5_vw(const uint32_t* __restrict__ tw, uint32_t idx) {
    \\    constexpr uint32_t nwords = 4u * RATE_X2;
    \\    if (idx == 0u) return 0x5A5Au;
    \\    return (idx <= nwords) ? __ldg(tw + (idx - 1u)) : 0u;
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ uint64_t ergo_tfq5_lane_bits(const uint32_t* __restrict__ tw, uint32_t lane) {
    \\    constexpr uint32_t k_even = RATE_X2 >> 1;
    \\    uint32_t b0 = 16u + 4u * lane * RATE_X2 + k_even;
    \\    uint32_t widx = b0 >> 5;
    \\    uint32_t off = b0 & 31u;
    \\    uint64_t t0 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx));
    \\    uint64_t t1 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx + 1u));
    \\    uint64_t hi = (t0 << 32) | t1;
    \\    if (!off) return hi;
    \\    uint64_t t2 = static_cast<uint64_t>(ergo_tfq5_vw<RATE_X2>(tw, widx + 2u));
    \\    return (hi << off) | (t2 >> (32u - off));
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ void ergo_tfq5_decode_f16(
    \\    const uint32_t* __restrict__ tw, uint32_t lane, const uint16_t* __restrict__ s_lut, uint16_t (&w)[8]
    \\) {
    \\    constexpr uint32_t k_odd = (RATE_X2 + 1u) >> 1;
    \\    uint64_t bits = ergo_tfq5_lane_bits<RATE_X2>(tw, lane);
    \\    #pragma unroll
    \\    for (uint32_t pair = 0u; pair < 4u; ++pair) {
    \\        uint32_t s_e = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2)) & 0xFFFFu);
    \\        uint32_t s_o = static_cast<uint32_t>((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFu);
    \\        w[2u * pair] = s_lut[(s_e * 0x61C88647u) >> 21];
    \\        w[2u * pair + 1u] = s_lut[(s_o * 0x61C88647u) >> 21];
    \\    }
    \\}
    \\
    \\template <uint32_t RATE_X2>
    \\static __device__ __forceinline__ void ergo_tfq5_block_accum(
    \\    const uint32_t* __restrict__ blk_w, float fsc, const uint16_t* __restrict__ s_lut,
    \\    const float* __restrict__ s_xrot, uint32_t warp, uint32_t lane,
    \\    float& acc_lo, float& acc_hi
    \\) {
    \\    constexpr uint32_t tw = 4u * RATE_X2;
    \\    uint32_t t = lane & 3u;
    \\    float blo = 0.0f, bhi = 0.0f;
    \\    #pragma unroll
    \\    for (uint32_t tc8 = 0u; tc8 < 8u; ++tc8) {
    \\        uint16_t w[8];
    \\        ergo_tfq5_decode_f16<RATE_X2>(blk_w + (8u * tc8 + warp) * tw, lane, s_lut, w);
    \\        float2 x01 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t);
    \\        float2 x89 = *reinterpret_cast<const float2*>(s_xrot + tc8 * 16u + 2u * t + 8u);
    \\        float2 w01 = __half22float2(*reinterpret_cast<const __half2*>(&w[0]));
    \\        float2 w23 = __half22float2(*reinterpret_cast<const __half2*>(&w[2]));
    \\        float2 w45 = __half22float2(*reinterpret_cast<const __half2*>(&w[4]));
    \\        float2 w67 = __half22float2(*reinterpret_cast<const __half2*>(&w[6]));
    \\        blo = fmaf(w01.x, x01.x, fmaf(w01.y, x01.y, fmaf(w23.x, x89.x, fmaf(w23.y, x89.y, blo))));
    \\        bhi = fmaf(w45.x, x01.x, fmaf(w45.y, x01.y, fmaf(w67.x, x89.x, fmaf(w67.y, x89.y, bhi))));
    \\    }
    \\    acc_lo = fmaf(blo, fsc, acc_lo);
    \\    acc_hi = fmaf(bhi, fsc, acc_hi);
    \\}
    \\
    \\static __device__ __forceinline__ void ergo_tfq5_block_dispatch(
    \\    uint32_t rate_x2, const uint32_t* __restrict__ row_w, uint32_t bc, float fsc,
    \\    const uint16_t* __restrict__ s_lut, const float* __restrict__ s_xrot,
    \\    uint32_t warp, uint32_t lane, float& acc_lo, float& acc_hi
    \\) {
    \\    const uint32_t* blk_w = row_w + static_cast<uint64_t>(bc) * (256ull * rate_x2);
    \\    switch (rate_x2) {
    \\        case 3u:  ergo_tfq5_block_accum<3>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 4u:  ergo_tfq5_block_accum<4>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 5u:  ergo_tfq5_block_accum<5>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 6u:  ergo_tfq5_block_accum<6>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 7u:  ergo_tfq5_block_accum<7>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 8u:  ergo_tfq5_block_accum<8>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 9u:  ergo_tfq5_block_accum<9>(blk_w,  fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        case 10u: ergo_tfq5_block_accum<10>(blk_w, fsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi); break;
    \\        default: break;
    \\    }
    \\}
    \\
    \\static __device__ __forceinline__ float ergo_tfq5_relu2_bf16_f32(float v) {
    \\    float r = (v > 0.0f) ? v : 0.0f;
    \\    return __bfloat162float(__float2bfloat16_rn(r * r));
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_up_relu2_bf16_k(
    \\    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    \\    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    \\    const uint16_t* __restrict__ lut_f16, const void* __restrict__ x,
    \\    const int32_t* __restrict__ picks, void* __restrict__ act_out,
    \\    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    \\    uint32_t pick_stride, uint32_t x_stride, uint32_t flags
    \\) {
    \\    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    \\    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    \\    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;
    \\
    \\    __shared__ alignas(16) uint16_t s_lut[2048];
    \\    __shared__ alignas(16) float s_xu[128];
    \\    __shared__ alignas(16) float s_yu[128];
    \\
    \\    uint32_t tid = threadIdx.x;
    \\    uint32_t warp = tid >> 5, lane = tid & 31u;
    \\    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    \\    __syncthreads();
    \\
    \\    Tfq5ExpertMeta em = metas[eid];
    \\    uint32_t nbc = dims >> 7;
    \\    uint32_t in_f32 = flags & 1u, act_f32 = (flags >> 2) & 1u;
    \\    bool u_has_su = (em.flags & 4u) != 0u, u_has_sv = (em.flags & 8u) != 0u;
    \\
    \\    const uint32_t* u_row_w = words + em.up_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.up_rate_x2);
    \\    const uint16_t* u_row_sc = scales + em.up_sc_off + static_cast<uint64_t>(br) * nbc;
    \\
    \\    float ulo = 0.0f, uhi = 0.0f;
    \\    for (uint32_t bc = 0u; bc < nbc; ++bc) {
    \\        if (warp == 0u) {
    \\            uint32_t col = bc * 128u + lane * 4u;
    \\            float4 vx = ergo_tfq5_load4_x(x, static_cast<uint64_t>(row) * x_stride + col, in_f32);
    \\            vx = ergo_tfq5_mul_su(vx, su_sv, em.up_su_off, col, u_has_su);
    \\            ergo_tfq5_fwht128_simd4(vx, lane);
    \\            *reinterpret_cast<float4*>(s_xu + lane * 4u) = vx;
    \\        }
    \\        __syncthreads();
    \\        float usc = __half2float(*reinterpret_cast<const __half*>(&u_row_sc[bc]));
    \\        ergo_tfq5_block_dispatch(em.up_rate_x2, u_row_w, bc, usc, s_lut, s_xu, warp, lane, ulo, uhi);
    \\        __syncthreads();
    \\    }
    \\
    \\    ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 1); ulo += __shfl_xor_sync(0xFFFFFFFFu, ulo, 2);
    \\    uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 1); uhi += __shfl_xor_sync(0xFFFFFFFFu, uhi, 2);
    \\
    \\    uint32_t g = lane >> 2, t = lane & 3u;
    \\    if (t == 0u) {
    \\        s_yu[warp * 16u + g] = ulo;
    \\        s_yu[warp * 16u + g + 8u] = uhi;
    \\    }
    \\    __syncthreads();
    \\    if (warp == 0u) {
    \\        float4 vu = *reinterpret_cast<const float4*>(s_yu + lane * 4u);
    \\        ergo_tfq5_fwht128_simd4(vu, lane);
    \\        uint32_t col = br * 128u + lane * 4u;
    \\        vu = ergo_tfq5_mul_su(vu, su_sv, em.up_sv_off, col, u_has_sv);
    \\        float4 va = make_float4(
    \\            ergo_tfq5_relu2_bf16_f32(vu.x),
    \\            ergo_tfq5_relu2_bf16_f32(vu.y),
    \\            ergo_tfq5_relu2_bf16_f32(vu.z),
    \\            ergo_tfq5_relu2_bf16_f32(vu.w)
    \\        );
    \\        ergo_tfq5_store4_y(act_out, static_cast<uint64_t>(slot_flat) * inter + col, va, act_f32);
    \\    }
    \\}
    \\
    \\extern "C" __global__ __launch_bounds__(256) void tfq5_moe_ergo_down_rmsnorm_sum_bf16_k(
    \\    const uint32_t* __restrict__ words, const uint16_t* __restrict__ scales,
    \\    const uint16_t* __restrict__ su_sv, const Tfq5ExpertMeta* __restrict__ metas,
    \\    const uint16_t* __restrict__ lut_f16, const void* __restrict__ act_in,
    \\    const void* __restrict__ expert_norm_w, const int32_t* __restrict__ picks,
    \\    const float* __restrict__ weights, void* __restrict__ out,
    \\    uint32_t dims, uint32_t inter, uint32_t experts, uint32_t top_k,
    \\    uint32_t pick_stride, uint32_t weight_stride, uint32_t out_stride,
    \\    float eps, uint32_t flags
    \\) {
    \\    if (dims == 0u || (dims & 127u) != 0u || dims > 8192u || inter == 0u || (inter & 127u) != 0u) return;
    \\    const uint32_t row = blockIdx.x;
    \\    const uint32_t tid = threadIdx.x;
    \\    const uint32_t warp = tid >> 5, lane = tid & 31u;
    \\    const uint32_t g = lane >> 2, t = lane & 3u;
    \\    const uint32_t half = tid >> 7;
    \\    const uint32_t local_col = tid & 127u;
    \\
    \\    const uint32_t nbr = dims >> 7;
    \\    const uint32_t nbc = inter >> 7;
    \\    const uint32_t n_owned = (half == 0u) ? ((nbr + 1u) >> 1) : (nbr >> 1);
    \\    const bool out_f32 = ((flags >> 1) & 1u) != 0u;
    \\    const uint32_t act_f32 = (flags >> 2) & 1u;
    \\    const bool norm_bf16 = ((flags >> 3) & 1u) != 0u;
    \\
    \\    __shared__ alignas(16) uint16_t s_lut[2048];
    \\    __shared__ alignas(16) float s_xrot[128];
    \\    __shared__ alignas(16) float s_yrot[128];
    \\    __shared__ float s_red[8];
    \\
    \\    reinterpret_cast<uint4*>(s_lut)[tid] = __ldg(&reinterpret_cast<const uint4*>(lut_f16)[tid]);
    \\    __syncthreads();
    \\
    \\    float reg_acc[32];
    \\    for (uint32_t k = 0u; k < n_owned; ++k) reg_acc[k] = 0.0f;
    \\
    \\    for (uint32_t s = 0u; s < top_k; ++s) {
    \\        int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    \\        if (eid < 0 || static_cast<uint32_t>(eid) >= experts) continue;
    \\
    \\        const Tfq5ExpertMeta em = metas[eid];
    \\        const float w_s = weights[static_cast<uint64_t>(row) * weight_stride + s];
    \\        const uint64_t slot_flat = static_cast<uint64_t>(row) * top_k + s;
    \\        const bool d_has_su = (em.flags & 16u) != 0u;
    \\        const bool d_has_sv = (em.flags & 32u) != 0u;
    \\
    \\        float reg_y[32];
    \\        float sum_sq = 0.0f;
    \\
    \\        for (uint32_t br = 0u; br < nbr; ++br) {
    \\            const uint32_t* d_row_w = words + em.down_word_off + static_cast<uint64_t>(br) * nbc * (256ull * em.down_rate_x2);
    \\            const uint16_t* d_row_sc = scales + em.down_sc_off + static_cast<uint64_t>(br) * nbc;
    \\            float acc_lo = 0.0f, acc_hi = 0.0f;
    \\
    \\            for (uint32_t bc = 0u; bc < nbc; ++bc) {
    \\                if (warp == 0u) {
    \\                    uint32_t col = bc * 128u + lane * 4u;
    \\                    float4 vx = ergo_tfq5_load4_x(act_in, slot_flat * inter + col, act_f32);
    \\                    vx = ergo_tfq5_mul_su(vx, su_sv, em.down_su_off, col, d_has_su);
    \\                    ergo_tfq5_fwht128_simd4(vx, lane);
    \\                    *reinterpret_cast<float4*>(s_xrot + lane * 4u) = vx;
    \\                }
    \\                __syncthreads();
    \\                float dsc = __half2float(*reinterpret_cast<const __half*>(&d_row_sc[bc]));
    \\                ergo_tfq5_block_dispatch(em.down_rate_x2, d_row_w, bc, dsc, s_lut, s_xrot, warp, lane, acc_lo, acc_hi);
    \\                __syncthreads();
    \\            }
    \\
    \\            acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1); acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2);
    \\            acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1); acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2);
    \\            if (t == 0u) {
    \\                s_yrot[warp * 16u + g] = acc_lo;
    \\                s_yrot[warp * 16u + g + 8u] = acc_hi;
    \\            }
    \\            __syncthreads();
    \\
    \\            if (warp == 0u) {
    \\                float4 vy = *reinterpret_cast<const float4*>(s_yrot + lane * 4u);
    \\                ergo_tfq5_fwht128_simd4(vy, lane);
    \\                uint32_t col = br * 128u + lane * 4u;
    \\                vy = ergo_tfq5_mul_su(vy, su_sv, em.down_sv_off, col, d_has_sv);
    \\                *reinterpret_cast<float4*>(s_yrot + lane * 4u) = vy;
    \\            }
    \\            __syncthreads();
    \\
    \\            if ((br & 1u) == half) {
    \\                float val = s_yrot[local_col];
    \\                reg_y[br >> 1] = val;
    \\                sum_sq += val * val;
    \\            }
    \\            __syncthreads();
    \\        }
    \\
    \\        float tot_sq = ergo_block_sum_256(sum_sq, s_red, warp, lane);
    \\        float inv_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fdiv_rn(tot_sq, static_cast<float>(dims)) + eps));
    \\
    \\        for (uint32_t k = 0u; k < n_owned; ++k) {
    \\            uint32_t col = ((k << 1) | half) * 128u + local_col;
    \\            float nw = ergo_load_norm_w(expert_norm_w, static_cast<uint64_t>(eid) * dims + col, norm_bf16);
    \\            float y_norm = ergo_round_bf16_f32(reg_y[k] * inv_rms * nw);
    \\            reg_acc[k] = fmaf(w_s, y_norm, reg_acc[k]);
    \\        }
    \\    }
    \\
    \\    const uint64_t out_base = static_cast<uint64_t>(row) * out_stride;
    \\    for (uint32_t k = 0u; k < n_owned; ++k) {
    \\        uint32_t col = ((k << 1) | half) * 128u + local_col;
    \\        if (out_f32) {
    \\            reinterpret_cast<float*>(out)[out_base + col] = reg_acc[k];
    \\        } else {
    \\            reinterpret_cast<uint16_t*>(out)[out_base + col] = ergo_f32_to_bf16_u16(reg_acc[k]);
    \\        }
    \\    }
    \\}
;
