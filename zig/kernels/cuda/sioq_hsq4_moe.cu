// SiOQ v0.9.8 routed HSQ4_GAUSS_G16 MoE gate/up+SwiGLU and down kernels (sm_70+).
#include "sioq_hsq4_common.cuh"

namespace tf_sioq_hsq4 {

static __device__ __forceinline__ uint32_t hsq4_g16_pack4_prmt(uint2 t, uint32_t u16) {
    const uint32_t neg = (~u16) & 0x8888u;
    const uint32_t sel = (u16 ^ (neg - (neg >> 3u))) & 0x7777u;
    const uint32_t mags = __byte_perm(t.x, t.y, sel);
    const uint32_t n0 = (neg & 0x0088u) | ((neg & 0x8800u) << 8u);
    const uint32_t b01 = ((n0 >> 3u) & 0x00010001u) | ((n0 << 1u) & 0x01000100u);
    const uint32_t m_sign = b01 << 7u;
    const uint32_t m_7f = m_sign - b01;
    return ((mags ^ m_7f) + b01) ^ m_sign;
}

static __device__ __forceinline__ void load_sm_half(uint2* sm_half, uint32_t tid) {
    if (tid < 16u) {
        const int8_t* p = d_hsq4_g16_tab + (tid << 4u) + 8u;
        const uint32_t tx = static_cast<uint32_t>(static_cast<uint8_t>(p[0]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24u);
        const uint32_t ty = static_cast<uint32_t>(static_cast<uint8_t>(p[4]))
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[5])) <<  8u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[6])) << 16u)
                          | (static_cast<uint32_t>(static_cast<uint8_t>(p[7])) << 24u);
        sm_half[tid] = make_uint2(tx, ty);
    }
}

static __device__ __forceinline__ float hsq4_moe_warp_dot_blk128(
    const uint2* __restrict__ sm_half,
    const int8_t* __restrict__ act_row,
    const float* __restrict__ act_sc_row,
    const uint8_t* __restrict__ codes_row,
    const uint8_t* __restrict__ sub_row,
    float super_w,
    uint32_t K,
    uint32_t lane) {
    const uint32_t nb = K >> 7u;
    const uint32_t sub_id = lane >> 2u;    // 0..7
    const uint32_t sub_lane = lane & 3u;   // 0..3
    const uint32_t n_iters = nb >> 3u;     // 1024-elem iters
    const uint32_t base_c_off = lane << 4u;
    const uint32_t base_k = lane << 5u;

    float facc = 0.0f;
    if (n_iters > 0u) {
        uint4 c_cur = __ldcs(reinterpret_cast<const uint4*>(codes_row + base_c_off));
        uint8_t sb_cur = __ldcs(sub_row + lane);
        float as_cur = (sub_lane == 0u) ? __ldg(act_sc_row + sub_id) : 0.0f;
#pragma unroll 1
        for (uint32_t it = 0u; it < n_iters; ++it) {
            uint4 c_nxt;
            uint8_t sb_nxt = 0u;
            float as_nxt = 0.0f;
            if (it + 1u < n_iters) {
                const uint32_t nit = it + 1u;
                c_nxt = __ldcs(reinterpret_cast<const uint4*>(codes_row + nit * 512u + base_c_off));
                sb_nxt = __ldcs(sub_row + nit * 32u + lane);
                if (sub_lane == 0u) as_nxt = __ldg(act_sc_row + nit * 8u + sub_id);
            }
            const uint32_t k_idx = it * 1024u + base_k;
            const uint2 t0 = sm_half[sb_cur & 0x0Fu];
            const uint2 t1 = sm_half[sb_cur >> 4u];
            const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_row + k_idx));
            const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(act_row + k_idx + 16u));
            int32_t d = 0;
            d = __dp4a(static_cast<int>(a0.x), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.x & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a0.y), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.x >> 16u)),    d);
            d = __dp4a(static_cast<int>(a0.z), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.y & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a0.w), static_cast<int>(hsq4_g16_pack4_prmt(t0, c_cur.y >> 16u)),    d);
            d = __dp4a(static_cast<int>(a1.x), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.z & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a1.y), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.z >> 16u)),    d);
            d = __dp4a(static_cast<int>(a1.z), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.w & 0xFFFFu)), d);
            d = __dp4a(static_cast<int>(a1.w), static_cast<int>(hsq4_g16_pack4_prmt(t1, c_cur.w >> 16u)),    d);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
            d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
            const float term = (sub_lane == 0u) ? __fmul_rn(static_cast<float>(d), as_cur) : 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 2));
                if (lane == 0u) facc = __fadd_rn(facc, tb);
            }
            c_cur = c_nxt;
            sb_cur = sb_nxt;
            as_cur = as_nxt;
        }
    }

    uint32_t kb_tail = n_iters << 3u;
    if (kb_tail + 4u <= nb) {
        const uint2 w2 = __ldcs(reinterpret_cast<const uint2*>(codes_row + kb_tail * 64u + (lane << 3u)));
        const uint8_t sb = __ldcs(sub_row + kb_tail * 4u + (lane >> 1u));
        const uint32_t mg4 = (lane & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
        const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(act_row + kb_tail * 128u + (lane << 4u)));
        const uint2 t = sm_half[mg4];
        int32_t d = 0;
        d = __dp4a(static_cast<int>(a0.x), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.x & 0xFFFFu)), d);
        d = __dp4a(static_cast<int>(a0.y), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.x >> 16u)),    d);
        d = __dp4a(static_cast<int>(a0.z), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.y & 0xFFFFu)), d);
        d = __dp4a(static_cast<int>(a0.w), static_cast<int>(hsq4_g16_pack4_prmt(t, w2.y >> 16u)),    d);
        const uint32_t g8 = lane >> 3u;
        const uint32_t l8 = lane & 7u;
        d += __shfl_down_sync(0xFFFFFFFFu, d, 4);
        d += __shfl_down_sync(0xFFFFFFFFu, d, 2);
        d += __shfl_down_sync(0xFFFFFFFFu, d, 1);
        const float term = (l8 == 0u) ? __fmul_rn(static_cast<float>(d), __ldg(act_sc_row + kb_tail + g8)) : 0.0f;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float tb = __shfl_sync(0xFFFFFFFFu, term, static_cast<uint32_t>(b << 3));
            if (lane == 0u) facc = __fadd_rn(facc, tb);
        }
        kb_tail += 4u;
    }

    for (uint32_t kb = kb_tail; kb < nb; ++kb) {
        const uint32_t k_idx = (kb << 7u) + (lane << 2u);
        const uint32_t u16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(codes_row + (k_idx >> 1u)));
        const uint8_t sb = sub_row[k_idx >> 5u];
        const uint32_t mg4 = ((k_idx >> 4u) & 1u) ? static_cast<uint32_t>(sb >> 4u) : static_cast<uint32_t>(sb & 0x0Fu);
        const uint32_t a4 = *reinterpret_cast<const uint32_t*>(act_row + k_idx);
        int32_t d = __dp4a(static_cast<int>(a4), static_cast<int>(hsq4_g16_pack4_prmt(sm_half[mg4], u16)), 0);
#pragma unroll
        for (int m = 16; m > 0; m >>= 1) d += __shfl_down_sync(0xFFFFFFFFu, d, m);
        if (lane == 0u) facc = __fadd_rn(facc, __fmul_rn(static_cast<float>(d), __ldg(act_sc_row + kb)));
    }
    return __fmul_rn(facc, super_w);
}

} // namespace tf_sioq_hsq4

extern "C" {

__global__ void __launch_bounds__(128) tf_sioq_hsq4_moe_gate_up_swiglu(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    const int32_t* __restrict__ picks,
    uint16_t* __restrict__ out_bf16,
    uint32_t M, uint32_t top_k, uint32_t I, uint32_t K, uint32_t num_experts) {
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::load_sm_half(sm_half, threadIdx.x);
    __syncthreads();

    const uint32_t pair = blockIdx.y;
    const uint32_t row_m = pair / top_k;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (row_m >= M || n >= I) return;

    const int32_t eid = picks[pair];
    if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
        if (lane == 0u) out_bf16[static_cast<size_t>(pair) * I + n] = 0u;
        return;
    }
    const uint32_t e = static_cast<uint32_t>(eid);
    const uint32_t rpe = 2u * I;
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint32_t nb = K >> 7u;

    const uint8_t* e_codes = hsq_codes + static_cast<size_t>(e) * rpe * code_stride;
    const uint16_t* e_super = super_f16 + static_cast<size_t>(e) * rpe;
    const uint8_t* e_sub = sub_u4 + static_cast<size_t>(e) * rpe * sub_stride;
    const int8_t* a_row = act_i8 + static_cast<size_t>(row_m) * K;
    const float* as_row = act_scales + static_cast<size_t>(row_m) * nb;

    const float sup_g = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + n)) : 0.0f;
    const float sup_u = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + I + n)) : 0.0f;

    const float gv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(n) * code_stride, e_sub + static_cast<size_t>(n) * sub_stride, sup_g, K, lane);
    const float uv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(I + n) * code_stride, e_sub + static_cast<size_t>(I + n) * sub_stride, sup_u, K, lane);
    if (lane == 0u) {
        const float gb = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(gv));
        const float ub = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(uv));
        const float sg = tf_sioq_hsq4::bf16_to_f32(tf_sioq_hsq4::f32_to_bf16_bits(gb / (1.0f + expf(-gb))));
        out_bf16[static_cast<size_t>(pair) * I + n] = tf_sioq_hsq4::f32_to_bf16_bits(sg * ub);
    }
}

// Routed MoE down_proj for stacked 3D HSQ4_GAUSS_G16 BLK128 banks.
__global__ void __launch_bounds__(128) tf_sioq_hsq4_moe_down(
    const int8_t* __restrict__ act_i8,
    const float* __restrict__ act_scales,
    const uint8_t* __restrict__ hsq_codes,
    const uint16_t* __restrict__ super_f16,
    const uint8_t* __restrict__ sub_u4,
    const int32_t* __restrict__ picks,
    uint16_t* __restrict__ out_bf16,
    uint32_t pairs, uint32_t H, uint32_t K, uint32_t num_experts) {
    __shared__ uint2 sm_half[16];
    tf_sioq_hsq4::load_sm_half(sm_half, threadIdx.x);
    __syncthreads();

    const uint32_t pair = blockIdx.y;
    const uint32_t warp_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp_id;
    if (pair >= pairs || n >= H) return;

    const int32_t eid = picks[pair];
    if (eid < 0 || static_cast<uint32_t>(eid) >= num_experts) {
        if (lane == 0u) out_bf16[static_cast<size_t>(pair) * H + n] = 0u;
        return;
    }
    const uint32_t e = static_cast<uint32_t>(eid);
    const size_t code_stride = static_cast<size_t>(K >> 1u);
    const size_t sub_stride = static_cast<size_t>(K >> 5u);
    const uint32_t nb = K >> 7u;

    const uint8_t* e_codes = hsq_codes + static_cast<size_t>(e) * H * code_stride;
    const uint16_t* e_super = super_f16 + static_cast<size_t>(e) * H;
    const uint8_t* e_sub = sub_u4 + static_cast<size_t>(e) * H * sub_stride;
    const int8_t* a_row = act_i8 + static_cast<size_t>(pair) * K;
    const float* as_row = act_scales + static_cast<size_t>(pair) * nb;

    const float sup_w = (lane == 0u) ? tf_sioq_hsq4::f16_to_f32(__ldg(e_super + n)) : 0.0f;
    const float dv = tf_sioq_hsq4::hsq4_moe_warp_dot_blk128(sm_half, a_row, as_row, e_codes + static_cast<size_t>(n) * code_stride, e_sub + static_cast<size_t>(n) * sub_stride, sup_w, K, lane);
    if (lane == 0u) {
        out_bf16[static_cast<size_t>(pair) * H + n] = tf_sioq_hsq4::f32_to_bf16_bits(dv);
    }
}

} // extern "C"
