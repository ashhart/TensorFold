// TensorFold TFQ3 opt-in prefill kernels (TF_GLM_TFQ3_GROUPED_MOE): grouped MoE, fused dense SwiGLU, PDL copies.
#include "tfq3_dense_pdl.cuh"
#include "tfq3_moe_grouped.cuh"

extern "C" {

__global__ void tf_tfq3_pdl_fwht_x(const __nv_bfloat16* x, __half* __restrict__ x_rot, uint32_t k, uint32_t ldx) {
    tfq3_pdl_trigger();
    tfq3_pdl_wait();
    uint32_t bc = blockIdx.x, r = blockIdx.y, c0 = bc * 128u, lane = threadIdx.x;
    const __nv_bfloat16* src = x + static_cast<uint64_t>(r) * ldx + c0;
    float4 v = make_float4(
        __bfloat162float(src[lane +  0u]) * tfq3_sgn(0x12345678u, c0 + lane +  0u),
        __bfloat162float(src[lane + 32u]) * tfq3_sgn(0x12345678u, c0 + lane + 32u),
        __bfloat162float(src[lane + 64u]) * tfq3_sgn(0x12345678u, c0 + lane + 64u),
        __bfloat162float(src[lane + 96u]) * tfq3_sgn(0x12345678u, c0 + lane + 96u));
    tfq3_fwht128_simd4(v, lane);
    __half* dst = x_rot + static_cast<uint64_t>(r) * k + c0;
    dst[lane +  0u] = __float2half(v.x); dst[lane + 32u] = __float2half(v.y);
    dst[lane + 64u] = __float2half(v.z); dst[lane + 96u] = __float2half(v.w);
}

__global__ void tf_tfq3_pdl_fwht_y(const float* yr, void* __restrict__ out, uint32_t rows, uint32_t n, uint32_t ldo, uint32_t sr_split, uint32_t row_off, uint32_t ksplit, uint32_t out_f32) {
    tfq3_pdl_trigger();
    tfq3_pdl_wait();
    uint32_t br = blockIdx.x, r = blockIdx.y, r0 = br * 128u, lane = threadIdx.x;
    uint64_t plane = static_cast<uint64_t>(rows) * n, off = static_cast<uint64_t>(r) * n + r0;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t kp = 0u; kp < ksplit; ++kp) {
        const float* p = yr + kp * plane + off;
        v.x += p[lane + 0u]; v.y += p[lane + 32u]; v.z += p[lane + 64u]; v.w += p[lane + 96u];
    }
    tfq3_fwht128_simd4(v, lane);
    uint32_t sr0 = tfq3_sr0(r0 + row_off, sr_split);
    uint64_t base = static_cast<uint64_t>(r) * ldo + r0;
    tfq3_store(out, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, sr0 + lane +  0u), out_f32);
    tfq3_store(out, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, sr0 + lane + 32u), out_f32);
    tfq3_store(out, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, sr0 + lane + 64u), out_f32);
    tfq3_store(out, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, sr0 + lane + 96u), out_f32);
}

// Fused MoE gate+up -> inv-FWHT-128 -> SwiGLU -> fwd-FWHT-128 -> act_rot[slot_flat, inter].
__global__ void tf_tfq3_pdl_moe_gu_swiglu(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* X_rot,
    const int32_t* picks,
    __half* __restrict__ act_rot,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k,
    uint32_t pick_stride,
    float lim,
    uint32_t act_mode
) {
    tfq3_pdl_wait();
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = dims >> 7;
    uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t strip = br * 8u + sg, r0 = br * 128u;
    int2 home = tfq3_frag_home(lane);
    const __half* xr = X_rot + static_cast<uint64_t>(row) * dims;
    const uint32_t* wg = W + em.gate_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const uint32_t* wu = W + em.up_word_off   + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sg_p = scales + em.gate_sc_off + static_cast<uint64_t>(br) * n_bc;
    const __half* su_p = scales + em.up_sc_off   + static_cast<uint64_t>(br) * n_bc;

    __shared__ float tg_g[128], tg_u[128];
    float g0, g1, u0, u1;
    tfq3_opt_mv1_dispatch(bits, wg, sg_p, n_bc, T, xr, lane, home, g0, g1);
    tfq3_opt_mv1_dispatch(bits, wu, su_p, n_bc, T, xr, lane, home, u0, u1);
    tfq3_pdl_trigger();
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        tg_g[idx] = g0; tg_g[idx + 8u] = g1;
        tg_u[idx] = u0; tg_u[idx + 8u] = u1;
    }
    __syncthreads();
    if (sg == 0u) {
        float4 gv = make_float4(tg_g[lane], tg_g[lane + 32u], tg_g[lane + 64u], tg_g[lane + 96u]);
        float4 uv = make_float4(tg_u[lane], tg_u[lane + 32u], tg_u[lane + 64u], tg_u[lane + 96u]);
        tfq3_fwht128_simd4(gv, lane);
        tfq3_fwht128_simd4(uv, lane);
        float4 z;
        z.x = tfq3_opt_glu(gv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), uv.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane +  0u);
        z.y = tfq3_opt_glu(gv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), uv.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 32u);
        z.z = tfq3_opt_glu(gv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), uv.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 64u);
        z.w = tfq3_opt_glu(gv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), uv.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), lim, act_mode) * tfq3_sgn(0x12345678u, r0 + lane + 96u);
        tfq3_fwht128_simd4(z, lane);
        __half* dst = act_rot + static_cast<uint64_t>(slot_flat) * inter + r0;
        dst[lane +  0u] = __float2half(z.x);
        dst[lane + 32u] = __float2half(z.y);
        dst[lane + 64u] = __float2half(z.z);
        dst[lane + 96u] = __float2half(z.w);
    }
}

// Fused MoE down -> inv-FWHT-128 -> ey[row, slot, dims] (bf16 or f32); grid=(dims/128, rows*top_k), block=256.
__global__ void tf_tfq3_pdl_moe_down(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ scales,
    const Tfq3ExpertMeta* __restrict__ metas,
    const Tfq3Tables* __restrict__ T,
    const __half* act_rot,
    const int32_t* picks,
    void* __restrict__ ey,
    uint32_t dims,
    uint32_t inter,
    uint32_t experts,
    uint32_t top_k,
    uint32_t pick_stride,
    uint32_t out_slot_stride,
    uint32_t out_f32
) {
    tfq3_pdl_wait();
    uint32_t br = blockIdx.x, slot_flat = blockIdx.y;
    uint32_t row = slot_flat / top_k, s = slot_flat - row * top_k;
    int32_t eid = picks[static_cast<uint64_t>(row) * pick_stride + s];
    if (eid < 0 || static_cast<uint32_t>(eid) >= experts) return;

    Tfq3ExpertMeta em = metas[eid];
    uint32_t bits = em.b_bits, wpb = bits * 2u, n_bc = inter >> 7;
    uint32_t sg = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    uint32_t strip = br * 8u + sg, r0 = br * 128u;
    int2 home = tfq3_frag_home(lane);
    const __half* ar = act_rot + static_cast<uint64_t>(slot_flat) * inter;
    const uint32_t* wd = W + em.down_word_off + static_cast<uint64_t>(strip) * n_bc * wpb * 32ull;
    const __half* sd_p = scales + em.down_sc_off + static_cast<uint64_t>(br) * n_bc;

    __shared__ float tg_y[128];
    float a0, a1;
    tfq3_opt_mv1_dispatch(bits, wd, sd_p, n_bc, T, ar, lane, home, a0, a1);
    tfq3_pdl_trigger();
    if ((lane & 9u) == 0u) {
        uint32_t idx = sg * 16u + home.y;
        tg_y[idx] = a0; tg_y[idx + 8u] = a1;
    }
    __syncthreads();
    if (sg == 0u) {
        float4 v = make_float4(tg_y[lane], tg_y[lane + 32u], tg_y[lane + 64u], tg_y[lane + 96u]);
        tfq3_fwht128_simd4(v, lane);
        uint64_t base = (static_cast<uint64_t>(row) * out_slot_stride + s) * dims + r0;
        tfq3_store(ey, base + lane +  0u, v.x * tfq3_sgn(0x9E3779B9u, r0 + lane +  0u), out_f32);
        tfq3_store(ey, base + lane + 32u, v.y * tfq3_sgn(0x9E3779B9u, r0 + lane + 32u), out_f32);
        tfq3_store(ey, base + lane + 64u, v.z * tfq3_sgn(0x9E3779B9u, r0 + lane + 64u), out_f32);
        tfq3_store(ey, base + lane + 96u, v.w * tfq3_sgn(0x9E3779B9u, r0 + lane + 96u), out_f32);
    }
}

#define TF_TFQ3_OPT_DENSE_INST(B) \
__global__ void tf_tfq3_pdl_wmma_sk8_##B##b(const uint32_t* W, const __half* S, const Tfq3Tables* T, const __half* X, float* YR, uint32_t rows, uint32_t n, uint32_t k) { tfq3_opt_wmma_sk8_impl<B>(W, S, T, X, YR, rows, n, k); } \
__global__ void tf_tfq3_pdl_wmma_fused_##B##b(const uint32_t* W, const __half* S, const Tfq3Tables* T, const __half* X, void* O, uint32_t rows, uint32_t k, uint32_t ldo, uint32_t sr, uint32_t ro, uint32_t f32) { tfq3_opt_wmma_fused_impl<B>(W, S, T, X, O, rows, k, ldo, sr, ro, f32); } \
__global__ void tf_tfq3_pdl_wmma_prefill64_##B##b(const uint32_t* W, const __half* S, const Tfq3Tables* T, const __half* X, void* O, uint32_t rows, uint32_t k, uint32_t ldo, uint32_t sr, uint32_t ro, uint32_t f32) { tfq3_opt_wmma_prefill64_impl<B>(W, S, T, X, O, rows, k, ldo, sr, ro, f32); } \
__global__ void tf_tfq3_wmma_prefill64_swiglu_##B##b(const uint32_t* Wg, const __half* Sg, const uint32_t* Wu, const __half* Su, const Tfq3Tables* T, const __half* X, void* O, uint32_t rows, uint32_t k, uint32_t ldo, uint32_t srg, uint32_t rog, uint32_t sru, uint32_t rou, float lim, uint32_t act, uint32_t f32) { tfq3_wmma_prefill64_swiglu_impl<B>(Wg, Sg, Wu, Su, T, X, O, rows, k, ldo, srg, rog, sru, rou, lim, act, f32); }

TF_TFQ3_OPT_DENSE_INST(3)
TF_TFQ3_OPT_DENSE_INST(4)
TF_TFQ3_OPT_DENSE_INST(5)

#define TF_TFQ3_MOE_GROUPED_INST(B) \
__global__ void tf_tfq3_moe_grouped_gateup_##B##b(const uint32_t* W, const __half* S, const Tfq3ExpertMeta* M, const Tfq3Tables* T, const __half* X, const int32_t* items, const int32_t* counts, const int32_t* members, __half* act_rot, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, float lim, uint32_t act_mode) { tfq3_moe_grouped_gateup_impl<B>(W, S, M, T, X, items, counts, members, act_rot, dims, inter, experts, pick_stride, lim, act_mode); } \
__global__ void tf_tfq3_moe_grouped_down_##B##b(const uint32_t* W, const __half* S, const Tfq3ExpertMeta* M, const Tfq3Tables* T, const __half* act_rot, const int32_t* items, const int32_t* counts, const int32_t* members, const float* wts, void* ey, uint32_t dims, uint32_t inter, uint32_t experts, uint32_t pick_stride, uint32_t out_slot_stride, uint32_t out_f32) { tfq3_moe_grouped_down_impl<B>(W, S, M, T, act_rot, items, counts, members, wts, ey, dims, inter, experts, pick_stride, out_slot_stride, out_f32); }

TF_TFQ3_MOE_GROUPED_INST(3)
TF_TFQ3_MOE_GROUPED_INST(4)
TF_TFQ3_MOE_GROUPED_INST(5)

} // extern "C"
