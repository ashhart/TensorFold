// SPDX-License-Identifier: Apache-2.0 | Mistral 5 Wave 22C gfx1201 WMMA GDP prefill (O_inter-fused, 0 wy_s_hist).
#include "common.hpp"
namespace {
typedef __bf16 w22_bf8 __attribute__((ext_vector_type(8)));
typedef float w22_f32x8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ w22_f32x8 w22_z() { return w22_f32x8{0, 0, 0, 0, 0, 0, 0, 0}; }
__device__ __forceinline__ w22_f32x8 w22_mma(uint4 a, uint4 b, w22_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
        __builtin_bit_cast(w22_bf8, a), __builtin_bit_cast(w22_bf8, b), c);
}
__device__ __forceinline__ w22_f32x8 w22_wmma_acc(
    const uint16_t* A, int astride, const uint16_t* B, int bstride,
    int arow0, int brow0, int K, int lane, w22_f32x8 acc) {
    const int koff = 8 * (lane >> 4), ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
#pragma unroll 1
    for (int k = 0; k < K; k += 16) {
        const uint4 a = *reinterpret_cast<const uint4*>(A + ma * astride + k + koff);
        const uint4 b = *reinterpret_cast<const uint4*>(B + nb * bstride + k + koff);
        acc = w22_mma(a, b, acc);
    }
    return acc;
}
__device__ __forceinline__ w22_f32x8 w22_wmma(
    const uint16_t* A, int astride, const uint16_t* B, int bstride, int arow0, int brow0, int K, int lane) {
    return w22_wmma_acc(A, astride, B, bstride, arow0, brow0, K, lane, w22_z());
}
__device__ __forceinline__ w22_f32x8 w22_wmma_swz128(const uint16_t* Kbuf, int arow0, int brow0, int lane) {
    const int h = lane >> 4, ma = arow0 + (lane & 15), nb = brow0 + (lane & 15);
    const int swa = ma & 7, swb = nb & 7;
    w22_f32x8 acc = w22_z();
#pragma unroll
    for (int k8 = 0; k8 < 16; k8 += 2) {
        const int c8 = k8 + h;
        const uint4 a = *reinterpret_cast<const uint4*>(Kbuf + ma * 128 + (c8 ^ swa) * 8);
        const uint4 b = *reinterpret_cast<const uint4*>(Kbuf + nb * 128 + (c8 ^ swb) * 8);
        acc = w22_mma(a, b, acc);
    }
    return acc;
}
typedef uint32_t w22_u32x4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 w22_nt_u4(const void* p) {
    const w22_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const w22_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ float w22_silu_fast(float x) { return x * __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ void w22_u4_to_f8(uint4 v, float (&f)[8]) {
    f[0] = bf16_to_f32(v.x & 0xffffu); f[1] = bf16_to_f32(v.x >> 16); f[2] = bf16_to_f32(v.y & 0xffffu); f[3] = bf16_to_f32(v.y >> 16);
    f[4] = bf16_to_f32(v.z & 0xffffu); f[5] = bf16_to_f32(v.z >> 16); f[6] = bf16_to_f32(v.w & 0xffffu); f[7] = bf16_to_f32(v.w >> 16);
}
__device__ __forceinline__ void w22_u4_to_u8(uint4 v, uint16_t (&u)[8]) {
    u[0] = static_cast<uint16_t>(v.x & 0xffffu); u[1] = static_cast<uint16_t>(v.x >> 16); u[2] = static_cast<uint16_t>(v.y & 0xffffu); u[3] = static_cast<uint16_t>(v.y >> 16);
    u[4] = static_cast<uint16_t>(v.z & 0xffffu); u[5] = static_cast<uint16_t>(v.z >> 16); u[6] = static_cast<uint16_t>(v.w & 0xffffu); u[7] = static_cast<uint16_t>(v.w >> 16);
}
__device__ __forceinline__ uint4 w22_f8_to_u4(const float (&y)[8]) {
    return make_uint4(
        static_cast<uint32_t>(f32_to_bf16_rn(y[0])) | (static_cast<uint32_t>(f32_to_bf16_rn(y[1])) << 16),
        static_cast<uint32_t>(f32_to_bf16_rn(y[2])) | (static_cast<uint32_t>(f32_to_bf16_rn(y[3])) << 16),
        static_cast<uint32_t>(f32_to_bf16_rn(y[4])) | (static_cast<uint32_t>(f32_to_bf16_rn(y[5])) << 16),
        static_cast<uint32_t>(f32_to_bf16_rn(y[6])) | (static_cast<uint32_t>(f32_to_bf16_rn(y[7])) << 16));
}
__device__ __forceinline__ void w22_conv1d_vec8_body(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ st, const uint16_t* __restrict__ w,
    uint16_t* __restrict__ out, int32_t rows, int32_t C, int32_t c0, int32_t r0, int32_t r1) {
    float w0[8], w1[8], w2[8], w3[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint2 ww = *reinterpret_cast<const uint2*>(w + static_cast<int64_t>(c0 + j) * 4);
        w0[j] = bf16_to_f32(ww.x & 0xffffu); w1[j] = bf16_to_f32(ww.x >> 16);
        w2[j] = bf16_to_f32(ww.y & 0xffffu); w3[j] = bf16_to_f32(ww.y >> 16);
    }
    const int64_t stride4 = static_cast<int64_t>(C >> 3);
    const uint4* x4 = reinterpret_cast<const uint4*>(x) + (c0 >> 3);
    uint4* o4 = reinterpret_cast<uint4*>(out) + (c0 >> 3);
    float h0[8], h1[8], h2[8];
    if (r0 == 0) {
        uint16_t u0[8], u1[8], u2[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t* sj = st + static_cast<int64_t>(c0 + j) * 3;
            u0[j] = sj[0]; u1[j] = sj[1]; u2[j] = sj[2];
            h0[j] = bf16_to_f32(u0[j]); h1[j] = bf16_to_f32(u1[j]); h2[j] = bf16_to_f32(u2[j]);
        }
        uint16_t n0[8], n1[8], n2[8];
        if (rows >= 3) {
            w22_u4_to_u8(x4[static_cast<int64_t>(rows - 3) * stride4], n0);
            w22_u4_to_u8(x4[static_cast<int64_t>(rows - 2) * stride4], n1);
            w22_u4_to_u8(x4[static_cast<int64_t>(rows - 1) * stride4], n2);
        } else if (rows == 2) {
            uint16_t t0[8], t1[8];
            w22_u4_to_u8(x4[0], t0); w22_u4_to_u8(x4[stride4], t1);
#pragma unroll
            for (int j = 0; j < 8; ++j) { n0[j] = u2[j]; n1[j] = t0[j]; n2[j] = t1[j]; }
        } else {
            uint16_t t0[8]; w22_u4_to_u8(x4[0], t0);
#pragma unroll
            for (int j = 0; j < 8; ++j) { n0[j] = u1[j]; n1[j] = u2[j]; n2[j] = t0[j]; }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint16_t* sj = st + static_cast<int64_t>(c0 + j) * 3;
            sj[0] = n0[j]; sj[1] = n1[j]; sj[2] = n2[j];
        }
    } else {
        w22_u4_to_f8(w22_nt_u4(x4 + static_cast<int64_t>(r0 - 3) * stride4), h0);
        w22_u4_to_f8(w22_nt_u4(x4 + static_cast<int64_t>(r0 - 2) * stride4), h1);
        w22_u4_to_f8(w22_nt_u4(x4 + static_cast<int64_t>(r0 - 1) * stride4), h2);
    }
    const uint4* xp = x4 + static_cast<int64_t>(r0) * stride4; uint4* op = o4 + static_cast<int64_t>(r0) * stride4;
    auto step_row = [&](uint4 cur, uint4* dst) {
        float xv[8], yv[8]; w22_u4_to_f8(cur, xv);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            yv[j] = w22_silu_fast(fmaf(h0[j], w0[j], fmaf(h1[j], w1[j], fmaf(h2[j], w2[j], xv[j] * w3[j]))));
            h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = xv[j];
        }
        *dst = w22_f8_to_u4(yv);
    };
    uint4 cur = w22_nt_u4(xp);
    for (int32_t r = r0; r + 1 < r1; ++r) { xp += stride4; const uint4 nxt = w22_nt_u4(xp); step_row(cur, op); cur = nxt; op += stride4; }
    step_row(cur, op);
}
union W22ScanSh {
    struct { uint16_t st[16 * 136], w[48 * 136], q[16 * 136], u[48 * 16]; float oi[16 * 16]; } p1;
    struct { uint16_t kend[128 * 56]; float ds[128 * 16]; } p2;
};
union W22OutSh {
    struct { uint16_t q[16 * 136], k[48 * 136]; } p1;
    struct { uint16_t vnt[64 * 56]; float oi[16 * 64]; uint16_t out[16 * 64]; } p2;
};
}  // namespace

extern "C" {

// Kernel 0: Fused 2D Q+K+V conv1d+SiLU+race-free state tail (grid=(((q+k+v)/8+31)/32, (rows+63)/64), block=32).
__global__ void __launch_bounds__(32) tf_ml5_w22_gdp_conv1d_silu_qkv_prefill(
    const uint16_t* __restrict__ q_in, uint16_t* __restrict__ q_st, const uint16_t* __restrict__ q_w,
    uint16_t* __restrict__ q_out, int32_t q_dim,
    const uint16_t* __restrict__ k_in, uint16_t* __restrict__ k_st, const uint16_t* __restrict__ k_w,
    uint16_t* __restrict__ k_out, int32_t k_dim,
    const uint16_t* __restrict__ v_in, uint16_t* __restrict__ v_st, const uint16_t* __restrict__ v_w,
    uint16_t* __restrict__ v_out, int32_t v_dim, int32_t rows) {
    if (rows <= 0) return;
    const int32_t r0 = static_cast<int32_t>(blockIdx.y) * 64;
    if (r0 >= rows) return;
    const int32_t r1 = (gridDim.y > 1) ? min(r0 + 64, rows) : rows;
    const int32_t vec_id = static_cast<int32_t>(blockIdx.x * 32 + threadIdx.x);
    const int32_t q_v = q_dim >> 3, k_v = k_dim >> 3, v_v = v_dim >> 3;
    const uint16_t* x; uint16_t* st; const uint16_t* w; uint16_t* out; int32_t C, c0;
    if (vec_id < q_v) { x = q_in; st = q_st; w = q_w; out = q_out; C = q_dim; c0 = vec_id << 3; }
    else if (vec_id < q_v + k_v) { x = k_in; st = k_st; w = k_w; out = k_out; C = k_dim; c0 = (vec_id - q_v) << 3; }
    else if (vec_id < q_v + k_v + v_v) { x = v_in; st = v_st; w = v_w; out = v_out; C = v_dim; c0 = (vec_id - q_v - k_v) << 3; }
    else return;
    w22_conv1d_vec8_body(x, st, w, out, rows, C, c0, r0, r1);
}

// Kernel 1: Full-WMMA WY prep (6-tile K@K^T, 6-WMMA 48x48 block inv, uint4 stores, compact 128x48 K_end^T).
__global__ void __launch_bounds__(128, 2) tf_ml5_w22_gdp_wy_prep(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
    const float* __restrict__ g, const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ wy_q_norm,
    uint16_t* __restrict__ wy_k_norm, uint16_t* __restrict__ wy_w, uint16_t* __restrict__ wy_u,
    uint16_t* __restrict__ wy_k_end_t, float* __restrict__ wy_g_cum,
    int32_t rows, int32_t n_heads, int32_t qk_dim, int32_t v_dim, int32_t n_h) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) uint8_t pool[31232];
    __shared__ float s_G[16], s_beta[48], s_eb[48], s_edec[16];
    uint16_t* sh_K = reinterpret_cast<uint16_t*>(pool);          // 12,288 B (48x128 XOR-swizzled)
    uint16_t* sh_Xb = reinterpret_cast<uint16_t*>(pool + 12288); //  4,608 B (48x48 BF16)
    uint8_t* scr = pool + 16896;                                 // 14,336 B phase-reused scratch
    if (tid < 32) {
        float gv = (lane < bt) ? g[static_cast<int64_t>(t0 + lane) * n_heads + hd] : 0.0f;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const float up = __shfl_up(gv, off, 32);
            if (lane >= off && lane < 16) gv += up;
        }
        if (lane < 16) { s_G[lane] = gv; wy_g_cum[ch * 16 + lane] = gv; }
    }
    __syncthreads();
    if (tid < 48) {
        const int i = tid, t = i / 3, u = i - t * 3;
        const float b = (i < L) ?
            sigmoid_f32(bf16_to_f32(beta_logit[((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h) + u])) : 0.0f;
        s_beta[i] = b; s_eb[i] = b * expf(s_G[t]);
    }
    if (tid < 16) s_edec[tid] = (tid < bt) ? expf(s_G[bt - 1] - s_G[tid]) : 0.0f;
#pragma unroll 1
    for (int row = wave; row < 64; row += 4) {
        const bool is_q = (row < 16);
        const int idx = is_q ? row : (row - 16), t = is_q ? idx : (idx / 3), u = is_q ? 0 : (idx - t * 3);
        const bool valid = is_q ? (idx < bt) : (idx < L);
        const uint16_t* src = valid ? (is_q ?
            (q + (static_cast<int64_t>(t0 + t) * n_heads + hd) * qk_dim + lane * 4) :
            (k + (((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * qk_dim) + lane * 4)) : nullptr;
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (valid) {
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            x0 = bf16_to_f32(raw.x & 0xffffu); x1 = bf16_to_f32(raw.x >> 16);
            x2 = bf16_to_f32(raw.y & 0xffffu); x3 = bf16_to_f32(raw.y >> 16);
        }
        const float sq = wave_reduce_sum((x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3));
        const float inv = valid ? rsqrtf(sq + 1e-6f) * (is_q ? kHadScale : 1.0f) : 0.0f;
        const uint2 pk = make_uint2(
            static_cast<uint32_t>(f32_to_bf16_rn(x0 * inv)) | (static_cast<uint32_t>(f32_to_bf16_rn(x1 * inv)) << 16),
            static_cast<uint32_t>(f32_to_bf16_rn(x2 * inv)) | (static_cast<uint32_t>(f32_to_bf16_rn(x3 * inv)) << 16));
        if (is_q) *reinterpret_cast<uint2*>(wy_q_norm + ch * 16 * 128 + t * 128 + lane * 4) = pk;
        else {
            const int c8 = (lane >> 1) ^ (idx & 7);
            *reinterpret_cast<uint2*>(sh_K + idx * 128 + c8 * 8 + (lane & 1) * 4) = pk;
            *reinterpret_cast<uint2*>(wy_k_norm + ch * 48 * 128 + idx * 128 + lane * 4) = pk;
        }
    }
    __syncthreads();
    float* sh_Ad = reinterpret_cast<float*>(scr);
    float* sh_Xd = reinterpret_cast<float*>(scr + 3072);
    uint16_t* sh_Aoff = reinterpret_cast<uint16_t*>(scr + 6144);
    uint16_t* sh_XdB = reinterpret_cast<uint16_t*>(scr + 7680);
    uint16_t* sh_XdT = reinterpret_cast<uint16_t*>(scr + 9216);
    uint16_t* sh_T10T = reinterpret_cast<uint16_t*>(scr + 10240);
    uint16_t* sh_T21T = reinterpret_cast<uint16_t*>(scr + 10752);
    float* sh_T20f = reinterpret_cast<float*>(scr + 11264);
    uint16_t* sh_X10T = reinterpret_cast<uint16_t*>(scr + 12288);
    uint16_t* sh_T20T = reinterpret_cast<uint16_t*>(scr + 12800);
    const int koff = 8 * (lane >> 4), col = lane & 15;
    static constexpr int kMi[6] = {0, 1, 1, 2, 2, 2}, kMj[6] = {0, 0, 1, 0, 1, 2}, kOffSlot[6] = {-1, 0, -1, 1, 2, -1};
#pragma unroll 1
    for (int ti = wave; ti < 6; ti += 4) {
        const int mi = kMi[ti], mj = kMj[ti], oslot = kOffSlot[ti];
        const w22_f32x8 kk = w22_wmma_swz128(sh_K, mi * 16, mj * 16, lane);
        const int j = mj * 16 + col;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int rloc = koff + e, i = mi * 16 + rloc;
            const float val = (i < L && j < L && j < i) ? (s_beta[i] * expf(s_G[i / 3] - s_G[j / 3]) * kk[e]) : 0.0f;
            if (mi == mj) sh_Ad[mi * 256 + rloc * 16 + col] = val;
            else sh_Aoff[oslot * 256 + rloc * 16 + col] = f32_to_bf16_rn(val);
        }
    }
    __syncthreads();
    if (tid < 48) {
        const int blk = tid >> 4, j = tid & 15;
        const float* Ab = sh_Ad + blk * 256;
        float* Xo = sh_Xd + blk * 256;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) Xo[i * 16 + j] = 0.0f;
#pragma unroll 1
        for (int i = j; i < 16; ++i) {
            float acc = 0.0f;
#pragma unroll 1
            for (int m = j; m < i; ++m) acc = fmaf(Ab[i * 16 + m], Xo[m * 16 + j], acc);
            Xo[i * 16 + j] = (i == j) ? 1.0f : -acc;
        }
        uint16_t* Xb_d = sh_XdB + blk * 256;
        uint16_t* Xt_d = (blk < 2) ? (sh_XdT + blk * 256) : nullptr;
#pragma unroll 1
        for (int i = 0; i < 16; ++i) {
            const uint16_t bv = f32_to_bf16_rn(Xo[i * 16 + j]);
            Xb_d[i * 16 + j] = bv;
            if (Xt_d != nullptr) Xt_d[j * 16 + i] = bv;
            sh_Xb[(blk * 16 + i) * 48 + blk * 16 + j] = bv;
        }
    } else {
        for (int idx = tid - 48; idx < 768; idx += 80) {
            const int blk = idx >> 8, loc = idx & 255, ri = loc >> 4, cj = loc & 15;
            const int bi = (blk == 2) ? 1 : 0, bj = (blk == 0) ? 1 : 2;
            sh_Xb[(bi * 16 + ri) * 48 + bj * 16 + cj] = 0u;
        }
    }
    __syncthreads();
    if (wave == 0) {
        const w22_f32x8 t10 = w22_wmma(sh_Aoff, 16, sh_XdT, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T10T[col * 16 + koff + e] = f32_to_bf16_rn(t10[e]);
    } else if (wave == 1) {
        const w22_f32x8 t21 = w22_wmma(sh_Aoff + 512, 16, sh_XdT + 256, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T21T[col * 16 + koff + e] = f32_to_bf16_rn(t21[e]);
    } else if (wave == 2) {
        const w22_f32x8 t20a = w22_wmma(sh_Aoff + 256, 16, sh_XdT, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T20f[(koff + e) * 16 + col] = t20a[e];
    }
    __syncthreads();
    if (wave == 0) {
        const w22_f32x8 x10 = w22_wmma(sh_XdB + 256, 16, sh_T10T, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint16_t bv = f32_to_bf16_rn(-x10[e]);
            sh_Xb[(16 + koff + e) * 48 + col] = bv; sh_X10T[col * 16 + koff + e] = bv;
        }
    } else if (wave == 1) {
        const w22_f32x8 x21 = w22_wmma(sh_XdB + 512, 16, sh_T21T, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_Xb[(32 + koff + e) * 48 + 16 + col] = f32_to_bf16_rn(-x21[e]);
    }
    __syncthreads();
    if (wave == 0) {
        w22_f32x8 acc;
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[e] = sh_T20f[(koff + e) * 16 + col];
        const w22_f32x8 t20 = w22_wmma_acc(sh_Aoff + 512, 16, sh_X10T, 16, 0, 0, 16, lane, acc);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_T20T[col * 16 + koff + e] = f32_to_bf16_rn(t20[e]);
    }
    __syncthreads();
    if (wave == 0) {
        const w22_f32x8 x20 = w22_wmma(sh_XdB + 512, 16, sh_T20T, 16, 0, 0, 16, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_Xb[(32 + koff + e) * 48 + col] = f32_to_bf16_rn(-x20[e]);
    }
    __syncthreads();
    uint16_t* sh_ebK_T = reinterpret_cast<uint16_t*>(scr);
    uint16_t* sh_stage = reinterpret_cast<uint16_t*>(scr + 12288);
    const int k_c8 = tid >> 3, k_sub = tid & 7;
#pragma unroll 1
    for (int m = 0; m < 48; ++m) {
        const uint16_t kv = sh_K[m * 128 + (k_c8 ^ (m & 7)) * 8 + k_sub];
        sh_ebK_T[tid * 48 + m] = f32_to_bf16_rn(s_eb[m] * bf16_to_f32(kv));
    }
    __syncthreads();
#pragma unroll 1
    for (int mi = 0; mi < 3; ++mi) {
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const w22_f32x8 acc = w22_wmma(sh_Xb, 48, sh_ebK_T, 48, mi * 16, (half * 4 + wave) * 16, 48, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh_stage[(koff + e) * 64 + wave * 16 + col] = f32_to_bf16_rn(acc[e]);
            __syncthreads();
            const int sr = tid >> 3, sc8 = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(wy_w + (ch * 48 + mi * 16 + sr) * 128 + half * 64 + sc8) =
                *reinterpret_cast<const uint4*>(sh_stage + sr * 64 + sc8);
            __syncthreads();
        }
    }
    uint16_t* sh_bV_T = reinterpret_cast<uint16_t*>(scr);
#pragma unroll 1
    for (int mb = 0; mb < 48; mb += 16) {
        const int m = mb + (tid >> 3), vc8 = (tid & 7) * 8;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (m < L) {
            const int t = m / 3, u = m - t * 3;
            raw = *reinterpret_cast<const uint4*>(
                v + (((static_cast<int64_t>(t0 + t) * n_heads + hd) * n_h + u) * v_dim) + vc8);
        }
        const float bm = s_beta[m];
        const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            sh_bV_T[(vc8 + 2 * q4) * 48 + m] = f32_to_bf16_rn(bm * bf16_to_f32(wv[q4] & 0xffffu));
            sh_bV_T[(vc8 + 2 * q4 + 1) * 48 + m] = f32_to_bf16_rn(bm * bf16_to_f32(wv[q4] >> 16));
        }
    }
    __syncthreads();
#pragma unroll 1
    for (int mi = 0; mi < 3; ++mi) {
        const w22_f32x8 acc = w22_wmma(sh_Xb, 48, sh_bV_T, 48, mi * 16, wave * 16, 48, lane);
#pragma unroll
        for (int e = 0; e < 8; ++e) sh_stage[(koff + e) * 64 + wave * 16 + col] = f32_to_bf16_rn(acc[e]);
        __syncthreads();
        const int sr = tid >> 3, sc8 = (tid & 7) * 8;
        *reinterpret_cast<uint4*>(wy_u + (ch * 48 + mi * 16 + sr) * 64 + sc8) =
            *reinterpret_cast<const uint4*>(sh_stage + sr * 64 + sc8);
        __syncthreads();
    }
    uint16_t* sh_end = reinterpret_cast<uint16_t*>(pool + 12288);
#pragma unroll 1
    for (int m = 0; m < 48; ++m) {
        const uint16_t kv = sh_K[m * 128 + (k_c8 ^ (m & 7)) * 8 + k_sub];
        sh_end[tid * 48 + m] = f32_to_bf16_rn((m < L) ? (s_edec[m / 3] * bf16_to_f32(kv)) : 0.0f);
    }
    __syncthreads();
    uint16_t* kdst = wy_k_end_t + ch * 128 * 48;
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        const int idx = i * 128 + tid;
        *reinterpret_cast<uint4*>(kdst + idx * 8) = *reinterpret_cast<const uint4*>(sh_end + idx * 8);
    }
}

// Kernel 2: O_inter-fused WY recurrence scan — Wave 3 computes Q@S in parallel with Waves 0..2 W@S (ZERO wy_s_hist!).
__global__ void __launch_bounds__(128, 2) tf_ml5_w22_gdp_wy_scan(
    float* __restrict__ s_mat, const uint16_t* __restrict__ wy_q_norm,
    const uint16_t* __restrict__ wy_k_end_t, const uint16_t* __restrict__ wy_w,
    const uint16_t* __restrict__ wy_u, const float* __restrict__ wy_g_cum,
    float* __restrict__ wy_o_inter, uint16_t* __restrict__ wy_v_new, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), dv0 = static_cast<int>(blockIdx.y) * 16;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int koff = 8 * (lane >> 4), num_chunks = (rows + 15) >> 4, dk = tid, dv_loc = lane & 15;
    __shared__ __align__(16) W22ScanSh sh;
    __shared__ __align__(16) uint16_t sh_VnT[16 * 56];
    for (int i = tid; i < 16 * 56; i += 128) sh_VnT[i] = 0u;
    __syncthreads();
    float* S = s_mat + static_cast<int64_t>(hd) * (128 * 64);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[static_cast<int64_t>(dk) * 64 + dv0 + j];
#pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 16, bt = min(16, rows - t0);
        const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
#pragma unroll
        for (int j = 0; j < 16; ++j) sh.p1.st[j * 136 + dk] = f32_to_bf16_rn(s_reg[j]);
        const uint16_t* wsrc = wy_w + ch * 48 * 128;
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int i = it * 128 + tid, row = i >> 4, chunk = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.w + row * 136 + chunk * 8) =
                *reinterpret_cast<const uint4*>(wsrc + row * 128 + chunk * 8);
        }
        const uint16_t* qsrc = wy_q_norm + ch * 16 * 128;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i = it * 128 + tid, row = i >> 4, chunk = i & 15;
            *reinterpret_cast<uint4*>(sh.p1.q + row * 136 + chunk * 8) =
                *reinterpret_cast<const uint4*>(qsrc + row * 128 + chunk * 8);
        }
        if (tid < 96) {
            const int r = tid >> 1, c8 = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(sh.p1.u + r * 16 + c8) =
                *reinterpret_cast<const uint4*>(wy_u + (ch * 48 + r) * 64 + dv0 + c8);
        }
        __syncthreads();
        if (wave < 3) {
            const w22_f32x8 ws = w22_wmma(sh.p1.w, 136, sh.p1.st, 136, wave * 16, 0, 128, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int i = wave * 16 + koff + e;
                const uint16_t vb = f32_to_bf16_rn(bf16_to_f32(sh.p1.u[i * 16 + dv_loc]) - ws[e]);
                sh.p1.u[i * 16 + dv_loc] = vb; sh_VnT[dv_loc * 56 + i] = vb;
            }
        } else {
            const w22_f32x8 oi = w22_wmma(sh.p1.q, 136, sh.p1.st, 136, 0, 0, 128, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh.p1.oi[(koff + e) * 16 + dv_loc] = oi[e];
        }
        __syncthreads();
        if (tid < 96) {
            const int r = tid >> 1, c8 = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(wy_v_new + (ch * 48 + r) * 64 + dv0 + c8) =
                *reinterpret_cast<const uint4*>(sh.p1.u + r * 16 + c8);
        }
        if (tid < 64) {
            const int t = tid >> 2, c4 = (tid & 3) * 4;
            *reinterpret_cast<float4*>(wy_o_inter + (ch * 16 + t) * 64 + dv0 + c4) =
                *reinterpret_cast<const float4*>(sh.p1.oi + t * 16 + c4);
        }
        __syncthreads();
        const uint16_t* end_src = wy_k_end_t + ch * 128 * 48 + dk * 48;
        uint16_t* end_dst = sh.p2.kend + dk * 56;
#pragma unroll
        for (int c8 = 0; c8 < 6; ++c8)
            *reinterpret_cast<uint4*>(end_dst + c8 * 8) = *reinterpret_cast<const uint4*>(end_src + c8 * 8);
        __syncthreads();
#pragma unroll 1
        for (int mi = wave; mi < 8; mi += 4) {
            const w22_f32x8 ds = w22_wmma(sh.p2.kend, 56, sh_VnT, 56, mi * 16, 0, 48, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) sh.p2.ds[(mi * 16 + koff + e) * 16 + dv_loc] = ds[e];
        }
        __syncthreads();
        const float dec = expf(wy_g_cum[ch * 16 + (bt - 1)]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(dec, s_reg[j], sh.p2.ds[dk * 16 + j]);
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[static_cast<int64_t>(dk) * 64 + dv0 + j] = s_reg[j];
}

// Kernel 3: Lightweight intra-chunk WY out (reads FP32 wy_o_inter, 0 wy_s_hist, 19 KiB LDS -> 3 CTAs/CU).
__global__ void __launch_bounds__(128, 3) tf_ml5_w22_gdp_wy_out(
    const uint16_t* __restrict__ wy_q_norm, const uint16_t* __restrict__ wy_k_norm,
    const float* __restrict__ wy_o_inter, const uint16_t* __restrict__ wy_v_new,
    const float* __restrict__ wy_g_cum, uint16_t* __restrict__ out, int32_t rows, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), c = static_cast<int>(blockIdx.y), t0 = c * 16;
    if (t0 >= rows) return;
    const int bt = min(16, rows - t0), L = bt * 3;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, koff = 8 * (lane >> 4), col = lane & 15;
    const int64_t ch = static_cast<int64_t>(c) * n_heads + hd;
    __shared__ __align__(16) W22OutSh sh;
    __shared__ __align__(16) uint16_t sh_M[16 * 56];
    __shared__ float s_G[16], s_eG[16];
    if (tid < 16) { const float gv = wy_g_cum[ch * 16 + tid]; s_G[tid] = gv; s_eG[tid] = expf(gv); }
    const uint16_t* qsrc = wy_q_norm + ch * 16 * 128;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 128 + tid, r = i >> 4, c8 = (i & 15) * 8;
        *reinterpret_cast<uint4*>(sh.p1.q + r * 136 + c8) = *reinterpret_cast<const uint4*>(qsrc + r * 128 + c8);
    }
    const uint16_t* ksrc = wy_k_norm + ch * 48 * 128;
#pragma unroll
    for (int it = 0; it < 6; ++it) {
        const int i = it * 128 + tid, r = i >> 4, c8 = (i & 15) * 8;
        *reinterpret_cast<uint4*>(sh.p1.k + r * 136 + c8) = *reinterpret_cast<const uint4*>(ksrc + r * 128 + c8);
    }
    __syncthreads();
    if (wave < 3) {
        const w22_f32x8 qk = w22_wmma(sh.p1.q, 136, sh.p1.k, 136, 0, wave * 16, 128, lane);
        const int j = wave * 16 + col;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = koff + e;
            const float mv = (t < bt && j < L && j / 3 <= t) ? (expf(s_G[t] - s_G[j / 3]) * qk[e]) : 0.0f;
            sh_M[t * 56 + j] = f32_to_bf16_rn(mv);
        }
    }
    __syncthreads();
    const uint16_t* vsrc = wy_v_new + ch * 48 * 64;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = it * 128 + tid, j = i >> 3, dvb = (i & 7) * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(vsrc + j * 64 + dvb);
        const uint32_t wv[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            sh.p2.vnt[(dvb + 2 * m) * 56 + j] = static_cast<uint16_t>(wv[m] & 0xffffu);
            sh.p2.vnt[(dvb + 2 * m + 1) * 56 + j] = static_cast<uint16_t>(wv[m] >> 16);
        }
    }
    const float* oisrc = wy_o_inter + ch * 16 * 64;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * 128 + tid;
        *reinterpret_cast<float4*>(sh.p2.oi + i * 4) = *reinterpret_cast<const float4*>(oisrc + i * 4);
    }
    __syncthreads();
    const int dv = wave * 16 + col;
    const w22_f32x8 oi = w22_wmma(sh_M, 56, sh.p2.vnt, 56, 0, wave * 16, 48, lane);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int t = koff + e;
        sh.p2.out[t * 64 + dv] = f32_to_bf16_rn(fmaf(s_eG[t], sh.p2.oi[t * 64 + dv], oi[e]));
    }
    __syncthreads();
    const int ot = tid >> 3, oc8 = (tid & 7) * 8;
    if (ot < bt) {
        *reinterpret_cast<uint4*>(out + ((static_cast<int64_t>(t0 + ot) * n_heads + hd) * 64) + oc8) =
            *reinterpret_cast<const uint4*>(sh.p2.out + ot * 64 + oc8);
    }
}

}  // extern "C"
