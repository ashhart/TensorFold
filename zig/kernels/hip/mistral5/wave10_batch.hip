// SPDX-License-Identifier: Apache-2.0 | Mistral 5 HIP TP2 Wave 10 batched MTP3 kernels (gfx1201, 0 spills).
#include "exl3_common.hpp"

namespace {
typedef uint32_t w10b_u4v __attribute__((ext_vector_type(4)));
typedef w10b_u4v __attribute__((address_space(1)))* w10b_gu4_ptr;
typedef const w10b_u4v __attribute__((address_space(1)))* w10b_gcu4_ptr;
typedef uint8_t __attribute__((address_space(1)))* w10b_gu8_ptr;
typedef const uint8_t __attribute__((address_space(1)))* w10b_gcu8_ptr;

__device__ __forceinline__ w10b_u4v w10b_nt_ld_u4(w10b_gcu4_ptr p) { return __builtin_nontemporal_load(p); }
__device__ __forceinline__ void w10b_nt_st_u4(w10b_gu4_ptr p, w10b_u4v v) { __builtin_nontemporal_store(v, p); }

// Wave 44C: 16 KB/CTA contiguous open-page NT burst for S + disjoint 4 KB cached q/k/v overlap (0 straggler skew).
__device__ __forceinline__ void w10b_copy_contig_nt(
    uint64_t dst_addr, uint64_t src_addr, int64_t bytes, int tid, int64_t bx, int64_t gx) {
    if (bytes <= 0 || dst_addr == src_addr) return;
    const int64_t n16 = bytes >> 4;
    w10b_gu4_ptr d4 = reinterpret_cast<w10b_gu4_ptr>(dst_addr);
    w10b_gcu4_ptr s4 = reinterpret_cast<w10b_gcu4_ptr>(src_addr);
    const int64_t blk_step = gx << 10;
    for (int64_t base = bx << 10; base < n16; base += blk_step) {
        if (base + 1024 <= n16) {
            const w10b_gcu4_ptr sb = s4 + base + tid;
            const w10b_gu4_ptr db = d4 + base + tid;
            const w10b_u4v v0 = w10b_nt_ld_u4(sb);
            const w10b_u4v v1 = w10b_nt_ld_u4(sb + 256);
            const w10b_u4v v2 = w10b_nt_ld_u4(sb + 512);
            const w10b_u4v v3 = w10b_nt_ld_u4(sb + 768);
            w10b_nt_st_u4(db, v0);
            w10b_nt_st_u4(db + 256, v1);
            w10b_nt_st_u4(db + 512, v2);
            w10b_nt_st_u4(db + 768, v3);
        } else {
            for (int64_t i = base + tid; i < n16; i += 256) w10b_nt_st_u4(d4 + i, w10b_nt_ld_u4(s4 + i));
        }
    }
    const int64_t rem_off = n16 << 4;
    if (bx == 0 && rem_off < bytes) {
        w10b_gu8_ptr d1 = reinterpret_cast<w10b_gu8_ptr>(dst_addr);
        w10b_gcu8_ptr s1 = reinterpret_cast<w10b_gcu8_ptr>(src_addr);
        for (int64_t j = rem_off + tid; j < bytes; j += 256) d1[j] = s1[j];
    }
}

// Single 4 KB cached uint4 chunk copy for L2/MALL-hot q/k/v conv states (balanced 1 chunk/CTA across bx=0..tot_qkv-1).
__device__ __forceinline__ void w10b_copy_chunk4k_cached(
    uint64_t dst_addr, uint64_t src_addr, int64_t bytes, int64_t chunk_idx, int tid) {
    if (bytes <= 0 || dst_addr == src_addr) return;
    const int64_t idx = (chunk_idx << 8) + tid, n16 = bytes >> 4;
    if (idx < n16) reinterpret_cast<w10b_gu4_ptr>(dst_addr)[idx] = reinterpret_cast<w10b_gcu4_ptr>(src_addr)[idx];
    const int64_t rem_off = n16 << 4;
    if (chunk_idx == 0 && rem_off < bytes) {
        for (int64_t j = rem_off + tid; j < bytes; j += 256) {
            reinterpret_cast<w10b_gu8_ptr>(dst_addr)[j] = reinterpret_cast<w10b_gcu8_ptr>(src_addr)[j];
        }
    }
}

__device__ __forceinline__ void w10b_gdp_norm128_w32(
    const uint16_t* __restrict__ src, float* dst, float extra_scale, int lane) {
    const uint2 raw = *reinterpret_cast<const uint2*>(src + lane * 4);
    const float x0 = bf16_to_f32(raw.x & 0xffffu);
    const float x1 = bf16_to_f32(raw.x >> 16);
    const float x2 = bf16_to_f32(raw.y & 0xffffu);
    const float x3 = bf16_to_f32(raw.y >> 16);
    const float sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, x3 * x3)));
    const float inv = rsqrtf(wave_reduce_sum(sq) + 1e-6f) * extra_scale;
    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    lds_fence();
}
}  // namespace

extern "C" {

// Batched conv1d+SiLU over B slots x M tokens with per-token snapshot writes for batched MTP3 verify.
__global__ void __launch_bounds__(256) tf_ml5_w10_gdp_conv1d_batch_snap(
    const uint16_t* __restrict__ x, const uint64_t* __restrict__ state_ptrs, const uint64_t* __restrict__ snap_ptrs,
    const uint16_t* __restrict__ w, uint16_t* __restrict__ out, int32_t B, int32_t M, int32_t C) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (c >= C || b >= B) return;
    uint16_t* st = reinterpret_cast<uint16_t*>(state_ptrs[b]) + static_cast<int64_t>(c) * 3;
    uint16_t* sn_base = reinterpret_cast<uint16_t*>(snap_ptrs[b]);
    const uint16_t* wc = w + static_cast<int64_t>(c) * 4;
    const float w0 = bf16_to_f32(wc[0]), w1 = bf16_to_f32(wc[1]);
    const float w2 = bf16_to_f32(wc[2]), w3 = bf16_to_f32(wc[3]);
    float h0 = bf16_to_f32(st[0]), h1 = bf16_to_f32(st[1]), h2 = bf16_to_f32(st[2]);
    for (int32_t r = 0; r < M; ++r) {
        const int64_t row = static_cast<int64_t>(b) * M + r;
        const float xr = bf16_to_f32(x[row * C + c]);
        const float acc = fmaf(h0, w0, fmaf(h1, w1, fmaf(h2, w2, xr * w3)));
        out[row * C + c] = f32_to_bf16_rn(silu_f32(acc));
        h0 = h1; h1 = h2; h2 = xr;
        if (sn_base != nullptr) {
            uint16_t* sn = sn_base + (static_cast<int64_t>(r) * C + c) * 3;
            sn[0] = f32_to_bf16_rn(h0); sn[1] = f32_to_bf16_rn(h1); sn[2] = f32_to_bf16_rn(h2);
        }
    }
    st[0] = f32_to_bf16_rn(h0); st[1] = f32_to_bf16_rn(h1); st[2] = f32_to_bf16_rn(h2);
}

// Single-Wave32 zero-barrier batched GDP-3 over B slots x M tokens with per-token state snapshots.
__global__ void __launch_bounds__(32) tf_ml5_w10_gdp_prefill_batch_snap_w32(
    const uint64_t* __restrict__ s_ptrs, const uint64_t* __restrict__ snap_ptrs, const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, const float* __restrict__ g,
    const uint16_t* __restrict__ beta_logit, uint16_t* __restrict__ out, int32_t B, int32_t M, int32_t n_heads) {
    const int hd = static_cast<int>(blockIdx.x), vt = static_cast<int>(blockIdx.y), b = static_cast<int>(blockIdx.z);
    if (hd >= n_heads || vt >= 16 || b >= B) return;
    const int lane = threadIdx.x, dvl = lane & 3, dkp = lane >> 2, dv = vt * 4 + dvl, dk0 = dkp * 16;
    __shared__ __align__(16) float sh_vec[128];
    const int64_t head_elems = 128 * 64, state_elems = static_cast<int64_t>(n_heads) * head_elems;
    float* S = reinterpret_cast<float*>(s_ptrs[b]) + static_cast<int64_t>(hd) * head_elems;
    float* s_snaps = reinterpret_cast<float*>(snap_ptrs[b]);
    float s_reg[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) s_reg[j] = S[static_cast<int64_t>(dk0 + j) * 64 + dv];
    for (int32_t r = 0; r < M; ++r) {
        const int64_t rh = (static_cast<int64_t>(b) * M + r) * n_heads + hd;
        const uint16_t* q_ptr = q + rh * 128;
        const uint16_t* k_base = k + rh * (3 * 128);
        const uint16_t* v_base = v + rh * (3 * 64);
        const uint16_t* beta_base = beta_logit + rh * 3;
        const float decay = expf(g[rh]);
#pragma unroll
        for (int j = 0; j < 16; ++j) s_reg[j] *= decay;
#pragma unroll
        for (int u = 0; u < 3; ++u) {
            w10b_gdp_norm128_w32(k_base + u * 128, sh_vec, 1.0f, lane);
            const float4 k0 = *reinterpret_cast<const float4*>(sh_vec + dk0);
            const float4 k1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
            const float4 k2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8);
            const float4 k3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
            const float kv[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w,
                                  k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};
            float pred = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) pred = fmaf(s_reg[j], kv[j], pred);
            pred += __shfl_xor(pred, 4, 32);
            pred += __shfl_xor(pred, 8, 32);
            pred += __shfl_xor(pred, 16, 32);
            const float vu = bf16_to_f32(v_base[u * 64 + dv]);
            const float bu = sigmoid_f32(bf16_to_f32(beta_base[u]));
            const float delta = bu * (vu - pred);
#pragma unroll
            for (int j = 0; j < 16; ++j) s_reg[j] = fmaf(delta, kv[j], s_reg[j]);
        }
        w10b_gdp_norm128_w32(q_ptr, sh_vec, kHadScale, lane);
        const float4 q0 = *reinterpret_cast<const float4*>(sh_vec + dk0);
        const float4 q1 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 4);
        const float4 q2 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 8);
        const float4 q3 = *reinterpret_cast<const float4*>(sh_vec + dk0 + 12);
        const float qv[16] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w,
                              q2.x, q2.y, q2.z, q2.w, q3.x, q3.y, q3.z, q3.w};
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) acc = fmaf(s_reg[j], qv[j], acc);
        acc += __shfl_xor(acc, 4, 32);
        acc += __shfl_xor(acc, 8, 32);
        acc += __shfl_xor(acc, 16, 32);
        if (dkp == 0) out[rh * 64 + dv] = f32_to_bf16_rn(acc);
        if (s_snaps != nullptr) {
            float* sn = s_snaps + static_cast<int64_t>(r) * state_elems + static_cast<int64_t>(hd) * head_elems;
#pragma unroll
            for (int j = 0; j < 16; ++j) sn[static_cast<int64_t>(dk0 + j) * 64 + dv] = s_reg[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) S[static_cast<int64_t>(dk0 + j) * 64 + dv] = s_reg[j];
}

// Wave 46C: O(1) zero-copy ring-slot GDP rollback (skips S copy when bit 17 set; q/k/v-only <=15 us on x8).
__global__ void __launch_bounds__(256) tf_ml5_w10_gdp_rollback_batch(
    const uint64_t* __restrict__ ptr_table, const int32_t* __restrict__ accept_ids, int32_t B, int32_t n_layers,
    int32_t s_elems, int32_t q_elems, int32_t k_elems, int32_t v_elems, int32_t* __restrict__ d_gdp_cur_slot) {
    const int layer = static_cast<int>(blockIdx.y), bz = static_cast<int>(blockIdx.z);
    if (layer >= n_layers || bz >= B) return;
    const int32_t raw = accept_ids[bz];
    if (raw < 0) return;
    const int slot_b = (raw & 0x10000) ? ((raw >> 8) & 0xff) : bz;
    const int64_t acc = static_cast<int64_t>(raw & 0xff);
    const int tid = threadIdx.x;
    const int64_t bx = static_cast<int64_t>(blockIdx.x), gx = static_cast<int64_t>(gridDim.x);
    const uint64_t* p = ptr_table + (static_cast<int64_t>(slot_b) * n_layers + layer) * 8;
    const int64_t q_bytes = static_cast<int64_t>(q_elems) * 2;
    const int64_t k_bytes = static_cast<int64_t>(k_elems) * 2;
    const int64_t v_bytes = static_cast<int64_t>(v_elems) * 2;
    const int64_t nq = (q_bytes + 4095) >> 12, nk = (k_bytes + 4095) >> 12, nv = (v_bytes + 4095) >> 12;
    const int64_t tot_qkv = nq + nk + nv;

    // Zero-copy ring fast path: update d_gdp_cur_slot[phys_slot] in O(1), copy ONLY q/k/v conv1d (0B S copy!).
    if ((raw & 0x20000) != 0) {
        if (layer == 0 && bx == 0 && tid == 0 && d_gdp_cur_slot != nullptr) {
            __hip_atomic_store(&d_gdp_cur_slot[(raw >> 19) & 0xf], (raw >> 23) & 0xf, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if ((raw & 0x40000) != 0) return;
        for (int64_t t = bx; t < tot_qkv; t += gx) {
            if (t < nq) w10b_copy_chunk4k_cached(p[2], p[3] + acc * q_bytes, q_bytes, t, tid);
            else if (t < nq + nk) w10b_copy_chunk4k_cached(p[4], p[5] + acc * k_bytes, k_bytes, t - nq, tid);
            else w10b_copy_chunk4k_cached(p[6], p[7] + acc * v_bytes, v_bytes, t - nq - nk, tid);
        }
        return;
    }

    const int64_t s_bytes = static_cast<int64_t>(s_elems) * 4;
    const int64_t blk_b = bx << 14;

    // Fast straight-line path: 1 exact 16 KB S burst overlapped with <=1 4 KB cached q/k/v load/store.
    if (blk_b + 16384 <= s_bytes && (gx << 14) >= s_bytes && (s_bytes & 15) == 0) {
        const uint64_t s_dst = p[0], s_src = p[1] + acc * s_bytes;
        w10b_u4v s0, s1, s2, s3;
        const bool do_s = (s_dst != s_src);
        const int64_t s_off = (bx << 10) + tid;
        w10b_gcu4_ptr ss4 = reinterpret_cast<w10b_gcu4_ptr>(s_src) + s_off;
        w10b_gu4_ptr sd4 = reinterpret_cast<w10b_gu4_ptr>(s_dst) + s_off;
        if (do_s) {
            s0 = w10b_nt_ld_u4(ss4);
            s1 = w10b_nt_ld_u4(ss4 + 256);
            s2 = w10b_nt_ld_u4(ss4 + 512);
            s3 = w10b_nt_ld_u4(ss4 + 768);
        }
        // Issue the single 4 KB cached q/k/v load while the 4 NT S loads are in flight.
        w10b_u4v qv_val = {0u, 0u, 0u, 0u};
        w10b_gu4_ptr qv_dst4 = nullptr;
        bool do_qv = false;
        if (bx < tot_qkv && tot_qkv <= gx) {
            uint64_t qd = 0, qs = 0;
            int64_t qb = 0, ch = bx;
            if (bx < nq) { qd = p[2]; qs = p[3] + acc * q_bytes; qb = q_bytes; }
            else if (bx < nq + nk) { qd = p[4]; qs = p[5] + acc * k_bytes; qb = k_bytes; ch = bx - nq; }
            else { qd = p[6]; qs = p[7] + acc * v_bytes; qb = v_bytes; ch = bx - nq - nk; }
            const int64_t idx = (ch << 8) + tid, n16 = qb >> 4;
            if (qd != qs && idx < n16) {
                qv_val = reinterpret_cast<w10b_gcu4_ptr>(qs)[idx];
                qv_dst4 = reinterpret_cast<w10b_gu4_ptr>(qd) + idx;
                do_qv = true;
            }
            const int64_t rem_off = n16 << 4;
            if (ch == 0 && qd != qs && rem_off < qb) {
                for (int64_t j = rem_off + tid; j < qb; j += 256) {
                    reinterpret_cast<w10b_gu8_ptr>(qd)[j] = reinterpret_cast<w10b_gcu8_ptr>(qs)[j];
                }
            }
        }
        if (do_s) {
            w10b_nt_st_u4(sd4, s0);
            w10b_nt_st_u4(sd4 + 256, s1);
            w10b_nt_st_u4(sd4 + 512, s2);
            w10b_nt_st_u4(sd4 + 768, s3);
        }
        if (do_qv) *qv_dst4 = qv_val;
        if (tot_qkv <= gx) return;
        for (int64_t t = bx; t < tot_qkv; t += gx) {
            if (t < nq) w10b_copy_chunk4k_cached(p[2], p[3] + acc * q_bytes, q_bytes, t, tid);
            else if (t < nq + nk) w10b_copy_chunk4k_cached(p[4], p[5] + acc * k_bytes, k_bytes, t - nq, tid);
            else w10b_copy_chunk4k_cached(p[6], p[7] + acc * v_bytes, v_bytes, t - nq - nk, tid);
        }
        return;
    }

    if (blk_b < s_bytes) w10b_copy_contig_nt(p[0], p[1] + acc * s_bytes, s_bytes, tid, bx, gx);
    for (int64_t t = bx; t < tot_qkv; t += gx) {
        if (t < nq) w10b_copy_chunk4k_cached(p[2], p[3] + acc * q_bytes, q_bytes, t, tid);
        else if (t < nq + nk) w10b_copy_chunk4k_cached(p[4], p[5] + acc * k_bytes, k_bytes, t - nq, tid);
        else w10b_copy_chunk4k_cached(p[6], p[7] + acc * v_bytes, v_bytes, t - nq - nk, tid);
    }
}

// Wave 46C: B=1 O(1) zero-copy ring-slot rollback + dual norm copy (0B S copy; in-graph d_cur_slot advance).
__global__ void __launch_bounds__(256) tf_ml5_w10_gdp_rollback_single_ring(
    const uint64_t* __restrict__ ptr_table, int32_t n_layers, int32_t accept_idx,
    int32_t q_elems, int32_t k_elems, int32_t v_elems,
    const uint16_t* __restrict__ norm_src, uint16_t* __restrict__ norm_dst0, uint16_t* __restrict__ norm_dst1,
    int32_t norm_dim, int32_t* __restrict__ d_cur_slot, int32_t ring_stride) {
    const int layer = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int64_t bx = static_cast<int64_t>(blockIdx.x), gx = static_cast<int64_t>(gridDim.x);
    if (layer == 0 && bx == 0) {
        if (tid == 0 && d_cur_slot != nullptr && ring_stride > 0) {
            int32_t cur = __hip_atomic_load(d_cur_slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            int32_t nxt = cur + 1 + accept_idx;
            if (nxt >= ring_stride) nxt -= ring_stride;
            __hip_atomic_store(d_cur_slot, nxt, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        if (norm_src != nullptr && norm_dim > 0) {
            const int n8 = norm_dim >> 3;
            w10b_gcu4_ptr s4 = reinterpret_cast<w10b_gcu4_ptr>(reinterpret_cast<uint64_t>(norm_src));
            w10b_gu4_ptr d0 = (norm_dst0 != nullptr) ? reinterpret_cast<w10b_gu4_ptr>(reinterpret_cast<uint64_t>(norm_dst0)) : nullptr;
            w10b_gu4_ptr d1 = (norm_dst1 != nullptr) ? reinterpret_cast<w10b_gu4_ptr>(reinterpret_cast<uint64_t>(norm_dst1)) : nullptr;
            for (int i = tid; i < n8; i += 256) {
                const w10b_u4v v = s4[i];
                if (d0 != nullptr) d0[i] = v;
                if (d1 != nullptr) d1[i] = v;
            }
        }
    }
    if (layer >= n_layers || ptr_table == nullptr) return;
    const uint64_t* p = ptr_table + static_cast<int64_t>(layer) * 8;
    const int64_t acc = static_cast<int64_t>(accept_idx);
    const int64_t q_bytes = static_cast<int64_t>(q_elems) * 2;
    const int64_t k_bytes = static_cast<int64_t>(k_elems) * 2;
    const int64_t v_bytes = static_cast<int64_t>(v_elems) * 2;
    const int64_t nq = (q_bytes + 4095) >> 12, nk = (k_bytes + 4095) >> 12, nv = (v_bytes + 4095) >> 12;
    const int64_t tot_qkv = nq + nk + nv;
    for (int64_t t = bx; t < tot_qkv; t += gx) {
        if (t < nq) w10b_copy_chunk4k_cached(p[2], p[3] + acc * q_bytes, q_bytes, t, tid);
        else if (t < nq + nk) w10b_copy_chunk4k_cached(p[4], p[5] + acc * k_bytes, k_bytes, t - nq, tid);
        else w10b_copy_chunk4k_cached(p[6], p[7] + acc * v_bytes, v_bytes, t - nq - nk, tid);
    }
}

// Vectorized 128b global scatter/gather of BF16 hidden rows (0 flat_*): mode=0 gathers ptrs->dense; mode=1 scatters.
__global__ void __launch_bounds__(256) tf_ml5_w10_bf16_rows_ptrs(
    uint16_t* __restrict__ dense, const uint64_t* __restrict__ ptrs, const int32_t* __restrict__ idx_arr,
    int32_t B, int32_t M, int32_t dim, int32_t mode) {
    const int b = static_cast<int>(blockIdx.y);
    if (b >= B) return;
    const int tid_base = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int gstride = static_cast<int>(gridDim.x) * blockDim.x;
    const int64_t drow = (mode == 0) ? static_cast<int64_t>(b) : (static_cast<int64_t>(b) * M + idx_arr[b]);
    const uint64_t dense_addr = reinterpret_cast<uint64_t>(dense + drow * dim);
    const uint64_t slot_addr = ptrs[b];
    if ((dim & 7) == 0) {
        const int n8 = dim >> 3;
        w10b_gu4_ptr dst4 = reinterpret_cast<w10b_gu4_ptr>((mode == 0) ? dense_addr : slot_addr);
        w10b_gcu4_ptr src4 = reinterpret_cast<w10b_gcu4_ptr>((mode == 0) ? slot_addr : dense_addr);
        for (int i = tid_base; i < n8; i += gstride) dst4[i] = src4[i];
        return;
    }
    typedef uint16_t __attribute__((address_space(1)))* gu16_ptr;
    typedef const uint16_t __attribute__((address_space(1)))* gcu16_ptr;
    gu16_ptr dst = reinterpret_cast<gu16_ptr>((mode == 0) ? dense_addr : slot_addr);
    gcu16_ptr src = reinterpret_cast<gcu16_ptr>((mode == 0) ? slot_addr : dense_addr);
    for (int i = tid_base; i < dim; i += gstride) dst[i] = src[i];
}

// Wave 38B: 1-launch L2/MALL-coherent BatchMTP pre-stage (replaces 4 H2D copyBuffers/rank + pre-expands v_pos).
__global__ void __launch_bounds__(256) tf_ml5_w38_batch_stage_pre(
    const int32_t* __restrict__ h_draft_ids, const int32_t* __restrict__ h_draft_pos,
    const int32_t* __restrict__ h_v_base_pos, const int32_t* __restrict__ h_smeta,
    int32_t* __restrict__ d_tok_ids, int32_t* __restrict__ d_batch_pos,
    int32_t* __restrict__ d_verify_ids, int32_t* __restrict__ d_aux_v_pos,
    int32_t* __restrict__ d_slot_meta, int32_t B, int32_t M) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < B) {
        const int32_t tok = __hip_atomic_load(h_draft_ids + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const int32_t dpos = __hip_atomic_load(h_draft_pos + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        const int32_t vpos0 = __hip_atomic_load(h_v_base_pos + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        d_tok_ids[tid] = tok;
        d_batch_pos[tid] = dpos;
        const int base = tid * M;
        d_verify_ids[base] = tok;
        d_aux_v_pos[base] = vpos0;
        for (int r = 1; r < M; ++r) {
            d_verify_ids[base + r] = 0;
            d_aux_v_pos[base + r] = vpos0 + r;
        }
    }
    if (h_smeta != nullptr && d_slot_meta != nullptr && tid < B * 8) {
        d_slot_meta[tid] = __hip_atomic_load(h_smeta + tid, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Wave 38B: 1-wave in-graph handoff from BatchMTP draft chain to verify (kills D2D + inter-graph H2D copyBuffers).
__global__ void __launch_bounds__(64) tf_ml5_w38_batch_chain_to_verify(
    int32_t* __restrict__ d_tok_ids, const int32_t* __restrict__ d_verify_ids,
    int32_t* __restrict__ d_batch_pos, const int32_t* __restrict__ d_aux_v_pos, int32_t n_rows) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < n_rows) {
        d_tok_ids[tid] = d_verify_ids[tid];
        d_batch_pos[tid] = d_aux_v_pos[tid];
    }
}

}  // extern "C"
