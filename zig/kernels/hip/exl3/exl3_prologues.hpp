#pragma once

// Fused EXL3 prologues/epilogues: GDN gnorm+rot, QSA attn-gate+rot, general [add+]RMS+rot_group, MoE combine+HC.

#include "exl3/exl3_m24_common.hpp"

namespace {

using namespace tf::exl3;

constexpr int kProMaxGroup = 4;

struct Exl3RmsRotGroupArgs {
    void* x;
    const void* residual;
    const float* weight;
    const __half* suh[kProMaxGroup];
    __half* xh[kProMaxGroup];
    int count;
    int kind;
    int M;
    int K;
    float eps;
    int m0;
};

struct Exl3GnormRotArgs {
    const float* y;
    const float* weight;
    const void* z;
    const __half* suh;
    __half* xh;
    int kind;
    int M;
    int heads;
    float eps;
    int sigmoid_gate;
    int m0;
};

struct Exl3AttnGateRotArgs {
    const float* att;
    const void* qg;
    const __half* suh;
    __half* xh;
    int kind;
    int M;
    int heads;
    int d;
    int rows_major;
    int m0;
};

struct Exl3MoeCombineHcArgs {
    const void* y;
    int y_kind;
    const float* wts;
    const void* shared;
    void* h;
    const void* inject;
    float* part_sq;
    int kind;
    int M;
    int top_k;
    int wts_stride;
    int D;
    int streams;
    int m0;
    int shared_kind;  // 0: fp32 (default), 2: bf16
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3HcBranchSqArgs {
    void* h;
    const void* branch;
    const void* inject;
    float* part_sq;
    int kind;
    int M;
    int D;
    int streams;
    int m0;
    int h_row_stride;
    int h_stream_stride;
};

__device__ __forceinline__ void gnorm_rot_in_body(const Exl3GnormRotArgs& a) {
    __shared__ float tmp[4][128];
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int head = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    if (head >= a.heads || row >= a.M) return;

    const long long base = (static_cast<long long>(row) * a.heads + head) * 128;
    float v[4];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane + 32 * j;
        v[j] = a.y[base + i];
        sum += v[j] * v[j];
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
    const float inv = rsqrtf(__shfl(sum, 0, 32) / 128.f + a.eps);

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = lane + 32 * j;
        float val = v[j] * inv;
        if (a.weight != nullptr) val *= a.weight[i];
        const float zv = load(a.z, a.kind, base + i);
        const float gate = a.sigmoid_gate ? sigmoid(zv) : silu(zv);
        tmp[wave][i] = rounded(val * rounded(gate, a.kind), a.kind);
    }
    __builtin_amdgcn_wave_barrier();

    const int col = head * 128 + 4 * lane;
    float sv[4];
    load4_f16(a.suh, col, sv);
    const f32x4 u4 = *reinterpret_cast<const f32x4*>(&tmp[wave][4 * lane]);
    float r[4] = {u4[0] * sv[0], u4[1] * sv[1], u4[2] * sv[2], u4[3] * sv[3]};
    fwht128(r, lane);
    float o4[4] = {r[0] * kHadScale, r[1] * kHadScale, r[2] * kHadScale, r[3] * kHadScale};
    store4_f16(a.xh, base + 4 * lane, o4);
}

__device__ __forceinline__ void attn_gate_rot_in_body(const Exl3AttnGateRotArgs& a) {
    const int blk = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    const int width = a.heads * a.d;
    if (blk * 128 >= width || row >= a.M) return;

    const int k = blk * 128 + 4 * lane;
    const int h = k / a.d;
    const int j0 = k % a.d;
    const long long att_at = a.rows_major
                                 ? (static_cast<long long>(row) * width + k)
                                 : ((static_cast<long long>(h) * a.M + row) * a.d + j0);
    const long long qg_at = (static_cast<long long>(row) * a.heads + h) * (2 * a.d) + a.d + j0;

    float av[4], gv[4], sv[4];
    load4(a.att, 0, att_at, av);
    load4(a.qg, a.kind, qg_at, gv);
    load4_f16(a.suh, k, sv);
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = rounded(av[q] * sigmoid(gv[q]), a.kind) * sv[q];
    fwht128(v, lane);
    float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
    store4_f16(a.xh, static_cast<long long>(row) * width + k, o4);
}

}  // namespace

// Fused GDN per-head (width 128) RMSNorm + silu/sigmoid gate + EXL3 rot_in matching gnorm_out + rot_in.
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_gnorm_rot_in(const Exl3GnormRotArgs a) {
    gnorm_rot_in_body(a);
}

// Fused QSA attention gate (att * sigmoid(qg_gate)) + EXL3 rot_in matching attn_gate + rot_in (d % 128 == 0).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_attn_gate_rot_in(const Exl3AttnGateRotArgs a) {
    attn_gate_rot_in_body(a);
}

// General fused [residual add +] RMSNorm + multi-output EXL3 rot_in_group (K <= 8192, K % 128 == 0).
extern "C" __global__ void __launch_bounds__(256)
tf_exl3_rms_rot_in_group(const Exl3RmsRotGroupArgs a) {
    __shared__ float row_v[8192];
    __shared__ float inv_s;
    const int row = a.m0 + static_cast<int>(blockIdx.x);
    if (row >= a.M) return;

    const int tid = threadIdx.x;
    const long long base = static_cast<long long>(row) * a.K;
    for (int i = tid; i < a.K; i += 256) {
        float val = load(a.x, a.kind, base + i);
        if (a.residual != nullptr) {
            val = rounded(val + load(a.residual, a.kind, base + i), a.kind);
            store(a.x, a.kind, base + i, val);
        }
        row_v[i] = val;
    }
    lds_barrier();

    if (tid < 32) {
        float sum = 0.f;
        for (int i = tid; i < a.K; i += 32) sum += row_v[i] * row_v[i];
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) sum += __shfl_xor(sum, mask, 32);
        if (tid == 0) inv_s = rsqrtf(sum / static_cast<float>(a.K) + a.eps);
    }
    lds_barrier();

    const float inv = inv_s;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int nblks = a.K >> 7;
    for (int blk = wave; blk < nblks; blk += 8) {
        const int k = blk * 128 + 4 * lane;
        const f32x4 u4 = *reinterpret_cast<const f32x4*>(&row_v[k]);
        float xv[4];
        if (a.weight != nullptr) {
            const f32x4 w4 = *gl(reinterpret_cast<const f32x4*>(a.weight + k));
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = rounded((u4[j] * inv) * w4[j], a.kind);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) xv[j] = rounded(u4[j] * inv, a.kind);
        }
#pragma unroll
        for (int m = 0; m < kProMaxGroup; ++m) {
            if (m >= a.count) break;
            float sv[4];
            load4_f16(a.suh[m], k, sv);
            float v[4] = {xv[0] * sv[0], xv[1] * sv[1], xv[2] * sv[2], xv[3] * sv[3]};
            fwht128(v, lane);
            float o4[4] = {v[0] * kHadScale, v[1] * kHadScale, v[2] * kHadScale, v[3] * kHadScale};
            store4_f16(a.xh[m], base + k, o4);
        }
    }
}

// Exact 8-lane XOR tree matching flashnext/streams.hpp fn_norm_sum32 (4 floats per wave -> up to 32 per row).
__device__ __forceinline__ void emit_fn_norm_sq(float* part_sq, long long row, int s, int streams, int nb_h, int nb,
                                                int lane, float s0, float s1, float s2, float s3) {
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        s0 += __shfl_xor(s0, mask, 32);
        s1 += __shfl_xor(s1, mask, 32);
        s2 += __shfl_xor(s2, mask, 32);
        s3 += __shfl_xor(s3, mask, 32);
    }
    if ((lane & 7) == 0) {
        part_sq[(row * streams + s) * nb_h + nb * 4 + (lane >> 3)] = (s0 + s2) + (s1 + s3);
    }
}

// Post-MoE fused combine (routed + shared) + HC write + exact fn_norm_sum32 part_sq (stride-1024).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_moe_combine_hc(const Exl3MoeCombineHcArgs a) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    const int nb_1k = min(a.D, 1024) >> 7;
    if (nb >= nb_1k || row >= a.M) return;

    const int nb_h = nb_1k * 4;
    const long long base_w = static_cast<long long>(row) * a.wts_stride;
    const long long base_p = static_cast<long long>(row) * a.top_k;
    const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.D);
    const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.D);
    const long long row_h = static_cast<long long>(row) * h_rs;

    auto combine_at = [&](int col, float (&b4)[4]) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int k = 0; k < a.top_k; ++k) {
            const float w = a.wts[base_w + k];
            float yv[4];
            if (a.y_kind == 2) {
                const u32x2 u = __builtin_nontemporal_load(
                    gl(reinterpret_cast<const u32x2*>(static_cast<const uint16_t*>(a.y) + (base_p + k) * a.D + col)));
                yv[0] = __uint_as_float((u[0] & 0xffffu) << 16);
                yv[1] = __uint_as_float(u[0] & 0xffff0000u);
                yv[2] = __uint_as_float((u[1] & 0xffffu) << 16);
                yv[3] = __uint_as_float(u[1] & 0xffff0000u);
            } else {
                load4(a.y, a.y_kind, (base_p + k) * a.D + col, yv);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += yv[j] * w;
        }
        if (a.shared != nullptr) {
            const float sw = (a.wts_stride > a.top_k) ? a.wts[base_w + a.top_k] : 1.f;
            float sh[4];
            load4(a.shared, a.shared_kind, static_cast<long long>(row) * a.D + col, sh);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[j] += sh[j] * sw;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) b4[j] = rounded(acc[j], a.kind);
    };

    auto update_stream = [&](int s, int col, const float (&b4)[4], float& s0, float& s1, float& s2, float& s3) {
        const long long hat = row_h + static_cast<long long>(s) * h_ss + col;
        float h4[4], hn[4];
        load4(a.h, a.kind, hat, h4);
        const float inj = (a.inject != nullptr) ? load(a.inject, a.kind, static_cast<long long>(row) * a.streams + s) : 1.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float add = (a.inject != nullptr) ? rounded(b4[j] * inj, a.kind) : b4[j];
            hn[j] = rounded(h4[j] + add, a.kind);
        }
        store4_out(a.h, a.kind, hat, hn);
        s0 += hn[0] * hn[0];
        s1 += hn[1] * hn[1];
        s2 += hn[2] * hn[2];
        s3 += hn[3] * hn[3];
    };

    if (a.streams == 4) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        for (int c_base = nb * 128; c_base < a.D; c_base += 1024) {
            const int col = c_base + 4 * lane;
            float br[4];
            combine_at(col, br);
            update_stream(0, col, br, a0, a1, a2, a3);
            update_stream(1, col, br, b0, b1, b2, b3);
            update_stream(2, col, br, c0, c1, c2, c3);
            update_stream(3, col, br, d0, d1, d2, d3);
        }
        if (a.part_sq != nullptr) {
            emit_fn_norm_sq(a.part_sq, row, 0, 4, nb_h, nb, lane, a0, a1, a2, a3);
            emit_fn_norm_sq(a.part_sq, row, 1, 4, nb_h, nb, lane, b0, b1, b2, b3);
            emit_fn_norm_sq(a.part_sq, row, 2, 4, nb_h, nb, lane, c0, c1, c2, c3);
            emit_fn_norm_sq(a.part_sq, row, 3, 4, nb_h, nb, lane, d0, d1, d2, d3);
        }
    } else {
        for (int s = 0; s < a.streams; ++s) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c_base = nb * 128; c_base < a.D; c_base += 1024) {
                const int col = c_base + 4 * lane;
                float br[4];
                combine_at(col, br);
                update_stream(s, col, br, s0, s1, s2, s3);
            }
            if (a.part_sq != nullptr) emit_fn_norm_sq(a.part_sq, row, s, a.streams, nb_h, nb, lane, s0, s1, s2, s3);
        }
    }
}

// Coalesced HC branch add (optional) + exact fn_norm_sum32 part_sq (stride-1024, bit-identical to fn_hc_norm).
extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_branch_sq(const Exl3HcBranchSqArgs a) {
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb = static_cast<int>(blockIdx.x) * 4 + wave;
    const int row = a.m0 + static_cast<int>(blockIdx.y);
    const int nb_1k = min(a.D, 1024) >> 7;
    if (nb >= nb_1k || row >= a.M) return;

    const int nb_h = nb_1k * 4;
    const int h_rs = (a.h_row_stride > 0) ? a.h_row_stride : (a.streams * a.D);
    const long long h_ss = static_cast<long long>((a.h_stream_stride > 0) ? a.h_stream_stride : a.D);
    const long long row_h = static_cast<long long>(row) * h_rs;

    auto step_stream = [&](int s, int col, const float (&b4)[4], float& s0, float& s1, float& s2, float& s3) {
        const long long hat = row_h + static_cast<long long>(s) * h_ss + col;
        float h4[4];
        load4(a.h, a.kind, hat, h4);
        if (a.branch != nullptr) {
            const float inj = (a.inject != nullptr) ? load(a.inject, a.kind, static_cast<long long>(row) * a.streams + s) : 1.f;
            float hn[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float add = (a.inject != nullptr) ? rounded(b4[j] * inj, a.kind) : b4[j];
                hn[j] = rounded(h4[j] + add, a.kind);
            }
            store4_out(a.h, a.kind, hat, hn);
            s0 += hn[0] * hn[0];
            s1 += hn[1] * hn[1];
            s2 += hn[2] * hn[2];
            s3 += hn[3] * hn[3];
        } else {
            s0 += h4[0] * h4[0];
            s1 += h4[1] * h4[1];
            s2 += h4[2] * h4[2];
            s3 += h4[3] * h4[3];
        }
    };

    if (a.streams == 4) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        for (int c_base = nb * 128; c_base < a.D; c_base += 1024) {
            const int col = c_base + 4 * lane;
            float br[4] = {0.f, 0.f, 0.f, 0.f};
            if (a.branch != nullptr) load4(a.branch, a.kind, static_cast<long long>(row) * a.D + col, br);
            step_stream(0, col, br, a0, a1, a2, a3);
            step_stream(1, col, br, b0, b1, b2, b3);
            step_stream(2, col, br, c0, c1, c2, c3);
            step_stream(3, col, br, d0, d1, d2, d3);
        }
        emit_fn_norm_sq(a.part_sq, row, 0, 4, nb_h, nb, lane, a0, a1, a2, a3);
        emit_fn_norm_sq(a.part_sq, row, 1, 4, nb_h, nb, lane, b0, b1, b2, b3);
        emit_fn_norm_sq(a.part_sq, row, 2, 4, nb_h, nb, lane, c0, c1, c2, c3);
        emit_fn_norm_sq(a.part_sq, row, 3, 4, nb_h, nb, lane, d0, d1, d2, d3);
    } else {
        for (int s = 0; s < a.streams; ++s) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
            for (int c_base = nb * 128; c_base < a.D; c_base += 1024) {
                const int col = c_base + 4 * lane;
                float br[4] = {0.f, 0.f, 0.f, 0.f};
                if (a.branch != nullptr) load4(a.branch, a.kind, static_cast<long long>(row) * a.D + col, br);
                step_stream(s, col, br, s0, s1, s2, s3);
            }
            emit_fn_norm_sq(a.part_sq, row, s, a.streams, nb_h, nb, lane, s0, s1, s2, s3);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_exl3_hc_embed_sq(const uint16_t* table, const int* ids, uint16_t* h, float* part_sq,
                     int streams, int hidden, int row_stride, int stream_stride, int row0) {
    const int lane = threadIdx.x & 31;
    const int nb = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int nb_1k = min(hidden, 1024) >> 7;
    if (nb >= nb_1k) return;
    const int nb_h = nb_1k * 4;
    const long long row = row0 + static_cast<int>(blockIdx.y);
    const long long id = ids[row * streams];
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int c_base = nb * 128; c_base < hidden; c_base += 1024) {
        const int col = c_base + 4 * lane;
        const u32x2 packed = *reinterpret_cast<const u32x2*>(table + id * hidden + col);
        const float v0 = __uint_as_float((packed[0] & 0xffffu) << 16);
        const float v1 = __uint_as_float(packed[0] & 0xffff0000u);
        const float v2 = __uint_as_float((packed[1] & 0xffffu) << 16);
        const float v3 = __uint_as_float(packed[1] & 0xffff0000u);
        s0 += v0 * v0;
        s1 += v1 * v1;
        s2 += v2 * v2;
        s3 += v3 * v3;
        uint16_t* dst = h + row * row_stride + col;
        for (int s = 0; s < streams; ++s) {
            *reinterpret_cast<u32x2*>(dst + static_cast<long long>(s) * stream_stride) = packed;
        }
    }
#pragma unroll
    for (int mask = 4; mask > 0; mask >>= 1) {
        s0 += __shfl_xor(s0, mask, 32);
        s1 += __shfl_xor(s1, mask, 32);
        s2 += __shfl_xor(s2, mask, 32);
        s3 += __shfl_xor(s3, mask, 32);
    }
    if ((lane & 7) == 0) {
        const float wsum = (s0 + s2) + (s1 + s3);
        const int slot = nb * 4 + (lane >> 3);
        for (int s = 0; s < streams; ++s) part_sq[(row * streams + s) * nb_h + slot] = wsum;
    }
}
