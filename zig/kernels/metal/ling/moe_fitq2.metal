// Ling-3.3 FITQ 2.0 (fq2p5 + plain8) grouped MoE Metal 3.2 and Metal 4 NAX kernels (zero-copy mmap, <=512).
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct LingFitq2RotArgs { uint rows, K, rot_in, x_stride; };
struct LingFitq2PackArgs { uint rows, topk, experts, max_active; };
struct LingFitq2MoeArgs { uint num_jobs, hidden, inter, topk; float limit; uint pad0, pad1, pad2; };
struct LingFitq2MoeCombArgs { uint rows, hidden, topk, has_shared, num_experts; };

struct LingFitq2MoeJob {
    uint pair_offset, count, slabs_g_u_d, codes_g_u_d;
    float unit_g, unit_u, unit_d;
    uint rot_in_out;
    ulong gate_w_off, gate_s_off, gate_os_off;
    ulong up_w_off, up_s_off, up_os_off;
    ulong down_w_off, down_s_off, down_os_off;
};
static_assert(sizeof(LingFitq2MoeJob) == 104, "LingFitq2MoeJob ABI size mismatch");

#define FQ2_SLAB_PARAMS \
    device const uchar* slab0 [[buffer(8)]], device const uchar* slab1 [[buffer(9)]], \
    device const uchar* slab2 [[buffer(10)]], device const uchar* slab3 [[buffer(11)]], \
    device const uchar* slab4 [[buffer(12)]], device const uchar* slab5 [[buffer(13)]], \
    device const uchar* slab6 [[buffer(14)]], device const uchar* slab7 [[buffer(15)]]
#define FQ2_SLAB_ARGS slab0, slab1, slab2, slab3, slab4, slab5, slab6, slab7

constant uint fq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint fq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint fq2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float fq2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline half fq2_to_half(float v) { return half(clamp(v, -65504.0f, 65504.0f)); }
inline uint fq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float fq2_centre_val(uint code) { return (code == 15u) ? 128.0f : 22.5f; }
inline float fq2_scale(float acc, uint code, float unit, float s_row) { return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row); }
inline float fq2_root(uint b) {
    return (b == 128u) ? as_type<float>(0x413504F3u) : ((b == 256u) ? 16.0f : ((b == 512u) ? as_type<float>(0x41B504F3u) : 1.0f));
}
inline uint4 fq2_load_u32x4(const device uchar* p) { return *reinterpret_cast<const device packed_uint4*>(p); }
inline device const uchar* fq2_slab(
    uint s, device const uchar* s0, device const uchar* s1, device const uchar* s2, device const uchar* s3,
    device const uchar* s4, device const uchar* s5, device const uchar* s6, device const uchar* s7
) {
    switch (s) {
        case 0u: return s0; case 1u: return s1; case 2u: return s2; case 3u: return s3;
        case 4u: return s4; case 5u: return s5; case 6u: return s6; default: return s7;
    }
}

// Fast 128-point Sylvester FWHT across 128 threads (5 simd-shuffle stages + 3 TG barriers).
inline float fq2_fwht128(float v, threadgroup float* sm, uint tid) {
    _Pragma("clang loop unroll(full)") for (uint h = 1u; h < 32u; h <<= 1) {
        const float mate = simd_shuffle_xor(v, ushort(h));
        v = ((tid & h) == 0u) ? (v + mate) : (mate - v);
    }
    sm[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m32 = sm[tid ^ 32u];
    v = ((tid & 32u) == 0u) ? (v + m32) : (m32 - v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sm[tid] = v; threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m64 = sm[tid ^ 64u];
    return ((tid & 64u) == 0u) ? (v + m64) : (m64 - v);
}

inline void fq2_fwht_gen(threadgroup float* x, uint b, uint tid) {
    for (uint h = 1u; h < b; h <<= 1) {
        for (uint p = tid; p < (b >> 1); p += 128u) {
            const uint j = 2u * h * (p / h) + (p % h);
            const float a = x[j], c = x[j + h];
            x[j] = a + c; x[j + h] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Specialized zero-branch coalesced fq2p5 (code 7: wc=20, ks=10, L=32, fam=q3) simd_shuffle decoder.
inline uint fq2_pick_c7(uint w_lo, uint w_hi, ushort sh_lo, ushort sh_hi, bool is_lo) {
    const uint a = simd_shuffle(w_lo, sh_lo), b = simd_shuffle(w_hi, sh_hi);
    return is_lo ? a : b;
}

inline uint4 fq2_decode_c7_words(
    uint w_lo, uint w_hi, ushort sh0_lo, ushort sh0_hi, bool lo0,
    ushort sh1_lo, ushort sh1_hi, bool lo1, ushort sh2_lo, ushort sh2_hi, bool lo2, uint r0, uint r0_inv
) {
    const uint w0 = fq2_pick_c7(w_lo, w_hi, sh0_lo, sh0_hi, lo0);
    const uint w1 = fq2_pick_c7(w_lo, w_hi, sh1_lo, sh1_hi, lo1);
    const uint w2 = fq2_pick_c7(w_lo, w_hi, sh2_lo, sh2_hi, lo2);
    const uint v0 = (w0 << r0) | (w1 >> r0_inv), v1 = (w1 << r0) | (w2 >> r0_inv);
    const uint x1 = (v0 << 10) | (v1 >> 22), x2 = (v0 << 20) | (v1 >> 12), x3 = (v0 << 30) | (v1 >> 2);
    return uint4(
        fq2_nib(v0 * fq2_k0[0]) + ((v0 * fq2_k1[0]) & 0x0F0F0F0Fu),
        fq2_nib(x1 * fq2_k0[1]) + ((x1 * fq2_k1[1]) & 0x0F0F0F0Fu),
        fq2_nib(x2 * fq2_k0[2]) + ((x2 * fq2_k1[2]) & 0x0F0F0F0Fu),
        fq2_nib(x3 * fq2_k0[3]) + ((x3 * fq2_k1[3]) & 0x0F0F0F0Fu)
    );
}

inline uint4 fq2_load_c7(const device uchar* w_base, uint n_dim, uint tk, uint tile_n, uint tid) {
    const uint rn = tid & 15u, half_base = tid & 16u;
    const device uint* gt = reinterpret_cast<const device uint*>(w_base) + (ulong(tk) * (n_dim >> 4) + tile_n) * 20u;
    const uint b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
    const uint j0 = b0 >> 5, r0 = b0 & 31u, j1 = (j0 == 19u) ? 0u : (j0 + 1u), j2 = (j1 == 19u) ? 0u : (j1 + 1u);
    return fq2_decode_c7_words(
        gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
        ushort(half_base | (j0 & 15u)), ushort(half_base | (j0 & 3u)), j0 < 16u,
        ushort(half_base | (j1 & 15u)), ushort(half_base | (j1 & 3u)), j1 < 16u,
        ushort(half_base | (j2 & 15u)), ushort(half_base | (j2 & 3u)), j2 < 16u, r0, 32u - r0
    );
}

inline uint4 fq2_load_row16_any(const device uchar* w_base, uint code, uint n_dim, uint k_dim, uint tk, uint tile_n, uint tid) {
    if (code == 15u) return fq2_load_u32x4(w_base + ulong((tile_n << 4) + (tid & 15u)) * k_dim + ulong(tk) * 16u);
    return fq2_load_c7(w_base, n_dim, tk, tile_n, tid);
}

inline float fq2_dot16_h(half4 q0, half4 q1, half4 q2, half4 q3, device const half* xp, float acc) {
    const device half4* x4 = reinterpret_cast<const device half4*>(xp);
    const float4 s = fma(float4(q3), float4(x4[3]), fma(float4(q2), float4(x4[2]), fma(float4(q1), float4(x4[1]), float4(q0) * float4(x4[0]))));
    return acc + ((s.x + s.y) + (s.z + s.w));
}

inline float fq2_dot16_h16(half4 q0, half4 q1, half4 q2, half4 q3, device const half* xp, float acc) {
    const device half4* x4 = reinterpret_cast<const device half4*>(xp);
    const half4 s = fma(q3, x4[3], fma(q2, x4[2], fma(q1, x4[1], q0 * x4[0])));
    return acc + ((float(s.x) + float(s.y)) + (float(s.z) + float(s.w)));
}

// Input rotation: BF16 -> FP16 (sign_in + FWHT / sqrt(rot_in)); grid (K / rot_in, rows, 1), tg 128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fitq2_rot_in_bf16(
    device const bfloat* x [[buffer(0)]], device const uint* sign_in [[buffer(1)]],
    device half* y [[buffer(2)]], constant LingFitq2RotArgs& a [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    if (tg.y >= a.rows || a.K == 0u || a.rot_in == 0u || (a.K % a.rot_in) != 0u) return;
    const uint col = tg.x * a.rot_in;
    if (col >= a.K) return;
    const ulong x_off = ulong(tg.y) * a.x_stride + col, y_off = ulong(tg.y) * a.K + col;
    if (a.rot_in == 128u) {
        threadgroup float sm[128];
        const float v = fq2_neg(float(x[x_off + tid]), fq2_sign(sign_in, col + tid));
        y[y_off + tid] = fq2_to_half(fq2_fwht128(v, sm, tid) * (1.0f / fq2_root(128u)));
        return;
    }
    if (a.rot_in == 1u) { if (tid == 0u) y[y_off] = fq2_to_half(float(x[x_off])); return; }
    threadgroup float sm[512];
    const float root = fq2_root(a.rot_in);
    for (uint j = tid; j < a.rot_in; j += 128u) sm[j] = fq2_neg(float(x[x_off + j]), fq2_sign(sign_in, col + j));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fq2_fwht_gen(sm, a.rot_in, tid);
    for (uint j = tid; j < a.rot_in; j += 128u) y[y_off + j] = fq2_to_half(sm[j] / root);
}

// GPU-side 512-expert FITQ 2.0 MoE job packer (1 tg of 256 threads, supports experts <= 512).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_fitq2_moe_pack(
    device const uint* pick [[buffer(0)]], device const LingFitq2MoeJob* pinned_jobs [[buffer(1)]],
    device LingFitq2MoeJob* out_jobs [[buffer(2)]], device uint* out_pairs [[buffer(3)]],
    constant LingFitq2PackArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
    const uint total = a.rows * a.topk, e0 = t, e1 = t + 256u;
    const bool h0 = (e0 < a.experts), h1 = (e1 < a.experts);
    uint c0 = 0u, c1 = 0u;
    if (h0 || h1) {
        for (uint p = 0u; p < total; ++p) {
            const uint ep = pick[p];
            if (h0 && ep == e0) c0 += 1u;
            if (h1 && ep == e1) c1 += 1u;
        }
    }
    const uint a0 = (c0 > 0u) ? 1u : 0u, a1 = (c1 > 0u) ? 1u : 0u;
    const uint sg_c0 = simd_prefix_exclusive_sum(c0), sg_a0 = simd_prefix_exclusive_sum(a0);
    const uint sg_c1 = simd_prefix_exclusive_sum(c1), sg_a1 = simd_prefix_exclusive_sum(a1);
    threadgroup uint sg_cnt0[8], sg_act0[8], sg_cnt1[8], sg_act1[8];
    if (lane == 31u) { sg_cnt0[sg] = sg_c0 + c0; sg_act0[sg] = sg_a0 + a0; sg_cnt1[sg] = sg_c1 + c1; sg_act1[sg] = sg_a1 + a1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base_c0 = 0u, base_a0 = 0u, tot_c0 = 0u, tot_a0 = 0u;
    for (uint i = 0u; i < 8u; ++i) { if (i < sg) { base_c0 += sg_cnt0[i]; base_a0 += sg_act0[i]; } tot_c0 += sg_cnt0[i]; tot_a0 += sg_act0[i]; }
    uint base_c1 = tot_c0, base_a1 = tot_a0, tot_a = tot_a0;
    for (uint i = 0u; i < 8u; ++i) { if (i < sg) { base_c1 += sg_cnt1[i]; base_a1 += sg_act1[i]; } tot_a += sg_act1[i]; }
    const uint pair_off0 = base_c0 + sg_c0, job_idx0 = base_a0 + sg_a0;
    const uint pair_off1 = base_c1 + sg_c1, job_idx1 = base_a1 + sg_a1;
    if (c0 > 0u) { LingFitq2MoeJob jb = pinned_jobs[e0]; jb.pair_offset = pair_off0; jb.count = c0; out_jobs[job_idx0] = jb; }
    if (c1 > 0u) { LingFitq2MoeJob jb = pinned_jobs[e1]; jb.pair_offset = pair_off1; jb.count = c1; out_jobs[job_idx1] = jb; }
    if (c0 > 0u || c1 > 0u) {
        uint k0 = 0u, k1 = 0u;
        for (uint p = 0u; p < total; ++p) {
            const uint ep = pick[p];
            if (c0 > 0u && ep == e0) { out_pairs[pair_off0 + k0] = ((p / a.topk) << 16) | (p & 0xFFFFu); k0 += 1u; }
            else if (c1 > 0u && ep == e1) { out_pairs[pair_off1 + k1] = ((p / a.topk) << 16) | (p & 0xFFFFu); k1 += 1u; }
        }
    }
    for (uint j = tot_a + t; j < a.max_active; j += 256u) out_jobs[j].count = 0u;
}

// Unified 32-row x 8-K-lane Metal 3.2 Stage 1 for gate/up (IsGu=true) and down (IsGu=false).
template <uint Code, bool Row1, bool IsGu>
inline void ling_fq2_moe_stage1_code(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, LingFitq2MoeJob job,
    uint n_dim, uint k_dim, uint tile_n0, uint which, uint tid, threadgroup float (&red)[8][32]
) {
    const uint k_lane = tid >> 5, lane = tid & 31u, n_sub = lane >> 4, local_r = lane & 15u;
    const uint tile_n = tile_n0 + n_sub, row = (tile_n0 << 4) + lane, k_tiles = k_dim >> 4, half_base = tid & 16u;
    const half hc = half(centre);
    const ulong n_tiles = n_dim >> 4;
    const uint c7_b0 = (local_r == 0u) ? 618u : (40u * local_r - 22u);
    const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
    const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u), c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
    const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
    const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
    const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
    const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;
    const uint m_lim = (Row1 || job.count == 1u) ? 1u : job.count;
    for (uint m0 = 0u; m0 < m_lim; m0 += 4u) {
        const uint nm = (Row1 || job.count == 1u) ? 1u : min(4u, m_lim - m0);
        const uint pk0 = pairs[job.pair_offset + m0];
        const uint pk1 = (nm > 1u) ? pairs[job.pair_offset + m0 + 1u] : pk0;
        const uint pk2 = (nm > 2u) ? pairs[job.pair_offset + m0 + 2u] : pk0;
        const uint pk3 = (nm > 3u) ? pairs[job.pair_offset + m0 + 3u] : pk0;
        device const half* xp0 = x_in + ulong(IsGu ? (pk0 >> 16) : (pk0 & 0xFFFFu)) * k_dim;
        device const half* xp1 = x_in + ulong(IsGu ? (pk1 >> 16) : (pk1 & 0xFFFFu)) * k_dim;
        device const half* xp2 = x_in + ulong(IsGu ? (pk2 >> 16) : (pk2 & 0xFFFFu)) * k_dim;
        device const half* xp3 = x_in + ulong(IsGu ? (pk3 >> 16) : (pk3 & 0xFFFFu)) * k_dim;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        if (Code == 7u) {
            const ulong k_step = n_tiles * 20u * 8u;
            const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(k_lane) * n_tiles + tile_n) * 20u;
            uint wlo_c = (k_lane < k_tiles) ? gt[local_r] : 0u;
            uint whi_c = (k_lane < k_tiles && local_r < 4u) ? gt[16u + local_r] : 0u;
            for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
                const device uint* gt_n = gt + k_step;
                const bool has_n = (tk + 8u < k_tiles);
                const uint wlo_n = has_n ? gt_n[local_r] : 0u;
                const uint whi_n = (has_n && local_r < 4u) ? gt_n[16u + local_r] : 0u;
                const uint4 q = fq2_decode_c7_words(
                    wlo_c, whi_c, sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
                const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
                const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
                const ulong ko = ulong(tk) * 16u;
                if (IsGu) {
                    a0 = fq2_dot16_h16(q0, q1, q2, q3, xp0 + ko, a0);
                    if (nm > 1u) a1 = fq2_dot16_h16(q0, q1, q2, q3, xp1 + ko, a1);
                    if (nm > 2u) a2 = fq2_dot16_h16(q0, q1, q2, q3, xp2 + ko, a2);
                    if (nm > 3u) a3 = fq2_dot16_h16(q0, q1, q2, q3, xp3 + ko, a3);
                } else {
                    a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
                    if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
                    if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
                    if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
                }
                wlo_c = wlo_n; whi_c = whi_n; gt = gt_n;
            }
        } else {
            for (uint tk = k_lane; tk < k_tiles; tk += 8u) {
                const uint4 q = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
                const half4 q0 = half4(as_type<uchar4>(q.x)) - hc, q1 = half4(as_type<uchar4>(q.y)) - hc;
                const half4 q2 = half4(as_type<uchar4>(q.z)) - hc, q3 = half4(as_type<uchar4>(q.w)) - hc;
                const ulong ko = ulong(tk) * 16u;
                a0 = fq2_dot16_h(q0, q1, q2, q3, xp0 + ko, a0);
                if (nm > 1u) a1 = fq2_dot16_h(q0, q1, q2, q3, xp1 + ko, a1);
                if (nm > 2u) a2 = fq2_dot16_h(q0, q1, q2, q3, xp2 + ko, a2);
                if (nm > 3u) a3 = fq2_dot16_h(q0, q1, q2, q3, xp3 + ko, a3);
            }
        }
        for (uint m = 0u; m < nm; ++m) {
            const float v = (m == 0u) ? a0 : ((m == 1u) ? a1 : ((m == 2u) ? a2 : a3));
            const uint pm = (m == 0u) ? (pk0 & 0xFFFFu) : ((m == 1u) ? (pk1 & 0xFFFFu) : ((m == 2u) ? (pk2 & 0xFFFFu) : (pk3 & 0xFFFFu)));
            red[k_lane][lane] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (k_lane == 0u) {
                const float sum = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                                  ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
                part_out[(IsGu ? ulong(pm * 2u + which) : ulong(pm)) * n_dim + row] = sum;
            }
            if (m + 1u < nm || m0 + 4u < m_lim) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define LING_FQ2_MOE_GU_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const LingFitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant LingFitq2MoeArgs& a [[buffer(4)]], FQ2_SLAB_PARAMS, \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    const uint tile_n0 = tg.x << 1, j = tg.y, which = tg.z; \
    if ((a.inter & 31u) != 0u || (tile_n0 << 4) >= a.inter || j >= a.num_jobs || which > 1u) return; \
    const LingFitq2MoeJob job = jobs[j]; \
    if (job.count == 0u) return; \
    const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
    const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
    device const uchar* wb = fq2_slab(slab, FQ2_SLAB_ARGS) + ((which == 0u) ? job.gate_w_off : job.up_w_off); \
    threadgroup float red[8][32]; \
    ling_fq2_moe_stage1_code<CODE, ROW1, true>(wb, code, (CODE == 7u) ? 22.5f : fq2_centre_val(code), x_rot, pairs, part_gu, job, a.inter, a.hidden, tile_n0, which, tid, red); \
}

#define LING_FQ2_MOE_DN_KERNEL(NAME, CODE, ROW1) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const LingFitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant LingFitq2MoeArgs& a [[buffer(4)]], FQ2_SLAB_PARAMS, \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    const uint tile_n0 = tg.x << 1, j = tg.y; \
    if ((a.hidden & 31u) != 0u || (tile_n0 << 4) >= a.hidden || j >= a.num_jobs) return; \
    const LingFitq2MoeJob job = jobs[j]; \
    if (job.count == 0u) return; \
    const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
    device const uchar* dw = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, FQ2_SLAB_ARGS) + job.down_w_off; \
    threadgroup float red[8][32]; \
    ling_fq2_moe_stage1_code<CODE, ROW1, false>(dw, cd, (CODE == 7u) ? 22.5f : fq2_centre_val(cd), act_rot, pairs, part_dn, job, a.hidden, a.inter, tile_n0, 0u, tid, red); \
}

LING_FQ2_MOE_GU_KERNEL(tf_ling_fitq2_moe_gu_r1_c7, 7u, true)
LING_FQ2_MOE_GU_KERNEL(tf_ling_fitq2_moe_gu_m4_c7, 7u, false)
LING_FQ2_MOE_GU_KERNEL(tf_ling_fitq2_moe_gu_r1_any, 99u, true)
LING_FQ2_MOE_GU_KERNEL(tf_ling_fitq2_moe_gu_m4_any, 99u, false)
LING_FQ2_MOE_DN_KERNEL(tf_ling_fitq2_moe_dn_r1_c7, 7u, true)
LING_FQ2_MOE_DN_KERNEL(tf_ling_fitq2_moe_dn_m4_c7, 7u, false)
LING_FQ2_MOE_DN_KERNEL(tf_ling_fitq2_moe_dn_r1_any, 99u, true)
LING_FQ2_MOE_DN_KERNEL(tf_ling_fitq2_moe_dn_m4_any, 99u, false)
#undef LING_FQ2_MOE_GU_KERNEL
#undef LING_FQ2_MOE_DN_KERNEL

// Grouped MoE gate+up Stage 2 epilogue: scale + FWHT-128 + clamped SwiGLU + down_proj rot_in -> half act_rot.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fitq2_moe_gu_epilogue(
    device const float* part_gu [[buffer(0)]], device const LingFitq2MoeJob* jobs [[buffer(1)]],
    device const uint* pairs [[buffer(2)]], device half* act_rot [[buffer(3)]],
    device const uint* down_sign_in [[buffer(4)]], constant LingFitq2MoeArgs& a [[buffer(5)]],
    FQ2_SLAB_PARAMS, uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint first = tg.x * 128u, j = tg.y;
    if (first >= a.inter || j >= a.num_jobs) return;
    const LingFitq2MoeJob job = jobs[j];
    if (job.count == 0u) return;
    const uint cg = job.codes_g_u_d & 0xFFu, cu = (job.codes_g_u_d >> 8) & 0xFFu;
    const uint rot_out = (job.rot_in_out >> 16) & 0xFFFFu, rot_dn_in = job.rot_in_out & 0xFFFFu;
    device const uchar* sg_base = fq2_slab(job.slabs_g_u_d & 0xFFu, FQ2_SLAB_ARGS);
    device const uchar* su_base = fq2_slab((job.slabs_g_u_d >> 8) & 0xFFu, FQ2_SLAB_ARGS);
    const uint row = first + tid;
    const float sr_g = reinterpret_cast<device const float*>(sg_base + job.gate_s_off)[row];
    const float sr_u = reinterpret_cast<device const float*>(su_base + job.up_s_off)[row];
    const uint sgn_go = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(sg_base + job.gate_os_off), row) : 0u;
    const uint sgn_uo = (rot_out == 128u) ? fq2_sign(reinterpret_cast<device const uint*>(su_base + job.up_os_off), row) : 0u;
    const uint sgn_di = (rot_dn_in == 128u) ? fq2_sign(down_sign_in, row) : 0u;
    const float inv_r = 1.0f / fq2_root(128u);
    threadgroup float sm[128];
    for (uint m = 0u; m < job.count; ++m) {
        const uint p = pairs[job.pair_offset + m] & 0xFFFFu;
        float vg = fq2_scale(part_gu[ulong(p * 2u) * a.inter + row], cg, job.unit_g, sr_g);
        float vu = fq2_scale(part_gu[ulong(p * 2u + 1u) * a.inter + row], cu, job.unit_u, sr_u);
        if (rot_out == 128u) {
            vg = fq2_neg(fq2_fwht128(vg, sm, tid) * inv_r, sgn_go);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            vu = fq2_neg(fq2_fwht128(vu, sm, tid) * inv_r, sgn_uo);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float gv = float(bfloat(vg));
        float uv = float(bfloat(vu));
        const float ex = precise::exp(-abs(gv));
        float silu = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
        if (a.limit > 0.0f) { silu = min(silu, a.limit); uv = clamp(uv, -a.limit, a.limit); }
        const float act_bf = float(bfloat(silu * uv));
        float out_v = act_bf;
        if (rot_dn_in == 128u) {
            out_v = fq2_fwht128(fq2_neg(act_bf, sgn_di), sm, tid) * inv_r;
            if (m + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        act_rot[ulong(p) * a.inter + row] = fq2_to_half(out_v);
    }
}

// Fused MoE down_proj Stage 2 epilogue + topk weighted combine + optional shared add -> BF16 delta.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_fitq2_moe_down_combine(
    device const float* part_dn [[buffer(0)]], device const uint* pick [[buffer(1)]],
    device const float* wts [[buffer(2)]], device const LingFitq2MoeJob* pinned_jobs [[buffer(3)]],
    device const bfloat* shared [[buffer(4)]], device bfloat* out [[buffer(5)]],
    constant LingFitq2MoeCombArgs& a [[buffer(6)]], FQ2_SLAB_PARAMS,
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    const uint first = tg.x * 128u, r = tg.y;
    if (first >= a.hidden || r >= a.rows) return;
    const uint row = first + tid;
    const float inv_r = 1.0f / fq2_root(128u);
    threadgroup float sm[128];
    float acc = 0.0f;
    for (uint k = 0u; k < a.topk; ++k) {
        const uint p = r * a.topk + k;
        const float w = wts[p];
        const uint eid = pick[p];
        if (w == 0.0f || eid >= a.num_experts) continue;
        const LingFitq2MoeJob job = pinned_jobs[eid];
        const uint cd = (job.codes_g_u_d >> 16) & 0xFFu, rot_out = (job.rot_in_out >> 16) & 0xFFFFu;
        device const uchar* sd_base = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, FQ2_SLAB_ARGS);
        const float sr_d = reinterpret_cast<device const float*>(sd_base + job.down_s_off)[row];
        float vd = fq2_scale(part_dn[ulong(p) * a.hidden + row], cd, job.unit_d, sr_d);
        if (rot_out == 128u) {
            const uint sgn_do = fq2_sign(reinterpret_cast<device const uint*>(sd_base + job.down_os_off), row);
            vd = fq2_neg(fq2_fwht128(vd, sm, tid) * inv_r, sgn_do);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc = fma(float(bfloat(vd)), w, acc);
    }
    float res = float(bfloat(acc));
    if (a.has_shared != 0u) res = float(bfloat(res + float(shared[ulong(r) * a.hidden + row])));
    out[ulong(r) * a.hidden + row] = bfloat(res);
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
inline void ling_nax_fq2_stage16_h(threadgroup half* dst, uint4 q4, half hc) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(as_type<uchar4>(q4.x)) - hc; d4[1] = half4(as_type<uchar4>(q4.y)) - hc;
    d4[2] = half4(as_type<uchar4>(q4.z)) - hc; d4[3] = half4(as_type<uchar4>(q4.w)) - hc;
}

// Double-buffered Metal 4 NAX BMx64x32 (BM=16 or 32) grouped MoE Stage 1 (prefill, rows > 16).
template <uint Code, bool IsGu, uint BM>
inline void ling_nax_fq2_moe_part_bm(
    device const uchar* wb, uint code, float centre, device const half* x_in,
    device const uint* pairs, device float* part_out, LingFitq2MoeJob job,
    uint n_dim, uint k_dim, uint n0, uint which, uint tid,
    threadgroup half (&sm_x)[2][32 * 32], threadgroup half (&sm_w)[2][64 * 32],
    threadgroup uint (&tg_r)[32], threadgroup uint (&tg_p)[32]
) {
    using namespace mpp::tensor_ops;
    const half hc = half(centre);
    const uint groups = k_dim >> 5, col_half = tid >> 6;
    const uint tile_n = (n0 >> 4) + ((tid >> 4) & 3u), wrow = tid & 63u, rn = tid & 15u, half_base = tid & 16u;
    const ulong n_tiles = n_dim >> 4;
    const uint c7_b0 = (rn == 0u) ? 618u : (40u * rn - 22u);
    const uint c7_j0 = c7_b0 >> 5, c7_r0 = c7_b0 & 31u, c7_r0_inv = 32u - c7_r0;
    const uint c7_j1 = (c7_j0 == 19u) ? 0u : (c7_j0 + 1u), c7_j2 = (c7_j1 == 19u) ? 0u : (c7_j1 + 1u);
    const ushort sh0_lo = ushort(half_base | (c7_j0 & 15u)), sh0_hi = ushort(half_base | (c7_j0 & 3u));
    const ushort sh1_lo = ushort(half_base | (c7_j1 & 15u)), sh1_hi = ushort(half_base | (c7_j1 & 3u));
    const ushort sh2_lo = ushort(half_base | (c7_j2 & 15u)), sh2_hi = ushort(half_base | (c7_j2 & 3u));
    const bool lo0 = c7_j0 < 16u, lo1 = c7_j1 < 16u, lo2 = c7_j2 < 16u;

    constexpr auto desc = matmul2d_descriptor(BM, 64, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx0(sm_x[0], dextents<int32_t, 2>(32, BM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tx1(sm_x[1], dextents<int32_t, 2>(32, BM));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw0(sm_w[0], dextents<int32_t, 2>(32, 64));
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tw1(sm_w[1], dextents<int32_t, 2>(32, 64));
    const uint xr = (BM == 16u) ? (tid >> 3) : (tid >> 2), xc = (BM == 16u) ? ((tid & 7u) << 2) : ((tid & 3u) << 3);

    auto load_w_stage = [&](uint buf_i, uint tk) {
        uint4 qv;
        if constexpr (Code == 7u) {
            const device uint* gt = reinterpret_cast<const device uint*>(wb) + (ulong(tk) * n_tiles + tile_n) * 20u;
            qv = fq2_decode_c7_words(
                gt[rn], (rn < 4u) ? gt[16u + rn] : 0u,
                sh0_lo, sh0_hi, lo0, sh1_lo, sh1_hi, lo1, sh2_lo, sh2_hi, lo2, c7_r0, c7_r0_inv);
        } else {
            qv = fq2_load_row16_any(wb, code, n_dim, k_dim, tk, tile_n, tid);
        }
        ling_nax_fq2_stage16_h(sm_w[buf_i] + wrow * 32u + col_half * 16u, qv, hc);
    };

    for (uint m0 = 0u; m0 < job.count; m0 += BM) {
        const uint nm = min(BM, job.count - m0);
        if (tid < nm) {
            const uint pk = pairs[job.pair_offset + m0 + tid];
            tg_r[tid] = IsGu ? (pk >> 16) : (pk & 0xFFFFu);
            tg_p[tid] = pk & 0xFFFFu;
        }
        if (xr >= nm) {
            if constexpr (BM == 16u) {
                *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = half4(0);
                *reinterpret_cast<threadgroup half4*>(sm_x[1] + xr * 32u + xc) = half4(0);
            } else {
                *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(sm_x[1] + xr * 32u + xc) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto acc = op.template get_destination_cooperative_tensor<decltype(tx0), decltype(tw0), float>();
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        device const half* x_row = (xr < nm) ? (x_in + ulong(tg_r[xr]) * k_dim + xc) : nullptr;
        if (xr < nm) {
            if constexpr (BM == 16u) *reinterpret_cast<threadgroup half4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device half4*>(x_row);
            else *reinterpret_cast<threadgroup uint4*>(sm_x[0] + xr * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row);
        }
        load_w_stage(0u, col_half);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint g = 0u; g < groups; ++g) {
            const uint nxt = (g & 1u) ^ 1u;
            if (g + 1u < groups) {
                const uint gn = g + 1u;
                if (xr < nm) {
                    if constexpr (BM == 16u) *reinterpret_cast<threadgroup half4*>(sm_x[nxt] + xr * 32u + xc) = *reinterpret_cast<const device half4*>(x_row + gn * 32u);
                    else *reinterpret_cast<threadgroup uint4*>(sm_x[nxt] + xr * 32u + xc) = *reinterpret_cast<const device uint4*>(x_row + gn * 32u);
                }
                load_w_stage(nxt, 2u * gn + col_half);
            }
            if ((g & 1u) == 0u) op.run(tx0, tw0, acc); else op.run(tx1, tw1, acc);
            if (g + 1u < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        _Pragma("clang loop unroll(full)") for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (acc.is_valid_element(i)) {
                auto idx = acc.get_multidimensional_index(i);
                const uint r = uint(idx[1]), cc = n0 + uint(idx[0]);
                if (r < nm && cc < n_dim) part_out[(IsGu ? ulong(tg_p[r] * 2u + which) : ulong(tg_p[r])) * n_dim + cc] = acc[i];
            }
        }
        if (m0 + BM < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define LING_NAX_FQ2_MOE_GU_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* x_rot [[buffer(0)]], device const LingFitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_gu [[buffer(3)]], \
    constant LingFitq2MoeArgs& a [[buffer(4)]], FQ2_SLAB_PARAMS, \
    uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    const uint n0 = tg.x * 64u, j = tg.y, which = tg.z; \
    if (n0 >= a.inter || j >= a.num_jobs || which > 1u || (a.hidden & 31u) != 0u) return; \
    const LingFitq2MoeJob job = jobs[j]; \
    if (job.count == 0u) return; \
    const uint code = (which == 0u) ? (job.codes_g_u_d & 0xFFu) : ((job.codes_g_u_d >> 8) & 0xFFu); \
    const uint slab = (which == 0u) ? (job.slabs_g_u_d & 0xFFu) : ((job.slabs_g_u_d >> 8) & 0xFFu); \
    device const uchar* wb = fq2_slab(slab, FQ2_SLAB_ARGS) + ((which == 0u) ? job.gate_w_off : job.up_w_off); \
    alignas(16) threadgroup half sm_x[2][32 * 32], sm_w[2][64 * 32]; \
    threadgroup uint tg_r[32], tg_p[32]; \
    const float centre = (CODE == 7u) ? 22.5f : fq2_centre_val(code); \
    if (job.count <= 16u) ling_nax_fq2_moe_part_bm<CODE, true, 16u>(wb, code, centre, x_rot, pairs, part_gu, job, a.inter, a.hidden, n0, which, tid, sm_x, sm_w, tg_r, tg_p); \
    else ling_nax_fq2_moe_part_bm<CODE, true, 32u>(wb, code, centre, x_rot, pairs, part_gu, job, a.inter, a.hidden, n0, which, tid, sm_x, sm_w, tg_r, tg_p); \
}

#define LING_NAX_FQ2_MOE_DN_KERNEL(NAME, CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    device const half* act_rot [[buffer(0)]], device const LingFitq2MoeJob* jobs [[buffer(1)]], \
    device const uint* pairs [[buffer(2)]], device float* part_dn [[buffer(3)]], \
    constant LingFitq2MoeArgs& a [[buffer(4)]], FQ2_SLAB_PARAMS, \
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) { \
    const uint n0 = tg.x * 64u, j = tg.y; \
    if (n0 >= a.hidden || j >= a.num_jobs || (a.inter & 31u) != 0u) return; \
    const LingFitq2MoeJob job = jobs[j]; \
    if (job.count == 0u) return; \
    const uint cd = (job.codes_g_u_d >> 16) & 0xFFu; \
    device const uchar* dw = fq2_slab((job.slabs_g_u_d >> 16) & 0xFFu, FQ2_SLAB_ARGS) + job.down_w_off; \
    alignas(16) threadgroup half sm_x[2][32 * 32], sm_w[2][64 * 32]; \
    threadgroup uint tg_r[32], tg_p[32]; \
    const float centre = (CODE == 7u) ? 22.5f : fq2_centre_val(cd); \
    if (job.count <= 16u) ling_nax_fq2_moe_part_bm<CODE, false, 16u>(dw, cd, centre, act_rot, pairs, part_dn, job, a.hidden, a.inter, n0, 0u, tid, sm_x, sm_w, tg_r, tg_p); \
    else ling_nax_fq2_moe_part_bm<CODE, false, 32u>(dw, cd, centre, act_rot, pairs, part_dn, job, a.hidden, a.inter, n0, 0u, tid, sm_x, sm_w, tg_r, tg_p); \
}

LING_NAX_FQ2_MOE_GU_KERNEL(tf_ling_nax_fitq2_moe_gu_part_c7, 7u)
LING_NAX_FQ2_MOE_GU_KERNEL(tf_ling_nax_fitq2_moe_gu_part_any, 99u)
LING_NAX_FQ2_MOE_DN_KERNEL(tf_ling_nax_fitq2_moe_dn_part_c7, 7u)
LING_NAX_FQ2_MOE_DN_KERNEL(tf_ling_nax_fitq2_moe_dn_part_any, 99u)
#undef LING_NAX_FQ2_MOE_GU_KERNEL
#undef LING_NAX_FQ2_MOE_DN_KERNEL
#endif
#undef FQ2_SLAB_PARAMS
#undef FQ2_SLAB_ARGS
