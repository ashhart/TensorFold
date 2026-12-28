#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

// FITQ 2.0 Metal kernels (codes 0..15, [K/16, N/16, W] tiles, FP32 s_row, row-invariant FP32 sums).

struct tf_fitq2_desc {
    ulong payload_off;   // byte offset into shared weights buffer
    ulong s_row_off;     // byte offset to float[n]
    ulong sign_in_off;   // byte offset to uint[(k+31)/32]
    ulong sign_out_off;  // byte offset to uint[(n+31)/32]
    uint n;
    uint k;
    uint code;           // 0..15
    uint rot_in;         // 1, 128, 256, 512
    uint rot_out;        // 1, 128, 256, 512
    float unit;          // 1.0 for plain8
    uint flags;          // bit 0: input already rotated FP32; bit 1: per-(token,slot) input
    uint pad;
};

struct tf_fitq2_call {
    uint tokens;
    uint topk;
    uint num_experts;
    uint desc_base;      // base index in descriptors array
    uint desc_stride;    // stride between expert descriptors (usually 1)
    uint up_desc_base;   // for fused gate_up_swiglu: up_proj base index
    uint x_stride;       // input row stride in elements (usually k)
    uint y_stride;       // output row stride in elements (usually n)
};

struct tf_fitq2_rot_call {
    uint tokens;
    uint k;
    uint rot_in;
    uint x_stride;
};

struct tf_fitq2_mix_call {
    uint hidden;
    uint topk;
    uint tokens;
    uint pad;
};

static_assert(sizeof(tf_fitq2_desc) == 64, "tf_fitq2_desc ABI size mismatch");
static_assert(sizeof(tf_fitq2_call) == 32, "tf_fitq2_call ABI size mismatch");
static_assert(sizeof(tf_fitq2_rot_call) == 16, "tf_fitq2_rot_call ABI size mismatch");
static_assert(sizeof(tf_fitq2_mix_call) == 16, "tf_fitq2_mix_call ABI size mismatch");

// FITQ 2.0 code tables for enum indices 0..14 (trellis) and 15 (plain8).
constant uint tf_fitq2_words[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 24u, 28u, 32u, 36u, 40u, 44u, 48u};
constant uint tf_fitq2_wc[15] = {4u, 6u, 8u, 10u, 12u, 14u, 16u, 20u, 16u, 12u, 16u, 20u, 16u, 12u, 16u};
constant uint tf_fitq2_ks[15] = {8u, 12u, 8u, 10u, 12u, 7u, 8u, 10u, 8u, 6u, 8u, 10u, 8u, 6u, 8u};
constant uint tf_fitq2_fbits[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 1u, 2u, 2u, 2u, 3u, 4u, 4u};
constant uint tf_fitq2_sc[15] = {1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 4u, 3u, 3u};
constant uint tf_fitq2_delta[15] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 8u, 4u, 4u, 4u, 7u, 4u, 4u};
constant float tf_fitq2_centre[16] = {
    1.5f, 1.0f, 7.5f, 15.0f, 15.0f, 15.0f, 22.5f, 22.5f,
    19.0f, 21.0f, 28.5f, 28.5f, 114.5f, 97.5f, 120.0f, 128.0f
};
constant uint tf_fitq2_k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
constant uint tf_fitq2_k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};

inline uint tf_fitq2_sign(const device uint* signs, uint i) { return (signs[i >> 5] >> (i & 31u)) & 1u; }
inline float tf_fitq2_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }
inline uint tf_fitq2_nib(uint u) { return (u & 0x0F0F0F0Fu) + ((u >> 4) & 0x0F0F0F0Fu); }
inline float tf_fitq2_bf16_to_f32(ushort h) { return as_type<float>(uint(h) << 16); }
inline bool tf_fitq2_valid_rot(uint b) { return b == 1u || b == 128u || b == 256u || b == 512u; }

inline float tf_fitq2_root(uint b) {
    if (b == 128u) return as_type<float>(0x413504F3u);
    if (b == 256u) return 16.0f;
    if (b == 512u) return as_type<float>(0x41B504F3u);
    return 1.0f;
}

inline ushort tf_fitq2_bf16(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void tf_fitq2_store4(thread uchar* dst, uint w) {
    dst[0] = uchar(w & 0xFFu);
    dst[1] = uchar((w >> 8) & 0xFFu);
    dst[2] = uchar((w >> 16) & 0xFFu);
    dst[3] = uchar((w >> 24) & 0xFFu);
}

inline float tf_fitq2_scale(float acc, uint code, float unit, float s_row) {
    return (code == 15u) ? (acc * s_row) : ((acc * unit) * s_row);
}

inline bool tf_fitq2_desc_ok(thread const tf_fitq2_desc& d) {
    return d.code <= 15u && d.n != 0u && d.k != 0u && (d.n & 15u) == 0u && (d.k & 15u) == 0u &&
           tf_fitq2_valid_rot(d.rot_in) && tf_fitq2_valid_rot(d.rot_out) &&
           (d.k % d.rot_in) == 0u && (d.n % d.rot_out) == 0u;
}

inline void tf_fitq2_fwht(threadgroup float* x, uint b, uint tid) {
    for (uint h = 1u; h < b; h <<= 1) {
        for (uint p = tid; p < (b >> 1); p += 128u) {
            const uint j = 2u * h * (p / h) + (p % h);
            const float a = x[j];
            const float c = x[j + h];
            x[j] = a + c;
            x[j + h] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void tf_fitq2_rot_block(
    const device ushort* x_bf16, const device uint* signs, ulong x_off, uint col,
    uint b, float root, threadgroup float* dst, uint tid) {
    for (uint j = tid; j < b; j += 128u) {
        const float v = tf_fitq2_bf16_to_f32(x_bf16[x_off + j]);
        const uint s = (b == 1u) ? 0u : tf_fitq2_sign(signs, col + j);
        dst[j] = tf_fitq2_neg(v, s);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_fitq2_fwht(dst, b, tid);
    if (b != 1u) {
        for (uint j = tid; j < b; j += 128u) dst[j] /= root;
    }
}

// MSB-first 32-bit circular window ending at bit `end` (1 <= end <= 32 * wc).
inline uint tf_fitq2_win(const device uint* tile, uint wc, uint end) {
    const uint nbits = wc << 5;
    const uint b = (end >= 32u) ? (end - 32u) : (end + nbits - 32u);
    const uint j = b >> 5;
    const uint r = b & 31u;
    const uint a = tile[j];
    if (r == 0u) return a;
    const uint j1 = (j + 1u == wc) ? 0u : (j + 1u);
    return (a << r) | (tile[j1] >> (32u - r));
}

inline uint tf_fitq2_fine_word(const device uint* fine, uint t, uint fbits) {
    if (fbits == 1u) return (fine[t >> 3] >> (t & 7u)) & 0x01010101u;
    if (fbits == 2u) return (fine[t >> 2] >> (2u * (t & 3u))) & 0x03030303u;
    if (fbits == 4u) return (fine[t >> 1] >> (4u * (t & 1u))) & 0x0F0F0F0Fu;
    const uint g = 3u * (t >> 3);
    const uint u0 = fine[g], u1 = fine[g + 1u], u2 = fine[g + 2u];
    switch (t & 7u) {
        case 0u: return u0 & 0x07070707u;
        case 1u: return (u0 >> 3) & 0x07070707u;
        case 2u: return u1 & 0x07070707u;
        case 3u: return (u1 >> 3) & 0x07070707u;
        case 4u: return u2 & 0x07070707u;
        case 5u: return (u2 >> 3) & 0x07070707u;
        case 6u: return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        default: return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
    }
}

// Decodes all 16 consecutive input weights (rk = 0..15) of in-tile row rn (0..15) for trellis codes 0..14.
inline void tf_fitq2_decode_row16(const device uint* tile, uint code, uint rn, thread uchar q16[16]) {
    const uint wc = tf_fitq2_wc[code];
    const uint ks = tf_fitq2_ks[code];
    if (code <= 1u) {
        const uint t = rn;
        const uint a = tf_fitq2_win(tile, wc, (t + 1u) * ks) * tf_fitq2_k0[t & 3u];
        const uint u = (code == 0u) ? a : (a - ((a >> 1) & 0x55555555u));
        for (uint q = 0u; q < 4u; ++q) tf_fitq2_store4(q16 + 4u * q, (u >> (2u * q)) & 0x03030303u);
        return;
    }
    if (code <= 4u) {
        for (uint s = 0u; s < 2u; ++s) {
            const uint t = 2u * rn + s;
            const uint x = tf_fitq2_win(tile, wc, (t + 1u) * ks);
            const uint a = x * tf_fitq2_k0[t & 3u];
            const uint w0 = (code == 2u) ? (a & 0x0F0F0F0Fu) : tf_fitq2_nib(a);
            const uint w1 = (code == 2u) ? ((a >> 4) & 0x0F0F0F0Fu) : tf_fitq2_nib(x * tf_fitq2_k1[t & 3u]);
            tf_fitq2_store4(q16 + 8u * s, w0);
            tf_fitq2_store4(q16 + 8u * s + 4u, w1);
        }
        return;
    }
    const uint fbits = tf_fitq2_fbits[code];
    const uint sc = tf_fitq2_sc[code];
    const uint delta = tf_fitq2_delta[code];
    const bool mask24 = (code == 9u || code == 13u);
    const bool is_q2 = (code == 5u || code == 8u || code == 9u);
    const bool is_q4 = (code == 14u);
    const device uint* fine = tile + wc;
    for (uint s = 0u; s < 4u; ++s) {
        const uint t = 4u * rn + s;
        uint x = tf_fitq2_win(tile, wc, (t + 1u) * ks);
        if (mask24) x &= 0x00FFFFFFu;
        uint c = tf_fitq2_nib(x * tf_fitq2_k0[t & 3u]);
        if (!is_q2) {
            const uint b = x * tf_fitq2_k1[t & 3u];
            c += is_q4 ? tf_fitq2_nib(b) : (b & 0x0F0F0F0Fu);
        }
        const uint w = (fbits != 0u) ? (sc * c + delta * tf_fitq2_fine_word(fine, t, fbits)) : c;
        tf_fitq2_store4(q16 + 4u * s, w);
    }
}

inline void tf_fitq2_load_row16(const device uchar* weights, thread const tf_fitq2_desc& desc,
                                uint tk, uint row, thread uchar q16[16]) {
    if (desc.code == 15u) {
        const device uchar* p = weights + desc.payload_off + ulong(row) * desc.k + ulong(tk) * 16u;
        for (uint rk = 0u; rk < 16u; ++rk) q16[rk] = p[rk];
        return;
    }
    const uint w_tile = tf_fitq2_words[desc.code];
    const device uint* base = reinterpret_cast<const device uint*>(weights + desc.payload_off);
    const device uint* tile = base + (ulong(tk) * (desc.n >> 4) + (row >> 4)) * w_tile;
    tf_fitq2_decode_row16(tile, desc.code, row & 15u, q16);
}

// 1. Reference dequantization for codes 0..15; threads [K, N, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_dequant(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    device uchar* q_out [[buffer(2)]],
    device float* w_out [[buffer(3)]],
    constant uint& desc_idx [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
    const tf_fitq2_desc desc = descs[desc_idx];
    if (desc.code > 15u || gid.x >= desc.k || gid.y >= desc.n) return;
    const uint c = gid.x, r = gid.y;
    uchar q;
    if (desc.code == 15u) {
        q = (weights + desc.payload_off)[ulong(r) * desc.k + c];
    } else {
        uchar q16[16];
        tf_fitq2_load_row16(weights, desc, c >> 4, r, q16);
        q = q16[c & 15u];
    }
    const device float* s_row = reinterpret_cast<const device float*>(weights + desc.s_row_off);
    const ulong at = ulong(r) * desc.k + c;
    q_out[at] = q;
    w_out[at] = tf_fitq2_scale(float(q) - tf_fitq2_centre[desc.code], desc.code, desc.unit, s_row[r]);
}

// 2. Standalone BF16 -> FP32 input rotation (sign_in + FWHT / sqrt(rot_in)); grid [k/rot_in, tokens, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_rot_in_bf16(
    const device ushort* x_bf16 [[buffer(0)]],
    const device uint* signs_u32 [[buffer(1)]],
    device float* y_f32 [[buffer(2)]],
    constant tf_fitq2_rot_call& call [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[512];
    if (!tf_fitq2_valid_rot(call.rot_in) || call.k == 0u || (call.k % call.rot_in) != 0u) return;
    if (tg.x >= call.k / call.rot_in || tg.y >= call.tokens) return;
    const uint b = call.rot_in;
    const uint col = tg.x * b;
    tf_fitq2_rot_block(x_bf16, signs_u32, ulong(tg.y) * call.x_stride + col, col, b, tf_fitq2_root(b), sm, tid);
    const ulong y_off = ulong(tg.y) * call.k + col;
    for (uint j = tid; j < b; j += 128u) y_f32[y_off + j] = sm[j];
}

// 3. Dense FITQ 2.0 matmul/GEMV (M_TILE=8, row-invariant FP32 accumulation); grid [n/rot_out, (tokens+7)/8, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_dense_bf16(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device uchar* x_buf [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    constant tf_fitq2_call& call [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[1024];
    const tf_fitq2_desc desc = descs[call.desc_base];
    if (!tf_fitq2_desc_ok(desc) || tg.x >= desc.n / desc.rot_out) return;
    const uint tok0 = tg.y * 8u;
    if (tok0 >= call.tokens) return;
    const uint m_cnt = min(8u, call.tokens - tok0);
    const uint first = tg.x * desc.rot_out;
    const uint r_iters = (desc.rot_out + 127u) >> 7;
    const float centre = tf_fitq2_centre[desc.code];
    float acc[4][8];
    for (uint rs = 0u; rs < 4u; ++rs) for (uint m = 0u; m < 8u; ++m) acc[rs][m] = 0.0f;

    const bool pre_rot = (desc.flags & 1u) != 0u;
    if (pre_rot || desc.rot_in == 1u) {
        const device float* x_f32 = reinterpret_cast<const device float*>(x_buf);
        const device ushort* x_bf16 = reinterpret_cast<const device ushort*>(x_buf);
        for (ulong col = 0ul; col < ulong(desc.k); col += 128ul) {
            const uint chunk = uint(min(128ul, ulong(desc.k) - col));
            for (uint m = 0u; m < m_cnt; ++m) {
                if (tid < chunk) {
                    const ulong idx = ulong(tok0 + m) * call.x_stride + col + tid;
                    sm[m * 128u + tid] = pre_rot ? x_f32[idx] : tf_fitq2_bf16_to_f32(x_bf16[idx]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < chunk; sub += 16u) {
                const uint tk = uint((col + sub) >> 4);
                for (uint rs = 0u; rs < r_iters; ++rs) {
                    const uint r = rs * 128u + tid;
                    if (r >= desc.rot_out) break;
                    uchar q16[16];
                    tf_fitq2_load_row16(weights, desc, tk, first + r, q16);
                    float w16[16];
                    for (uint rk = 0u; rk < 16u; ++rk) w16[rk] = float(q16[rk]) - centre;
                    for (uint m = 0u; m < m_cnt; ++m) {
                        float sum = acc[rs][m];
                        const threadgroup float* xp = sm + m * 128u + sub;
                        for (uint rk = 0u; rk < 16u; ++rk) sum = sum + (w16[rk] * xp[rk]);
                        acc[rs][m] = sum;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const device ushort* x_bf16 = reinterpret_cast<const device ushort*>(x_buf);
        const device uint* sign_in = reinterpret_cast<const device uint*>(weights + desc.sign_in_off);
        const float root_in = tf_fitq2_root(desc.rot_in);
        const uint m_chunk = 1024u / desc.rot_in;
        for (ulong col = 0ul; col < ulong(desc.k); col += ulong(desc.rot_in)) {
            for (uint m0 = 0u; m0 < m_cnt; m0 += m_chunk) {
                const uint mc = min(m_chunk, m_cnt - m0);
                for (uint dm = 0u; dm < mc; ++dm) {
                    const ulong x_off = ulong(tok0 + m0 + dm) * call.x_stride + col;
                    tf_fitq2_rot_block(x_bf16, sign_in, x_off, uint(col), desc.rot_in, root_in, sm + dm * desc.rot_in, tid);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint sub = 0u; sub < desc.rot_in; sub += 16u) {
                    const uint tk = uint((col + sub) >> 4);
                    for (uint rs = 0u; rs < r_iters; ++rs) {
                        const uint r = rs * 128u + tid;
                        if (r >= desc.rot_out) break;
                        uchar q16[16];
                        tf_fitq2_load_row16(weights, desc, tk, first + r, q16);
                        float w16[16];
                        for (uint rk = 0u; rk < 16u; ++rk) w16[rk] = float(q16[rk]) - centre;
                        for (uint dm = 0u; dm < mc; ++dm) {
                            float sum = acc[rs][m0 + dm];
                            const threadgroup float* xp = sm + dm * desc.rot_in + sub;
                            for (uint rk = 0u; rk < 16u; ++rk) sum = sum + (w16[rk] * xp[rk]);
                            acc[rs][m0 + dm] = sum;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    const device float* s_row = reinterpret_cast<const device float*>(weights + desc.s_row_off);
    const device uint* sign_out = reinterpret_cast<const device uint*>(weights + desc.sign_out_off);
    const float root_out = tf_fitq2_root(desc.rot_out);
    for (uint m = 0u; m < m_cnt; ++m) {
        for (uint rs = 0u; rs < r_iters; ++rs) {
            const uint r = rs * 128u + tid;
            if (r < desc.rot_out) sm[r] = tf_fitq2_scale(acc[rs][m], desc.code, desc.unit, s_row[first + r]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tf_fitq2_fwht(sm, desc.rot_out, tid);
        const ulong y_off = ulong(tok0 + m) * call.y_stride + first;
        for (uint r = tid; r < desc.rot_out; r += 128u) {
            const float v = (desc.rot_out == 1u) ? sm[r] : (sm[r] / root_out);
            const uint s = (desc.rot_out == 1u) ? 0u : tf_fitq2_sign(sign_out, first + r);
            y_bf16[y_off + r] = tf_fitq2_bf16(tf_fitq2_neg(v, s));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4. Routed mixed-code FITQ 2.0 MoE projection; grid [n/rot_out, tokens, topk].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_moe_bf16(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device uchar* x_buf [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    const device uint* routes_u32 [[buffer(4)]],
    constant tf_fitq2_call& call [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm[512];
    if (call.num_experts == 0u || tg.y >= call.tokens || tg.z >= call.topk) return;
    const tf_fitq2_desc d0 = descs[call.desc_base];
    if (!tf_fitq2_valid_rot(d0.rot_out) || d0.n == 0u || (d0.n % d0.rot_out) != 0u) return;
    if (tg.x >= d0.n / d0.rot_out) return;
    const uint first = tg.x * d0.rot_out;
    const ulong out_row = ulong(tg.y) * call.topk + tg.z;
    const ulong y_off = out_row * call.y_stride + first;
    const uint e = routes_u32[out_row];
    if (e == 0xFFFFFFFFu || e >= call.num_experts) {
        for (uint r = tid; r < d0.rot_out; r += 128u) y_bf16[y_off + r] = 0u;
        return;
    }
    const tf_fitq2_desc desc = descs[call.desc_base + ulong(e) * call.desc_stride];
    if (!tf_fitq2_desc_ok(desc)) {
        for (uint r = tid; r < d0.rot_out; r += 128u) y_bf16[y_off + r] = 0u;
        return;
    }

    const ulong x_row = ((desc.flags & 2u) != 0u) ? out_row : ulong(tg.y);
    const ulong x_base = x_row * call.x_stride;
    const uint r_iters = (desc.rot_out + 127u) >> 7;
    const float centre = tf_fitq2_centre[desc.code];
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool pre_rot = (desc.flags & 1u) != 0u;

    if (pre_rot || desc.rot_in == 1u) {
        const device float* x_f32 = reinterpret_cast<const device float*>(x_buf);
        const device ushort* x_bf16 = reinterpret_cast<const device ushort*>(x_buf);
        for (ulong col = 0ul; col < ulong(desc.k); col += 512ul) {
            const uint chunk = uint(min(512ul, ulong(desc.k) - col));
            for (uint j = tid; j < chunk; j += 128u) {
                const ulong idx = x_base + col + j;
                sm[j] = pre_rot ? x_f32[idx] : tf_fitq2_bf16_to_f32(x_bf16[idx]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < chunk; sub += 16u) {
                const uint tk = uint((col + sub) >> 4);
                for (uint rs = 0u; rs < r_iters; ++rs) {
                    const uint r = rs * 128u + tid;
                    if (r >= desc.rot_out) break;
                    uchar q16[16];
                    tf_fitq2_load_row16(weights, desc, tk, first + r, q16);
                    float sum = acc[rs];
                    const threadgroup float* xp = sm + sub;
                    for (uint rk = 0u; rk < 16u; ++rk) sum = sum + ((float(q16[rk]) - centre) * xp[rk]);
                    acc[rs] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        const device ushort* x_bf16 = reinterpret_cast<const device ushort*>(x_buf);
        const device uint* sign_in = reinterpret_cast<const device uint*>(weights + desc.sign_in_off);
        const float root_in = tf_fitq2_root(desc.rot_in);
        for (ulong col = 0ul; col < ulong(desc.k); col += ulong(desc.rot_in)) {
            tf_fitq2_rot_block(x_bf16, sign_in, x_base + col, uint(col), desc.rot_in, root_in, sm, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < desc.rot_in; sub += 16u) {
                const uint tk = uint((col + sub) >> 4);
                for (uint rs = 0u; rs < r_iters; ++rs) {
                    const uint r = rs * 128u + tid;
                    if (r >= desc.rot_out) break;
                    uchar q16[16];
                    tf_fitq2_load_row16(weights, desc, tk, first + r, q16);
                    float sum = acc[rs];
                    const threadgroup float* xp = sm + sub;
                    for (uint rk = 0u; rk < 16u; ++rk) sum = sum + ((float(q16[rk]) - centre) * xp[rk]);
                    acc[rs] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const device float* s_row = reinterpret_cast<const device float*>(weights + desc.s_row_off);
    const device uint* sign_out = reinterpret_cast<const device uint*>(weights + desc.sign_out_off);
    const float root_out = tf_fitq2_root(desc.rot_out);
    for (uint rs = 0u; rs < r_iters; ++rs) {
        const uint r = rs * 128u + tid;
        if (r < desc.rot_out) sm[r] = tf_fitq2_scale(acc[rs], desc.code, desc.unit, s_row[first + r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_fitq2_fwht(sm, desc.rot_out, tid);
    for (uint r = tid; r < desc.rot_out; r += 128u) {
        const float v = (desc.rot_out == 1u) ? sm[r] : (sm[r] / root_out);
        const uint s = (desc.rot_out == 1u) ? 0u : tf_fitq2_sign(sign_out, first + r);
        y_bf16[y_off + r] = tf_fitq2_bf16(tf_fitq2_neg(v, s));
    }
}

// 5. Fused mixed-code routed MoE gate + up + Qwen4 BF16 SwiGLU; grid [n/rot_out, tokens, topk].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_moe_gu_swiglu_bf16(
    const device uchar* weights [[buffer(0)]],
    const device tf_fitq2_desc* descs [[buffer(1)]],
    const device float* x_rot_f32 [[buffer(2)]],
    device ushort* y_bf16 [[buffer(3)]],
    const device uint* routes_u32 [[buffer(4)]],
    constant tf_fitq2_call& call [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sm_g[512];
    threadgroup float sm_u[512];
    if (call.num_experts == 0u || tg.y >= call.tokens || tg.z >= call.topk) return;
    const tf_fitq2_desc d0 = descs[call.desc_base];
    if (!tf_fitq2_valid_rot(d0.rot_out) || d0.n == 0u || (d0.n % d0.rot_out) != 0u) return;
    if (tg.x >= d0.n / d0.rot_out) return;
    const uint first = tg.x * d0.rot_out;
    const ulong out_row = ulong(tg.y) * call.topk + tg.z;
    const ulong y_off = out_row * call.y_stride + first;
    const uint e = routes_u32[out_row];
    if (e == 0xFFFFFFFFu || e >= call.num_experts) {
        for (uint r = tid; r < d0.rot_out; r += 128u) y_bf16[y_off + r] = 0u;
        return;
    }
    const tf_fitq2_desc g_desc = descs[call.desc_base + ulong(e) * call.desc_stride];
    const tf_fitq2_desc u_desc = descs[call.up_desc_base + ulong(e) * call.desc_stride];
    if (!tf_fitq2_desc_ok(g_desc) || !tf_fitq2_desc_ok(u_desc) ||
        g_desc.n != u_desc.n || g_desc.k != u_desc.k || g_desc.rot_out != u_desc.rot_out) {
        for (uint r = tid; r < d0.rot_out; r += 128u) y_bf16[y_off + r] = 0u;
        return;
    }

    const uint rot_out = g_desc.rot_out;
    const uint r_iters = (rot_out + 127u) >> 7;
    const float cg = tf_fitq2_centre[g_desc.code];
    const float cu = tf_fitq2_centre[u_desc.code];
    const ulong x_base = ulong(tg.y) * call.x_stride;
    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (ulong col = 0ul; col < ulong(g_desc.k); col += 512ul) {
        const uint chunk = uint(min(512ul, ulong(g_desc.k) - col));
        for (uint j = tid; j < chunk; j += 128u) sm_g[j] = x_rot_f32[x_base + col + j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint sub = 0u; sub < chunk; sub += 16u) {
            const uint tk = uint((col + sub) >> 4);
            const threadgroup float* xp = sm_g + sub;
            for (uint rs = 0u; rs < r_iters; ++rs) {
                const uint r = rs * 128u + tid;
                if (r >= rot_out) break;
                const uint row = first + r;
                uchar qg[16], qu[16];
                tf_fitq2_load_row16(weights, g_desc, tk, row, qg);
                tf_fitq2_load_row16(weights, u_desc, tk, row, qu);
                float sg = acc_g[rs], su = acc_u[rs];
                for (uint rk = 0u; rk < 16u; ++rk) {
                    const float xv = xp[rk];
                    sg = sg + ((float(qg[rk]) - cg) * xv);
                    su = su + ((float(qu[rk]) - cu) * xv);
                }
                acc_g[rs] = sg;
                acc_u[rs] = su;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device float* g_s_row = reinterpret_cast<const device float*>(weights + g_desc.s_row_off);
    const device float* u_s_row = reinterpret_cast<const device float*>(weights + u_desc.s_row_off);
    const device uint* g_sign_out = reinterpret_cast<const device uint*>(weights + g_desc.sign_out_off);
    const device uint* u_sign_out = reinterpret_cast<const device uint*>(weights + u_desc.sign_out_off);
    const float root_out = tf_fitq2_root(rot_out);
    for (uint rs = 0u; rs < r_iters; ++rs) {
        const uint r = rs * 128u + tid;
        if (r < rot_out) {
            const uint row = first + r;
            sm_g[r] = tf_fitq2_scale(acc_g[rs], g_desc.code, g_desc.unit, g_s_row[row]);
            sm_u[r] = tf_fitq2_scale(acc_u[rs], u_desc.code, u_desc.unit, u_s_row[row]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_fitq2_fwht(sm_g, rot_out, tid);
    tf_fitq2_fwht(sm_u, rot_out, tid);
    for (uint r = tid; r < rot_out; r += 128u) {
        const float vg = (rot_out == 1u) ? sm_g[r] : (sm_g[r] / root_out);
        const float vu = (rot_out == 1u) ? sm_u[r] : (sm_u[r] / root_out);
        const uint sg = (rot_out == 1u) ? 0u : tf_fitq2_sign(g_sign_out, first + r);
        const uint su = (rot_out == 1u) ? 0u : tf_fitq2_sign(u_sign_out, first + r);
        const float g_bf = tf_fitq2_bf16_to_f32(tf_fitq2_bf16(tf_fitq2_neg(vg, sg)));
        const float u_bf = tf_fitq2_bf16_to_f32(tf_fitq2_bf16(tf_fitq2_neg(vu, su)));
        const float ex = precise::exp(-metal::abs(g_bf));
        const float silu_f = (g_bf < 0.0f ? (g_bf * ex) : g_bf) / (1.0f + ex);
        const float silu_bf = tf_fitq2_bf16_to_f32(tf_fitq2_bf16(silu_f));
        y_bf16[y_off + r] = tf_fitq2_bf16(silu_bf * u_bf);
    }
}

// 6. Qwen4 MoE combine: weighted experts in FP32 + sigmoid(gate) * shared; grid [(hidden+127)/128, tokens, 1].
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq2_moe_mix_bf16(
    const device ushort* experts [[buffer(0)]],
    const device ushort* weights [[buffer(1)]],
    const device ushort* shared [[buffer(2)]],
    const device ushort* gate [[buffer(3)]],
    device ushort* out [[buffer(4)]],
    constant tf_fitq2_mix_call& call [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint d = g.x * 128u + tid;
    if (call.hidden == 0u || call.topk == 0u || g.y >= call.tokens || d >= call.hidden) return;
    float sum = 0.0f;
    const ulong row_base = ulong(g.y) * call.topk;
    for (uint j = 0u; j < call.topk; ++j) {
        const ulong slot = row_base + j;
        const float prod = tf_fitq2_bf16_to_f32(experts[slot * call.hidden + d]) *
                           tf_fitq2_bf16_to_f32(weights[slot]);
        sum = sum + tf_fitq2_bf16_to_f32(tf_fitq2_bf16(prod));
    }
    const ulong i = ulong(g.y) * call.hidden + d;
    const float sig_bf = tf_fitq2_bf16_to_f32(
        tf_fitq2_bf16(1.0f / (1.0f + precise::exp(-tf_fitq2_bf16_to_f32(gate[g.y])))));
    const float gated = tf_fitq2_bf16_to_f32(tf_fitq2_bf16(tf_fitq2_bf16_to_f32(shared[i]) * sig_bf));
    const float sum_bf = tf_fitq2_bf16_to_f32(tf_fitq2_bf16(sum));
    out[i] = tf_fitq2_bf16(sum_bf + gated);
}
