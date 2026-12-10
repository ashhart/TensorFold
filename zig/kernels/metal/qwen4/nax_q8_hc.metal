#include <metal_stdlib>
using namespace metal;

struct Qwen4NaxHcDownP {
    uint rows;
    uint k;
    uint n_down;
    uint n_inj;
    uint streams;
    uint pad0;
    uint pad1;
    uint pad2;
};

static inline float q4_nax_bf_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

static inline ushort q4_nax_f32_to_bf(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
    uint lsb = (u >> 16) & 1u;
    return ushort((u + 0x7FFFu + lsb) >> 16);
}

static inline ushort q4_nax_hc_act(float raw_val, uint streams, bool injection) {
    const float divided = q4_nax_bf_to_f32(q4_nax_f32_to_bf(q4_nax_bf_to_f32(q4_nax_f32_to_bf(raw_val)) / float(streams)));
    const float e = metal::precise::exp(-metal::abs(divided));
    if (injection) {
        const float sig = (divided < 0.0f ? e : 1.0f) / (1.0f + e);
        return q4_nax_f32_to_bf(2.0f * q4_nax_bf_to_f32(q4_nax_f32_to_bf(sig)));
    }
    const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
    return q4_nax_f32_to_bf(silu);
}

static inline float q4_nax_fma4_u8(uchar4 u, float4 x, float a) {
    a = fma(float(u.x), x.x, a);
    a = fma(float(u.y), x.y, a);
    a = fma(float(u.z), x.z, a);
    a = fma(float(u.w), x.w, a);
    return a;
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_nax_hc_down_m1_q8(
    device const bfloat4* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]],
    device const bfloat* s_down [[buffer(2)]],
    device const bfloat* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]],
    device const bfloat* s_inj [[buffer(5)]],
    device const bfloat* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]],
    device ushort* out_inj [[buffer(8)]],
    constant Qwen4NaxHcDownP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint total_cols = p.n_down + p.n_inj;
    const uint gcol = group.x;
    if (gcol >= total_cols) return;
    const bool is_inj = (gcol >= p.n_down);
    const uint col = is_inj ? (gcol - p.n_down) : gcol;
    const uint k_u = p.k;
    const uint kgroups = k_u >> 6;
    const device uchar* wc = (is_inj ? w_inj : w_down) + ulong(col) * k_u;
    const device bfloat* sc = (is_inj ? s_inj : s_down) + ulong(col) * kgroups;
    const device bfloat* bi = (is_inj ? b_inj : b_down) + ulong(col) * kgroups;
    float a = 0.0f;
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const uint gi = k0 >> 6;
        const float sv = float(sc[gi]);
        const float bv = float(bi[gi]);
        const float4 x0 = float4(x[(k0 >> 2)]);
        const float4 x1 = float4(x[(k0 >> 2) + 1u]);
        const device uchar4* wp = reinterpret_cast<const device uchar4*>(wc + k0);
        const uchar4 u0 = wp[0];
        const uchar4 u1 = wp[1];
        const float dq = q4_nax_fma4_u8(u1, x1, q4_nax_fma4_u8(u0, x0, 0.0f));
        const float xs = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
        a = fma(sv, dq, fma(bv, xs, a));
    }
    const uint lane = lid & 31u;
    const uint sg = lid >> 5;
    threadgroup float sm[8];
    const float r = simd_sum(a);
    if (lane == 0u) sm[sg] = r;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid == 0u) {
        const float v = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        const ushort bv_out = q4_nax_hc_act(v, p.streams, is_inj);
        if (is_inj) out_inj[col] = bv_out; else out_low[col] = bv_out;
    }
}

template <uint R>
static inline void tf_nax_hc_down_mr_body(
    device const ushort* x,
    device const uchar* w_down,
    device const bfloat* s_down,
    device const bfloat* b_down,
    device const uchar* w_inj,
    device const bfloat* s_inj,
    device const bfloat* b_inj,
    device ushort* out_low,
    device ushort* out_inj,
    constant Qwen4NaxHcDownP& p,
    uint lid,
    uint2 group,
    threadgroup float sm[R][8]) {
    const uint total_cols = p.n_down + p.n_inj;
    const uint gcol = group.x;
    if (gcol >= total_cols) return;
    const bool is_inj = (gcol >= p.n_down);
    const uint col = is_inj ? (gcol - p.n_down) : gcol;
    const uint k_u = p.k;
    const uint kgroups = k_u >> 6;
    const device uchar* wc = (is_inj ? w_inj : w_down) + ulong(col) * k_u;
    const device bfloat* sc = (is_inj ? s_inj : s_down) + ulong(col) * kgroups;
    const device bfloat* bi = (is_inj ? b_inj : b_down) + ulong(col) * kgroups;
    float a[R];
    for (uint r = 0u; r < R; ++r) a[r] = 0.0f;
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const uint gi = k0 >> 6;
        const float sv = float(sc[gi]);
        const float bv = float(bi[gi]);
        const device uchar4* wp = reinterpret_cast<const device uchar4*>(wc + k0);
        const uchar4 u0 = wp[0];
        const uchar4 u1 = wp[1];
        const float4 w0 = fma(float4(u0), sv, bv);
        const float4 w1 = fma(float4(u1), sv, bv);
        for (uint r = 0u; r < R; ++r) {
            const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(x + ulong(r) * k_u + k0);
            const float4 x0 = float4(xp[0]);
            const float4 x1 = float4(xp[1]);
            a[r] = fma(x0.x, w0.x, a[r]);
            a[r] = fma(x0.y, w0.y, a[r]);
            a[r] = fma(x0.z, w0.z, a[r]);
            a[r] = fma(x0.w, w0.w, a[r]);
            a[r] = fma(x1.x, w1.x, a[r]);
            a[r] = fma(x1.y, w1.y, a[r]);
            a[r] = fma(x1.z, w1.z, a[r]);
            a[r] = fma(x1.w, w1.w, a[r]);
        }
    }
    const uint lane = lid & 31u;
    const uint sg = lid >> 5;
    for (uint r = 0u; r < R; ++r) {
        const float sr = simd_sum(a[r]);
        if (lane == 0u) sm[r][sg] = sr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < R) {
        const uint r = lid;
        const float v = sm[r][0] + sm[r][1] + sm[r][2] + sm[r][3] + sm[r][4] + sm[r][5] + sm[r][6] + sm[r][7];
        const ushort bv_out = q4_nax_hc_act(v, p.streams, is_inj);
        if (is_inj) out_inj[ulong(r) * p.n_inj + col] = bv_out;
        else out_low[ulong(r) * p.n_down + col] = bv_out;
    }
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_nax_hc_down_m2_q8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]],
    device const bfloat* s_down [[buffer(2)]],
    device const bfloat* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]],
    device const bfloat* s_inj [[buffer(5)]],
    device const bfloat* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]],
    device ushort* out_inj [[buffer(8)]],
    constant Qwen4NaxHcDownP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float sm[2][8];
    tf_nax_hc_down_mr_body<2u>(x, w_down, s_down, b_down, w_inj, s_inj, b_inj, out_low, out_inj, p, lid, group, sm);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_nax_hc_down_m3_q8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]],
    device const bfloat* s_down [[buffer(2)]],
    device const bfloat* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]],
    device const bfloat* s_inj [[buffer(5)]],
    device const bfloat* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]],
    device ushort* out_inj [[buffer(8)]],
    constant Qwen4NaxHcDownP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float sm[3][8];
    tf_nax_hc_down_mr_body<3u>(x, w_down, s_down, b_down, w_inj, s_inj, b_inj, out_low, out_inj, p, lid, group, sm);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_nax_hc_down_m4_q8(
    device const ushort* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]],
    device const bfloat* s_down [[buffer(2)]],
    device const bfloat* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]],
    device const bfloat* s_inj [[buffer(5)]],
    device const bfloat* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]],
    device ushort* out_inj [[buffer(8)]],
    constant Qwen4NaxHcDownP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float sm[4][8];
    tf_nax_hc_down_mr_body<4u>(x, w_down, s_down, b_down, w_inj, s_inj, b_inj, out_low, out_inj, p, lid, group, sm);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_nax_hc_down_mr8_q8(
    device const bfloat4* x [[buffer(0)]],
    device const uchar* w_down [[buffer(1)]],
    device const bfloat* s_down [[buffer(2)]],
    device const bfloat* b_down [[buffer(3)]],
    device const uchar* w_inj [[buffer(4)]],
    device const bfloat* s_inj [[buffer(5)]],
    device const bfloat* b_inj [[buffer(6)]],
    device ushort* out_low [[buffer(7)]],
    device ushort* out_inj [[buffer(8)]],
    constant Qwen4NaxHcDownP& p [[buffer(9)]],
    uint lid [[thread_index_in_threadgroup]],
    uint2 group [[threadgroup_position_in_grid]]) {
    const uint total_cols = p.n_down + p.n_inj;
    const uint gcol = group.x;
    if (gcol >= total_cols) return;
    const bool is_inj = (gcol >= p.n_down);
    const uint col = is_inj ? (gcol - p.n_down) : gcol;
    const uint k_u = p.k;
    const uint k4 = k_u >> 2;
    const uint kgroups = k_u >> 6;
    const uint row0 = group.y * 8u;
    if (row0 >= p.rows) return;
    const uint nrows = min(8u, p.rows - row0);
    const device uchar* wc = (is_inj ? w_inj : w_down) + ulong(col) * k_u;
    const device bfloat* sc = (is_inj ? s_inj : s_down) + ulong(col) * kgroups;
    const device bfloat* bi = (is_inj ? b_inj : b_down) + ulong(col) * kgroups;
    device const bfloat4* xrow[8];
    for (uint r = 0u; r < 8u; ++r)
        xrow[r] = x + ulong(row0 + (r < nrows ? r : (nrows - 1u))) * k4;
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (uint k0 = lid * 8u; k0 < k_u; k0 += 2048u) {
        const uint gi = k0 >> 6;
        const uint i4 = k0 >> 2;
        const float sv = float(sc[gi]);
        const float bv = float(bi[gi]);
        const device uchar4* wp = reinterpret_cast<const device uchar4*>(wc + k0);
        const float4 wf0 = fma(float4(wp[0]), sv, bv);
        const float4 wf1 = fma(float4(wp[1]), sv, bv);
        for (uint r = 0u; r < 8u; ++r) {
            const float4 x0 = float4(xrow[r][i4]);
            const float4 x1 = float4(xrow[r][i4 + 1u]);
            acc[r] += dot(x0, wf0) + dot(x1, wf1);
        }
    }
    const uint lane = lid & 31u;
    const uint sg = lid >> 5;
    threadgroup float sm[8][8];
    for (uint r = 0u; r < 8u; ++r) {
        const float sr = simd_sum(acc[r]);
        if (lane == 0u) sm[r][sg] = sr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lid < nrows) {
        const float v = sm[lid][0] + sm[lid][1] + sm[lid][2] + sm[lid][3] + sm[lid][4] + sm[lid][5] + sm[lid][6] + sm[lid][7];
        const ushort bv = q4_nax_hc_act(v, p.streams, is_inj);
        if (is_inj) out_inj[ulong(row0 + lid) * p.n_inj + col] = bv;
        else out_low[ulong(row0 + lid) * p.n_down + col] = bv;
    }
}
