// Clean-room utq.v1 routed experts: gate and up projections with SwiGLU, then down projections, per routed pair.
struct UtqMoeArgs {
    uint rows;
    uint top_k;
    uint experts;
    uint hidden;
    uint inter;
    uint k_pad;
    uint inter_pad;
    uint gate_x2;
    uint gate_shift;
    uint gate_lut;
    uint up_x2;
    uint up_shift;
    uint up_lut;
    uint down_x2;
    uint down_shift;
    uint down_lut;
};

struct UtqRotArgs {
    uint orig_k;
    uint k_pad;
    uint rows;
    uint pad0;
};

// Dense MLP SwiGLU arithmetic: shared experts produce identical bits here and via separate projections.
static inline bfloat utq_swiglu(float gate, float up) {
    const float gv = float(bfloat(gate));
    const float uv = float(bfloat(up));
    const float e = metal::exp(-metal::abs(gv));
    const float silu = float(bfloat((gv < 0.0f ? gv * e : gv) / (1.0f + e)));
    return bfloat(silu * uv);
}

// Narrow rows: a group per tile row and routed pair writes BF16 SwiGLU activations [pairs, inter].
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_moe_gate_up_rows(
    const device uint* gate_words [[buffer(0)]],
    const device float* gate_scales [[buffer(1)]],
    const device uint* up_words [[buffer(2)]],
    const device float* up_scales [[buffer(3)]],
    const device uint* signs [[buffer(4)]],
    const device char* lut_i8 [[buffer(5)]],
    const device bfloat* x [[buffer(6)]],
    const device uint* picks [[buffer(7)]],
    device bfloat* acts [[buffer(8)]],
    constant UtqMoeArgs& a [[buffer(9)]],
    threadgroup bfloat* xr [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pair = tg.y;
    const uint e = min(picks[pair], a.experts - 1u);
    utq_rotate_row(x + ulong(pair / a.top_k) * a.hidden, signs, xr, a.hidden, a.k_pad, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_rt = (a.inter + 31u) >> 5u;
    const uint n_cb = a.k_pad >> 3u;
    const ulong tile = (ulong(e) * n_rt + tg.x) * n_cb * 4u;
    const UtqCode cg = utq_code(a.gate_x2, a.gate_shift, a.gate_lut);
    const UtqCode cu = utq_code(a.up_x2, a.up_shift, a.up_lut);
    threadgroup float gate[16][32];
    threadgroup float up[16][32];
    const UtqTrellis gw(gate_words + tile * cg.bpw_x2, lut_i8, cg, lane);
    const UtqTrellis uw(up_words + tile * cu.bpw_x2, lut_i8, cu, lane);
    gate[sg][lane] = utq_chunk_sum(gw, n_cb, (threadgroup const bfloat*)xr, sg);
    up[sg][lane] = utq_chunk_sum(uw, n_cb, (threadgroup const bfloat*)xr, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (sg == 0u && r < a.inter) {
        const float2 sum = float2(utq_fold(gate, lane), utq_fold(up, lane));
        const ulong at = ulong(e) * n_rt * 32u + r;
        acts[ulong(pair) * a.inter + r] =
            utq_swiglu((sum.x * gate_scales[at]) * UTQ_INV_128, (sum.y * up_scales[at]) * UTQ_INV_128);
    }
}

// Narrow rows: a group per tile row and routed pair writes BF16 expert outputs [pairs, hidden].
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_moe_down_rows(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device uint* signs [[buffer(2)]],
    const device char* lut_i8 [[buffer(3)]],
    const device bfloat* acts [[buffer(4)]],
    const device uint* picks [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant UtqMoeArgs& a [[buffer(7)]],
    threadgroup bfloat* xr [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pair = tg.y;
    const uint e = min(picks[pair], a.experts - 1u);
    utq_rotate_row(acts + ulong(pair) * a.inter, signs, xr, a.inter, a.inter_pad, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_rt = (a.hidden + 31u) >> 5u;
    const uint n_cb = a.inter_pad >> 3u;
    const UtqCode c = utq_code(a.down_x2, a.down_shift, a.down_lut);
    const ulong tile = (ulong(e) * n_rt + tg.x) * n_cb * 4u;
    threadgroup float part[16][32];
    const UtqTrellis w(words + tile * c.bpw_x2, lut_i8, c, lane);
    part[sg][lane] = utq_chunk_sum(w, n_cb, (threadgroup const bfloat*)xr, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (sg == 0u && r < a.hidden) {
        const float sum = utq_fold(part, lane);
        out[ulong(pair) * a.hidden + r] = bfloat((sum * scales[ulong(e) * n_rt * 32u + r]) * UTQ_INV_128);
    }
}

// Rotates [rows, orig_k] BF16 values into BF16 scratch, one SIMD group per block.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_moe_rot(
    const device bfloat* x [[buffer(0)]],
    const device uint* signs [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]],
    constant UtqRotArgs& args [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    tg.x = tg.x * 4u + sg;
    if (tg.x >= (args.k_pad >> 7u)) return;
    uint4 at;
    const float4 v = utq_rotate_block(x + ulong(tg.y) * args.orig_k, signs, args.orig_k, tg.x, lane, at);
    device bfloat* out = x_rot + ulong(tg.y) * args.k_pad;
    for (uint j = 0u; j < 4u; ++j) out[at[j]] = bfloat(v[j]);
}

// Orders routed pairs by expert, cuts them into (expert, first, count <= 16, 0) chunks, and sizes both wide grids.
[[max_total_threads_per_threadgroup(1024)]]
kernel void utq_moe_group(
    const device uint* picks [[buffer(0)]],
    device uint* order [[buffer(1)]],
    device uint4* chunks [[buffer(2)]],
    device uint* grid [[buffer(3)]],
    constant UtqMoeArgs& a [[buffer(4)]],
    threadgroup atomic_uint* count [[threadgroup(0)]],
    threadgroup uint* first [[threadgroup(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint width [[threads_per_threadgroup]]
) {
    const uint pairs = a.rows * a.top_k;
    for (uint e = tid; e < a.experts; e += width) atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += width)
        atomic_fetch_add_explicit(&count[min(picks[p], a.experts - 1u)], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint at = 0u;
        uint n = 0u;
        for (uint e = 0u; e < a.experts; ++e) {
            const uint total = atomic_load_explicit(&count[e], memory_order_relaxed);
            first[e] = at;
            for (uint i = 0u; i < total; i += UTQ_WIDE) chunks[n++] = uint4(e, at + i, min(total - i, UTQ_WIDE), 0u);
            at += total;
            atomic_store_explicit(&count[e], 0u, memory_order_relaxed);
        }
        grid[0] = (a.inter + 31u) >> 5u;
        grid[1] = n;
        grid[2] = 1u;
        grid[3] = (a.hidden + 31u) >> 5u;
        grid[4] = n;
        grid[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint p = tid; p < pairs; p += width) {
        const uint e = min(picks[p], a.experts - 1u);
        order[first[e] + atomic_fetch_add_explicit(&count[e], 1u, memory_order_relaxed)] = p;
    }
}

// The rotated rows of one chunk of routed pairs; `div` maps a pair to the row it reads.
struct UtqPairs {
    const device bfloat* x;
    const device uint* order;
    uint stride;
    uint div;
    uint live;

    uint operator[](uint r) const thread { return (order[r < live ? r : 0u] / div) * stride; }
};

// Gate and up consume the same BF16 row. Keep separate ordered accumulators until the SwiGLU boundary.
template <bool Dual>
static inline void utq_expert(
    thread const UtqTrellis& w, thread const UtqTrellis& u, uint n_cb, thread const UtqPairs& rows,
    threadgroup float* sum, threadgroup float* up, UtqGroup g, threadgroup bfloat* stage
) {
    switch (rows.live) {
        case 1: return utq_fold_rows<1, Dual>(w, n_cb, rows, sum, g, stage, u, up);
        case 2: return utq_fold_rows<2, Dual>(w, n_cb, rows, sum, g, stage, u, up);
        case 3: return utq_fold_rows<3, Dual>(w, n_cb, rows, sum, g, stage, u, up);
        case 4: return utq_fold_rows<4, Dual>(w, n_cb, rows, sum, g, stage, u, up);
        default:
            if (rows.live <= 8u) return utq_fold_rows<8, Dual>(w, n_cb, rows, sum, g, stage, u, up);
            return utq_fold_rows<16, Dual>(w, n_cb, rows, sum, g, stage, u, up);
    }
}

// Common per-expert rates have fixed window shifts. Untied pairs retain both original descriptors.
template <uint Rate, bool Dual>
static inline bool utq_try_rate(
    thread const UtqTrellis& w, thread const UtqTrellis& u, uint n_cb, thread const UtqPairs& rows,
    threadgroup float* sum, threadgroup float* up, UtqGroup g, threadgroup bfloat* stage
) {
    const UtqCode code{Rate, Rate < 8u ? 25u : 22u, Rate < 8u ? 0u : 640u};
    if (w.code.bpw_x2 != Rate || w.code.cb_shift != code.cb_shift || w.code.lut_off != code.lut_off) return false;
    if (Dual && (u.code.bpw_x2 != Rate || u.code.cb_shift != code.cb_shift || u.code.lut_off != code.lut_off))
        return false;
    const device char* lut = w.lut - code.lut_off;
    const UtqTrellis a(w.tiles, lut, code, g.lane);
    const UtqTrellis b(u.tiles, lut, code, g.lane);
    utq_expert<Dual>(a, b, n_cb, rows, sum, up, g, stage);
    return true;
}

template <bool Dual>
static inline void utq_expert_codes(
    thread const UtqTrellis& w, thread const UtqTrellis& u, uint n_cb, thread const UtqPairs& rows,
    threadgroup float* sum, threadgroup float* up, UtqGroup g, threadgroup bfloat* stage
) {
    if (utq_try_rate<8, Dual>(w, u, n_cb, rows, sum, up, g, stage)) return;
    if (utq_try_rate<7, Dual>(w, u, n_cb, rows, sum, up, g, stage)) return;
    if (utq_try_rate<6, Dual>(w, u, n_cb, rows, sum, up, g, stage)) return;
    if (utq_try_rate<5, Dual>(w, u, n_cb, rows, sum, up, g, stage)) return;
    if (utq_try_rate<9, Dual>(w, u, n_cb, rows, sum, up, g, stage)) return;
    utq_expert<Dual>(w, u, n_cb, rows, sum, up, g, stage);
}

// Wide rows: a group per tile row and expert chunk writes the same BF16 activations as the narrow kernel.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_moe_gate_up_wide(
    const device uint* gate_words [[buffer(0)]],
    const device float* gate_scales [[buffer(1)]],
    const device uint* up_words [[buffer(2)]],
    const device float* up_scales [[buffer(3)]],
    const device bfloat* x_rot [[buffer(4)]],
    const device char* lut_i8 [[buffer(5)]],
    const device uint* order [[buffer(6)]],
    const device uint4* chunks [[buffer(7)]],
    device bfloat* acts [[buffer(8)]],
    constant UtqMoeArgs& a [[buffer(9)]],
    threadgroup float* gate [[threadgroup(0)]],
    threadgroup float* up [[threadgroup(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    const uint4 ch = chunks[tg.y];
    const uint n_rt = (a.inter + 31u) >> 5u;
    const uint n_cb = a.k_pad >> 3u;
    const ulong tile = (ulong(ch.x) * n_rt + tg.x) * n_cb * 4u;
    const UtqCode cg = utq_code(a.gate_x2, a.gate_shift, a.gate_lut);
    const UtqCode cu = utq_code(a.up_x2, a.up_shift, a.up_lut);
    const UtqPairs rows{x_rot, order + ch.y, a.k_pad, a.top_k, ch.z};
    threadgroup bfloat stage[4 * UTQ_WIDE * 8];
    const UtqTrellis gw = UtqTrellis(gate_words + tile * cg.bpw_x2, lut_i8, cg, lane);
    const UtqTrellis uw = UtqTrellis(up_words + tile * cu.bpw_x2, lut_i8, cu, lane);
    utq_expert<true>(gw, uw, n_cb, rows, gate, up, g, stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (r >= a.inter) return;
    const ulong at = ulong(ch.x) * n_rt * 32u + r;
    for (uint i = sg; i < ch.z; i += sgs) {
        const float gv = (utq_folded(gate, i, g) * gate_scales[at]) * UTQ_INV_128;
        const float uv = (utq_folded(up, i, g) * up_scales[at]) * UTQ_INV_128;
        acts[ulong(order[ch.y + i]) * a.inter + r] = utq_swiglu(gv, uv);
    }
}

// Wide rows: a group per tile row and expert chunk writes the same BF16 expert outputs as the narrow kernel.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_moe_down_wide(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* a_rot [[buffer(2)]],
    const device char* lut_i8 [[buffer(3)]],
    const device uint* order [[buffer(4)]],
    const device uint4* chunks [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant UtqMoeArgs& a [[buffer(7)]],
    threadgroup float* sum [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    const uint4 ch = chunks[tg.y];
    const uint n_rt = (a.hidden + 31u) >> 5u;
    const uint n_cb = a.inter_pad >> 3u;
    const UtqCode c = utq_code(a.down_x2, a.down_shift, a.down_lut);
    const ulong tile = (ulong(ch.x) * n_rt + tg.x) * n_cb * 4u;
    const UtqPairs rows{a_rot, order + ch.y, a.inter_pad, 1u, ch.z};
    threadgroup bfloat stage[4 * UTQ_WIDE * 8];
    const UtqTrellis w = UtqTrellis(words + tile * c.bpw_x2, lut_i8, c, lane);
    utq_expert<false>(w, w, n_cb, rows, sum, sum, g, stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (r >= a.hidden) return;
    const float scale = scales[ulong(ch.x) * n_rt * 32u + r];
    for (uint i = sg; i < ch.z; i += sgs)
        out[ulong(order[ch.y + i]) * a.hidden + r] = bfloat((utq_folded(sum, i, g) * scale) * UTQ_INV_128);
}

// Per-expert descriptor matching `utq.moe.ExpertDesc` (16 bytes, 8-byte aligned).
struct UtqExpertDesc {
    ulong word_off;
    ushort bpw_x2;
    ushort shift;
    uint lut;
};

// Hoist the 5 common routed codebook descriptors out of the tile loop; keep all others on the generic path.
template <typename X>
static inline float utq_pe_chunk(const device uint* row, const device char* lut, UtqCode code,
                                uint lane, uint n_cb, X x, uint sg) {
    if (code.bpw_x2 == 5u && code.cb_shift == 25u && code.lut_off == 0u)
        return utq_chunk_sum(UtqTrellis(row, lut, UtqCode{5u, 25u, 0u}, lane), n_cb, x, sg);
    if (code.bpw_x2 == 6u && code.cb_shift == 25u && code.lut_off == 0u)
        return utq_chunk_sum(UtqTrellis(row, lut, UtqCode{6u, 25u, 0u}, lane), n_cb, x, sg);
    if (code.bpw_x2 == 7u && code.cb_shift == 25u && code.lut_off == 0u)
        return utq_chunk_sum(UtqTrellis(row, lut, UtqCode{7u, 25u, 0u}, lane), n_cb, x, sg);
    if (code.bpw_x2 == 8u && code.cb_shift == 22u && code.lut_off == 640u)
        return utq_chunk_sum(UtqTrellis(row, lut, UtqCode{8u, 22u, 640u}, lane), n_cb, x, sg);
    if (code.bpw_x2 == 9u && code.cb_shift == 22u && code.lut_off == 640u)
        return utq_chunk_sum(UtqTrellis(row, lut, UtqCode{9u, 22u, 640u}, lane), n_cb, x, sg);
    return utq_chunk_sum(UtqTrellis(row, lut, code, lane), n_cb, x, sg);
}

// Narrow rows with per-expert `(word_off, bpw_x2, codebook)` tables for gate and up.
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_moe_gate_up_pe_rows(
    const device uint* gate_words [[buffer(0)]],
    const device float* gate_scales [[buffer(1)]],
    const device uint* up_words [[buffer(2)]],
    const device float* up_scales [[buffer(3)]],
    const device uint* signs [[buffer(4)]],
    const device char* lut_i8 [[buffer(5)]],
    const device bfloat* x [[buffer(6)]],
    const device uint* picks [[buffer(7)]],
    device bfloat* acts [[buffer(8)]],
    const device UtqExpertDesc* gate_meta [[buffer(9)]],
    const device UtqExpertDesc* up_meta [[buffer(10)]],
    constant UtqMoeArgs& a [[buffer(11)]],
    threadgroup bfloat* xr [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pair = tg.y;
    const uint e = min(picks[pair], a.experts - 1u);
    utq_rotate_row(x + ulong(pair / a.top_k) * a.hidden, signs, xr, a.hidden, a.k_pad, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_rt = (a.inter + 31u) >> 5u;
    const uint n_cb = a.k_pad >> 3u;
    const UtqExpertDesc eg = gate_meta[e];
    const UtqExpertDesc eu = up_meta[e];
    const UtqCode cg = utq_code(uint(eg.bpw_x2), uint(eg.shift), eg.lut);
    const UtqCode cu = utq_code(uint(eu.bpw_x2), uint(eu.shift), eu.lut);
    const ulong gt = eg.word_off + ulong(tg.x) * n_cb * 4u * cg.bpw_x2;
    const ulong ut = eu.word_off + ulong(tg.x) * n_cb * 4u * cu.bpw_x2;
    threadgroup float gate[16][32];
    threadgroup float up[16][32];
    gate[sg][lane] = utq_pe_chunk(gate_words + gt, lut_i8, cg, lane, n_cb, (threadgroup const bfloat*)xr, sg);
    up[sg][lane] = utq_pe_chunk(up_words + ut, lut_i8, cu, lane, n_cb, (threadgroup const bfloat*)xr, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (sg == 0u && r < a.inter) {
        const float2 sum = float2(utq_fold(gate, lane), utq_fold(up, lane));
        const ulong at = ulong(e) * n_rt * 32u + r;
        acts[ulong(pair) * a.inter + r] =
            utq_swiglu((sum.x * gate_scales[at]) * UTQ_INV_128, (sum.y * up_scales[at]) * UTQ_INV_128);
    }
}

// Narrow rows with per-expert `(word_off, bpw_x2, codebook)` table for down.
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_moe_down_pe_rows(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device uint* signs [[buffer(2)]],
    const device char* lut_i8 [[buffer(3)]],
    const device bfloat* acts [[buffer(4)]],
    const device uint* picks [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    const device UtqExpertDesc* meta [[buffer(7)]],
    constant UtqMoeArgs& a [[buffer(8)]],
    threadgroup bfloat* xr [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint pair = tg.y;
    const uint e = min(picks[pair], a.experts - 1u);
    utq_rotate_row(acts + ulong(pair) * a.inter, signs, xr, a.inter, a.inter_pad, lane, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n_rt = (a.hidden + 31u) >> 5u;
    const uint n_cb = a.inter_pad >> 3u;
    const UtqExpertDesc ed = meta[e];
    const UtqCode c = utq_code(uint(ed.bpw_x2), uint(ed.shift), ed.lut);
    const ulong dt = ed.word_off + ulong(tg.x) * n_cb * 4u * c.bpw_x2;
    threadgroup float part[16][32];
    part[sg][lane] = utq_pe_chunk(words + dt, lut_i8, c, lane, n_cb, (threadgroup const bfloat*)xr, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (sg == 0u && r < a.hidden) {
        const float sum = utq_fold(part, lane);
        out[ulong(pair) * a.hidden + r] = bfloat((sum * scales[ulong(e) * n_rt * 32u + r]) * UTQ_INV_128);
    }
}

// Wide rows with per-expert `(word_off, bpw_x2, codebook)` tables for gate and up.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_moe_gate_up_pe_wide(
    const device uint* gate_words [[buffer(0)]],
    const device float* gate_scales [[buffer(1)]],
    const device uint* up_words [[buffer(2)]],
    const device float* up_scales [[buffer(3)]],
    const device bfloat* x_rot [[buffer(4)]],
    const device char* lut_i8 [[buffer(5)]],
    const device uint* order [[buffer(6)]],
    const device uint4* chunks [[buffer(7)]],
    device bfloat* acts [[buffer(8)]],
    const device UtqExpertDesc* gate_meta [[buffer(9)]],
    const device UtqExpertDesc* up_meta [[buffer(10)]],
    constant UtqMoeArgs& a [[buffer(11)]],
    threadgroup float* gate [[threadgroup(0)]],
    threadgroup float* up [[threadgroup(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    const uint4 ch = chunks[tg.y];
    const uint n_rt = (a.inter + 31u) >> 5u;
    const uint n_cb = a.k_pad >> 3u;
    const UtqExpertDesc eg = gate_meta[ch.x];
    const UtqExpertDesc eu = up_meta[ch.x];
    const UtqCode cg = utq_code(uint(eg.bpw_x2), uint(eg.shift), eg.lut);
    const UtqCode cu = utq_code(uint(eu.bpw_x2), uint(eu.shift), eu.lut);
    const ulong gt = eg.word_off + ulong(tg.x) * n_cb * 4u * cg.bpw_x2;
    const ulong ut = eu.word_off + ulong(tg.x) * n_cb * 4u * cu.bpw_x2;
    const UtqPairs rows{x_rot, order + ch.y, a.k_pad, a.top_k, ch.z};
    threadgroup bfloat stage[4 * UTQ_WIDE * 8];
    const UtqTrellis gw = UtqTrellis(gate_words + gt, lut_i8, cg, lane);
    const UtqTrellis uw = UtqTrellis(up_words + ut, lut_i8, cu, lane);
    utq_expert_codes<true>(gw, uw, n_cb, rows, gate, up, g, stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (r >= a.inter) return;
    const ulong at = ulong(ch.x) * n_rt * 32u + r;
    for (uint i = sg; i < ch.z; i += sgs) {
        const float gv = (utq_folded(gate, i, g) * gate_scales[at]) * UTQ_INV_128;
        const float uv = (utq_folded(up, i, g) * up_scales[at]) * UTQ_INV_128;
        acts[ulong(order[ch.y + i]) * a.inter + r] = utq_swiglu(gv, uv);
    }
}

// Wide rows with per-expert `(word_off, bpw_x2, codebook)` table for down.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_moe_down_pe_wide(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* a_rot [[buffer(2)]],
    const device char* lut_i8 [[buffer(3)]],
    const device uint* order [[buffer(4)]],
    const device uint4* chunks [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    const device UtqExpertDesc* meta [[buffer(7)]],
    constant UtqMoeArgs& a [[buffer(8)]],
    threadgroup float* sum [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    const uint4 ch = chunks[tg.y];
    const uint n_rt = (a.hidden + 31u) >> 5u;
    const uint n_cb = a.inter_pad >> 3u;
    const UtqExpertDesc ed = meta[ch.x];
    const UtqCode c = utq_code(uint(ed.bpw_x2), uint(ed.shift), ed.lut);
    const ulong dt = ed.word_off + ulong(tg.x) * n_cb * 4u * c.bpw_x2;
    const UtqPairs rows{a_rot, order + ch.y, a.inter_pad, 1u, ch.z};
    threadgroup bfloat stage[4 * UTQ_WIDE * 8];
    const UtqTrellis w = UtqTrellis(words + dt, lut_i8, c, lane);
    utq_expert_codes<false>(w, w, n_cb, rows, sum, sum, g, stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint r = tg.x * 32u + lane;
    if (r >= a.hidden) return;
    const float scale = scales[ulong(ch.x) * n_rt * 32u + r];
    for (uint i = sg; i < ch.z; i += sgs)
        out[ulong(order[ch.y + i]) * a.hidden + r] = bfloat((utq_folded(sum, i, g) * scale) * UTQ_INV_128);
}
