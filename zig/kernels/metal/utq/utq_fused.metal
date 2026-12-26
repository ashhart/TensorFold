// Clean-room fused UTQ dispatches for a few rows; each writes the bits its separate kernels write.
constant uint UTQ_SLOTS = 4u;

struct UtqSlot {
    uint first;
    uint n;
    uint y_stride;
    uint kind;  // 0 trellis, 1 int8_gs64, 2 BF16
    uint act;   // 0 none, 1 hyper-connection SiLU, 2 its injection gate
};

struct UtqMultiArgs {
    uint k;
    uint n_cb;
    uint slots;
    uint streams;
    uint bpw_x2;
    uint cb_shift;
    uint lut_off;
    uint rows;
    UtqSlot slot[UTQ_SLOTS];
};

struct UtqWeights {
    const device uchar* w;
    const device uchar* s;
    const device uint* signs;
    device ushort* y;
};

// Up to four matrices of one input: a group per input row and 32 outputs of the slot its index falls in.
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_multi_rows(
    const device uchar* w0 [[buffer(0)]],
    const device uchar* w1 [[buffer(1)]],
    const device uchar* w2 [[buffer(2)]],
    const device uchar* w3 [[buffer(3)]],
    const device uchar* s0 [[buffer(4)]],
    const device uchar* s1 [[buffer(5)]],
    const device uchar* s2 [[buffer(6)]],
    const device uchar* s3 [[buffer(7)]],
    const device uint* g0 [[buffer(8)]],
    const device uint* g1 [[buffer(9)]],
    const device uint* g2 [[buffer(10)]],
    const device uint* g3 [[buffer(11)]],
    const device char* lut_i8 [[buffer(12)]],
    const device bfloat* x [[buffer(13)]],
    device ushort* y0 [[buffer(14)]],
    device ushort* y1 [[buffer(15)]],
    device ushort* y2 [[buffer(16)]],
    device ushort* y3 [[buffer(17)]],
    constant UtqMultiArgs& a [[buffer(18)]],
    threadgroup bfloat* xr [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    uint i = 0u;
    while (i + 1u < a.slots && tg.x >= a.slot[i + 1u].first) ++i;
    const UtqSlot slot = a.slot[i];
    const UtqWeights m = i == 0u   ? UtqWeights{w0, s0, g0, y0}
                         : i == 1u ? UtqWeights{w1, s1, g1, y1}
                         : i == 2u ? UtqWeights{w2, s2, g2, y2}
                                   : UtqWeights{w3, s3, g3, y3};
    const uint rt = tg.x - slot.first;
    const uint n = rt * 32u + lane;
    const bool live = n < slot.n;
    const device bfloat* row = x + ulong(tg.y) * a.k;
    const uint n_cb = a.k >> 3u;
    threadgroup float part[16][32];
    if (slot.kind == 0u) {
        utq_rotate_row(row, m.signs, xr, a.k, a.n_cb * 8u, lane, sg);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const UtqCode code = utq_code(a.bpw_x2, a.cb_shift, a.lut_off);
        const device uint* tiles = (const device uint*)m.w + ulong(rt) * a.n_cb * (code.bpw_x2 * 4u);
        part[sg][lane] =
            utq_chunk_sum(UtqTrellis(tiles, lut_i8, code, lane), a.n_cb, (threadgroup const bfloat*)xr, sg);
    } else if (live && slot.kind == 1u) {
        const UtqInt8 w((const device char*)m.w, (const device half*)m.s, n, a.k);
        part[sg][lane] = utq_chunk_sum(w, n_cb, row, sg);
    } else if (live) {
        const UtqBf16 w((const device bfloat*)m.w, (const device half*)m.s, n, a.k);
        part[sg][lane] = utq_chunk_sum(w, n_cb, row, sg);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u || !live) return;
    float sum = utq_fold(part, lane);
    if (slot.kind == 0u) sum = (sum * ((const device float*)m.s)[n]) * UTQ_INV_128;
    ushort bits = as_type<ushort>(bfloat(sum));
    if (slot.act != 0u) bits = tf_hc_activation(bits, int(a.streams), slot.act == 2u ? 1 : 0);
    m.y[ulong(tg.y) * slot.y_stride + n] = bits;
}

// The same slots for more rows: 16 SIMD groups take eight rows, reading trellis inputs one rotation prepared.
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_multi_wide(
    const device uchar* w0 [[buffer(0)]],
    const device uchar* w1 [[buffer(1)]],
    const device uchar* w2 [[buffer(2)]],
    const device uchar* w3 [[buffer(3)]],
    const device uchar* s0 [[buffer(4)]],
    const device uchar* s1 [[buffer(5)]],
    const device uchar* s2 [[buffer(6)]],
    const device uchar* s3 [[buffer(7)]],
    const device bfloat* x_rot [[buffer(8)]],
    const device char* lut_i8 [[buffer(12)]],
    const device bfloat* x [[buffer(13)]],
    device ushort* y0 [[buffer(14)]],
    device ushort* y1 [[buffer(15)]],
    device ushort* y2 [[buffer(16)]],
    device ushort* y3 [[buffer(17)]],
    constant UtqMultiArgs& a [[buffer(18)]],
    threadgroup float* sum [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    uint i = 0u;
    while (i + 1u < a.slots && tg.x >= a.slot[i + 1u].first) ++i;
    const UtqSlot slot = a.slot[i];
    const UtqWeights m = i == 0u   ? UtqWeights{w0, s0, nullptr, y0}
                         : i == 1u ? UtqWeights{w1, s1, nullptr, y1}
                         : i == 2u ? UtqWeights{w2, s2, nullptr, y2}
                                   : UtqWeights{w3, s3, nullptr, y3};
    const uint rt = tg.x - slot.first;
    const uint n = rt * 32u + lane;
    const uint at = n < slot.n ? n : 0u;
    const uint first = tg.y * utq_group_rows(g);
    const uint live = min(a.rows - first, utq_group_rows(g));
    const uint n_cb = a.k >> 3u;
    const UtqRows rows{x + ulong(first) * a.k, a.k, live};
    if (slot.kind == 0u) {
        const uint k_pad = a.n_cb * 8u;
        const UtqCode code = utq_code(a.bpw_x2, a.cb_shift, a.lut_off);
        const device uint* tiles = (const device uint*)m.w + ulong(rt) * a.n_cb * (code.bpw_x2 * 4u);
        const UtqRows rotated{x_rot + ulong(first) * k_pad, k_pad, live};
        utq_fold_live(UtqTrellis(tiles, lut_i8, code, lane), a.n_cb, rotated, live, sum, g);
    } else if (slot.kind == 1u) {
        const UtqInt8 w((const device char*)m.w, (const device half*)m.s, at, a.k);
        utq_fold_live(w, n_cb, rows, live, sum, g);
    } else {
        const UtqBf16 w((const device bfloat*)m.w, (const device half*)m.s, at, a.k);
        utq_fold_live(w, n_cb, rows, live, sum, g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n >= slot.n) return;
    for (uint r = sg; r < live; r += sgs) {
        float v = utq_folded(sum, r, g);
        if (slot.kind == 0u) v = (v * ((const device float*)m.s)[n]) * UTQ_INV_128;
        ushort bits = as_type<ushort>(bfloat(v));
        if (slot.act != 0u) bits = tf_hc_activation(bits, int(a.streams), slot.act == 2u ? 1 : 0);
        m.y[ulong(first + r) * slot.y_stride + n] = bits;
    }
}

struct UtqHcArgs {
    uint hidden;
    uint streams;
    uint low;
    uint round_mid;
    uint branch;
    float eps;
};

// One group per row: the optional branch writeback, then each stream's norm in the separate kernels' sum order.
[[max_total_threads_per_threadgroup(1024)]]
kernel void utq_hc_enter(
    device ushort* h [[buffer(0)]],
    const device ushort* branch [[buffer(1)]],
    const device ushort* inject [[buffer(2)]],
    const device float* norm [[buffer(3)]],
    device bfloat* normed [[buffer(4)]],
    constant UtqHcArgs& a [[buffer(5)]],
    threadgroup bfloat* hv [[threadgroup(0)]],
    threadgroup float* part [[threadgroup(1)]],
    threadgroup float* block [[threadgroup(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]],
    uint threads [[threads_per_threadgroup]]
) {
    const uint wide = a.hidden * a.streams;
    device ushort* hr = h + ulong(row) * wide;
    const device ushort* br = branch + ulong(row) * a.hidden;
    const device ushort* ir = inject + ulong(row) * a.streams;
    for (uint u = sg; u < (wide >> 5u); u += sgs) {
        const uint e = u * 32u + lane;
        ushort bits = hr[e];
        if (a.branch != 0u) {
            bits = tf_hc_branch(bits, br[e % a.hidden], ir[e / a.hidden], int(a.round_mid));
            hr[e] = bits;
        }
        hv[e] = as_type<bfloat>(bits);
        const float v = float(hv[e]);
        const float squares = simd_sum(v * v);
        if (lane == 0u) part[u] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < (wide >> 8u); b += threads) {
        float total = 0.0f;
        for (uint k = 0u; k < 8u; ++k) total += part[b * 8u + k];
        block[b] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < a.streams) {
        const uint nt = a.hidden >> 8u;
        float total = 0.0f;
        for (uint j = 0u; j < nt; ++j) total += block[tid * nt + j];
        part[tid] = metal::rsqrt(total / float(a.hidden) + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* out = normed + ulong(row) * wide;
    for (uint e = tid; e < wide; e += threads) out[e] = bfloat((float(hv[e]) * part[e / a.hidden]) * norm[e]);
}

// One group per row and 32 mixed values: the int8_gs64 up projection of every stream, then the gated mean.
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_hc_up_mix(
    const device char* w [[buffer(0)]],
    const device half* s [[buffer(1)]],
    const device bfloat* low [[buffer(2)]],
    const device bfloat* normed [[buffer(3)]],
    device bfloat* mixed [[buffer(4)]],
    constant UtqHcArgs& a [[buffer(5)]],
    threadgroup float* part [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint d = tg.x * 32u + lane;
    const device bfloat* x = low + ulong(tg.y) * a.low;
    typedef threadgroup float (*Part)[16][32];
    for (uint t = 0u; t < a.streams; ++t)
        ((Part)part)[t][sg][lane] = utq_chunk_sum(UtqInt8(w, s, t * a.hidden + d, a.low), a.low >> 3u, x, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0u) return;
    const device bfloat* nr = normed + ulong(tg.y) * a.hidden * a.streams;
    float total = 0.0f;
    for (uint t = 0u; t < a.streams; ++t) {
        const float up = float(bfloat(utq_fold(((Part)part)[t], lane)));
        const float gate = float(bfloat(1.0f / (1.0f + metal::exp(-up))));
        total += float(bfloat(gate * float(nr[t * a.hidden + d])));
    }
    mixed[ulong(tg.y) * a.hidden + d] = bfloat(total / float(a.streams));
}
