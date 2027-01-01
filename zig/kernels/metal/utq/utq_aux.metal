// Clean-room int8_gs64 and BF16 projections: BF16 rows, FP32 FMA accumulation, BF16 output.
struct UtqAuxArgs {
    uint n;
    uint k;
    uint rows;
    uint y_stride;
};

// Narrow rows: one group per 32 outputs and input row; SIMD group s sums chunk s.
template <typename W, typename T>
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_aux_rows(
    const device T* w [[buffer(0)]],
    const device half* s [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant UtqAuxArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    const uint n = tg.x * 32u + lane;
    threadgroup float part[16][32];
    if (n < a.n) part[sg][lane] = utq_chunk_sum(W(w, s, n, a.k), a.k >> 3u, x + ulong(tg.y) * a.k, sg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && n < a.n) y[ulong(tg.y) * a.y_stride + n] = bfloat(utq_fold(part, lane));
}

// Wide rows: one group per 32 outputs and up to 16 input rows, in the same accumulation order.
template <typename W, typename T>
[[max_total_threads_per_threadgroup(512)]]
kernel void utq_aux_wide(
    const device T* w [[buffer(0)]],
    const device half* s [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant UtqAuxArgs& a [[buffer(4)]],
    threadgroup float* sum [[threadgroup(0)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint sgs [[simdgroups_per_threadgroup]]
) {
    const UtqGroup g{sgs, sg, lane};
    const uint n = tg.x * 32u + lane;
    const uint first = tg.y * utq_group_rows(g);
    const uint live = min(a.rows - first, utq_group_rows(g));
    const UtqRows rows{x + ulong(first) * a.k, a.k, live};
    // Lanes past the last output repeat output 0 and write nothing.
    threadgroup bfloat stage[4 * UTQ_WIDE * 8];
    utq_fold_live(W(w, s, n < a.n ? n : 0u, a.k), a.k >> 3u, rows, live, sum, g, stage);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (n >= a.n) return;
    for (uint i = sg; i < live; i += sgs)
        y[ulong(first + i) * a.y_stride + n] = bfloat(utq_folded(sum, i, g));
}

typedef decltype(utq_aux_rows<UtqInt8, char>) utq_int8_rows_t;
typedef decltype(utq_aux_wide<UtqInt8, char>) utq_int8_wide_t;
typedef decltype(utq_aux_rows<UtqBf16, bfloat>) utq_bf16_rows_t;
typedef decltype(utq_aux_wide<UtqBf16, bfloat>) utq_bf16_wide_t;
template [[host_name("utq_int8_rows")]] kernel utq_int8_rows_t utq_aux_rows<UtqInt8, char>;
template [[host_name("utq_int8_wide")]] kernel utq_int8_wide_t utq_aux_wide<UtqInt8, char>;
template [[host_name("utq_bf16_rows")]] kernel utq_bf16_rows_t utq_aux_rows<UtqBf16, bfloat>;
template [[host_name("utq_bf16_wide")]] kernel utq_bf16_wide_t utq_aux_wide<UtqBf16, bfloat>;
