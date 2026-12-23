// Clean-room native Metal utq.v1 input rotation and packed trellis projection kernels (BF16 input, FP32 FMA).
#include <metal_stdlib>
using namespace metal;

constant uint UTQ_MUL_CONST = 0x6B859E4Du;
constant float UTQ_INV_128 = 0.0078125f;
constant float UTQ_INV_SQRT_128 = 0.08838834764831844f;

struct UtqRotArgs {
    uint orig_k;
    uint k_pad;
    uint rows;
    uint pad0;
};

struct UtqProjArgs {
    uint n_rt;
    uint n_cb;
    uint eff_n;
    uint rows;
    uint bpw_x2;
    uint cb_shift;
    uint lut_off;
    uint pad0;
};

static inline uint utq_ring_word(const device uint* tile, uint nw, uint idx) {
    if (idx == 0u) return tile[nw - 1u];
    if (idx <= nw) return tile[idx - 1u];
    return 0u;
}

// Applies packed 1-bit signs and orthonormal Sylvester FWHT-128 to BF16-rounded rows, writing BF16 scratch.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_rot_bf16(
    const device float* x_in [[buffer(0)]],
    const device uint* signs [[buffer(1)]],
    device bfloat* x_rot [[buffer(2)]],
    constant UtqRotArgs& args [[buffer(3)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint blk = tg_id.x;
    const uint row = tg_id.y;
    if (row >= args.rows || blk >= (args.k_pad >> 7u)) return;
    const uint k = blk * 128u + tid;

    threadgroup float buf[128];
    float v = 0.0f;
    if (k < args.orig_k) {
        v = float(bfloat(x_in[row * args.orig_k + k]));
    }
    const uint word = signs[k >> 5u];
    const uint bit = (word >> (k & 31u)) & 1u;
    buf[tid] = (bit != 0u) ? -v : v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1u; step < 128u; step <<= 1u) {
        const bool hi = (tid & step) != 0u;
        const uint partner = tid ^ step;
        const float self_v = buf[tid];
        const float other_v = buf[partner];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = hi ? (other_v - self_v) : (self_v + other_v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    x_rot[row * args.k_pad + k] = bfloat(buf[tid] * UTQ_INV_SQRT_128);
}

// Decodes packed TILE_32x8 utq.v1 tiles against BF16 rotated inputs with 4-simdgroup strided FP32 FMA accumulation.
[[max_total_threads_per_threadgroup(128)]]
kernel void utq_proj_bf16(
    const device uint* words [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device bfloat* x_rot [[buffer(2)]],
    const device char* lut_i8 [[buffer(3)]],
    device float* y_out [[buffer(4)]],
    constant UtqProjArgs& args [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint rt = tg_id.x;
    const uint row = tg_id.y;
    if (rt >= args.n_rt || row >= args.rows) return;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;
    const uint r = rt * 32u + lane;
    const uint nw = args.bpw_x2 * 4u;
    const uint ke = args.bpw_x2 >> 1u;
    const uint ko = (args.bpw_x2 + 1u) >> 1u;
    const uint b0 = 16u + 4u * lane * args.bpw_x2 + ke;
    const uint word_idx = b0 >> 5u;
    const uint bit_off = b0 & 31u;
    const uint k_pad = args.n_cb * 8u;
    const device bfloat* x_row = x_rot + row * k_pad;
    const device char* lut = lut_i8 + args.lut_off;

    float acc = 0.0f;
    if (r < args.eff_n) {
        for (uint cb_i = sg; cb_i < args.n_cb; cb_i += 4u) {
            const device uint* tile = words + (rt * args.n_cb + cb_i) * nw;
            const ulong w0 = ulong(utq_ring_word(tile, nw, word_idx));
            const ulong w1 = ulong(utq_ring_word(tile, nw, word_idx + 1u));
            const ulong w2 = ulong(utq_ring_word(tile, nw, word_idx + 2u));
            const ulong lo64 = w0 | (w1 << 32u);
            const ulong bits = (bit_off == 0u) ? lo64 : ((lo64 >> bit_off) | (w2 << (64u - bit_off)));

            for (uint pair = 0u; pair < 4u; ++pair) {
                const uint sh0 = pair * args.bpw_x2;
                const uint sh1 = sh0 + ko;
                const uint s0 = uint(bits >> sh0) & 0xFFFFu;
                const uint s1 = uint(bits >> sh1) & 0xFFFFu;
                const float q0 = float(lut[(s0 * UTQ_MUL_CONST) >> args.cb_shift]) * UTQ_INV_128;
                const float q1 = float(lut[(s1 * UTQ_MUL_CONST) >> args.cb_shift]) * UTQ_INV_128;
                const uint k0 = cb_i * 8u + pair * 2u;
                acc = fma(q0, float(x_row[k0]), acc);
                acc = fma(q1, float(x_row[k0 + 1u]), acc);
            }
        }
    }

    threadgroup float partial[4][32];
    partial[sg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && r < args.eff_n) {
        const float sum = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
        y_out[row * args.eff_n + r] = sum * scales[r];
    }
}
