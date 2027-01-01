#include <metal_stdlib>
using namespace metal;

struct Qwen27LoraDownParams {
    uint rows;
    uint in_dim;
    uint rank;
};

struct Qwen27LoraUpParams {
    uint rows;
    uint out_dim;
    uint rank;
    uint stride;
    uint col0;
};

// Match qwen35_loop_lora_down: t[row][k] = bf16(sum_i x[row][i] * a_t[i][k]); grid (rows, rank), block (256).
kernel void qwen27_lora_down(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* a_t [[buffer(1)]],
    device bfloat* t [[buffer(2)]],
    constant Qwen27LoraDownParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    const uint row = gid.x;
    const uint k = gid.y;
    if (row >= p.rows || k >= p.rank) return;

    threadgroup float warp_sums[8];
    const ulong x_base = (ulong)row * (ulong)p.in_dim;
    float acc = 0.0f;
    for (uint i = tid; i < p.in_dim; i += 256u) {
        acc += float(x[x_base + (ulong)i]) * float(a_t[(ulong)i * (ulong)p.rank + (ulong)k]);
    }
    const float sg = simd_sum(acc);
    if (simd_lane == 0u) warp_sums[simd_id] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float total = 0.0f;
        for (uint w = 0u; w < 8u; ++w) total += warp_sums[w];
        t[(ulong)row * (ulong)p.rank + (ulong)k] = bfloat(total);
    }
}

// Match qwen35_loop_lora_up: out[row][col0 + j] += bf16(sum_k t[row][k] * b_t[k][j]); grid (cols, rows).
kernel void qwen27_lora_up(
    device bfloat* out [[buffer(0)]],
    device const bfloat* t [[buffer(1)]],
    device const bfloat* b_t [[buffer(2)]],
    constant Qwen27LoraUpParams& p [[buffer(3)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = gid.x * 256u + tid;
    const uint row = gid.y;
    if (row >= p.rows || j >= p.out_dim) return;

    const ulong t_base = (ulong)row * (ulong)p.rank;
    float acc = 0.0f;
    for (uint k = 0u; k < p.rank; ++k) {
        acc += float(t[t_base + (ulong)k]) * float(b_t[(ulong)k * (ulong)p.out_dim + (ulong)j]);
    }
    const ulong out_idx = (ulong)row * (ulong)p.stride + (ulong)p.col0 + (ulong)j;
    const float delta = float(bfloat(acc));
    out[out_idx] = bfloat(float(out[out_idx]) + delta);
}
