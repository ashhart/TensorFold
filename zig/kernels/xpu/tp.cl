// Level Zero P2P collectives for Intel Xe2: rank-ordered FP32 sums (#pragma OPENCL FP_CONTRACT OFF) for exact bits.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel

static inline float bf2f(ushort h) { return as_float((uint)h << 16); }
static inline ushort f2bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf2f(f2bf(f)); }

static inline float wg_sum(float v, local float *red, int nsg) {
    const float s = sub_group_reduce_add(v);
    const int sg = get_sub_group_id();
    if (get_sub_group_local_id() == 0) red[sg] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float tot = 0.0f;
    for (int i = 0; i < nsg; i++) tot += red[i];
    barrier(CLK_LOCAL_MEM_FENCE);
    return tot;
}

// 1-shot P2P AllReduce (FP16): out[i] = fp16_rte(p0[i] + p1[i])
KERNEL(256) void tp2_allreduce_f16(
    global const half *p0,
    global const half *p1,
    global half *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const float4 s = convert_float4(vload4(idx, p0)) + convert_float4(vload4(idx, p1));
    vstore4(convert_half4_rte(s), idx, out);
}

// 1-shot P2P AllReduce (FP16): out[i] = fp16_rte(((p0[i] + p1[i]) + p2[i]) + p3[i])
KERNEL(256) void tp4_allreduce_f16(
    global const half *p0,
    global const half *p1,
    global const half *p2,
    global const half *p3,
    global half *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    float4 s = convert_float4(vload4(idx, p0)) + convert_float4(vload4(idx, p1));
    s = s + convert_float4(vload4(idx, p2));
    s = s + convert_float4(vload4(idx, p3));
    vstore4(convert_half4_rte(s), idx, out);
}

// 2-shot P2P ReduceScatter (FP16): sums slice [off4 .. off4 + slice_n4) into rs_out[0 .. slice_n4)
KERNEL(256) void tp2_rs_f16(
    global const half *p0,
    global const half *p1,
    global half *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    const float4 s = convert_float4(vload4(src, p0)) + convert_float4(vload4(src, p1));
    vstore4(convert_half4_rte(s), idx, rs_out);
}

KERNEL(256) void tp4_rs_f16(
    global const half *p0,
    global const half *p1,
    global const half *p2,
    global const half *p3,
    global half *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    float4 s = convert_float4(vload4(src, p0)) + convert_float4(vload4(src, p1));
    s = s + convert_float4(vload4(src, p2));
    s = s + convert_float4(vload4(src, p3));
    vstore4(convert_half4_rte(s), idx, rs_out);
}

// 1-shot P2P AllReduce (BF16) for BF16/FlashNext activations
KERNEL(256) void tp2_allreduce_bf16(
    global const ushort *p0,
    global const ushort *p1,
    global ushort *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const ushort4 a0 = vload4(idx, p0), a1 = vload4(idx, p1);
    ushort4 r;
    r.s0 = f2bf(bf2f(a0.s0) + bf2f(a1.s0));
    r.s1 = f2bf(bf2f(a0.s1) + bf2f(a1.s1));
    r.s2 = f2bf(bf2f(a0.s2) + bf2f(a1.s2));
    r.s3 = f2bf(bf2f(a0.s3) + bf2f(a1.s3));
    vstore4(r, idx, out);
}

KERNEL(256) void tp4_allreduce_bf16(
    global const ushort *p0,
    global const ushort *p1,
    global const ushort *p2,
    global const ushort *p3,
    global ushort *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    const ushort4 a0 = vload4(idx, p0), a1 = vload4(idx, p1), a2 = vload4(idx, p2), a3 = vload4(idx, p3);
    ushort4 r;
    r.s0 = f2bf(((bf2f(a0.s0) + bf2f(a1.s0)) + bf2f(a2.s0)) + bf2f(a3.s0));
    r.s1 = f2bf(((bf2f(a0.s1) + bf2f(a1.s1)) + bf2f(a2.s1)) + bf2f(a3.s1));
    r.s2 = f2bf(((bf2f(a0.s2) + bf2f(a1.s2)) + bf2f(a2.s2)) + bf2f(a3.s2));
    r.s3 = f2bf(((bf2f(a0.s3) + bf2f(a1.s3)) + bf2f(a2.s3)) + bf2f(a3.s3));
    vstore4(r, idx, out);
}

// 1-shot P2P AllReduce (FP32) for FlashNext routed MoE / FP32 partials
KERNEL(256) void tp2_allreduce_f32(
    global const float *p0,
    global const float *p1,
    global float *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    vstore4(vload4(idx, p0) + vload4(idx, p1), idx, out);
}

KERNEL(256) void tp4_allreduce_f32(
    global const float *p0,
    global const float *p1,
    global const float *p2,
    global const float *p3,
    global float *out,
    int n4)
{
    const int idx = get_global_id(0);
    if (idx >= n4) return;
    float4 s = vload4(idx, p0) + vload4(idx, p1);
    s = s + vload4(idx, p2);
    s = s + vload4(idx, p3);
    vstore4(s, idx, out);
}

KERNEL(256) void tp4_rs_f32(
    global const float *p0,
    global const float *p1,
    global const float *p2,
    global const float *p3,
    global float *rs_out,
    int off4,
    int slice_n4)
{
    const int idx = get_global_id(0);
    if (idx >= slice_n4) return;
    const int src = off4 + idx;
    float4 s = vload4(src, p0) + vload4(src, p1);
    s = s + vload4(src, p2);
    s = s + vload4(src, p3);
    vstore4(s, idx, rs_out);
}

// XPU_TP_SPIN=1: event-free TP=2 FP32 peer-store spin AllReduce (1 CTA of 256, up to 48 rows x 2560).
#define TP_SPIN_MAX_N4 30720
#define TP_SPIN_WATCHDOG 50000000u
#define TP_SPIN_WG 256

KERNEL(TP_SPIN_WG) void tp2_allreduce_f32_spin(
    global const float *send,
    global float *peer_recv,
    global const float *local_recv,
    global uint *peer_flag,
    global uint *local_flag,
    global uint *local_epoch,
    global uint *err,
    global float *out,
    int n4,
    int slot_n4,
    int rank)
{
    local uint ep_s;
    const int lid = get_local_id(0);
    if (lid == 0) ep_s = *local_epoch + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_s;
    const int base = (int)(ep & 1u) * slot_n4;
    for (int i = lid; i < n4; i += 256) vstore4(vload4(i, send), base + i, peer_recv);
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        atomic_store_explicit((volatile global atomic_uint *)peer_flag, ep, memory_order_release, memory_scope_all_svm_devices);
        uint spins = 0u;
        while ((int)(atomic_load_explicit((volatile global atomic_uint *)local_flag, memory_order_relaxed, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins >= TP_SPIN_WATCHDOG) {
                *err = 1u;
                break;
            }
        }
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
    for (int i = lid; i < n4; i += 256) {
        const float4 mine = vload4(i, send);
        const float4 peer = vload4(base + i, local_recv);
        vstore4(rank == 0 ? mine + peer : peer + mine, i, out);
    }
    if (lid == 0) *local_epoch = ep;
}

// XPU_TP_HC_FUSE=1: fused TP=2 spin AllReduce + 4-stream HC writeback + RMSNorm (d = c*256+lid, bit-exact).
KERNEL(256) void tp2_allreduce_hc_norm_spin(
    global const float *send,
    global float *peer_recv,
    global const float *local_recv,
    global uint *peer_flags,
    global uint *local_flags,
    global uint *local_epochs,
    global uint *err,
    global ushort *H,
    global const ushort *INJ,
    global const float *SCALE,
    global ushort *NORM,
    float eps,
    int D,
    int slot_n4,
    int rank)
{
    local uint ep_s;
    local float red[16];
    const int r = get_group_id(0);
    const int lid = get_local_id(0);
    const int nchunks = D >> 8;
    const long row_off = (long)r * (long)D;
    if (lid == 0) ep_s = local_epochs[r * 16] + 1u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint ep = ep_s;
    const long slot_off = (long)(ep & 1u) * (long)slot_n4 * 4L + row_off;

    float mine[10];
    for (int c = 0; c < nchunks; c++) {
        const int d = c * 256 + lid;
        mine[c] = send[row_off + d];
        peer_recv[slot_off + d] = mine[c];
    }

    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    if (lid == 0) {
        atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
        atomic_store_explicit((volatile global atomic_uint *)(peer_flags + r * 16), ep, memory_order_release, memory_scope_all_svm_devices);
        uint spins = 0u;
        while ((int)(atomic_load_explicit((volatile global atomic_uint *)(local_flags + r * 16), memory_order_relaxed, memory_scope_all_svm_devices) - ep) < 0) {
            if (++spins >= TP_SPIN_WATCHDOG) {
                *err = 1u;
                break;
            }
        }
    }
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_all_svm_devices);
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);

    float b[10];
    for (int c = 0; c < nchunks; c++) {
        const int d = c * 256 + lid;
        const float peer = local_recv[slot_off + d];
        b[c] = rbf(rank == 0 ? mine[c] + peer : peer + mine[c]);
    }

    #pragma unroll 1
    for (int s = 0; s < 4; s++) {
        global ushort *hrow = H + (long)r * (4 * D) + (long)s * D;
        global ushort *nrow = NORM + (long)r * (4 * D) + (long)s * D;
        global const float *srow = SCALE + (long)s * D;
        const float inj_v = bf2f(INJ[(long)r * 4 + s]);
        float hv[10];
        float ss = 0.0f;
        for (int c = 0; c < nchunks; c++) {
            const int d = c * 256 + lid;
            const float v = rbf(fma(b[c], inj_v, bf2f(hrow[d])));
            hrow[d] = f2bf(v);
            hv[c] = v;
            ss = fma(v, v, ss);
        }
        const float tot = wg_sum(ss, red, 16);
        const float rinv = rsqrt(tot / (float)D + eps);
        for (int c = 0; c < nchunks; c++) {
            const int d = c * 256 + lid;
            nrow[d] = f2bf((hv[c] * rinv) * srow[d]);
        }
    }

    if (lid == 0) local_epochs[r * 16] = ep;
}
