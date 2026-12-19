// Assemble after fitq_dequant.metal; all dispatches use 128 threads and disjoint input/output buffers.
inline uint tf_fitq_sign(const device uchar* p, ulong i) { return (p[i / 8] >> (i % 8)) & 1; }

inline float tf_fitq_neg(float x, uint s) { return as_type<float>(as_type<uint>(x) ^ (s << 31)); }

inline float tf_fitq_root(uint b) {
    if (b == 128) return as_type<float>(0x413504F3u);
    if (b == 256) return 16.0f;
    if (b == 512) return as_type<float>(0x41B504F3u);
    return 1.0f;
}

inline void tf_fitq_fwht(threadgroup float* x, uint b, uint tid) {
    for (uint h = 1; h < b; h *= 2) {
        for (uint p = tid; p < b / 2; p += 128) {
            const uint j = 2 * h * (p / h) + p % h;
            const float a = x[j], c = x[j + h];
            x[j] = a + c;
            x[j + h] = a - c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct tf_fitq_rot_args { uint count, after; };

inline void tf_fitq_rotate(const device float* x, const device uchar* signs, device float* y,
    constant tf_fitq_rot_args& a, uint block, uint tid, uint b, threadgroup float* sm) {
    const ulong base = ulong(block) * b;
    if (base >= a.count) return;
    for (uint j = tid; j < b; j += 128)
        sm[j] = tf_fitq_neg(x[base + j], a.after == 0 ? tf_fitq_sign(signs, base + j) : 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_fitq_fwht(sm, b, tid);
    for (uint j = tid; j < b; j += 128) {
        const float v = sm[j] / tf_fitq_root(b);
        y[base + j] = tf_fitq_neg(v, a.after != 0 ? tf_fitq_sign(signs, base + j) : 0);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_128(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[128];
    tf_fitq_rotate(x, s, y, a, g, t, 128, sm);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_256(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[256];
    tf_fitq_rotate(x, s, y, a, g, t, 256, sm);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_rot_512(const device float* x [[buffer(0)]],
    const device uchar* s [[buffer(1)]], device float* y [[buffer(2)]],
    constant tf_fitq_rot_args& a [[buffer(3)]], uint g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float sm[512];
    tf_fitq_rotate(x, s, y, a, g, t, 512, sm);
}

inline ushort tf_fitq_bf16(float f) {
    const uint u = as_type<uint>(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return ushort((u >> 16) | 0x40u);
    return ushort((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline void tf_fitq_matvec(const device uchar* p, const device uchar* scales,
    const device uchar* si, const device uchar* so, const device ushort* x, device ushort* y,
    constant tf_fitq_args& a, uint rowblock, uint token, uint slot, uint expert, uint tid,
    threadgroup float* input, threadgroup float* output) {
    const uint b = a.rot_out, first = rowblock * b;
    const ulong dest = (ulong(token) * a.topk + slot) * a.n;
    if (expert >= a.experts) {
        for (uint j = tid; j < b; j += 128) y[dest + first + j] = 0;
        return;
    }
    si += ulong(expert) * ((ulong(a.k) + 31) / 32) * 4;
    so += ulong(expert) * ((ulong(a.n) + 31) / 32) * 4;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint col = 0; col < a.k; col += a.rot_in) {
        for (uint j = tid; j < a.rot_in; j += 128) {
            const float v = as_type<float>(uint(x[ulong(token) * a.k + col + j]) << 16);
            input[j] = tf_fitq_neg(v, a.rot_in == 1 ? 0 : tf_fitq_sign(si, col + j));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tf_fitq_fwht(input, a.rot_in, tid);
        for (uint j = tid; j < a.rot_in; j += 128) input[j] /= tf_fitq_root(a.rot_in);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = tid; r < b; r += 128) {
            float sum = acc[r / 128];
            for (uint j = 0; j < a.rot_in; ++j) {
                const float product = tf_fitq_weight(p, scales, a, expert, first + r, col + j) * input[j];
                sum = sum + product;
            }
            acc[r / 128] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint r = tid; r < b; r += 128) output[r] = acc[r / 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tf_fitq_fwht(output, b, tid);
    for (uint r = tid; r < b; r += 128) {
        const float v = output[r] / tf_fitq_root(b);
        y[dest + first + r] = tf_fitq_bf16(tf_fitq_neg(v, b == 1 ? 0 : tf_fitq_sign(so, first + r)));
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_gemv_bf16(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], const device uchar* si [[buffer(2)]],
    const device uchar* so [[buffer(3)]], const device ushort* x [[buffer(4)]],
    device ushort* y [[buffer(5)]], constant tf_fitq_args& a [[buffer(6)]],
    uint3 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float input[512], output[512];
    if (g.x >= a.n / a.rot_out || g.y >= a.tokens) return;
    tf_fitq_matvec(p, scales, si, so, x, y, a, g.x, g.y, 0, 0, t, input, output);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_metal_fitq_moe_gemv_bf16(const device uchar* p [[buffer(0)]],
    const device uchar* scales [[buffer(1)]], const device uchar* si [[buffer(2)]],
    const device uchar* so [[buffer(3)]], const device ushort* x [[buffer(4)]],
    device ushort* y [[buffer(5)]], constant tf_fitq_args& a [[buffer(6)]],
    const device uint* routes [[buffer(7)]], uint3 g [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
    threadgroup float input[512], output[512];
    if (g.x >= a.n / a.rot_out || g.y >= a.tokens || g.z >= a.topk) return;
    const uint e = routes[ulong(g.y) * a.topk + g.z];
    tf_fitq_matvec(p, scales, si, so, x, y, a, g.x, g.y, g.z, e, t, input, output);
}
