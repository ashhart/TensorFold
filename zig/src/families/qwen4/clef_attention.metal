// Dedicated Clef-2 arithmetic. Q/K/V and index caches retain their Qwen4 token-major layout.
#include <metal_stdlib>
using namespace metal;

struct Args {
    uint start, rows, score_stride, ids_stride;
    uint vision, gated, record_rows;
};
inline float bf(float x) { return float(bfloat(x)); }

// Match the CUDA sinf/cosf range reduction and polynomials for Clef-2's
// bounded rotary angles. A one-ULP change can cross the BF16 midpoint.
inline float2 rotary_pair(float angle) {
    float q = rint(angle * as_type<float>(0x3f22f983u));
    float x = fma(q, as_type<float>(0xbfc90fdau), angle);
    x = fma(q, as_type<float>(0xb3a22168u), x);
    x = fma(q, as_type<float>(0xa7c234c5u), x);
    float z = x*x;
    float s = fma(as_type<float>(0xb94d4153u), z, as_type<float>(0x3c0885e4u));
    s = fma(s, z, as_type<float>(0xbe2aaaa8u));
    s = fma(s, z*x, x);
    float c = fma(as_type<float>(0x37cbac00u), z, as_type<float>(0xbab607edu));
    c = fma(c, z, as_type<float>(0x3d2aaabbu));
    c = fma(c, z, as_type<float>(0xbeffffffu));
    c = fma(c, z, 1.0f);
    float2 cs = (int(q) & 1) ? float2(-s, c) : float2(c, s);
    return (int(q) & 2) ? -cs : cs;
}

// Each SIMD lane handles four adjacent components, plus their second half for Q and K.
template<uint D, bool key = false>
inline bfloat norm_rope(float x, float gamma, uint d, uint row, uint position,
                        constant int *pos3, constant float *rope, constant Args &a,
                        threadgroup float *tmp) {
    if (d < D) tmp[d] = x*x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d < 32) {
        uint j = 4*d;
        float t = tmp[j] + tmp[j+1] + tmp[j+2] + tmp[j+3];
        if (key && a.record_rows < 8) {
            t += tmp[j+128] + tmp[j+129] + tmp[j+130] + tmp[j+131];
        } else if (D == 256) {
            t = (tmp[j]+tmp[j+128]) + (tmp[j+1]+tmp[j+129])
              + (tmp[j+2]+tmp[j+130]) + (tmp[j+3]+tmp[j+131]);
        }
        for (ushort step = 16; step; step >>= 1) t += simd_shuffle_down(t, step);
        if (d == 0) tmp[D] = clef_rsqrt(t / float(D) + 1.0e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float n = bf((x * tmp[D]) * gamma);
    if (d < D) tmp[d] = n;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d >= 64) return bfloat(n);
    uint i = d % 32;
    float pos = a.vision ? float(pos3[row*3 + i%3]) : float(position);
    float2 cs = rotary_pair(pos * rope[3+i]);
    float other = d < 32 ? -tmp[d^32] : tmp[d^32];
    return bfloat(bf(n * bf(cs.x)) + bf(other * bf(cs.y)));
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void clef_qsa_prep(device const bfloat *proj [[buffer(0)]], device const float *qw [[buffer(1)]],
                   device const float *kw [[buffer(2)]], device const float *iw [[buffer(3)]],
                   constant float *rope [[buffer(4)]], device bfloat *q [[buffer(5)]],
                   device bfloat *k [[buffer(6)]], device bfloat *v [[buffer(7)]],
                   device bfloat *iq [[buffer(8)]], device bfloat *ik [[buffer(9)]],
                   constant Args &a [[buffer(10)]], constant int *pos3 [[buffer(11)]],
                   uint2 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint head = group.x, r = group.y, pos = a.start + r;
    device const bfloat *p = proj + r*9856;
    threadgroup float tmp[257];
    if (head < 16) {
        q[(r*16+head)*256+d] = norm_rope<256>(float(p[head*512+d]), qw[d], d, r, pos, pos3, rope, a, tmp);
    } else if (head < 18) {
        uint j = (head-16)*256+d;
        k[pos*512+j] = norm_rope<256, true>(float(p[8192+j]), kw[d], d, r, pos, pos3, rope, a, tmp);
        v[pos*512+j] = p[8704+j];
    } else {
        // All 256 lanes participate in the barriers even for 128-wide index vectors.
        uint i = (head-18)*128 + (d%128);
        float x = float(p[9216+i]);
        bfloat y = norm_rope<128>(x, iw[d%128], d, r, pos, pos3, rope, a, tmp);
        if (d >= 128) return;
        iq[r*512+i] = y;
        if (head == 18) ik[pos*128+d] = p[9728+d];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void clef_qsa_pool(device const bfloat *ik [[buffer(0)]], device const float *kw [[buffer(1)]],
                   constant float *rope [[buffer(2)]], device bfloat *out [[buffer(3)]],
                   constant Args &a [[buffer(4)]], constant int *pos3 [[buffer(5)]],
                   uint j [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    uint block = a.start/4 + j;
    device const bfloat *p = ik + block*512 + d;
    float x = bf((float(p[0])+float(p[128])+float(p[256])+float(p[384]))*0.25f);
    threadgroup float tmp[129];
    out[block*128+d] = norm_rope<128>(x, kw[d], d, j, 4*block, pos3, rope, a, tmp);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void clef_qsa_scores(device const bfloat *q [[buffer(0)]], device const bfloat *pool [[buffer(1)]],
                     device float *scores [[buffer(2)]], constant Args &a [[buffer(3)]],
                     uint2 pos [[thread_position_in_grid]]) {
    uint r = pos.y, block = pos.x, complete = (a.start + r + 1) / 4;
    if (complete <= 512 || block >= complete) return;
    float sum = 0;
    for (uint h = 0; h < 4; ++h) {
        device const ushort *x = (device const ushort *)(q + r*512 + h*128);
        device const ushort *k = (device const ushort *)(pool + block*128);
        float dot_product = 0;
        for (uint i = 0; i < 128; i += 16) {
            ushort left[16], right[16];
            for (uint t = 0; t < 16; ++t) {
                left[t] = x[i+t];
                right[t] = k[i+t];
            }
            dot_product = mma<16>(dot_product, left, right);
        }
        sum += max(0.0f, bf(dot_product));
    }
    scores[r*a.score_stride+block] = sum * 0.08838834764831844f;
}

// Use absolute 128-key tiles, retaining the running max and denominator in FP32.
// Round only the unnormalized exponentials fed to the value product.
[[kernel, max_total_threads_per_threadgroup(256)]]
void clef_qsa_sdpa(device const bfloat *q [[buffer(0)]], device const bfloat *keys [[buffer(1)]],
                   device const bfloat *values [[buffer(2)]], device const int *ids [[buffer(3)]],
                   device const bfloat *proj [[buffer(4)]], device bfloat *out [[buffer(5)]],
                   constant Args &a [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                   uint d [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint h = group.x, r = group.y, end = a.start + r + 1, kv = (h/8)*256;
    uint complete = end / 4;
    threadgroup uchar selected[2048];
    if (complete > 512) {
        for (uint i=d; i<complete; i+=256) selected[i]=0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=d; i<512; i+=256) selected[ids[r*a.ids_stride+i*4]/4]=1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint base = (r*16+h)*256;
    // Both dot products in the CUDA attention tile use m16n8k8. Keep
    // successive groups of eight in order, including across tile boundaries.
    threadgroup ushort query[256], prob[128];
    query[d] = as_type<ushort>(q[base+d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float score[128], denom_part[4], high;
    float top = -INFINITY, total = 0, running = 0;
    for (uint start = 0; start < end; start += 128) {
        if (d < 128) {
            uint j = start+d;
            float s = -INFINITY;
            if (j < end && (complete <= 512 || j/4 >= complete || selected[j/4])) {
                device const bfloat *k = keys + j*512 + kv;
                float acc = 0;
                for (uint i = 0; i < 256; i += 8) {
                    ushort x[8], y[8];
                    for (uint t = 0; t < 8; ++t) {
                        x[t] = query[i+t];
                        y[t] = as_type<ushort>(k[i+t]);
                    }
                    acc = mma<8>(acc, x, y);
                }
                s = acc * (0.0625f * 1.4426950408889634f);
            }
            score[d] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float m = max(max(score[lane],score[lane+32]),max(score[lane+64],score[lane+96]));
            float next = max(top, simd_max(m));
            if (!lane) high = next;
            uint first = ((lane%16)/4)*32 + (lane%4)*2;
            float part = 0;
            for (uint j=0; j<8; ++j) {
                uint i = first+(j/2)*8+j%2;
                float e = clef_ex2(score[i] - (next == -INFINITY ? 0.0f : next));
                part += e;
                if (lane < 16) prob[i] = as_type<ushort>(bfloat(e));
            }
            part += simd_shuffle_xor(part, 1);
            part += simd_shuffle_xor(part, 2);
            if (lane < 16 && !(lane%4)) denom_part[lane/4]=part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rescale = high > top ? clef_ex2(top-high) : 1.0f;
        total *= rescale;
        for (uint k=0; k<4; ++k) total += denom_part[k];
        top = high;
        float tile = 0;
        for (uint i = 0; i < min(128u, end-start); i += 8) {
            ushort x[8], y[8];
            for (uint t = 0; t < 8; ++t) {
                uint j = start+i+t;
                x[t] = prob[i+t];
                y[t] = j < end ? as_type<ushort>(values[j*512+kv+d]) : 0;
            }
            tile = mma<8>(tile, x, y);
        }
        // A causal prefix can finish before the final tile of the record.
        // Later masked tiles contribute zero, with the reciprocal applied only at the end.
        if (start+128 < a.record_rows) running = fma(running, rescale, tile);
        else {
            float scale = 1.0f / total;
            running = fma(scale, tile, (scale*rescale)*running);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (((end + 127) / 128) * 128 < a.record_rows) running *= 1.0f / total;
    float y = bf(running);
    if (a.gated) {
        float g = float(proj[r*9856+h*512+256+d]);
        y *= bf(1.0f / (1.0f + clef_expf(-g)));
    }
    out[base+d] = bfloat(y);
}
