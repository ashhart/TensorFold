// Clef-2 decision-only precision boundaries. All tensor dimensions are
// checked when attaching the head. The ordinary Qwen4 graph retains BF16.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

static inline float bf(float x) { return float(bfloat(x)); }
static inline float sig(float x) { return 1.0f / (1.0f + clef_expf(-x)); }
static inline float sum32(float f) {
    for (ushort d = 16; d; d >>= 1) f += simd_shuffle_down(f, d);
    return simd_broadcast(f, 0u);
}
static inline float inv_rms(float4 sums) {
    return clef_rsqrt(sum32(sums.x + sums.y + sums.z + sums.w) / 2048.0f + 1.0e-6f);
}

kernel void clef_expand(device const bfloat *h [[buffer(0)]], device float *res [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    res[i] = float(h[i]);
}

// Keep normalized FP32 values for the HC mix, but use BF16 projections.
kernel void clef_norm(device const float *res [[buffer(0)]], device const float *gamma [[buffer(1)]],
                      device float *norm [[buffer(2)]], device bfloat *proj [[buffer(3)]],
                      constant uint &first [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint base = row * 2048;
    float4 sums(0.0f);
    for (uint j = lane * 4; j < 2048; j += 128) {
        float4 x = *((device const float4*)(res + base + j));
        sums += x*x;
    }
    float inv = inv_rms(sums);
    for (uint j = lane; j < 2048; j += 32) {
        uint i = base + j;
        float x = (res[i] * inv) * gamma[i % 8192];
        norm[i] = first ? bf(x) : x;
        proj[i] = bfloat(x);
    }
}

kernel void clef_combine(device const bfloat *high [[buffer(0)]], device const float *norm [[buffer(1)]],
                         device bfloat *out [[buffer(2)]], constant uint &first [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint base = (i / 2048) * 8192 + (i % 2048);
    float s = 0.0f;
    for (uint j = base; j < base + 8192; j += 2048) {
        float product = bf(sig(float(high[j]))) * norm[j];
        s += first ? bf(product) : product;
    }
    out[i] = bfloat(s * 0.25f);
}

// The attention branch stays BF16, while the expert branch has a float
// sum of two independently rounded terms after the first layer.
kernel void clef_inject(device float *res [[buffer(0)]], device const ushort *branch [[buffer(1)]],
                        device const bfloat *inj [[buffer(2)]], constant uint2 &mode [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    uint j = (i / 8192) * 2048 + i % 2048;
    float x = mode.y ? ((device const float *)branch)[j] : float(as_type<bfloat>(branch[j]));
    if (mode.x) x = bf(x);
    float p = x * float(inj[i / 2048]);
    float s = res[i] + ((mode.x || !mode.y) ? bf(p) : p);
    res[i] = mode.x ? bf(s) : s;
}

// A full softmax precedes top-eight renormalization. Preserve the CUDA tie
// permutation because the following expert reduction has four partial sums.
struct Route { uint width, top, rows, logits, picks, weights; };
kernel void clef_route(device const bfloat *logits [[buffer(0)]], device int *picks [[buffer(1)]],
                       device bfloat *weights [[buffer(2)]], constant Route &a [[buffer(3)]],
                       uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    if (a.width != 256 || a.top != 8 || row >= a.rows) return;
    float p[8], high = -INFINITY;
    bool invalid = false;
    for (uint j = 0; j < 8; ++j) {
        p[j] = float(logits[row*256 + lane + j*32]);
        invalid |= !isfinite(p[j]);
        high = max(high, p[j]);
    }
    if (simd_any(invalid)) {
        // Keep the gather in bounds and propagate invalid rows to the finite check.
        if (lane < 8) {
            picks[row*8 + lane] = int(lane);
            weights[row*8 + lane] = bfloat(NAN);
        }
        return;
    }
    high = simd_max(high);
    float total = 0;
    for (uint j = 0; j < 8; ++j) {
        p[j] = clef_expf(p[j] - high);
        total += p[j];
    }
    for (ushort d = 16; d; d >>= 1) total += simd_shuffle_xor(total, d);
    float selected = 0;
    int expert = -1;
    for (uint k = 0; k < 8; ++k) {
        float best = -1;
        int id = -1;
        for (uint j = 0; j < 8; ++j) {
            if (p[j] > best) { best = p[j]; id = int(lane + j*32); }
        }
        for (ushort d = 16; d; d >>= 1) {
            float other = simd_shuffle_xor(best, d);
            int idx = simd_shuffle_xor(id, d);
            if (other > best || (other == best && idx < id)) { best = other; id = idx; }
        }
        if (lane == k) { selected = best / total; expert = id; }
        if (lane == (uint(id) & 31)) p[id >> 5] = -1;
    }
    // Gather above-cutoff experts by ID, then the cutoff ties by ID. The
    // padded 32-lane bitonic sort deliberately swaps equal values.
    float cutoff = simd_shuffle(selected, 7);
    int key = expert + (selected == cutoff ? 256 : 0);
    uint rank = 0;
    for (ushort j = 0; j < 8; ++j) rank += simd_shuffle(key, j) < key;
    ushort source = 0;
    for (ushort j = 0; j < 8; ++j) if (simd_shuffle(rank, j) == lane) source = j;
    selected = simd_shuffle(selected, source);
    expert = simd_shuffle(expert, source);
    if (lane >= 8) { selected = -1; expert = -1; }
    for (ushort size = 2; size <= 32; size *= 2) {
        for (ushort gap = size/2; gap; gap >>= 1) {
            float other = simd_shuffle_xor(selected, gap);
            int idx = simd_shuffle_xor(expert, gap);
            bool swap = (lane & gap) ? other <= selected : selected <= other;
            if (swap != bool(lane & size)) { selected = other; expert = idx; }
        }
    }
    float norm = selected;
    for (ushort d = 4; d; d >>= 1) norm += simd_shuffle_down(norm, d);
    norm = simd_broadcast(norm, 0u);
    if (lane < 8) {
        picks[row*8 + lane] = expert;
        weights[row*8 + lane] = bfloat(selected / norm);
    }
}

kernel void clef_experts(device const bfloat *expert [[buffer(0)]], device const bfloat *weights [[buffer(1)]],
                         device const bfloat *shared [[buffer(2)]], device const bfloat *gate [[buffer(3)]],
                         device float *out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint row = i / 2048;
    float acc[4] = {};
    for (uint j = 0; j < 8; ++j) {
        uint slot = row * 8 + j;
        acc[j % 4] += bf(float(expert[slot * 2048 + i % 2048]) * float(weights[slot]));
    }
    out[i] = bf(acc[0] + acc[1] + acc[2] + acc[3]) + bf(bf(sig(float(gate[row]))) * float(shared[i]));
}

// PLE is the boundary at which the carry first widens. Only the input
// to the convolution and the stored nine-row tail are rounded to BF16.
kernel void clef_ple_gate(device const bfloat *kv [[buffer(0)]], device const float *res [[buffer(1)]],
                          device const float *key_scale [[buffer(2)]], device const float *query_scale [[buffer(3)]],
                          device const float *conv_scale [[buffer(4)]], device float *delta [[buffer(5)]],
                          device bfloat *normed [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint base = row * 2048, stream = row % 4 * 2048;
    device const bfloat *k = kv + row / 4 * 10240 + stream;
    device const bfloat *v = kv + row / 4 * 10240 + 8192;
    float4 keys(0.f), queries(0.f);
    for (uint j = lane * 4; j < 2048; j += 128) {
        float4 x = float4(*((device const bfloat4*)(k+j)));
        float4 q = *((device const float4*)(res+base+j));
        keys += x*x;
        queries += q*q;
    }
    const float ki = inv_rms(keys), qi = inv_rms(queries);
    float terms[8] = {};
    for (uint j = lane * 8; j < 2048; j += 256) for (uint d = 0; d < 8; ++d) {
        uint col = j + d;
        float kn = bf(float(k[col]) * ki * key_scale[stream + col]);
        float qn = bf(res[base + col] * qi * query_scale[stream + col]);
        terms[d] += bf(kn * qn);
    }
    float dotp = 0;
    for (uint d = 0; d < 8; ++d) dotp += terms[d];
    float score = sum32(dotp) * 0.02209708691207961f;
    float alpha = sig(score == 0 ? 0.0f : copysign(precise::sqrt(max(abs(score), 1.0e-6f)), score));
    float4 squares(0.f);
    for (uint j = lane * 4; j < 2048; j += 128) {
        float4 x = alpha * float4(*((device const bfloat4*)(v+j)));
        squares += x*x;
    }
    float inv = inv_rms(squares);
    for (uint j = lane; j < 2048; j += 32) {
        float x = alpha * float(v[j]);
        delta[base+j] = x;
        normed[base+j] = bfloat(x * inv * conv_scale[stream+j]);
    }
}

kernel void clef_ple_conv(device const bfloat *tail [[buffer(0)]], device const bfloat *normed [[buffer(1)]],
                          device const float *weight [[buffer(2)]], device const float *delta [[buffer(3)]],
                          device float *res [[buffer(4)]], device bfloat *next [[buffer(5)]],
                          constant ulong &stride [[buffer(6)]], uint2 p [[thread_position_in_grid]],
                          uint2 n [[threads_per_grid]]) {
    float y = 0;
    for (uint t = 0; t < 4; ++t) {
        uint r = p.y + t * 3;
        float x = float(r < 9 ? tail[r * 8192 + p.x] : normed[(r - 9) * 8192 + p.x]);
        y = fma(x, weight[p.x * 4 + t], y);
    }
    y = bf(y);
    uint i = p.y * 8192 + p.x;
    res[i] += delta[i] + bf(y / (1.0f + clef_expf(-y)));
    if (stride || p.y + 1 == n.y) for (uint j = 0; j < 9; ++j) {
        uint r = p.y + 1 + j;
        next[stride * p.y + j*8192 + p.x] = r < 9 ? tail[r*8192 + p.x] : normed[(r-9)*8192 + p.x];
    }
}
