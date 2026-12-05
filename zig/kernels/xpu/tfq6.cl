// One workgroup decodes a validated 16-by-16 TFQ6 tile into signed byte weights.
__constant uint tfq6_salt0[] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef373u, 0xa54ff53bu};
__constant uint tfq6_salt1[] = {0x510e527fu, 0x9b05688du, 0x1f83d9abu, 0x5be0cd19u};

static uint unpack_four(__global const uint *words, uint step, uint coarse_bits, uint fine_bits,
                        uint coarse_mul, uint fine_mul, uint bias) {
    uint bit = 14 + (step + 1) * coarse_bits;
    uint wi = bit / 32, shift = bit % 32;
    uint upper = wi ? words[wi - 1] : 0x9e375a5au;
    uint lower = wi < 2 * coarse_bits ? words[wi] : 0;
    uint window = (upper << shift) | (shift ? lower >> (32 - shift) : 0);
    uint state = window >> 14;
    uint rot = ((state >> 7) | (state << 11)) & 0x3ffffu;
    uint a = state * tfq6_salt0[step % 4], b = rot * tfq6_salt1[step % 4];
    uint coarse = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu) +
                  (b & 0x0f0f0f0fu) + ((b >> 4) & 0x0f0f0f0fu);
    __global const uint *plane = words + 2 * coarse_bits;
    uint fine = 0;
    if (fine_bits == 3) {
        uint sh = step % 8;
        plane += step / 8;
        fine = ((plane[0] >> sh) & 0x01010101u) | (((plane[8] >> sh) & 0x01010101u) << 1) |
               (((plane[16] >> sh) & 0x01010101u) << 2);
    } else if (fine_bits) {
        uint per = 8 / fine_bits;
        fine = (plane[step / per] >> (fine_bits * (step % per))) & (((1u << fine_bits) - 1u) * 0x01010101u);
    }
    return (coarse * coarse_mul + fine * (2 * fine_mul) + bias * 0x01010101u) ^ 0x80808080u;
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(64, 1, 1)))
__kernel void tfq6_unpack_tile(__global const uint *words, __global uint *decoded, uint coarse_bits,
                               uint fine_bits, uint coarse_mul, uint fine_mul, uint bias) {
    uint step = get_local_id(0);
    decoded[step] = unpack_four(words, step, coarse_bits, fine_bits, coarse_mul, fine_mul, bias);
}

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
static float tfq6_hadamard(__local float *values, uint lane, float input) {
    values[lane] = input;
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint axes[] = {4, 8, 16, 32, 64, 1, 2};
    for (uint i = 0; i < 7; ++i) {
        uint axis = axes[i];
        if ((lane & axis) == 0) {
            float a = values[lane], b = values[lane + axis];
            values[lane] = a + b;
            values[lane + axis] = a - b;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return values[lane] * 0.08838834764831845f;
}

// Apply input calibration, the checkpoint's 128-point transform and per-block A8 quantization.
static void prepare_block(__global const ushort *input, __global const half *su,
                          __global char *q, __global float *scales, uint has_su,
                          __local float *values, __local float *magnitudes, __local float *inverse) {
    uint lane = get_local_id(0), col = get_global_id(0);
    float x = as_float(((uint)input[col]) << 16);
    if (has_su) x *= vload_half(col, su);
    float y = tfq6_hadamard(values, lane, x);
    magnitudes[lane] = fabs(y);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = 64; step; step >>= 1) {
        if (lane < step) magnitudes[lane] = fmax(magnitudes[lane], magnitudes[lane + step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        float scale = magnitudes[0] / 127.0f;
        scales[get_group_id(0)] = scale;
        *inverse = magnitudes[0] > 0.0f ? 1.0f / scale : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float scaled = y * *inverse;
    q[col] = isnan(scaled) ? -127 : convert_char_rte(clamp(scaled, -127.0f, 127.0f));
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_a8_prepare(__global const ushort *input, __global const half *su,
                              __global char *q, __global float *scales, uint has_su) {
    __local float values[128], magnitudes[128], inverse;
    prepare_block(input, su, q, scales, has_su, values, magnitudes, &inverse);
}

// Project one prepared A8 row directly from a uniform-rate TFQ6 tensor.
static float project_value(__global const uint *weights, __global const half *weight_scales,
                              __global const char *activations, __global const float *activation_scales,
                              __global const half *sv, uint blocks, uint tile_words,
                              uint coarse_bits, uint fine_bits, uint coarse_mul, uint fine_mul, uint bias,
                              float unit, uint has_sv, __local float *values) {
    uint lane = get_local_id(0);
    uint row_group = get_group_id(0);
    float acc = 0.0f;
    for (uint bc = 0; bc < blocks; ++bc) {
        uint block = row_group * blocks + bc;
        int dot = 0;
        for (uint tc = 0; tc < 8; ++tc) {
            __global const uint *tile = weights + (block * 64 + tc * 8 + lane / 16) * tile_words;
            for (uint quad = 0; quad < 4; ++quad) {
                char4 w = as_char4(unpack_four(tile, 4 * (lane % 16) + quad, coarse_bits, fine_bits,
                                               coarse_mul, fine_mul, bias));
                char4 x = vload4(quad, activations + bc * 128 + tc * 16);
                int4 prod = convert_int4(w) * convert_int4(x);
                dot += prod.s0 + prod.s1 + prod.s2 + prod.s3;
            }
        }
        float weight_scale = vload_half(block, weight_scales) * unit;
        acc = fma((float)dot, activation_scales[bc] * weight_scale, acc);
    }

    uint row = row_group * 128 + lane;
    float y = tfq6_hadamard(values, lane, acc);
    return has_sv ? y * vload_half(row, sv) : y;
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_a8_project(__global const uint *weights, __global const half *weight_scales,
                              __global const char *activations, __global const float *activation_scales,
                              __global const half *sv, __global float *output, uint blocks, uint tile_words,
                              uint coarse_bits, uint fine_bits, uint coarse_mul, uint fine_mul, uint bias,
                              float unit, uint has_sv) {
    __local float values[128];
    output[get_global_id(0)] = project_value(weights, weight_scales, activations, activation_scales, sv, blocks,
        tile_words, coarse_bits, fine_bits, coarse_mul, fine_mul, bias, unit, has_sv, values);
}

typedef struct {
    uint weights, scales, su, sv;
    uint tile_words, coarse_bits, fine_bits, coarse_mul, fine_mul, bias;
    float unit;
} tfq_desc;

static ushort narrow(float v) {
    uint u = as_uint(v);
    return isnan(v) ? 0x7fc0 : (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static float rounded(float v) { return as_float((uint)narrow(v) << 16); }

// Each rank owns a contiguous range of whole experts and one copy of the shared expert.
// Uniform workgroup selection allows the entire inactive slot to skip all transform barriers.
static int local_expert(__global const int *picks, uint slot, int first, int count) {
    int id = picks[slot];
    if (id == 256) return count;
    return id >= first && id < first + count ? id - first : -1;
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_slot_prepare(__global const uchar *packed, __global const tfq_desc *table,
        __global const int *picks, __global const ushort *input, __global char *codes,
        __global float *scales, int first, int count, uint role) {
    uint slot = get_group_id(1);
    int id = local_expert(picks, slot, first, count);
    if (id < 0) return;
    uint cols = role == 2 ? 512 : 2048;
    tfq_desc d = table[id * 3 + role];
    __local float values[128], mags[128], inverse;
    prepare_block(input + (role == 2 ? slot : slot / 9) * cols, (__global const half *)(packed + d.su),
                  codes + slot * cols, scales + slot * (cols / 128), 1, values, mags, &inverse);
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_slot_project(__global const uchar *packed, __global const tfq_desc *table,
        __global const int *picks, __global const char *codes, __global const float *scales,
        __global float *gate, __global ushort *activation, __global ushort *down,
        int first, int count, uint role) {
    uint slot = get_group_id(1);
    uint col = get_global_id(0);
    int id = local_expert(picks, slot, first, count);
    if (id < 0) {
        if (role == 2) down[slot * 2048 + col] = 0;
        return;
    }
    uint cols = role == 2 ? 512 : 2048;
    tfq_desc d = table[id * 3 + role];
    __local float values[128];
    float y = project_value((__global const uint *)(packed + d.weights), (__global const half *)(packed + d.scales),
        codes + slot * cols, scales + slot * (cols / 128), (__global const half *)(packed + d.sv),
        cols / 128, d.tile_words, d.coarse_bits, d.fine_bits, d.coarse_mul, d.fine_mul, d.bias, d.unit, 1, values);
    uint at = slot * 512 + col;
    if (role == 0) gate[at] = y;
    else if (role == 1) {
        float g = gate[at];
        // Keep the two FP32 products around the device reciprocal until the BF16 store.
        activation[at] = narrow((g * native_recip(1.0f + native_exp(-g))) * y);
    } else down[slot * 2048 + col] = narrow(y);
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_routed_sum(__global const ushort *d0, __global const ushort *d1,
        __global const ushort *d2, __global const ushort *d3, __global const int *picks,
        __global const float *w, __global float *out, uint experts_per_rank) {
    uint c = get_global_id(0), r = get_group_id(1);
    float acc = 0.0f;
    __global const ushort *down[4] = {d0, d1, d2, d3};
    for (uint s = 0; s < 8; ++s) {
        uint slot = r * 9 + s;
        uint expert = (uint)picks[slot];
        ushort value = expert < 256 ? down[expert / experts_per_rank][slot * 2048 + c] : 0;
        acc += rounded(as_float((uint)value << 16) * w[slot]);
    }
    out[r * 2048 + c] = acc;
}

__attribute__((intel_reqd_sub_group_size(32), reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_add_shared(__global const ushort *down, __global const float *w, __global float *out) {
    uint c = get_global_id(0), r = get_group_id(1);
    float shared = as_float((uint)down[(r * 9 + 8) * 2048 + c] << 16);
    uint idx = r * 2048 + c;
    out[idx] = rounded(rounded(out[idx]) + rounded(shared * w[r * 9 + 8]));
}
