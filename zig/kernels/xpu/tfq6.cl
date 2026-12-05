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

__attribute__((reqd_work_group_size(64, 1, 1)))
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
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_a8_prepare(__global const ushort *input, __global const half *su,
                              __global char *q, __global float *scales, uint has_su) {
    uint lane = get_local_id(0), col = get_global_id(0);
    __local float values[128], magnitudes[128];
    __local float inverse;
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
        inverse = magnitudes[0] > 0.0f ? 1.0f / scale : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float scaled = y * inverse;
    q[col] = isnan(scaled) ? -127 : convert_char_rte(clamp(scaled, -127.0f, 127.0f));
}

// Project one prepared A8 row directly from a uniform-rate TFQ6 tensor.
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void tfq6_a8_project(__global const uint *weights, __global const half *weight_scales,
                              __global const char *activations, __global const float *activation_scales,
                              __global const half *sv, __global float *output, uint blocks, uint tile_words,
                              uint coarse_bits, uint fine_bits, uint coarse_mul, uint fine_mul, uint bias,
                              float unit, uint has_sv) {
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

    __local float values[128];
    uint row = row_group * 128 + lane;
    float y = tfq6_hadamard(values, lane, acc);
    output[row] = has_sv ? y * vload_half(row, sv) : y;
}
