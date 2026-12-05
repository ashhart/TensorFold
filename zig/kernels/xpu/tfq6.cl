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
