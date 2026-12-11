// Shared TFP6 FP32 transform. The CUDA reference's axes are 2–6, then 0–1.
shared float tfq6_hadamard[128];

void tfq6_transform(uint lane, float input_value) {
    tfq6_hadamard[lane] = input_value;
    barrier();
    const uint axes[7] = uint[7](4u, 8u, 16u, 32u, 64u, 1u, 2u);
    for (int axis = 0; axis < axes.length(); ++axis) {
        uint bit = axes[axis];
        if ((lane & bit) == 0u) {
            precise float a = tfq6_hadamard[lane];
            precise float b = tfq6_hadamard[lane + bit];
            tfq6_hadamard[lane] = a + b;
            tfq6_hadamard[lane + bit] = a - b;
        }
        barrier();
    }
    precise float value = tfq6_hadamard[lane] * 0.08838834764831845;
    tfq6_hadamard[lane] = value;
    barrier();
}

float tfq6_half(uint16_t bits) {
    return unpackHalf2x16(uint(bits)).x;
}

// IEEE binary32 division rounded to nearest-even for nonnegative operands.
// A8 uses it for the scale and reciprocal. This avoids approximate OpFDiv.
float tfq6_divide_rte(float numerator, float denominator) {
    uint a_bits = floatBitsToUint(numerator);
    uint b_bits = floatBitsToUint(denominator);
    if (a_bits > 0x7f800000u || b_bits > 0x7f800000u ||
        (a_bits == 0x7f800000u && b_bits == 0x7f800000u) || (a_bits == 0u && b_bits == 0u))
        return uintBitsToFloat(0x7fc00000u);
    if (a_bits == 0x7f800000u || b_bits == 0u) return uintBitsToFloat(0x7f800000u);
    if (a_bits == 0u || b_bits == 0x7f800000u) return 0.0;

    uint a = a_bits & 0x7fffffu;
    uint b = b_bits & 0x7fffffu;
    int a_exponent = int(a_bits >> 23u) - 127;
    int b_exponent = int(b_bits >> 23u) - 127;
    if (a_exponent == -127) {
        int shift = 23 - findMSB(a);
        a <<= shift;
        a_exponent = -126 - shift;
    } else {
        a |= 1u << 23u;
    }
    if (b_exponent == -127) {
        int shift = 23 - findMSB(b);
        b <<= shift;
        b_exponent = -126 - shift;
    } else {
        b |= 1u << 23u;
    }

    int exponent = a_exponent - b_exponent;
    if (a < b) {
        a <<= 1u;
        --exponent;
    }
    if (exponent < -150) return 0.0;
    if (exponent == -150) return uintBitsToFloat(a == b ? 0u : 1u);

    int fraction_bits = exponent >= -126 ? 23 : exponent + 149;
    uint quotient = 1u << fraction_bits;
    uint remainder = a - b;
    for (int i = fraction_bits - 1; i >= 0; --i) {
        remainder <<= 1u;
        if (remainder >= b) {
            remainder -= b;
            quotient |= 1u << i;
        }
    }
    uint twice = remainder << 1u;
    if (twice > b || (twice == b && (quotient & 1u) != 0u)) ++quotient;
    if (exponent < -126) return uintBitsToFloat(quotient);
    if (quotient == 1u << 24u) {
        quotient >>= 1u;
        ++exponent;
    }
    if (exponent > 127) return uintBitsToFloat(0x7f800000u);
    return uintBitsToFloat((uint(exponent + 127) << 23u) | (quotient & 0x7fffffu));
}
