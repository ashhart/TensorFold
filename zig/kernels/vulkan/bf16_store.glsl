// FP32 to BF16, ties to even. A NaN keeps its sign and high payload bits, with the quiet bit raised.
uint16_t bf16_store(float value) {
  uint bits = floatBitsToUint(value);
  uint high = bits >> 16u;
  if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u) {
    return uint16_t(high | 0x0040u);
  }
  uint low = bits & 0xffffu;
  bool up = low > 0x8000u || (low == 0x8000u && (high & 1u) != 0u);
  return uint16_t(high + (up ? 1u : 0u));
}
