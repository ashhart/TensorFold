// Minimal reproduction of the supplied non-kernel threadgroup allocation diagnostic.
inline void helper(uint lane) {
    threadgroup float sums[16];
    threadgroup float inverse[16];
    threadgroup half staged[32];
}
