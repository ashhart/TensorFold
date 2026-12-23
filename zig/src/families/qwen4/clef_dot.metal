// Accumulate in logical K order. Splitting the reduction changes cancellation and rounding.
inline float clef_dot(device const ushort *x, device const ushort *w, uint k) {
    float total = 0;
    for (uint j = 0; j < k; j += 16) total = step16(total, x+j, w+j);
    return total;
}

inline float expert_dot(device const ushort *x, device const ushort *w, uint, uint, uint, uint k) {
    return float(clef_rne(clef_dot(x,w,k)));
}

inline bfloat projection(device const ushort *x, device const ushort *w, uint k, uint, uint, uint, uint, float bias) {
    return clef_rne(clef_add(clef_dot(x,w,k), bias));
}
