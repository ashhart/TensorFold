inline float step16(float acc, device const ushort *x, device const ushort *w) {
    ushort a[16], b[16];
    for (uint t = 0; t < 16; ++t) {
        a[t] = x[t];
        b[t] = w[t];
    }
    return mma16(acc, a, b);
}
