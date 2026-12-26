// Between the shared TFQ6 expert pieces: 2.5-bit weights take the templated decoder, with the generic one's sums.

inline float tf_ling_tfq6_dispatch_m1(
    uint r2, const device uint* words, const device half* scales, ulong w_off, uint sc_off, uint rb, uint tr8, uint n_bc,
    uint bc0, uint bc1, const device half* X_e, ushort lane
) {
    if (r2 == 5u) return tfq6_dot_m1_t<5u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
    return tfq6_dispatch_m1(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X_e, lane);
}

inline float2 tf_ling_tfq6_dispatch_m2(
    uint r2, const device uint* words, const device half* scales, ulong w_off, uint sc_off, uint rb, uint tr8, uint n_bc,
    uint bc0, uint bc1, const device half* X0, const device half* X1, ushort lane
) {
    if (r2 == 5u) return tfq6_dot_m2_t<5u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
    return tfq6_dispatch_m2(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, lane);
}

inline float4 tf_ling_tfq6_dispatch_multi(
    uint r2, const device uint* words, const device half* scales, ulong w_off, uint sc_off, uint rb, uint tr8, uint n_bc,
    uint bc0, uint bc1, const device half* X0, const device half* X1, const device half* X2, const device half* X3, uint n_tok, ushort lane
) {
    if (r2 == 5u) return tfq6_dot_multi_t<5u>(words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
    return tfq6_dispatch_multi(r2, words, scales, w_off, sc_off, rb, tr8, n_bc, bc0, bc1, X0, X1, X2, X3, n_tok, lane);
}

// the shared kernels that follow this file call these instead
#define tfq6_dispatch_m1 tf_ling_tfq6_dispatch_m1
#define tfq6_dispatch_m2 tf_ling_tfq6_dispatch_m2
#define tfq6_dispatch_multi tf_ling_tfq6_dispatch_multi
