// One row through the shared quantizer: each thread of the row's block in turn, warp maxima shared as the GPU's.
template <int WIDTH, bool FINITE_SCALE>
static void kv_fp8_row(const float* x, unsigned char* q, float* s) {
    float red[WIDTH / 32];
    for (int w = 0; w < WIDTH / 32; w++) {
        float m = 0.0f;
        for (int i = 0; i < 32; i++) m = fmaxf(m, fabsf(x[w * 32 + i]));
        red[w] = m;
    }
    for (int d = 0; d < WIDTH; d++) {
        kv_fp8_warp_max = red[d >> 5];
        tf_kv_fp8::quant_row<WIDTH, FINITE_SCALE>(x[d], d, q, s, red);
    }
}

extern "C" int tf_kv_fp8_host_row(const float* x, int width, int finite, unsigned char* q, float* s) {
    if (width == 256 && !finite) kv_fp8_row<256, false>(x, q, s);
    else if (width == 128 && !finite) kv_fp8_row<128, false>(x, q, s);
    else if (width == 512 && finite) kv_fp8_row<512, true>(x, q, s);
    else return 1;
    return 0;
}
