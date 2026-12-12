// SM120 1-warp/CTA decode conv (4x CTA grid vs 128-thread conv) with hoisted tap weights; bit-exact to tf_ink2_conv.
extern "C" __global__ void __launch_bounds__(32) tf_ink2_conv_v2(const ConvArgs a) {
    const int c = blockIdx.x * 32 + threadIdx.x;
    const int C = a.C, r0 = blockIdx.z * 32, hd = a.dyn ? c / (C / a.heads) : 0;
    const int4 sg = a.segs ? a.segs[blockIdx.y] : make_int4(0, a.rows, 0, 0);
    if (c >= C || r0 >= sg.y) return;
    float* state = a.state + sg.z * a.state_stride;
    float* const hist =
        a.hists ? reinterpret_cast<float*>(a.hists[blockIdx.y] + reinterpret_cast<size_t>(a.hist)) : a.hist;
    const int hist_t0 = a.hists ? sg.x : 0;
    const auto input = [&](int t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        float x = a.x_bf16 ? bf(static_cast<const uint16_t*>(a.x)[at]) : static_cast<const float*>(a.x)[at];
        for (int r = 1; r < a.parts; ++r) x += static_cast<const float*>(a.x)[at + r * a.part_stride];
        return a.round_in ? bfr(x) : x;
    };
    const int t0 = sg.x + r0, t1 = sg.x + min(sg.y, r0 + 32), end = sg.x + sg.y;
    float h0 = r0 == 0 ? state[c] : input(t0 - 3);
    float h1 = r0 == 0 ? state[C + c] : input(t0 - 2);
    float h2 = r0 == 0 ? state[2 * C + c] : input(t0 - 1);
    float w0, w1, w2, w3;
    if (a.dyn) {
        w0 = bf(a.w[c]);
        w1 = bf(a.w[C + c]);
        w2 = bf(a.w[2 * C + c]);
        w3 = bf(a.w[3 * C + c]);
    } else {
        const uint2 w4 = *reinterpret_cast<const uint2*>(a.w + static_cast<size_t>(c) * kConvTaps);
        w0 = bf(static_cast<uint16_t>(w4.x & 0xFFFFu));
        w1 = bf(static_cast<uint16_t>(w4.x >> 16));
        w2 = bf(static_cast<uint16_t>(w4.y & 0xFFFFu));
        w3 = bf(static_cast<uint16_t>(w4.y >> 16));
    }
    for (int t = t0; t < t1; ++t) {
        const size_t at = static_cast<size_t>(t) * C + c;
        const float x = input(t);
        float y;
        if (hist) hist[static_cast<size_t>(t - hist_t0) * C + c] = x;
        if (a.dyn) {
            const float* d = a.dyn + (static_cast<size_t>(t) * a.heads + hd) * kConvTaps;
            y = (w0 + d[0]) * x + (w1 + d[1]) * h2;
            y += (w2 + d[2]) * h1;
            y += (w3 + d[3]) * h0;
            y = (y + x) / 3.0f;
        } else {
            y = w0 * h0 + w1 * h1;
            y += w2 * h2;
            y += w3 * x;
            y = (y + x) / 2.2360679774997896f;
        }
        if (a.mode == 0) a.out[at] = tobf(y);
        else if (a.mode == 1) a.resid[at] = (a.base ? bf(a.base[at]) : 0.0f) + bfr(y);
        else a.out[at] = tobf(a.resid[at] + bfr(y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (r0 != 0) return;
    const bool last = t1 == end;
    state[c] = last ? h0 : input(end - 3);
    state[C + c] = last ? h1 : input(end - 2);
    state[2 * C + c] = last ? h2 : input(end - 1);
}
