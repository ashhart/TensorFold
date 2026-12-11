// A row's k best at any k (the score command's top-k): tf_topk_slices' candidates merged into plain id and logit rows.
#pragma once

// Row blockIdx.x's k best candidates (logit desc, id asc; NaN never ranks) into IDS and VALS at row * k.
extern "C" __global__ void __launch_bounds__(256) tf_topk_merge_rows(const float* PV, const unsigned* PI, unsigned n, unsigned k,
                                                                     unsigned* IDS, float* VALS) {
    const size_t row = blockIdx.x;
    const float* v = PV + row * n;
    const unsigned* id = PI + row * n;
    float pv = INFINITY;
    unsigned pi = 0;
    for (unsigned r = 0; r < k; ++r) {
        tf_logprob::topk_best(v, id, 0, n, pv, pi, pv, pi);
        if (threadIdx.x == 0) {
            IDS[row * k + r] = pi;
            VALS[row * k + r] = pv;
        }
    }
}
