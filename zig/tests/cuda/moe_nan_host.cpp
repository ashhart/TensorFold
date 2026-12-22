// Host gate for the NaN fixes: production NaN-preserving clamps plus a scalar
// transcription of tf_moe_topk's per-lane pick loop (moe.cu) proving the
// sentinel contract: a row whose candidates never win resolves to NE.
#include <math.h>
#include <stdint.h>
#include <string.h>
#define __device__
#define __forceinline__ inline
#include "common/fclamp.cuh"

extern "C" float tf_clamp_hi_host(float v, float hi) { return tf_clamp_hi(v, hi); }
extern "C" float tf_clamp_lo_hi_host(float v, float lo, float hi) { return tf_clamp_lo_hi(v, lo, hi); }

// The fminf/fmaxf forms the clamps replace, kept as the finite-input control.
extern "C" float old_clamp_hi(float v, float hi) { return fminf(v, hi); }
extern "C" float old_clamp_lo_hi(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

// Transcription of tf_moe_topk's selection (moe.cu:77-94): candidates e < NE
// with v[e] = -INFINITY padding beyond NE, beats() as the kernel writes it,
// bi seeded at the sentinel the fix installs. MAXC folded to a flat scan: the
// per-lane order is ascending e, so the warp's winner is the same (value, min
// index) under the xor-reduce.
extern "C" int moe_pick_host(const float* row, int ne, int topk, int* picks, float* values) {
    float v[256];
    for (int i = 0; i < 256; ++i) v[i] = i < ne ? row[i] : -INFINITY;
    float total = 0.0f, top = -INFINITY;
    for (int k = 0; k < topk; ++k) {
        float bv = -INFINITY;
        int bi = ne;  // padded sentinel (was 0x7fffffff): no candidate ever beats it
        for (int e = 0; e < ne; ++e)
            if (v[e] > bv || (v[e] == bv && e < bi)) { bv = v[e]; bi = e; }
        if (k == 0) top = bv;
        const float ex = expf(bv - top);
        total += ex;
        picks[k] = bi;
        values[k] = ex;
        if (bi < ne) v[bi] = -INFINITY;
    }
    for (int k = 0; k < topk; ++k) values[k] /= total;
    return picks[0];
}
