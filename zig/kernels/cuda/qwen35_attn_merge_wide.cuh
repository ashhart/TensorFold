// tf_q35_attn_merge with a thread per output value, each running the warp kernel's chunk loop: the same bits.
#pragma once

extern "C" __global__ void __launch_bounds__(256) tf_q35_attn_merge_wide(Geo geo, const float* __restrict__ PM, const float* __restrict__ PL,
                                                                          const float* __restrict__ PO, const Seg* __restrict__ segs,
                                                                          const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc,
                                                                          const int* __restrict__ P, __nv_bfloat16* __restrict__ OUT) {
    static_assert(HD == 256, "a thread per head value");
    static_assert(MAXCH <= 256, "a staging thread per chunk");
    __shared__ float sm[MAXCH], sl[MAXCH];
    const int QH = geo.qh;
    const int d = threadIdx.x, qh = blockIdx.x;
    if (past_rows(P, blockIdx.y)) return; // the whole block leaves: the row is the block's
    const size_t m = blockIdx.y;
    const int keys = segs[rowseg[m]].len + rows_seen(rowanc[m]);
    const int ck = chunk_keys(keys), nch = (keys + ck - 1) / ck;
    const size_t base = (m * QH + qh) * MAXCH;
    if (d < nch) {
        sm[d] = PM[base + d];
        sl[d] = PL[base + d];
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int c = 0; c < nch; c++)
        if (sl[c] > 0.0f) mx = fmaxf(mx, sm[c]);
    float lsum = 0.0f, acc = 0.0f;
#pragma unroll 8
    for (int c = 0; c < nch; c++) {
        if (!(sl[c] > 0.0f)) continue;
        const float e = __expf(sm[c] - mx);
        lsum = fmaf(sl[c], e, lsum);
        acc = fmaf(PO[(base + c) * HD + d], e, acc);
    }
    OUT[(m * QH + qh) * HD + d] = __float2bfloat16_rn(acc / lsum);
}
