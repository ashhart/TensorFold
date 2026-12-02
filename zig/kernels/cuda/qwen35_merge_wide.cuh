// tf_q35_attn_merge with 256 threads a (head, row), a value each: the same chunk loop and fmaf operands, same bytes.
extern "C" __global__ void __launch_bounds__(256) tf_q35_attn_merge_wide(Geo geo, const float* __restrict__ PM, const float* __restrict__ PL,
                                                                          const float* __restrict__ PO, const Seg* __restrict__ segs,
                                                                          const int* __restrict__ rowseg, const Ancestor* __restrict__ rowanc,
                                                                          const int* __restrict__ P, __nv_bfloat16* __restrict__ OUT) {
    static_assert(HD == 256, "a thread per head value");
    __shared__ float sm[MAXCH], sl[MAXCH];
    const int QH = geo.qh;
    const int d = threadIdx.x, qh = blockIdx.x;
    if (past_rows(P, blockIdx.y)) return;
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

// TF_QWEN_MERGE_WIDE_VERIFY: the wide merge's live rows against the warp merge's, byte for byte; a difference traps.
extern "C" __global__ void __launch_bounds__(256) tf_q35_merge_check(const unsigned short* __restrict__ A, const unsigned short* __restrict__ B,
                                                                      int width, const int* __restrict__ P, int plant) {
    if (past_rows(P, blockIdx.x)) return;
    const size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        bool bad = A[row * width + i] != B[row * width + i];
        // plant flips row 0's first value: the negative control, a run that does not trap proves nothing.
        if (plant && row == 0 && i == 0) bad = !bad;
        if (bad) __trap();
    }
}

