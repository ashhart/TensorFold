extern "C" __global__ void __launch_bounds__(512)
tf_fn_idx_sel_k3_finish(const float* __restrict__ scores, long long stride, const int* __restrict__ complete,
                        const int* __restrict__ ends, void* __restrict__ work_v, int* __restrict__ keys,
                        long long key_stride, int* __restrict__ count, int* __restrict__ sparse, int top, int ratio) {
    const int r = blockIdx.x, t = threadIdx.x;
    const int nb = complete[r], end = ends[r];
    if (nb <= top) {
        if (t == 0) {
            count[r] = end;
            sparse[r] = 0;
        }
        return;
    }
    FnSelWork* work = static_cast<FnSelWork*>(work_v);
    __shared__ int hist[2048];
    __shared__ int s_out[512];
    __shared__ int s_waves[16];
    __shared__ int s_gt_cnt, s_tie_cnt, s_need;
    __shared__ unsigned s_cut;

    const unsigned t11 = static_cast<unsigned>(work[r].t11);
    const int eq_total = work[r].eq_total;
    const int need11 = work[r].need11;
    const int gt_n = work[r].gt_cnt;

    if (t < gt_n) s_out[t] = work[r].gt_b[t];
    if (t == 0) {
        s_gt_cnt = gt_n;
        s_tie_cnt = 0;
    }
    __syncthreads();
    for (int i = t; i < 2048; i += 512) work[r].hist[i] = 0;
    if (t == 0) {
        work[r].gt_cnt = 0;
        work[r].eq_cnt = 0;
    }
    __syncthreads();

    if (eq_total <= 4096) {
        const unsigned* eq_k = work[r].eq_k;
        const int* eq_b = work[r].eq_b;
        unsigned prefix = t11 << 21, mask = 0xFFE00000u;
        int need = need11;
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (t < 128) hist[t] = 0;
            __syncthreads();
            for (int i = t; i < eq_total; i += 512) {
                const unsigned k = eq_k[i];
                if ((k & mask) == prefix) atomicAdd(&hist[(k >> shift) & 127u], 1);
            }
            __syncthreads();
            if (t == 0) {
                int above = 0, bin = 127;
                while (bin > 0 && above + hist[bin] < need) above += hist[bin--];
                s_cut = prefix | (static_cast<unsigned>(bin) << shift);
                s_need = need - above;
            }
            __syncthreads();
            prefix = s_cut;
            need = s_need;
            mask |= 127u << shift;
        }
        for (int i = t; i < eq_total; i += 512) {
            const unsigned k = eq_k[i];
            if (k > prefix) s_out[atomicAdd(&s_gt_cnt, 1)] = eq_b[i];
            else if (k == prefix) hist[atomicAdd(&s_tie_cnt, 1)] = eq_b[i];
        }
        __syncthreads();
        const int tie_cnt = s_tie_cnt;
        if (need > 0) {
            if (tie_cnt <= need) {
                for (int i = t; i < tie_cnt; i += 512) s_out[atomicAdd(&s_gt_cnt, 1)] = hist[i];
            } else {
                for (int i = t; i < tie_cnt; i += 512) {
                    const int bi = hist[i];
                    int rank = 0;
                    for (int j = 0; j < tie_cnt; ++j) rank += (hist[j] < bi);
                    if (rank < need) s_out[atomicAdd(&s_gt_cnt, 1)] = bi;
                }
            }
        }
        __syncthreads();
    } else {
        fn_select_fallback512(scores + r * stride, nb, t11, need11, hist, s_out, s_waves, &s_cut, &s_need, t);
    }

    fn_sort512(s_out, t);

    int* row = keys + r * key_stride;
    const int b = s_out[t];
    if (ratio == 4) {
        const FnU32x4 tok = {static_cast<uint32_t>(b * 4), static_cast<uint32_t>(b * 4 + 1),
                             static_cast<uint32_t>(b * 4 + 2), static_cast<uint32_t>(b * 4 + 3)};
        fn_st_g_u4(row + t * 4, tok);
    } else {
        for (int j = 0; j < ratio; ++j) row[t * ratio + j] = b * ratio + j;
    }
    for (int k = nb * ratio + t; k < end; k += 512) row[top * ratio + k - nb * ratio] = k;
    if (t == 0) {
        count[r] = top * ratio + end - nb * ratio;
        sparse[r] = 1;
    }
}
