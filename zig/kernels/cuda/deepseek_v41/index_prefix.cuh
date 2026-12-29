// All keys fit. Reproduce the indexer's scan order including invisible slots before the -1 tail.
#pragma once

extern "C" __global__ void __launch_bounds__(256) dsv41_index_prefix(
    int* __restrict__ sel, int* __restrict__ cnt, const long long* __restrict__ pos,
    int k, int ratio, int dense_keys, int candidate_block) {
    const int r = blockIdx.x;
    const int n = pos[r] < 0 ? 0 : static_cast<int>((pos[r] + 1) / ratio);
    const int span = candidate_block ? ((n + candidate_block - 1) / candidate_block) * candidate_block : dense_keys;
    if (threadIdx.x == 0) cnt[r] = n;
    for (int j = threadIdx.x; j < k; j += blockDim.x) sel[r * k + j] = j < span ? j : -1;
}
