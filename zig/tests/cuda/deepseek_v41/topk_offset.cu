// From here run nvcc -std=c++17 -O3 -arch=sm_121 -I../../../kernels/cuda/deepseek_v41 topk_offset.cu -o topk_offset
#include "topk_b.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace dsv41_topk;

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T> T* alloc(size_t n) {
    T* result;
    check(cudaMalloc(&result, n * sizeof(T)));
    return result;
}

int main() {
    constexpr int k = 512, bs = 8, limit = NT * MAXEPT * MAXCL;
    constexpr int guard = 0x55555555;
    std::mt19937 rng(1214);
    float* scores = alloc<float>(limit * bs);
    int* blocks = alloc<int>(limit / bs);
    int* pos = alloc<int>(1);
    int* count = alloc<int>(1);
    int* out = alloc<int>(k + 2);
    check(cudaFuncSetAttribute(topk_b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem(MAXEPT)));
    int cases = 0;
    for (int n : {512, 513, 1025, 4095, 4096, 4097, 12289, limit}) {
        const int cl = std::min(8, (n + NT - 1) / NT);
        const int ept = ((n + cl * NT - 1) / (cl * NT)) | 1;
        for (int mode : {0, 2, 3}) for (int pattern = 0; pattern < 4; ++pattern) {
            const int size = mode == 2 ? n * bs : n;
            std::vector<float> h(size);
            std::vector<int> cand((n + bs - 1) / bs);
            for (int i = 0; i < size; ++i) {
                if (pattern == 0) h[i] = float(int(rng() % 1000000) - 500000);
                if (pattern == 1) h[i] = float(int(rng() % 7) - 3);
                if (pattern == 2) h[i] = i % 2 ? -0.f : 0.f;
                if (pattern == 3) h[i] = i % 3 ? INFINITY : -INFINITY;
            }
            for (int i = 0; i < int(cand.size()); ++i)
                cand[i] = i + 1 == int(cand.size()) ? -1 : i * 2;
            check(cudaMemcpy(scores, h.data(), size * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaMemcpy(blocks, cand.data(), cand.size() * sizeof(int), cudaMemcpyHostToDevice));
            for (int vis : {size, size / 2 - 1}) for (int bounded : {0, 1}) {
                std::vector<std::pair<float, int>> keys;
                for (int i = 0; i < n; ++i) {
                    if (mode == 3 && cand[i / bs] < 0) continue;
                    if (mode == 0 && bounded && i >= std::max(vis, k)) continue;
                    float score;
                    if (mode == 2) {
                        if (i * bs >= vis) continue;
                        const int end = std::min(vis, (i + 1) * bs);
                        score = end == vis ? INFINITY : *std::max_element(h.begin() + i * bs, h.begin() + end);
                    } else score = h[i];
                    const int id = mode == 3 ? cand[i / bs] * bs + i % bs : i;
                    keys.emplace_back(-score, id);
                }
                const int keep = std::min(k, int(keys.size()));
                std::partial_sort(keys.begin(), keys.begin() + keep, keys.end());
                std::vector<int> expected(k + 2, -1);
                expected[0] = expected[k + 1] = guard;
                int visible = 0;
                for (int i = 0; i < keep; ++i) {
                    expected[i + 1] = keys[i].second;
                    visible += keys[i].second < vis;
                }
                std::sort(expected.begin() + 1, expected.begin() + 1 + keep);
                const int q = vis - 1;
                check(cudaMemcpy(pos, &q, sizeof(q), cudaMemcpyHostToDevice));
                check(cudaMemset(out, 0x55, (k + 2) * sizeof(int)));
                check(cudaMemset(count, 0x55, sizeof(int)));
                Args a = {};
                a.pos = pos;
                a.ratio = 1;
                a.bs = bs;
                a.job[0] = {scores, size, blocks, int(cand.size()), out + 1, k, count, n, k, mode, ept};
                if (bounded) {
                    cudaLaunchConfig_t cfg = {};
                    cfg.gridDim = dim3(cl, 1, 1);
                    cfg.blockDim = dim3(NT);
                    cfg.dynamicSmemBytes = smem(ept);
                    cudaLaunchAttribute at = {};
                    at.id = cudaLaunchAttributeClusterDimension;
                    at.val.clusterDim.x = cl;
                    at.val.clusterDim.y = at.val.clusterDim.z = 1;
                    cfg.attrs = &at;
                    cfg.numAttrs = 1;
                    check(cudaLaunchKernelEx(&cfg, topk_b_kernel, a));
                } else check(launch(a, 1, 1, cl, ept, nullptr));
                std::vector<int> actual(k + 2);
                int got;
                check(cudaMemcpy(actual.data(), out, actual.size() * sizeof(int), cudaMemcpyDeviceToHost));
                check(cudaMemcpy(&got, count, sizeof(int), cudaMemcpyDeviceToHost));
                if (actual != expected || got != visible) {
                    std::fprintf(stderr, "n=%d mode=%d pattern=%d vis=%d bounded=%d count=%d expected=%d\n",
                                 n, mode, pattern, vis, bounded, got, visible);
                    return 1;
                }
                ++cases;
            }
        }
    }
    check(cudaFree(scores));
    check(cudaFree(blocks));
    check(cudaFree(pos));
    check(cudaFree(count));
    check(cudaFree(out));
    std::printf("PASS %d cases including counts, guards and padding\n", cases);
}
