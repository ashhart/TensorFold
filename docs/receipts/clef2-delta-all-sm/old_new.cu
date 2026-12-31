// The fused gated delta-net from C, on seeded BF16 inputs: built against main's headers with -DOLD, against this change's without.
#include "delta_fused.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace clef;
using namespace clef::fused_delta_detail;

static B* filled(size_t count, uint64_t seed, float mean, float spread, int plant) {
    static std::map<std::vector<uint64_t>, B*> made;  // kept on the device: the launches read their inputs, z aside
    B*& device = made[{count, seed, uint64_t(plant)}];
    if (device) return device;
    std::vector<B> host(count);
    std::mt19937_64 rng(seed);
    for (auto& v : host) v = __float2bfloat16(mean + spread * (float(rng() >> 40) / float(1 << 23) - 1.f));
    const float odd[3] = {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()};
    for (int i = 0; i < plant; ++i) host[rng() % count] = __float2bfloat16(odd[i % 3]);
    CUDA_TRY(cudaMalloc(&device, count * sizeof(B)));
    CUDA_TRY(cudaMemcpy(device, host.data(), count * sizeof(B), cudaMemcpyHostToDevice));
    return device;
}

// z after one launch of heads [h0, h0 + count) into `out` (n * 4096 BF16); `parts` 0 is the launcher's choice, returned.
extern "C" int old_new(int n, int h0, int count, int parts, int plant, int dirt, void* out) try {
    B *packed = filled(size_t(n) * 8192, 1, 0, 3, plant), *kernel = filled(8192 * 4, 2, 0, 0.7f, 0);
    B *b = filled(size_t(n) * 32, 3, 0, 4, plant ? 2 : 0), *a = filled(size_t(n) * 32, 4, 0, 4, plant ? 2 : 0);
    B *bias = filled(4096, 5, -3, 1.5f, 0), *rate = filled(4096, 6, 0.7f, 0.7f, 0), *weight = filled(4096, 7, 1, 0.5f, 0);
    const size_t z_bytes = size_t(n) * 4096 * sizeof(B);
    const B* gate = filled(size_t(n) * 4096, 8, 0, 4, plant);
    B* z = nullptr;
    CUDA_TRY(cudaMalloc(&z, z_bytes));
    CUDA_TRY(cudaMemcpy(z, gate, z_bytes, cudaMemcpyDeviceToDevice));
    int took = 1;
#ifdef OLD
    (void)parts, (void)dirt;
    CUDA_TRY(cudaFuncSetAttribute(chunks<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    chunks<false><<<count, threads, smem_bytes>>>(packed, kernel, b, a, bias, rate, weight, z, n, h0);
    CUDA_TRY(cudaGetLastError());
#else
    unsigned char* share = nullptr;
    CUDA_TRY(cudaMalloc(&share, size_t(count / 2) * share_bytes));
    CUDA_TRY(cudaMemset(share, dirt, size_t(count / 2) * share_bytes));
    took = parts ? parts : parts_for(count);
    if (!parts) launch(packed, kernel, b, a, bias, rate, weight, z, share, n, h0, count);
    else if (parts == 1) launch_parts<1>(packed, kernel, b, a, bias, rate, weight, z, share, n, h0, count);
    else if (parts == 2) launch_parts<2>(packed, kernel, b, a, bias, rate, weight, z, share, n, h0, count);
    else launch_parts<4>(packed, kernel, b, a, bias, rate, weight, z, share, n, h0, count);
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaFree(share));
#endif
    CUDA_TRY(cudaDeviceSynchronize());
    CUDA_TRY(cudaMemcpy(out, z, z_bytes, cudaMemcpyDeviceToHost));
    CUDA_TRY(cudaFree(z));
    return took;
} catch (const std::exception& e) {
    fprintf(stderr, "old_new: %s\n", e.what());
    return -1;
}

// Median microseconds of `reps` launches of `count` heads after 5 unmeasured ones, by device events.
extern "C" double old_new_time(int n, int count, int reps) try {
    B *packed = filled(size_t(n) * 8192, 1, 0, 3, 0), *kernel = filled(8192 * 4, 2, 0, 0.7f, 0);
    B *b = filled(size_t(n) * 32, 3, 0, 4, 0), *a = filled(size_t(n) * 32, 4, 0, 4, 0), *z = nullptr;
    B *bias = filled(4096, 5, -3, 1.5f, 0), *rate = filled(4096, 6, 0.7f, 0.7f, 0), *weight = filled(4096, 7, 1, 0.5f, 0);
    CUDA_TRY(cudaMalloc(&z, size_t(n) * 4096 * sizeof(B)));
    CUDA_TRY(cudaMemset(z, 0, size_t(n) * 4096 * sizeof(B)));
    unsigned char* share = nullptr;
    CUDA_TRY(cudaMalloc(&share, 16u << 20));
    cudaEvent_t from, to;
    CUDA_TRY(cudaEventCreate(&from));
    CUDA_TRY(cudaEventCreate(&to));
    std::vector<float> ms;
    for (int i = -5; i < reps; ++i) {
        CUDA_TRY(cudaEventRecord(from));
#ifdef OLD
        CUDA_TRY(cudaFuncSetAttribute(chunks<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        chunks<false><<<count, threads, smem_bytes>>>(packed, kernel, b, a, bias, rate, weight, z, n, 0);
#else
        launch(packed, kernel, b, a, bias, rate, weight, z, share, n, 0, count);
#endif
        CUDA_TRY(cudaEventRecord(to));
        CUDA_TRY(cudaEventSynchronize(to));
        float took = 0;
        CUDA_TRY(cudaEventElapsedTime(&took, from, to));
        if (i >= 0) ms.push_back(took);
    }
    CUDA_TRY(cudaFree(z));
    CUDA_TRY(cudaFree(share));
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2] * 1000.;
} catch (const std::exception& e) {
    fprintf(stderr, "old_new_time: %s\n", e.what());
    return -1;
}
