// nvcc -arch=sm_121 -O3 -Izig/kernels/cuda zig/tests/cuda/deepseek_v41/pair_frags.cu -o pair_frags
#include "exl3_block/dense3.cu"
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { cudaError_t rc = (expr); if (rc != cudaSuccess) { \
    fprintf(stderr, "%s\n", cudaGetErrorString(rc)); exit(2); } } while (0)

template<int K2, int CB>
__global__ void compare_fragments(unsigned *bad) {
    using namespace dsv41_dense3;
    const int lane = threadIdx.x % 32;
    unsigned seed = blockIdx.x * blockDim.x + threadIdx.x + 1214;
    uint32_t r[gwords<K2>()];
    for (auto &v : r) {
        seed = seed * 1664525u + 1013904223u;
        v = blockIdx.x == 0 ? 0u : blockIdx.x == 1 ? ~0u : seed;
    }
    constexpr int n = 4 * K2;
    for (int g = 0; g < group_steps(K2); ++g) {
        for (int j = 0; j < 8; j += 2) {
            uint32_t got[2][2][2];
            pair_frags<K2, CB>(r, g, j, lane, got);
            for (int h = 0; h < 2; ++h) {
                const uint64_t word = take_bits(r, (g * 8 + j + h) * n, n);
                const uint64_t pre = __shfl_sync(0xffffffffu, uint32_t(word) & 0xffffu, (lane + 31) & 31);
                uint32_t states[8];
                for (int v = 0; v < 8; ++v) {
                    const int shift = (7 - v) * K2 / 2;
                    uint64_t w = word >> shift;
                    if (n - shift < 16) w |= pre << (n - shift);
                    states[v] = w & 0xffffu;
                }
                for (int q = 0; q < 4; ++q) {
                    const unsigned ref = decode2<CB>(states[2*q], states[2*q+1]);
                    if (got[h][q/2][q%2] != ref) atomicAdd(bad, 1);
                }
            }
        }
    }
}

template<int K2> void run(unsigned *bad) {
    compare_fragments<K2,0><<<64,128>>>(bad);
    compare_fragments<K2,1><<<64,128>>>(bad);
    compare_fragments<K2,2><<<64,128>>>(bad);
    CHECK(cudaGetLastError());
}

int main() {
    unsigned *bad, count;
    CHECK(cudaMalloc(&bad, sizeof(count)));
    CHECK(cudaMemset(bad, 0, sizeof(count)));
    run<4>(bad); run<6>(bad); run<8>(bad); run<10>(bad); run<12>(bad);
    CHECK(cudaMemcpy(&count, bad, sizeof(count), cudaMemcpyDeviceToHost));
    CHECK(cudaFree(bad));
    printf("pair_frags 5 widths, 3 codebooks, %u mismatched words\n", count);
    return count != 0;
}
