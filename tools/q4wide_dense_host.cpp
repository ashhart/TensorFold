// clang++ -std=c++20 -O2 -ffp-contract=off -pthread tools/q4wide_dense_host.cpp -o tools/q4wide_dense_host
#include <barrier>
#include <bit>
#include <cmath>
#include <thread>
#include <vector>

static std::barrier<> block(256);
#define TF_Q4WIDE_HOST_TEST
#define TF_INLINE inline
#define TF_FROM_BITS(x) std::bit_cast<float>(unsigned(x))
#define TF_TO_BITS(x) std::bit_cast<unsigned>(float(x))
#define TF_LDEXP std::ldexp
#define TF_FMA std::fma
#define TF_HALF(bits) float(std::bit_cast<_Float16>(bits))
#define __fadd_rn(a,b) ((a)+(b))
#define __syncthreads() block.arrive_and_wait()
#include "../zig/kernels/cuda/q4wide_dense.cu"
#include "q4wide_dense_cases.h"

using namespace cases;

static size_t words = 0;
static void test(const Data& d, bool control) {
    auto p = d.p;
    const auto* x = d.x.data()+d.offset;
    const auto* w = d.w.data()+d.offset;
    const auto* s = d.s.empty() ? nullptr : d.s.data()+d.offset;
    const auto* b = d.b.empty() ? nullptr : d.b.data()+d.offset;
    std::vector<Word> ref(p.rows*p.n), got(p.rows*d.stride+2, guard);
    for (int r = 0; r < p.rows; ++r) for (int c = 0; c < p.n; ++c) {
        float total = 0;
        for (int first = 0; first < p.k; first += p.group) {
            float lanes[32];
            for (int j = 0; j < 32; ++j) lanes[j] = tf_wo_partial(x,w,s,b,p,r,c,first,j,0);
            for (int step = 16; step; step /= 2)
                for (int j = 0; j < step; ++j) lanes[j] += lanes[j+step];
            total += lanes[0];
        }
        ref[r*p.n+c] = tf_wo_round(total);
    }
    if (control) {
        float wrong = 0;
        for (int i = 0; i < p.k; ++i) wrong = std::fma(tf_wo_bf(x[i]),tf_wo_weight(w,s,b,p,0,i),wrong);
        if (ref[0] != 0 || tf_wo_round(wrong) != 0x3f80) std::abort();
    }
    q4wide::DensePanel panels[2];
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 256; ++tid) threads.emplace_back([&,tid] {
        for (int r = 0; r < p.rows; r += 128) for (int c = 0; c < p.n; c += 32) {
            q4wide::run({x,w,s,b,p,r,c}, panels, got.data()+1, d.stride, tid);
            block.arrive_and_wait();
        }
    });
    for (auto& worker : threads) worker.join();
    d.check(ref,got,"host");
    words += ref.size();
}

int main() {
    sweep(test);
    std::printf("host %zu BF16 words, zero mismatches, cancellation 0000 vs wrong 3f80\n",words);
}
