// clang++ -std=c++20 -O2 -ffp-contract=off -pthread tools/q4wide_dense_host.cpp -o tools/q4wide_dense_host
#include <barrier>
#include <bit>
#include <cmath>
#include <thread>
#include <vector>

static std::barrier<> block(256), narrow(128);
static thread_local std::barrier<>* sync_block = &block;
#define TF_Q4WIDE_HOST_TEST
#define TF_INLINE inline
#define TF_FROM_BITS(x) std::bit_cast<float>(unsigned(x))
#define TF_TO_BITS(x) std::bit_cast<unsigned>(float(x))
#define TF_LDEXP std::ldexp
#define TF_FMA std::fma
#define TF_HALF(bits) float(std::bit_cast<_Float16>(bits))
#define __fadd_rn(a,b) ((a)+(b))
#define __syncthreads() sync_block->arrive_and_wait()
#include "../zig/kernels/cuda/q4wide_dense.cu"
#include "q4wide_dense_cases.h"

using namespace cases;

// Drive the actual cooperative panel code with one host worker per CUDA thread.
template<int N>
static void tiled(q4wide::Tile t, Word* out, int stride) {
    q4wide::BfPanel<N> panel;
    std::vector<std::thread> threads;
    for (int tid = 0; tid < 4*N; ++tid) threads.emplace_back([&,tid] {
        sync_block = N == 32 ? &narrow : &block;
        auto tile = t;
        for (tile.row = 0; tile.row < t.p.rows; tile.row += 2*N)
            for (tile.col = 0; tile.col < t.p.n; tile.col += N) {
                q4wide::project_bf16<N>(tile, panel, out, stride, tid);
                sync_block->arrive_and_wait();
            }
    });
    for (auto& worker : threads) worker.join();
}

template<int N>
static void tiny(q4wide::Tile t, Word* out, int stride) {
    for (t.row = 0; t.row < t.p.rows; ++t.row) {
        float total[N]{};
        for (int first = 0; first < t.p.k; first += 64) {
            float v[32][N];
            for (int j = 0; j < 32; ++j) q4wide::tiny_pair<N>(t, first, j, v[j]);
            for (int bit = 16; bit; bit >>= 1)
                for (int j = 0; j < bit; ++j)
                    for (int c = 0; c < N; ++c) v[j][c] += v[j+bit][c];
            for (int c = 0; c < N; ++c) total[c] += v[0][c];
        }
        for (int c = 0; c < N; ++c) out[t.row*stride+c] = tf_wo_round(total[c]);
    }
}

static size_t words = 0, specialized = 0;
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
    if (p.format || p.group != 64 || p.k%64 || p.rows == 1) return;
    const q4wide::Tile tile{x,w,s,b,p,0,0};
    std::fill(got.begin(),got.end(),guard);
    auto* out = got.data()+1;
    if (p.n == 1) tiny<1>(tile,out,d.stride);
    else if (p.n == 4) tiny<4>(tile,out,d.stride);
    else if (p.rows%64 || d.offset) return;
    else if (p.n == 32) tiled<32>(tile,out,d.stride);
    else if (p.n%64 == 0 && p.rows%128 == 0) tiled<64>(tile,out,d.stride);
    else return;
    d.check(ref,got,"specialized");
    specialized += ref.size();
}

int main() {
    sweep(test);
    std::printf("specialized %zu BF16 words, zero mismatches\n",specialized);
    std::printf("host %zu BF16 words, zero mismatches, cancellation 0000 vs wrong 3f80\n",words);
}
