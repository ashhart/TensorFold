// DeepSeek-V4.1's MoE route on HIP, route.metal's arithmetic; fault 1-4: ties high, NaN wins, bias weight, write past.

#include <hip/hip_runtime.h>
#include <stdint.h>

#define TF_DSV41_ROUTE_TG 256

static_assert(TF_WAVE == 32 || TF_WAVE == 64, "a row is one wave32's");

// The reference's softplus: the linear tail above 20 and the quadratic one below -10, as the CUDA router computes it.
__device__ __forceinline__ float tf_dsv41_softplus(float z) {
    if (z != z) return z;
    const float e = expf(fminf(z, 20.0f));
    if (z > 20.0f) return z;
    if (z < -10.0f) return e - 0.5f * e * e;
    return logf(1.0f + e);
}

// A candidate beats the incumbent when its key is larger, or the keys tie and its id is lower; NaN keys never win.
template <int E>
__device__ __forceinline__ bool tf_dsv41_better(float as, int ai, float bs, int bi, int fault) {
    if (ai >= E) return false;
    if (bi >= E) return true;
    if (as != as) return fault == 2; // fault 2: a NaN key beats every other
    if (bs != bs) return fault != 2;
    if (as > bs) return true;
    if (as < bs) return false;
    return fault == 1 ? ai > bi : ai < bi;
}

// One wave a row: the top-k of score plus bias (ties to the lower id), then each picked score over the sum.
template <int E, int TOPK>
__device__ __forceinline__ void tf_dsv41_route_row(const float* logits, const float* bias_text, const float* bias_vl,
                                                   const uint8_t* image, int rows, int topk, float scale, float eps,
                                                   int* pick, float* wts, int fault) {
    static_assert(TOPK <= 32, "lane k keeps pick k");
    constexpr int PER = (E + 31) / 32;
    const int r = static_cast<int>(blockIdx.x) * (TF_DSV41_ROUTE_TG / 32) + static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    if (r >= rows || topk < 1 || topk > TOPK) return;
    const float* bias = image[r] != 0 ? bias_vl : bias_text;
    float s[PER], ch[PER];
    int eid[PER];
#pragma unroll
    for (int j = 0; j < PER; j++) {
        const int e = j * 32 + lane;
        if (e < E) {
            s[j] = sqrtf(tf_dsv41_softplus(logits[static_cast<size_t>(r) * E + e]));
            ch[j] = s[j] + bias[e];
            eid[j] = e;
        } else {
            s[j] = 0.0f;
            ch[j] = -INFINITY;
            eid[j] = -1;
        }
    }
    // Lane k keeps pick k: its expert (-1: none left) and its unbiased score.
    int my_pick = -1;
    float my_score = 0.0f;
    for (int k = 0; k < topk; k++) {
        // The lane's own best: its ids ascend with j, so a strict > keeps the lower id on a tie.
        float best = -INFINITY;
        int bid = E; // nothing yet
#pragma unroll
        for (int j = 0; j < PER; j++) {
            const bool nan_wins = fault == 2 && ch[j] != ch[j]; // fault 2: a NaN key beats every other
            if (eid[j] >= 0 && (nan_wins || ch[j] > best || (ch[j] == best && eid[j] < bid))) {
                best = ch[j];
                bid = eid[j];
            }
        }
        // The butterfly: key descending then id ascending is a total order, so every lane ends with the same pick.
        for (int off = 16; off > 0; off >>= 1) {
            const float ob = __shfl_xor(best, off, 32);
            const int oi = __shfl_xor(bid, off, 32);
            if (tf_dsv41_better<E>(ob, oi, best, bid, fault)) {
                best = ob;
                bid = oi;
            }
        }
        // The winner's own unbiased score: its lane holds it, and lane k takes it from there.
        float mine = 0.0f;
        if (bid < E) {
#pragma unroll
            for (int j = 0; j < PER; j++) {
                if (eid[j] == bid) { // the slot is spent
                    mine = s[j];
                    eid[j] = -1;
                    ch[j] = -INFINITY;
                }
            }
        }
        const float got = __shfl(mine, bid & 31, 32);
        if (lane == k) {
            my_pick = bid < E ? bid : -1;
            my_score = bid < E ? got : 0.0f;
        }
    }
    // The picks' sum in pick order, as route.metal adds them; then lane k writes pick k and its weight.
    float total = __shfl(my_score, 0, 32);
    for (int k = 1; k < topk; k++) total = total + __shfl(my_score, k, 32);
    if (lane < topk) {
        const size_t at = static_cast<size_t>(r) * topk + lane;
        float w = (my_score / (total + eps)) * scale;
        if (fault == 3 && lane == 0) w = w + bias[0]; // fault 3: the bias added to the chosen weight
        pick[at] = my_pick;
        wts[at] = w;
    }
    if (fault == 4 && lane == 0 && r == rows - 1) wts[static_cast<size_t>(r) * topk + topk] = 1.0f; // fault 4: one past
}

#define TF_DSV41_ROUTE(Name, E, TOPK)                                                                                  \
    extern "C" __global__ void __launch_bounds__(TF_DSV41_ROUTE_TG)                                                    \
        Name(const float* logits, const float* bias, const float* bias_vl, const uint8_t* image, int rows, int topk,  \
             float scale, float eps, int* pick, float* wts, int fault) {                                               \
        tf_dsv41_route_row<E, TOPK>(logits, bias, bias_vl, image, rows, topk, scale, eps, pick, wts, fault);           \
    }

// [rows, E] fp32 logits to pick [rows, topk] expert ids (-1: none left) and their scaled weights, 8 rows a block.
TF_DSV41_ROUTE(tf_dsv41_route_select_backbone, 384, 6)
TF_DSV41_ROUTE(tf_dsv41_route_select_drafter, 128, 3)
