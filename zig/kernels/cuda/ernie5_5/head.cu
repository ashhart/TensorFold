// ERNIE 5.5's head: MultiMax on the fp32 logits in place, each step rounded once in the vendor's order; DSpark's pick.

namespace ernie55h {

// torch.relu as the vendor's kernel writes it: NaN stays NaN, -0 becomes +0.
__device__ __forceinline__ float relu(float v) { return v <= 0.0f ? 0.0f : v; }

// x + t0 relu(r0-x) + t1 relu(x-r1) + t2 relu(r2-x)^2 + t3 relu(x-r3)^2, no step fused (FUSE: the fma control).
template <bool FUSE, bool DROP>
__device__ __forceinline__ float multimax(float x, float r0, float r1, float r2, float r3, float t0, float t1, float t2,
                                          float t3) {
    const float a = relu(__fsub_rn(r0, x));
    const float b = relu(__fsub_rn(x, r1));
    const float c = relu(__fsub_rn(r2, x));
    const float d = relu(__fsub_rn(x, r3));
    const float dd = DROP ? d : __fmul_rn(d, d);
    if (FUSE) return fmaf(t3, dd, fmaf(t2, __fmul_rn(c, c), fmaf(t1, b, fmaf(t0, a, x))));
    float y = __fadd_rn(x, __fmul_rn(t0, a));
    y = __fadd_rn(y, __fmul_rn(t1, b));
    y = __fadd_rn(y, __fmul_rn(t2, __fmul_rn(c, c)));
    return __fadd_rn(y, __fmul_rn(t3, dd));
}

template <bool FUSE, bool DROP>
__device__ __forceinline__ void rows(float* x, long long n, float r0, float r1, float r2, float r3, float t0, float t1,
                                     float t2, float t3) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] = multimax<FUSE, DROP>(x[i], r0, r1, r2, r3, t0, t1, t2, t3);
}

// DSpark's pick: the lowest index of the greatest; controls: UPPER takes the highest, UNBIASED adds no bias.
enum Pick { lower, upper, unbiased };

template <Pick P>
__device__ __forceinline__ bool wins(float v, int i, float b, int j) {
    return v > b || (v == b && (P == upper ? i > j : i < j));
}

// One block: MultiMax(logits + bias) over vocab, its pick (0 if any output is not finite, fault 1), w1's row to ev.
template <Pick P>
__device__ __forceinline__ void pick(const float* __restrict__ logits, const float* __restrict__ bias, long long vocab,
                                     float r0, float r1, float r2, float r3, float t0, float t1, float t2, float t3,
                                     const unsigned short* __restrict__ w1, int rank, unsigned short* __restrict__ ev,
                                     int* __restrict__ out, int* __restrict__ fault) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ int won;
    const float none = __uint_as_float(0xff800000u);
    const int nobody = 0x7fffffff;
    float best = none;
    int at = nobody;
    int bad = 0;
    for (long long j = threadIdx.x; j < vocab; j += blockDim.x) {
        const float z = P == unbiased ? logits[j] : __fadd_rn(logits[j], bias[j]);
        const float y = multimax<false, false>(z, r0, r1, r2, r3, t0, t1, t2, t3);
        if (!isfinite(y)) {
            bad = 1;
        } else if (y > best || (P == upper && y == best)) {
            best = y;
            at = static_cast<int>(j);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float v = __shfl_down_sync(0xffffffffu, best, o);
        const int i = __shfl_down_sync(0xffffffffu, at, o);
        if (wins<P>(v, i, best, at)) best = v, at = i;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) sv[warp] = best, si[warp] = at;
    bad = __syncthreads_or(bad);
    if (warp == 0) {
        const bool held = lane < static_cast<int>(blockDim.x >> 5);
        best = held ? sv[lane] : none;
        at = held ? si[lane] : nobody;
        for (int o = 16; o > 0; o >>= 1) {
            const float v = __shfl_down_sync(0xffffffffu, best, o);
            const int i = __shfl_down_sync(0xffffffffu, at, o);
            if (wins<P>(v, i, best, at)) best = v, at = i;
        }
        if (lane == 0) won = bad || at == nobody ? 0 : at;
    }
    __syncthreads();
    if (threadIdx.x == 0) *out = won, *fault = bad;
    for (int d = threadIdx.x; d < rank; d += blockDim.x) ev[d] = w1[static_cast<long long>(won) * rank + d];
}

}  // namespace ernie55h

// The DSpark hold's draft row: its pick and the next row's Markov input, one block of 1,024.
extern "C" __global__ void __launch_bounds__(1024)
    tf_ernie55_dsp_pick(const float* __restrict__ logits, const float* __restrict__ bias, long long vocab, float r0,
                        float r1, float r2, float r3, float t0, float t1, float t2, float t3,
                        const unsigned short* __restrict__ w1, int rank, unsigned short* __restrict__ ev,
                        int* __restrict__ out, int* __restrict__ fault) {
    ernie55h::pick<ernie55h::lower>(logits, bias, vocab, r0, r1, r2, r3, t0, t1, t2, t3, w1, rank, ev, out, fault);
}

// The contract's planted control: ties to the higher index.
extern "C" __global__ void __launch_bounds__(1024)
    tf_ctl_ernie55_dsp_pick_upper(const float* __restrict__ logits, const float* __restrict__ bias, long long vocab,
                                  float r0, float r1, float r2, float r3, float t0, float t1, float t2, float t3,
                                  const unsigned short* __restrict__ w1, int rank, unsigned short* __restrict__ ev,
                                  int* __restrict__ out, int* __restrict__ fault) {
    ernie55h::pick<ernie55h::upper>(logits, bias, vocab, r0, r1, r2, r3, t0, t1, t2, t3, w1, rank, ev, out, fault);
}

// The contract's planted control: the Markov bias not added.
extern "C" __global__ void __launch_bounds__(1024)
    tf_ctl_ernie55_dsp_pick_unbiased(const float* __restrict__ logits, const float* __restrict__ bias, long long vocab,
                                     float r0, float r1, float r2, float r3, float t0, float t1, float t2, float t3,
                                     const unsigned short* __restrict__ w1, int rank, unsigned short* __restrict__ ev,
                                     int* __restrict__ out, int* __restrict__ fault) {
    ernie55h::pick<ernie55h::unbiased>(logits, bias, vocab, r0, r1, r2, r3, t0, t1, t2, t3, w1, rank, ev, out, fault);
}

// n logits in place, 256 a block.
extern "C" __global__ void __launch_bounds__(256)
    tf_ernie55_multimax(float* __restrict__ x, long long n, float r0, float r1, float r2, float r3, float t0, float t1,
                        float t2, float t3) {
    ernie55h::rows<false, false>(x, n, r0, r1, r2, r3, t0, t1, t2, t3);
}

// The contract's planted control: each term's multiply and add fused into an fma.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_multimax_fma(float* __restrict__ x, long long n, float r0, float r1, float r2, float r3, float t0,
                                float t1, float t2, float t3) {
    ernie55h::rows<true, false>(x, n, r0, r1, r2, r3, t0, t1, t2, t3);
}

// The contract's planted control: the last term's square dropped.
extern "C" __global__ void __launch_bounds__(256)
    tf_ctl_ernie55_multimax_drop_square(float* __restrict__ x, long long n, float r0, float r1, float r2, float r3,
                                        float t0, float t1, float t2, float t3) {
    ernie55h::rows<false, true>(x, n, r0, r1, r2, r3, t0, t1, t2, t3);
}
