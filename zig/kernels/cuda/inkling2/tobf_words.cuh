// fp32 logits rows into bf16 whole rows at column col0: the first n columns rounded, the rest of `width` -inf.
extern "C" __global__ void tf_ink2_tobf(const float* __restrict__ x, long long stride, int n, uint16_t* __restrict__ out,
                                        long long out_stride, long long col0, int width) {
    using namespace ink2o;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t row = blockIdx.y;
    out[row * out_stride + col0 + i] = i < n ? tobf(x[row * stride + i]) : static_cast<uint16_t>(0xff80u);
}

// A link step's words (header and ids) written to the device buffer every rank broadcasts from.
struct Ink2Words {
    unsigned w[96];
};

extern "C" __global__ void tf_ink2_put_words(unsigned* __restrict__ dst, int n, const Ink2Words words) {
    const int i = threadIdx.x;
    if (i < n) dst[i] = words.w[i];
}
