// Final-only 16/32-head Qwen4 prompt. Appended to the generated prompt translation unit.
// One strip of up to 1024 rows in scratch: float QK[16][rows][2][128],
// BF16 V[32][rows][128], float2 gates[32][rows]. Keep the original P for the tap halo.
namespace q4prompt {
constexpr int pitch = 12352;
constexpr int qk_words = 4096, v_words = 2048;

__device__ __forceinline__ void unpack4(const __nv_bfloat16* ptr, float (&x)[4]) {
    const uint2 bits = *reinterpret_cast<const uint2*>(ptr);
    x[0] = __uint_as_float(bits.x << 16);
    x[1] = __uint_as_float(bits.x & 0xffff0000u);
    x[2] = __uint_as_float(bits.y << 16);
    x[3] = __uint_as_float(bits.y & 0xffff0000u);
}
__device__ __forceinline__ void pack4(__nv_bfloat16* ptr, const float (&x)[4]) {
    const uint2 bits = {(__float_as_uint(x[0]) >> 16) | (__float_as_uint(x[1]) & 0xffff0000u),
                        (__float_as_uint(x[2]) >> 16) | (__float_as_uint(x[3]) & 0xffff0000u)};
    *reinterpret_cast<uint2*>(ptr) = bits; // all four values have already passed through bf()
}
} // namespace q4prompt

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_prepare(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float* __restrict__ scratch, int rows, int weight_flags, int first) {
    using namespace q4prompt;
    const int job = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (job >= rows * 8) {
        const int r = job - rows * 8;
        const auto* pb = P + (first + r) * pitch + 12288 + lane;
        const float a = __bfloat162float(pb[32]), b = __bfloat162float(*pb);
        const float g = expf(-expf(a_log[lane]) * softplusf_(a + dt_bias[lane]));
        auto* gates = reinterpret_cast<float2*>(scratch + rows * (qk_words + v_words));
        gates[lane * rows + r] = make_float2(g, bf(sigmoidf_(b)));
        return;
    }
    // One warp slides the original four raw taps over eight rows of a 128-channel head.
    const int h = job % 64, c = h * 128 + lane * 4, start = (job / 64) * 8;
    float w[4][4], x[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = (c + i) * 4 + j;
            w[j][i] = weight_flags & 1 ? static_cast<const float*>(cw)[idx]
                                       : __bfloat162float(static_cast<const __nv_bfloat16*>(cw)[idx]);
        }
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int r = first + start + j - 3;
        unpack4(r < 0 ? cs + (r + 3) * 8192 + c : P + r * pitch + c, x[j]);
    }
#pragma unroll 1
    for (int r = start; r < start + 8; ++r) {
        unpack4(P + (first + r) * pitch + c, x[3]);
        float y[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) acc = acc + w[j][i] * x[j][i];
            y[i] = bf(siluf_(weight_flags & 8 ? bf(acc) : acc));
#pragma unroll
            for (int j = 0; j < 3; ++j) x[j][i] = x[j + 1][i];
        }
        if (h < 32) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) ss = ss + y[i] * y[i];
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (h < 16) inv = inv * (1.0f / sqrtf((float)DK));
            auto* qk = reinterpret_cast<float4*>(scratch);
            qk[((h % 16 * rows + r) * 2 + h / 16) * 32 + lane] =
                make_float4(y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        } else {
            auto* v = reinterpret_cast<__nv_bfloat16*>(scratch + rows * qk_words);
            pack4(v + ((h - 32) * rows + r) * 128 + lane * 4, y);
        }
    }
}

// State pointers may coincide after the first strip. Each scalar belongs to exactly one lane.
extern "C" __global__ void __launch_bounds__(64, 12) qwen4_gdn_recur(
        const float* __restrict__ scratch, const float* state_in, float* final_state,
        __nv_bfloat16* __restrict__ out, int rows) {
    using namespace q4prompt;
    const int warp = blockIdx.x * 2 + threadIdx.x / 32;
    const int hv = warp / 32, lane = threadIdx.x % 32;
    const int base = warp * 4 * DK + lane * 4;
    const auto* qk = reinterpret_cast<const float4*>(scratch) + hv / 2 * rows * 64 + lane;
    const auto* v = reinterpret_cast<const __nv_bfloat16*>(scratch + rows * qk_words)
                    + hv * rows * 128 + warp % 32 * 4;
    const auto* gates = reinterpret_cast<const float2*>(scratch + rows * (qk_words + v_words)) + hv * rows;
    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 cell = *reinterpret_cast<const float4*>(state_in + base + j * DK);
        s[j][0] = cell.x;
        s[j][1] = cell.y;
        s[j][2] = cell.z;
        s[j][3] = cell.w;
    }
#pragma unroll 2
    for (int r = 0; r < rows; ++r) {
        const float4 q = qk[r * 64], k = qk[r * 64 + 32];
        const float2 gb = gates[r];
        const float kk[4] = {k.x, k.y, k.z, k.w}, qq[4] = {q.x, q.y, q.z, q.w};
        float value[4], y[4];
        unpack4(v + r * 128, value);
        update(s, kk, value, 0, gb.x, gb.y);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            y[j] = bf(warp_sum(o));
        }
        if (lane == 0) pack4(out + r * 4096 + warp * 4, y);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        *reinterpret_cast<float4*>(final_state + base + j * DK) = make_float4(s[j][0], s[j][1], s[j][2], s[j][3]);
}

extern "C" __global__ void __launch_bounds__(128) qwen4_gdn_finish(
        const __nv_bfloat16* __restrict__ P, const void* __restrict__ norm_w, __nv_bfloat16* out,
        float* __restrict__ xs, float eps, int rows, int gate, int weight_flags, int first) {
    const int r = blockIdx.x / 32, hv = blockIdx.x % 32, t = threadIdx.x;
    if (r >= rows) return;
    const int offset = (r * 32 + hv) * DV + t;
    __shared__ float ys[DV], rinv;
    ys[t] = __bfloat162float(out[offset]);
    const float z = __bfloat162float(P[(first + r) * q4prompt::pitch + 8192 + hv * DV + t]);
    __syncthreads();
    if (t < 32) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[t * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (t == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    const float weighted = bf(ys[t] * rinv) * ((weight_flags & 2) ? static_cast<const float*>(norm_w)[t]
                                          : __bfloat162float(static_cast<const __nv_bfloat16*>(norm_w)[t]));
    const float yn = (weight_flags & 4) ? weighted : bf(weighted);
    const float o = bf(yn * (gate ? sigmoidf_(z) : siluf_(z)));
    out[offset] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (t % 32 == 0) xs[offset / 32] = gs;
}
