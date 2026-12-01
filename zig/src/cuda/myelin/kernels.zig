//! Self-contained headerless CUDA C++ reference kernels for NVRTC Myelin verification & evolution.

/// Pure IEEE-754 BF16 helpers (zero external CUDA headers required for NVRTC on any OS).
pub const bf16_prelude =
    \\typedef unsigned short bf16_t;
    \\typedef unsigned int u32_t;
    \\__device__ __forceinline__ float bf16_to_f32(bf16_t v) {
    \\  return __uint_as_float(((u32_t)v) << 16);
    \\}
    \\__device__ __forceinline__ bf16_t f32_to_bf16(float f) {
    \\  u32_t u = __float_as_uint(f);
    \\  u32_t lsb = (u >> 16) & 1u;
    \\  u += 0x7FFFu + lsb;
    \\  return (bf16_t)(u >> 16);
    \\}
    \\
;

/// Reference CUDA fused residual add + RMSNorm kernel (0-ULP oracle for NVRTC evolution).
pub const fused_add_norm_source = bf16_prelude ++
    \\// MYELIN_BLOCK: 256, 1, 1
    \\extern "C" __global__ void cuda_fused_add_norm(
    \\    const bf16_t* __restrict__ H,
    \\    const bf16_t* __restrict__ R,
    \\    const bf16_t* __restrict__ W,
    \\    bf16_t* __restrict__ HO,
    \\    bf16_t* __restrict__ XO,
    \\    u32_t hidden,
    \\    float eps) {
    \\  __shared__ float warp_sum[32];
    \\  const u32_t tid = threadIdx.x;
    \\  const u32_t tpg = blockDim.x;
    \\  const u32_t base = blockIdx.y * hidden;
    \\  float ss = 0.0f;
    \\  for (u32_t i = tid; i < hidden; i += tpg) {
    \\    bf16_t h = f32_to_bf16(bf16_to_f32(H[base + i]) + bf16_to_f32(R[base + i]));
    \\    HO[base + i] = h;
    \\    float hf = bf16_to_f32(h);
    \\    ss = fmaf(hf, hf, ss);
    \\  }
    \\  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
    \\  const u32_t lane = tid & 31u, wid = tid >> 5u, nwarps = (tpg + 31u) >> 5u;
    \\  if (lane == 0u) warp_sum[wid] = ss;
    \\  __syncthreads();
    \\  float total = 0.0f;
    \\  for (u32_t w = 0u; w < nwarps; ++w) total += warp_sum[w];
    \\  const float inv = rsqrtf(total / (float)hidden + eps);
    \\  for (u32_t i = tid; i < hidden; i += tpg) {
    \\    XO[base + i] = f32_to_bf16(bf16_to_f32(W[i]) * (bf16_to_f32(HO[base + i]) * inv));
    \\  }
    \\}
;

/// Reference CUDA SwiGLU SiLU-mul kernel (0-ULP oracle for NVRTC evolution).
pub const silu_mul_source = bf16_prelude ++
    \\// MYELIN_BLOCK: 256, 1, 1
    \\extern "C" __global__ void cuda_silu_mul(
    \\    const bf16_t* __restrict__ G,
    \\    const bf16_t* __restrict__ U,
    \\    bf16_t* __restrict__ OUT,
    \\    u32_t n) {
    \\  const u32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  if (gid >= n) return;
    \\  const float gf = bf16_to_f32(G[gid]);
    \\  const float sig = 1.0f / (1.0f + expf(-gf));
    \\  OUT[gid] = f32_to_bf16((gf * sig) * bf16_to_f32(U[gid]));
    \\}
;

/// Vectorized 32-bit BF16x2 CUDA SwiGLU candidate (0-ULP bit-exact with cuda_silu_mul, halves memory transactions).
pub const silu_mul_vec2_source = bf16_prelude ++
    \\// MYELIN_BLOCK: 256, 1, 1
    \\extern "C" __global__ void cuda_silu_mul(
    \\    const bf16_t* __restrict__ G,
    \\    const bf16_t* __restrict__ U,
    \\    bf16_t* __restrict__ OUT,
    \\    u32_t n) {
    \\  const u32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    \\  const u32_t stride = gridDim.x * blockDim.x;
    \\  const u32_t pairs = n >> 1u;
    \\  const u32_t* __restrict__ g2 = (const u32_t*)G;
    \\  const u32_t* __restrict__ u2 = (const u32_t*)U;
    \\  u32_t* __restrict__ o2 = (u32_t*)OUT;
    \\  for (u32_t p = tid; p < pairs; p += stride) {
    \\    const u32_t gp = g2[p], up = u2[p];
    \\    const float g0 = bf16_to_f32((bf16_t)(gp & 0xFFFFu));
    \\    const float g1 = bf16_to_f32((bf16_t)(gp >> 16u));
    \\    const float u0 = bf16_to_f32((bf16_t)(up & 0xFFFFu));
    \\    const float u1 = bf16_to_f32((bf16_t)(up >> 16u));
    \\    const float s0 = 1.0f / (1.0f + expf(-g0));
    \\    const float s1 = 1.0f / (1.0f + expf(-g1));
    \\    const bf16_t y0 = f32_to_bf16((g0 * s0) * u0);
    \\    const bf16_t y1 = f32_to_bf16((g1 * s1) * u1);
    \\    o2[p] = ((u32_t)y0) | (((u32_t)y1) << 16u);
    \\  }
    \\  if ((n & 1u) && tid == 0u) {
    \\    const float gf = bf16_to_f32(G[n - 1u]);
    \\    const float sig = 1.0f / (1.0f + expf(-gf));
    \\    OUT[n - 1u] = f32_to_bf16((gf * sig) * bf16_to_f32(U[n - 1u]));
    \\  }
    \\}
;
