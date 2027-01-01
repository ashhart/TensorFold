// Semi-AR drafter dense kernels: the embedding, the RMS norm, the pass-zero conv, the BF16 projections and the SwiGLU.

struct SemiARNormArgs { uint width; float eps; };
struct SemiARGemmArgs { uint rows, cols, depth; };
struct SemiARActArgs { uint cols; };
static_assert(sizeof(SemiARNormArgs) == 8 && sizeof(SemiARGemmArgs) == 12 && sizeof(SemiARActArgs) == 4, "argument sizes");

// A token's embedding row under the target's own norm: the drafter's mask row is prepared from it once at load.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_embed(
    const device bfloat* table [[buffer(0)]], const device bfloat* weight [[buffer(1)]],
    const device int* ids [[buffer(2)]], device bfloat* out [[buffer(3)]], constant SemiARNormArgs& a [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh[8];
  const uint width = a.width;
  const device bfloat* xr = table + ulong(uint(ids[r])) * ulong(width);
  float ssum = 0.0f;
  for (uint c = tid; c < width; c += 256) {
    const float v = float(xr[c]);
    ssum = fma(v, v, ssum);
  }
  const float rinv = precise::rsqrt(sa_block_sum(ssum, tid, sh) / float(width) + a.eps);
  device bfloat* dst = out + ulong(r) * ulong(width);
  for (uint c = tid; c < width; c += 256) {
    const float xn = float(bfloat(float(xr[c]) * rinv));
    dst[c] = bfloat(xn * float(weight[c]));
  }
}

// A row's RMS norm with the rounded boundaries of the reference: the scaled row to BF16, then the weight.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_norm(
    const device bfloat* x [[buffer(0)]], const device bfloat* w [[buffer(1)]], device bfloat* out [[buffer(2)]],
    constant SemiARNormArgs& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sh[8];
  const uint width = a.width;
  const device bfloat* xr = x + ulong(r) * ulong(width);
  float ssum = 0.0f;
  for (uint c = tid; c < width; c += 256) {
    const float v = float(xr[c]);
    ssum = fma(v, v, ssum);
  }
  const float rinv = precise::rsqrt(sa_block_sum(ssum, tid, sh) / float(width) + a.eps);
  device bfloat* dst = out + ulong(r) * ulong(width);
  for (uint c = tid; c < width; c += 256) {
    const float xn = float(bfloat(float(xr[c]) * rinv));
    dst[c] = bfloat(xn * float(w[c]));
  }
}

// The first pass's two-tap causal conv inside one block, where each stream's previous row is the row before it.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_conv(
    const device bfloat* z [[buffer(0)]], const device bfloat* dyn [[buffer(1)]], const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]], constant SemiARArgs& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint width = a.hidden;
  const uint groups = a.groups;
  const uint block = a.dst_rows;
  const uint t = r % block;
  const device bfloat* kernels = dyn + ulong(r) * 4ul * ulong(groups) + ulong(a.which) * 2ul * ulong(groups);
  const device bfloat* current = z + ulong(r) * ulong(width);
  const device bfloat* previous = (t > 0u) ? (z + ulong(r - 1u) * ulong(width)) : nullptr;
  for (uint c = tid; c < width; c += 256) {
    const uint g = c / SA_GROUP;
    float y = (float(base[c]) + float(kernels[g])) * float(current[c]);
    if (previous != nullptr) y = fma(float(base[width + c]) + float(kernels[groups + g]), float(previous[c]), y);
    device bfloat* o = out + ulong(r) * ulong(width) + c;
    const bfloat yb = bfloat(y);
    *o = (a.add != 0u) ? bfloat(float(*o) + float(yb)) : yb;
  }
}

// Y[rows, cols] = X[rows, depth] * W[cols, depth]^T: one column a simdgroup, eight BF16 of a row a lane at a time.
template <bool OutF32>
inline void sa_gemm(const device bfloat* X, const device bfloat* W, device void* Y_raw, constant SemiARGemmArgs& a,
    uint2 tg, uint sg, uint lane) {
  const uint n = tg.x * 8u + sg;
  if (n >= a.cols) return;
  const uint m0 = tg.y * 8u;
  if (m0 >= a.rows) return;
  const uint rows = min(8u, a.rows - m0);
  const device bfloat* w = W + ulong(n) * ulong(a.depth);

  if (rows == 1u) {
    const device bfloat* x = X + ulong(m0) * ulong(a.depth);
    float acc = 0.0f;
    for (uint i = 8u * lane; i < a.depth; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      acc += dot(w0, float4(*(const device bfloat4*)(x + i))) + dot(w1, float4(*(const device bfloat4*)(x + i + 4u)));
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
      if (OutF32) reinterpret_cast<device float*>(Y_raw)[ulong(m0) * ulong(a.cols) + n] = sum;
      else reinterpret_cast<device bfloat*>(Y_raw)[ulong(m0) * ulong(a.cols) + n] = bfloat(sum);
    }
    return;
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (rows == 8u) {
    for (uint i = 8u * lane; i < a.depth; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      #pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const device bfloat* x = X + ulong(m0 + r) * ulong(a.depth) + i;
        acc[r] += dot(w0, float4(*(const device bfloat4*)x)) + dot(w1, float4(*(const device bfloat4*)(x + 4u)));
      }
    }
  } else {
    for (uint i = 8u * lane; i < a.depth; i += 256u) {
      const float4 w0 = float4(*(const device bfloat4*)(w + i));
      const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
      for (uint r = 0u; r < rows; ++r) {
        const device bfloat* x = X + ulong(m0 + r) * ulong(a.depth) + i;
        acc[r] += dot(w0, float4(*(const device bfloat4*)x)) + dot(w1, float4(*(const device bfloat4*)(x + 4u)));
      }
    }
  }
  for (uint r = 0u; r < rows; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      if (OutF32) reinterpret_cast<device float*>(Y_raw)[ulong(m0 + r) * ulong(a.cols) + n] = sum;
      else reinterpret_cast<device bfloat*>(Y_raw)[ulong(m0 + r) * ulong(a.cols) + n] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_gemm(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant SemiARGemmArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  sa_gemm<false>(X, W, Y, a, tg, sg, lane);
}

// The same projection with its sums left as f32: the selector's hidden projection.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_gemm_f32(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    constant SemiARGemmArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  sa_gemm<true>(X, W, Y, a, tg, sg, lane);
}

// A sixteen-row projection that reads each weight once for all sixteen rows: the second pass of one stream.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_gemm_m16(
    const device bfloat* X [[buffer(0)]], const device bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    constant SemiARGemmArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg.x * 8u + sg;
  if (n >= a.cols) return;
  const device bfloat* w = W + ulong(n) * ulong(a.depth);
  float acc[16];
  #pragma unroll
  for (uint r = 0u; r < 16u; ++r) acc[r] = 0.0f;

  for (uint i = 8u * lane; i < a.depth; i += 256u) {
    const float4 w0 = float4(*(const device bfloat4*)(w + i));
    const float4 w1 = float4(*(const device bfloat4*)(w + i + 4u));
    #pragma unroll
    for (uint r = 0u; r < 16u; ++r) {
      const device bfloat* x = X + ulong(r) * ulong(a.depth) + i;
      acc[r] += dot(w0, float4(*(const device bfloat4*)x)) + dot(w1, float4(*(const device bfloat4*)(x + 4u)));
    }
  }
  #pragma unroll
  for (uint r = 0u; r < 16u; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) Y[ulong(r) * ulong(a.cols) + n] = bfloat(sum);
  }
}

// The SwiGLU of separate gate and up projections, each half rounded to BF16 before their product.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_semiar_swiglu(
    const device bfloat* gate [[buffer(0)]], const device bfloat* up [[buffer(1)]], device bfloat* out [[buffer(2)]],
    constant SemiARActArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint r = tg.x;
  const uint cols = a.cols;
  const uint c0 = tg.y * 1024u;
  const uint c1 = min(c0 + 1024u, cols);
  const ulong base = ulong(r) * ulong(cols);
  for (uint c = c0 + tid; c < c1; c += 256) {
    const float g = float(gate[base + c]);
    const float s = float(bfloat(g / (1.0f + precise::exp(-g))));
    out[base + c] = bfloat(s * float(up[base + c]));
  }
}
