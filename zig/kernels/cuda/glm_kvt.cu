// TF_GLM_KV4: full GLM's latent rows turned by a 512-wide Hadamard transform and stored over their rms (kv_tfq6.cuh).
#include "glm_pdl.cuh"
#include "kv_tfq6.cuh"
#include "tfq6_beam.cuh"
#include "tfq6_common.cuh"

namespace {

using namespace tf_kvt;
constexpr int WIDE = LATENT + ROPE;

// x[512] in shared memory through the orthonormal Hadamard transform, its own inverse. The whole block calls it.
__device__ __forceinline__ void hadamard(float* x) {
  for (int len = 1; len < LATENT; len <<= 1) {
    for (int b = threadIdx.x; b < LATENT / 2; b += blockDim.x) {
      const int i = b / len * 2 * len + b % len;
      const float u = x[i], v = x[i + len];
      x[i] = u + v;
      x[i + len] = u - v;
    }
    __syncthreads();
  }
  for (int i = threadIdx.x; i < LATENT; i += blockDim.x) x[i] *= 0x1.6a09e6p-5f;  // 512^-0.5
  __syncthreads();
}

// The block's sum of each thread's v, in one order whatever the threads' timing.
template <int THREADS>
__device__ __forceinline__ float ordered_sum(float* s, float v) {
  s[threadIdx.x] = v;
  __syncthreads();
  for (int o = THREADS / 2; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
    __syncthreads();
  }
  const float all = s[0];
  __syncthreads();  // read by every thread before a later sum writes it
  return all;
}

// A rotary key's scale field, its 64 values a thread each.
__device__ __forceinline__ uint32_t rope_field(uint32_t* top, float x) {
  top[threadIdx.x] = magnitude(x);
  __syncthreads();
  for (int o = ROPE / 2; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) top[threadIdx.x] = max(top[threadIdx.x], top[threadIdx.x + o]);
    __syncthreads();
  }
  return scale_field(top[0]);
}

// Row b of sets of turned bf16 rows, `each` a set: `step` apart from `first` on, in rings of `ring` rows.
__device__ __forceinline__ const __nv_bfloat16* source(const __nv_bfloat16* src, int64_t ring, int64_t first, int step, int each, int64_t b) {
  return src + (b / each * ring + (first + b % each * step) % ring) * WIDE;
}

}  // namespace

// Rows of x (bf16, stride values apart), their first 512 values turned in place: latent rows, or weights they meet.
extern "C" __global__ void __launch_bounds__(128) tf_glm_kvt_rows(__nv_bfloat16* x, int64_t stride) {
  glm_pdl::enter_weights();  // or a dependent reads the weights early
  __shared__ float v[LATENT];
  __nv_bfloat16* row = x + (int64_t)blockIdx.x * stride;
  for (int i = threadIdx.x; i < LATENT; i += 128) v[i] = __bfloat162float(row[i]);
  __syncthreads();
  hadamard(v);
  for (int i = threadIdx.x; i < LATENT; i += 128) row[i] = __float2bfloat16_rn(v[i]);
}

// Turned rows from + b of `src` over their rms into tiles [rows][512], and rms; zeros for a row with a NaN or infinity.
extern "C" __global__ void __launch_bounds__(128)
    tf_glm_kvt_unit(const __nv_bfloat16* __restrict__ src, int64_t ring, int64_t first, int step, int each, int64_t from,
                    float* __restrict__ tiles, float* __restrict__ rms) {
  glm_pdl::enter();
  __shared__ float sum[128];
  const int64_t r = blockIdx.x;
  const __nv_bfloat16* row = source(src, ring, first, step, each, from + r);
  float own = 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) own += __bfloat162float(row[i]) * __bfloat162float(row[i]);
  const float s = sqrtf(ordered_sum<128>(sum, own) / LATENT);
  const bool some = s > 0.0f && s < INFINITY;
  const float by = some ? 1.0f / s : 0.0f;
  for (int i = threadIdx.x; i < LATENT; i += 128) tiles[r * LATENT + i] = some ? __bfloat162float(row[i]) * by : 0.0f;
  if (threadIdx.x == 0) rms[r] = s;
}

// TFQ's turbo search, a tile a block: tiles [n][256] into words [n][36] and stats [n][3], bt [n][8192] its own.
extern "C" __global__ void __launch_bounds__(256, 2)
    tf_glm_kvt_beam(const float* tiles, uint32_t* bt, uint32_t* words, float* stats, int n, int keep) {
  glm_pdl::enter();
  using R = Tfq6RateTraits<RATE_X2>;
  const float unit = __uint_as_float(R::unit_u32);
  tfq6_beam18<R::kS_c, R::f_bits, (int)R::a_mul, (int)R::b_mul>(tiles, nullptr, bt, words, nullptr, stats, n, keep, 0, 0, unit, 1.0f / unit, unit * unit);
}

// tf_glm_kvt_unit's rows as stored: words, the scale that fits them best, the roped key; into a set's cache or `out`.
extern "C" __global__ void __launch_bounds__(64)
    tf_glm_kvt_put(const uint32_t* __restrict__ words, const float* __restrict__ tiles, const float* __restrict__ rms,
                   const __nv_bfloat16* __restrict__ src, int64_t ring, int64_t first, int step, int each, int64_t from,
                   unsigned char* out, const uint64_t* caches, int64_t to) {
  glm_pdl::enter();
  constexpr int ALL = LATENT / TILE * WORDS;
  __shared__ float sum[ROPE];
  __shared__ __align__(8) unsigned char codes[ROPE];
  const int t = threadIdx.x, lane = t & 31, half = t >> 5;
  const int64_t r = blockIdx.x, b = from + r;
  uint32_t v[2];
  tfq6_decode_steps_i8<RATE_X2>(words + r * ALL + half * WORDS, lane, v[0], v[1]);
  float xy = 0.0f, yy = 0.0f;
  for (int j = 0; j < 8; ++j) {
    const float y = (float)(int8_t)(v[j >> 2] >> (8 * (j & 3)));
    xy += tiles[r * LATENT + half * TILE + (j >> 2) * 128 + lane * 4 + (j & 3)] * y;
    yy += y * y;
  }
  xy = ordered_sum<ROPE>(sum, xy);
  yy = ordered_sum<ROPE>(sum, yy);
  unsigned char* row = (caches ? reinterpret_cast<unsigned char*>(caches[b / each]) : out) + (to + b % each) * ROW;
  for (int i = t; i < ALL; i += ROPE) reinterpret_cast<uint32_t*>(row)[i] = words[r * ALL + i];
  const float x = __bfloat162float(source(src, ring, first, step, each, b)[LATENT + t]);
  const uint32_t field = rope_field(reinterpret_cast<uint32_t*>(sum), x);
  codes[t] = (unsigned char)code(x, inverse_of(field));
  __syncthreads();
  if (t < ROPE / 8) reinterpret_cast<uint64_t*>(row + AT_ROPE)[t] = reinterpret_cast<const uint64_t*>(codes)[t];
  if (t == 0) {
    reinterpret_cast<float*>(row + AT_SCALE)[0] = yy > 0.0f ? xy / yy * rms[r] : 0.0f;
    reinterpret_cast<float*>(row + AT_SCALE)[1] = scale_of(field);
  }
}

// The ranks' stored rows [world][each] as the window's: row r is rank r % world's, its r / world th.
extern "C" __global__ void tf_glm_kvt_weave(const uint64_t* __restrict__ in, uint64_t* __restrict__ out, int each, int world) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, from = r % world * each + r / world;
  for (int i = threadIdx.x; i < ROW / 8; i += blockDim.x) out[r * (ROW / 8) + i] = in[from * (ROW / 8) + i];
}

// An ascending list's keys apart at `reach`: far counts the older, near names the rest, p % ring or p - base.
extern "C" __global__ void tf_glm_kvt_split(const int* __restrict__ tokens, const int* __restrict__ counts, const int* __restrict__ pos, int w,
                                            int reach, int ring, int base, int* __restrict__ far, int* __restrict__ near,
                                            int* __restrict__ near_counts) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x;
  const int q = *pos + (int)r, cut = q - reach;  // keys to `cut` are far
  const int* list = tokens + r * w;
  int lo = 0, n = q < reach ? q + 1 : reach;
  if (counts) {
    const int all = counts[r] < w ? counts[r] : w;
    for (int hi = all; lo < hi;) {
      const int mid = (lo + hi) / 2;
      if (list[mid] <= cut) lo = mid + 1;
      else hi = mid;
    }
    n = all - lo < reach ? all - lo : reach;
  }
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int p = counts ? list[lo + i] : q - n + 1 + i;
    near[r * reach + i] = ring > 0 ? p % ring : p - base;
  }
  if (threadIdx.x == 0) {
    far[r] = lo;
    near_counts[r] = n;
  }
}
