// TF_GLM_KV4's stored rows (kv_tfq6.cuh) as attention tiles, and the int8 index keys beside them.
#include "common/mla.cuh"
#include "glm_index_rope.cuh"
#include "glm_pdl.cuh"
#include "kv_tfq6.cuh"
#include "tfq6_common.cuh"
#define GLM_INDEX_BODY
#include "glm_index_scores.cuh"

namespace {

using namespace tf_kvt;

// A lane's four of a row's 128 values through the orthonormal Hadamard transform.
__device__ __forceinline__ void hadamard(float (&x)[4]) {
  const float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
  x[0] = a + c;
  x[1] = b + d;
  x[2] = a - c;
  x[3] = b - d;
  for (int o = 1; o < 32; o <<= 1)
    for (int j = 0; j < 4; ++j) {
      const float v = __shfl_xor_sync(0xffffffffu, x[j], o);
      x[j] = (threadIdx.x & o) ? v - x[j] : x[j] + v;
    }
  for (int j = 0; j < 4; ++j) x[j] = __fmul_rn(x[j], 0x1.6a09e6p-4f);  // 128^-0.5
}

// Index keys for glm_index_scores.cuh's tiles: two stages of stored rows after one bf16 tile without its scales.
struct Int8Keys {
  static constexpr bool packed = true;
  static constexpr int BP = glm_index::BP, D = glm_index::D, extra = 128;
  static_assert(D == KEY && BP * D + 2 * extra == BP * KEY_ROW && BP * KEY_ROW % 16 == 0, "two stages fill what one bf16 tile leaves");
  static __device__ __forceinline__ unsigned char* row(__nv_bfloat16* tile, int buf, int key) {
    return reinterpret_cast<unsigned char*>(tile + BP * D) + (buf * BP + key) * KEY_ROW;
  }
  static __device__ __forceinline__ void stage(__nv_bfloat16* tile, const __nv_bfloat16* pk, int buf, int64_t pb, int64_t nmax) {
    // a tile's rows lie end to end: 16 bytes that start in a visible row are read whole
    const int64_t p = pb * BP, bytes = (nmax - p) * KEY_ROW;
    const unsigned char* keys = reinterpret_cast<const unsigned char*>(pk);
    for (int at = threadIdx.x * 16; at < BP * KEY_ROW; at += blockDim.x * 16)
      tf_common::cp16z(row(tile, buf, 0) + at, bytes > at ? keys + p * KEY_ROW + at : keys, bytes > at);
  }
  static __device__ __forceinline__ void widen(__nv_bfloat16* tile, int buf) {
    for (int idx = threadIdx.x; idx < BP * (D / 8); idx += blockDim.x) {
      const int key = idx / (D / 8), u = idx % (D / 8);
      uint4 v;
      eight(row(tile, buf, key) + 8 * u, 1.0f, &v.x);
      *reinterpret_cast<uint4*>(tile + glm_index::tile_at(key, u)) = v;
    }
  }
  static __device__ __forceinline__ float scale(__nv_bfloat16* tile, int buf, int key) {
    return *reinterpret_cast<const float*>(row(tile, buf, key) + KEY);
  }
};

// glm_attn::chunks_wide's rows as stored: a warp decodes a tile of 256 latent values, a thread eight roped ones.
struct Stored {
  static constexpr int ROW = tf_kvt::ROW;
  template <int KW>
  static __device__ __forceinline__ void widen(const unsigned char* rows, __nv_bfloat16* kvs) {
    const int lane = threadIdx.x & 31;
    for (int tile = threadIdx.x >> 5; tile < 2 * glm_attn::KT; tile += blockDim.x >> 5) {
      const unsigned char* row = rows + (tile >> 1) * ROW;
      const uint32_t* w = reinterpret_cast<const uint32_t*>(row) + (tile & 1) * WORDS;
      const float s = *reinterpret_cast<const float*>(row + AT_SCALE);
      uint32_t v[2];
      tfq6_decode_words_i8<RATE_X2>(w[lane], lane < WORDS - 32 ? w[32 + lane] : 0u, lane, v[0], v[1]);
      for (int i = 0; i < 2; ++i) {
        const int at = (tile & 1) * TILE + i * 128 + lane * 4;
        const uint2 four = make_uint2(pair(__fmul_rn((float)(int8_t)v[i], s), __fmul_rn((float)(int8_t)(v[i] >> 8), s)),
                                      pair(__fmul_rn((float)(int8_t)(v[i] >> 16), s), __fmul_rn((float)(int8_t)(v[i] >> 24), s)));
        *reinterpret_cast<uint2*>(kvs + glm_attn::wide<KW>(tile >> 1, at >> 3) + (at & 7)) = four;
      }
    }
    for (int idx = threadIdx.x; idx < glm_attn::KT * (ROPE / 8); idx += blockDim.x) {
      const int key = idx / (ROPE / 8), u = idx % (ROPE / 8);
      const unsigned char* row = rows + key * ROW;
      uint4 v;
      eight(row + AT_ROPE + 8 * u, reinterpret_cast<const float*>(row + AT_SCALE)[1], &v.x);
      *reinterpret_cast<uint4*>(kvs + glm_attn::wide<KW>(key, LATENT / 8 + u)) = v;
    }
  }
};

}  // namespace

// tf_mla_chunks_r16 over stored rows, `lc` their first: the partials of a bf16 cache that holds what they read back.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                          float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, ROPE, false, false, false, Stored>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}

// The same for a rank of 17 to 24 heads in one block, which reads each key once.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r24(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                          float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, false, ROPE, false, false, false, Stored, 16, 24>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}

// tf_mla_chunks_r16 for lists of 64 bf16 keys at most: a chunk's first two tiles.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_near_r16(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                        float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, ROPE, false, false, false, glm_attn::Bf16Rows, 2>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}

// The three with fp32 softmax weights, as tf_mla_chunks_r16_wp takes them: GLM-5.4's second cycle.
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r16_wp(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                             float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, ROPE, false, false, true, Stored>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_chunks_r24_wp(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                             float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<32, false, ROPE, false, false, true, Stored, 16, 24>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}
extern "C" __global__ void __launch_bounds__(256)
    tf_glm_kvt_near_r16_wp(const __nv_bfloat16* qa, const __nv_bfloat16* lc, const int* pos, const int* tok, const int* cnt, float* po,
                           float* pm, float* pl, int64_t rows, int64_t heads, int64_t w, float scale, int sparse) {
  glm_pdl::enter();
  glm_attn::chunks_wide<16, false, ROPE, false, false, true, glm_attn::Bf16Rows, 2>(qa, lc, pos, tok, cnt, po, pm, pl, rows, heads, w, scale, sparse, nullptr, 0);
}

// GLM-5.4's second cycle, its own keys: a block a row at q, its newest `window` positions (all q + 1 before that).
extern "C" __global__ void tf_glm_kvt_window(const int* pos, int window, int* tokens, int* counts) {
  glm_pdl::enter();
  const int r = blockIdx.x, q = *pos + r, own = q + 1 < window ? q + 1 : window;
  for (int i = threadIdx.x; i < own; i += blockDim.x) tokens[(int64_t)r * window + i] = q - own + 1 + i;
  if (threadIdx.x == 0) counts[r] = own;
}

// Index keys ik [pos + r][128] turned and stored at pk.
extern "C" __global__ void __launch_bounds__(32) tf_glm_kvt_key(const __nv_bfloat16* ik, unsigned char* pk, const int* pos) {
  glm_pdl::enter();
  const int64_t at = (int64_t)pos[0] + blockIdx.x;
  const int d0 = threadIdx.x * 4;
  float x[4];
  uint32_t top = 0u;
  for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(ik[at * KEY + d0 + j]);
  hadamard(x);
  for (int j = 0; j < 4; ++j) {
    x[j] = __bfloat162float(__float2bfloat16_rn(x[j]));
    top = max(top, magnitude(x[j]));
  }
  for (int o = 1; o < 32; o <<= 1) top = max(top, __shfl_xor_sync(0xffffffffu, top, o));
  const uint32_t field = scale_field(top);
  const float inv = inverse_of(field);
  unsigned char* row = pk + at * KEY_ROW;
  *reinterpret_cast<uint32_t*>(row + d0) = code(x[0], inv) | code(x[1], inv) << 8 | code(x[2], inv) << 16 | code(x[3], inv) << 24;
  if (threadIdx.x == 0) *reinterpret_cast<float*>(row + KEY) = scale_of(field);
}

// Index queries qi [r][h][128] (bf16) in place: dims below `rope` roped at pos + r, then turned as the stored keys are.
extern "C" __global__ void __launch_bounds__(32) tf_glm_kvt_query(__nv_bfloat16* qi, const int* pos, int rope, const float* inv) {
  glm_pdl::enter();
  __nv_bfloat16* q = qi + ((int64_t)blockIdx.x * gridDim.y + blockIdx.y) * KEY + threadIdx.x * 4;
  const int d0 = threadIdx.x * 4;
  float x[4];
  for (int j = 0; j < 4; ++j) x[j] = __bfloat162float(q[j]);
  if (d0 < rope)
    for (int j = 0; j < 4; j += 2) glm_rope::pair(x[j], x[j + 1], (int64_t)pos[0] + blockIdx.x, inv, (d0 + j) / 2);
  hadamard(x);
  for (int j = 0; j < 4; ++j) q[j] = __float2bfloat16_rn(x[j]);
}

// tf_glm_index_scores_nan over stored keys and turned queries: the scores a bf16 cache of the keys' values gives.
extern "C" __global__ void __launch_bounds__(glm_index::RB * 32)
    tf_glm_kvt_scores(const __nv_bfloat16* qi, const __nv_bfloat16* wts, int64_t w_stride, const __nv_bfloat16* pk, float* out, const int* pos,
                      int64_t rows, int64_t np, int64_t nb, float scale, float wscale, int64_t heads, int loop) {
  glm_pdl::enter();
  tf_glm_index_scores_body<true, Int8Keys>(qi, wts, w_stride, pk, out, pos, rows, np, nb, scale, wscale, heads, loop, nullptr, 0, 1, 0, nullptr);
}
