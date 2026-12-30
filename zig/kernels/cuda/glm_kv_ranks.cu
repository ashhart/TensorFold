// TF_GLM_KV_RANKS: latent rows p >= head on rank (p - head) % world, index keys on p % world, and the picks among them.
#include <math.h>
#include <stdint.h>
#include "glm_pdl.cuh"

namespace {

constexpr int RANKS = 4;       // the most ranks a call serves
constexpr int SPAN = 512;      // tf_glm_kvr_count's threads
constexpr int PACKED = 16;     // words of bits a block of tf_glm_kvr_pack takes
constexpr int JOINED = 8;      // blocks a row of tf_glm_kvr_join

// The bits of a word whose first is position `first` (from the head) that are rank k's.
__device__ __forceinline__ uint32_t own_bits(int64_t first, int k, int world) {
  uint32_t m = 0;
  for (int b = (int)((k - first % world + world) % world); b < 32; b += world) m |= 1u << b;
  return m;
}

// Of positions [0, n), how many are rank k's where the ranks take turns from the first on.
__device__ __forceinline__ int64_t owned(int64_t n, int k, int world) { return (n + world - 1 - k) / world; }

}  // namespace

// The window's stored rows (r at pos + r, `words` 4-byte words each) into this rank's cache: the head's and its own.
extern "C" __global__ void tf_glm_kvr_store(const uint32_t* __restrict__ win, uint32_t* __restrict__ cache, const int* pos,
                                            int words, int rank, int world, int head) {
  glm_pdl::enter();
  const int64_t p = (int64_t)*pos + blockIdx.x;
  int64_t at = p;
  if (p >= head) {
    if ((p - head) % world != rank) return;
    at = head + (p - head) / world;
  }
  for (int i = threadIdx.x; i < words; i += blockDim.x) cache[at * words + i] = win[(int64_t)blockIdx.x * words + i];
}

// A bit for each position of [head, p0) that lists [rows][w] name.
extern "C" __global__ void tf_glm_kvr_mark(const int* __restrict__ tokens, const int* __restrict__ counts, uint32_t* bits, int w,
                                           int p0, int head) {
  glm_pdl::enter();
  const int64_t row = (int64_t)blockIdx.x * w;
  const int n = counts[blockIdx.x] < w ? counts[blockIdx.x] : w;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int t = tokens[row + i];
    if (t >= head && t < p0) atomicOr(bits + ((t - head) >> 5), 1u << ((t - head) & 31));
  }
}

// before [world][words]: each rank's marked positions ahead of each word; a rank's most into host memory. One block.
extern "C" __global__ void __launch_bounds__(SPAN) tf_glm_kvr_count(const uint32_t* __restrict__ bits, int* __restrict__ before,
                                                                    volatile int* most, int words, int world) {
  glm_pdl::enter();
  __shared__ int sum[2][RANKS][SPAN];
  // whole fours a thread: `bits` lies on 16 bytes, and its last four are whole
  const int t = threadIdx.x, each = ((words + SPAN - 1) / SPAN + 3) & ~3, lo = t * each, hi = lo + each < words ? lo + each : words;
  int own[RANKS] = {};
  for (int w = lo; w < hi; w += 4) {
    const uint4 four = *reinterpret_cast<const uint4*>(bits + w);
    const uint32_t b[4] = {four.x, four.y, four.z, four.w};
    for (int j = 0; j < 4 && w + j < hi; ++j)
      for (int k = 0; k < world; ++k) own[k] += __popc(b[j] & own_bits((int64_t)(w + j) * 32, k, world));
  }
  for (int k = 0; k < world; ++k) sum[0][k][t] = own[k];
  __syncthreads();
  int from = 0;
  for (int step = 1; step < SPAN; step <<= 1, from ^= 1) {  // each thread's sum up to and with its own
    for (int k = 0; k < world; ++k) sum[from ^ 1][k][t] = sum[from][k][t] + (t >= step ? sum[from][k][t - step] : 0);
    __syncthreads();
  }
  int n[RANKS];
  for (int k = 0; k < world; ++k) n[k] = sum[from][k][t] - own[k];
  for (int w = lo; w < hi; w += 4) {
    const uint4 four = *reinterpret_cast<const uint4*>(bits + w);
    const uint32_t b[4] = {four.x, four.y, four.z, four.w};
    for (int j = 0; j < 4 && w + j < hi; ++j)
      for (int k = 0; k < world; ++k) {
        before[k * words + w + j] = n[k];
        n[k] += __popc(b[j] & own_bits((int64_t)(w + j) * 32, k, world));
      }
  }
  if (t == 0) {
    int m = 0;
    for (int k = 0; k < world; ++k) m = sum[from][k][SPAN - 1] > m ? sum[from][k][SPAN - 1] : m;
    *most = m;
  }
}

// This rank's marked rows of its cache, in position order, into `out`. A block takes PACKED words of bits.
extern "C" __global__ void tf_glm_kvr_pack(const uint32_t* __restrict__ bits, const int* __restrict__ before,
                                           const uint64_t* __restrict__ cache, uint64_t* __restrict__ out, int n_words, int words,
                                           int rank, int world, int head) {
  glm_pdl::enter();
  for (int w = blockIdx.x * PACKED; w < (int)(blockIdx.x + 1) * PACKED && w < n_words; ++w) {
    uint32_t m = bits[w] & own_bits((int64_t)w * 32, rank, world);
    for (int64_t to = before[rank * n_words + w]; m; ++to, m &= m - 1) {
      const int64_t from = head + ((int64_t)w * 32 + __ffs(m) - 1) / world;
      for (int i = threadIdx.x; i < words; i += blockDim.x) out[to * words + i] = cache[from * words + i];
    }
  }
}

// Lists [rows][w] of positions as rows from the cache's first: the head's in place, the rest `shift` rows on, m a rank.
extern "C" __global__ void tf_glm_kvr_map(const int* __restrict__ tokens, const int* __restrict__ counts, int* __restrict__ out,
                                          int w, int p0, int m, int world, int head, int shift, const uint32_t* bits,
                                          const int* before, int n_words) {
  glm_pdl::enter();
  const int64_t row = (int64_t)blockIdx.x * w;
  const int n = counts[blockIdx.x] < w ? counts[blockIdx.x] : w;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const int t = tokens[row + i], q = t - head;
    int at = t;
    if (t >= p0) {
      at = shift + world * m + (t - p0);
    } else if (q >= 0) {
      const int k = q % world, word = q >> 5;
      at = shift + k * m +
           (bits ? before[k * n_words + word] + __popc(bits[word] & own_bits((int64_t)word * 32, k, world) & ((1u << (q & 31)) - 1u))
                 : q / world);
    }
    out[row + i] = at;
  }
}

// -inf over the keys a row does not see yet, some never written: a rank's score tiles count one more a row than row 0.
extern "C" __global__ void tf_glm_kvr_hide(float* scores, const int* pos, int r0, int64_t np, int rank, int world) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x, n = (int64_t)*pos + r0 + 1, counted = owned(n, rank, world) + r, end = counted < np ? counted : np;
  for (int64_t i = owned(n + r, rank, world) + threadIdx.x; i < end; i += blockDim.x) scores[r * np + i] = -INFINITY;
}

// A rank's picks [rows][K] among its own keys, ascending, as (position, score bits).
extern "C" __global__ void tf_glm_kvr_send(const float* __restrict__ scores, const int64_t* __restrict__ picks, int2* __restrict__ out,
                                           int64_t np, int K, int rank, int world) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x;
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    const int64_t at = picks[r * K + i];
    out[r * K + i] = make_int2((int)(at * world + rank), __float_as_int(scores[r * np + at]));
  }
}

// The ranks' picks [world][rows][K], each ascending, as one ascending list a row: scores, and `names`, their positions.
extern "C" __global__ void tf_glm_kvr_join(const int2* __restrict__ in, float* __restrict__ scores, int* __restrict__ names, int rows,
                                           int K, int world) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x / JOINED;
  for (int i = blockIdx.x % JOINED * blockDim.x + threadIdx.x; i < world * K; i += JOINED * blockDim.x) {
    const int k = i / K;
    const int2 x = in[((int64_t)k * rows + r) * K + i % K];
    int64_t at = r * world * K + i % K;
    for (int o = 0; o < world; ++o) {  // and the other ranks' before it: a position is one rank's
      const int2* row = in + ((int64_t)o * rows + r) * K;
      int lo = 0, hi = o == k ? 0 : K;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (row[mid].x < x.x) lo = mid + 1;
        else hi = mid;
      }
      at += lo;
    }
    scores[at] = __int_as_float(x.y);
    names[at] = x.x;
  }
}

// Picks [rows][K] of places in joined lists of n as the positions there.
extern "C" __global__ void tf_glm_kvr_name(int64_t* __restrict__ picks, const int* __restrict__ names, int K, int n) {
  glm_pdl::enter();
  const int64_t r = blockIdx.x;
  for (int i = threadIdx.x; i < K; i += blockDim.x) picks[r * K + i] = names[r * n + picks[r * K + i]];
}
