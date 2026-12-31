// TF_GLM_KV_RANKS: latent rows p >= head on rank (p - head) % world, and the rows a window's lists name.
#include <stdint.h>
#include "glm_pdl.cuh"

namespace {

constexpr int RANKS = 4;       // the most ranks a call serves
constexpr int SPAN = 512;      // tf_glm_kvr_count's threads
constexpr int PACKED = 16;     // words of bits a block of tf_glm_kvr_pack takes

// The bits of a word whose first is position `first` (from the head) that are rank k's.
__device__ __forceinline__ uint32_t own_bits(int64_t first, int k, int world) {
  uint32_t m = 0;
  for (int b = (int)((k - first % world + world) % world); b < 32; b += world) m |= 1u << b;
  return m;
}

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
