// The DFlash2 drafter's kernels (cuda_draft*.zig's design): tap gathers, key ring, dynamic conv, block attention.

#include "common/arch.hpp"
#include "ops/common.hpp"

// Rows of a window to gather, by value (a tree's kept path); n 0: rows 0, 1, 2, ... in order.
struct DraftRows {
    int n;
    int rows[64];
};

// A stream's slice of a frame: its drafter ring, and the context's first and next positions.
struct DraftSegment {
    unsigned long long ring;
    long long begin, position;
};

constexpr int kDraftBatchMax = 16;

// One contiguous stream slice in a batched tap gather.
struct DraftGatherItem {
    unsigned long long ring;
    long long start;
    int R;
    int out_row;
    int n;
    int pad;
};

struct DraftGatherBatch {
    int count;
    int pad;
    DraftGatherItem items[kDraftBatchMax];
};

// One stream slice in a batched layer ring put.
struct DraftRingPutItem {
    unsigned long long rk;
    unsigned long long rv;
    long long pos0;
    int in_row;
    int n;
};

struct DraftRingPutBatch {
    int count;
    int pad;
    DraftRingPutItem items[kDraftBatchMax];
};

namespace {

constexpr int kHead = 128;   // the drafter's head width (q, k, v)
constexpr int kChunk = 256;  // keys a partial block scores
constexpr int kChunks = 9;   // partials a row: a 2048-row window and a block of up to 256 rows
constexpr int kWaves = 4;    // waves a partial block, each owns kQPerWave queries
constexpr int kQPerWave = 4;
constexpr int kQTile = kWaves * kQPerWave;  // 16 (row, head) queries sharing one KV head per block
constexpr int kKTile = 32;                  // 32 keys staged per step (1 lane per key, zero dot shuffles)
constexpr int kStride16 = kHead + 8;        // 136 uint16 (16-byte aligned; 4-way spread on uint4 LDS reads)
constexpr int kDpl = kHead / 32;            // head dims a lane accumulates (4)

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x += __shfl_xor(x, mask, 32);
    return x;
}

__device__ __forceinline__ float wave_max(float x) {
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) x = fmaxf(x, __shfl_xor(x, mask, 32));
    return x;
}

template <int kKind>
__device__ __forceinline__ float load_k(uint16_t bits) {
    if constexpr (kKind == 2) return __uint_as_float(static_cast<uint32_t>(bits) << 16);
    return __half2float(__ushort_as_half(bits));
}

template <int kKind>
__device__ __forceinline__ void draft_attn_partial_impl(
    const float* __restrict__ Q, const float* __restrict__ KB, const uint16_t* __restrict__ VB,
    const unsigned* __restrict__ mask, const DraftSegment* __restrict__ segments, int block_rows, int heads,
    int kv_heads, int W, int window, int layer, float* __restrict__ PM, float* __restrict__ PL, float* __restrict__ PO,
    uint16_t (&skv)[kKTile][kStride16]) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int gqa = heads / kv_heads;
    const int total_q = block_rows * gqa;
    const int q_tiles = (total_q + kQTile - 1) / kQTile;
    const int stream = blockIdx.x / q_tiles;
    const int q_tile = blockIdx.x % q_tiles;
    const int kvh = blockIdx.y, chunk = blockIdx.z;
    const DraftSegment sg = segments[stream];
    const int width = kv_heads * kHead;
    const uint16_t* __restrict__ RK =
        reinterpret_cast<const uint16_t*>(sg.ring) + static_cast<long long>(layer) * 2 * W * width;
    const uint16_t* __restrict__ RV = RK + static_cast<long long>(W) * width;

    long long first_min = max(sg.begin, sg.position - window + 1);
    if (first_min > sg.position) first_min = sg.position;
    const int ring_total = static_cast<int>(sg.position - first_min);
    const int total_keys = ring_total + block_rows;
    const int chunk_start = chunk * kChunk;
    const int chunk_n = max(min(total_keys - chunk_start, kChunk), 0);

    int q_m[kQPerWave], q_h[kQPerWave], q_skip[kQPerWave];
    unsigned q_seen[kQPerWave];
    bool q_valid[kQPerWave];
    const float* q_ptr[kQPerWave];
    float o[kQPerWave][kDpl];
    float mx[kQPerWave], sum[kQPerWave];

    const int q_base = q_tile * kQTile + wave * kQPerWave;
#pragma unroll
    for (int qi = 0; qi < kQPerWave; ++qi) {
        const int qid = q_base + qi;
        q_valid[qi] = qid < total_q;
        mx[qi] = -INFINITY;
        sum[qi] = 0.0f;
#pragma unroll
        for (int i = 0; i < kDpl; ++i) o[qi][i] = 0.0f;
        if (q_valid[qi]) {
            const int local = qid / gqa;
            const int h = kvh * gqa + (qid % gqa);
            const int m = stream * block_rows + local;
            q_m[qi] = m;
            q_h[qi] = h;
            q_ptr[qi] = Q + (static_cast<long long>(m) * heads + h) * kHead;
            long long fl = max(sg.begin, sg.position + local - window + 1);
            if (fl > sg.position) fl = sg.position;
            q_skip[qi] = static_cast<int>(fl - first_min);
            q_seen[qi] = mask != nullptr ? mask[m] : 0u;
        } else {
            q_ptr[qi] = Q;
        }
    }

    if (chunk_n == 0) {
        if (lane == 0) {
#pragma unroll
            for (int qi = 0; qi < kQPerWave; ++qi) {
                if (!q_valid[qi]) continue;
                const long long slot = (static_cast<long long>(q_m[qi]) * heads + q_h[qi]) * kChunks + chunk;
                PM[slot] = -INFINITY;
                PL[slot] = 0.0f;
            }
        }
        return;
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(kHead));
    const int st_k = tid >> 4;
    const int st_c16 = (tid & 15) * 8;

    for (int t0 = 0; t0 < chunk_n; t0 += kKTile) {
        const int tn = min(kKTile, chunk_n - t0);
        const int t_base = chunk_start + t0;

        // 1. Stage 16-bit ring keys coalesced into skv[k][0..127] (block keys read directly from fp32 KB).
#pragma unroll
        for (int kk = 0; kk < kKTile; kk += 8) {
            const int k = kk + st_k;
            if (k < tn && (t_base + k) < ring_total) {
                const long long row =
                    static_cast<long long>((first_min + t_base + k) % W) * width + kvh * kHead + st_c16;
                *reinterpret_cast<uint4*>(&skv[k][st_c16]) = *reinterpret_cast<const uint4*>(RK + row);
            }
        }
        __syncthreads();

        // 2. Lane k scores key k against all 4 wave-uniform queries from L1/scalar cache with zero shuffles.
        float sc[kQPerWave];
#pragma unroll
        for (int qi = 0; qi < kQPerWave; ++qi) sc[qi] = 0.0f;
        const bool lane_in = lane < tn;
        const int lane_idx = t_base + lane;
        if (lane_in) {
            if (lane_idx < ring_total) {
                const uint4* kp = reinterpret_cast<const uint4*>(skv[lane]);
#pragma unroll 1
                for (int c = 0; c < kHead / 8; ++c) {
                    const uint4 kv = kp[c];
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(&kv);
                    const float k0 = load_k<kKind>(h[0]), k1 = load_k<kKind>(h[1]);
                    const float k2 = load_k<kKind>(h[2]), k3 = load_k<kKind>(h[3]);
                    const float k4 = load_k<kKind>(h[4]), k5 = load_k<kKind>(h[5]);
                    const float k6 = load_k<kKind>(h[6]), k7 = load_k<kKind>(h[7]);
#pragma unroll
                    for (int qi = 0; qi < kQPerWave; ++qi) {
                        const float4 qa = *reinterpret_cast<const float4*>(q_ptr[qi] + c * 8 + 0);
                        const float4 qb = *reinterpret_cast<const float4*>(q_ptr[qi] + c * 8 + 4);
                        float d = sc[qi];
                        d = fmaf(qa.x, k0, d); d = fmaf(qa.y, k1, d);
                        d = fmaf(qa.z, k2, d); d = fmaf(qa.w, k3, d);
                        d = fmaf(qb.x, k4, d); d = fmaf(qb.y, k5, d);
                        d = fmaf(qb.z, k6, d); d = fmaf(qb.w, k7, d);
                        sc[qi] = d;
                    }
                }
            } else {
                const float4* kp = reinterpret_cast<const float4*>(
                    KB + (static_cast<long long>(stream * block_rows + lane_idx - ring_total) * kv_heads + kvh) * kHead);
                for (int c = 0; c < kHead / 4; ++c) {
                    const float4 kv = kp[c];
#pragma unroll
                    for (int qi = 0; qi < kQPerWave; ++qi) {
                        const float4 q4 = *reinterpret_cast<const float4*>(q_ptr[qi] + c * 4);
                        float d = sc[qi];
                        d = fmaf(q4.x, kv.x, d); d = fmaf(q4.y, kv.y, d);
                        d = fmaf(q4.z, kv.z, d); d = fmaf(q4.w, kv.w, d);
                        sc[qi] = d;
                    }
                }
            }
        }

        // 3. Wave-wide tile softmax update for each of the 4 queries, keeping exp probs in registers.
        bool tile_has[kQPerWave];
        float p_reg[kQPerWave];
#pragma unroll
        for (int qi = 0; qi < kQPerWave; ++qi) {
            const bool vis = lane_in && q_valid[qi] &&
                             (lane_idx < ring_total ? (lane_idx >= q_skip[qi])
                                                    : (mask == nullptr || ((q_seen[qi] >> (lane_idx - ring_total)) & 1u) != 0));
            const float s = vis ? (sc[qi] * inv_sqrt_d) : -INFINITY;
            const float tmx = wave_max(s);
            tile_has[qi] = q_valid[qi] && (tmx > -INFINITY);
            if (!tile_has[qi]) {
                p_reg[qi] = 0.0f;
                continue;
            }
            const float new_mx = fmaxf(mx[qi], tmx);
            const float p = vis ? expf(s - new_mx) : 0.0f;
            p_reg[qi] = p;
            const float tsum = wave_sum(p);
            const float alpha = mx[qi] > -INFINITY ? expf(mx[qi] - new_mx) : 0.0f;
            sum[qi] = fmaf(sum[qi], alpha, tsum);
#pragma unroll
            for (int i = 0; i < kDpl; ++i) o[qi][i] *= alpha;
            mx[qi] = new_mx;
        }
        __syncthreads();

        // 4. Stage tn 16-bit values coalesced into skv[0..tn-1][0..127].
#pragma unroll
        for (int kk = 0; kk < kKTile; kk += 8) {
            const int k = kk + st_k;
            if (k < tn) {
                const int idx = t_base + k;
                const uint16_t* vsrc =
                    idx < ring_total
                        ? (RV + static_cast<long long>((first_min + idx) % W) * width + kvh * kHead + st_c16)
                        : (VB +
                           (static_cast<long long>(stream * block_rows + idx - ring_total) * kv_heads + kvh) * kHead +
                           st_c16);
                *reinterpret_cast<uint4*>(&skv[k][st_c16]) = *reinterpret_cast<const uint4*>(vsrc);
            }
        }
        __syncthreads();

        // 5. Accumulate weighted values for all 4 queries via v_readlane_b32 (__shfl).
        for (int kk = 0; kk < tn; ++kk) {
            const uint2 v2 = *reinterpret_cast<const uint2*>(skv[kk] + lane * kDpl);
            const uint16_t* vh = reinterpret_cast<const uint16_t*>(&v2);
            const float v0 = load_k<kKind>(vh[0]), v1 = load_k<kKind>(vh[1]);
            const float v2f = load_k<kKind>(vh[2]), v3 = load_k<kKind>(vh[3]);
#pragma unroll
            for (int qi = 0; qi < kQPerWave; ++qi) {
                if (!tile_has[qi]) continue;
                const float p = __shfl(p_reg[qi], kk, 32);
                if (p == 0.0f) continue;
                o[qi][0] = fmaf(p, v0, o[qi][0]);
                o[qi][1] = fmaf(p, v1, o[qi][1]);
                o[qi][2] = fmaf(p, v2f, o[qi][2]);
                o[qi][3] = fmaf(p, v3, o[qi][3]);
            }
        }
        if (t0 + kKTile < chunk_n) __syncthreads();
    }

#pragma unroll
    for (int qi = 0; qi < kQPerWave; ++qi) {
        if (!q_valid[qi]) continue;
        const long long slot = (static_cast<long long>(q_m[qi]) * heads + q_h[qi]) * kChunks + chunk;
        if (lane == 0) {
            PM[slot] = sum[qi] > 0.0f ? mx[qi] : -INFINITY;
            PL[slot] = sum[qi];
        }
#pragma unroll
        for (int i = 0; i < kDpl; ++i) PO[slot * kHead + lane * kDpl + i] = o[qi][i];
    }
}

}  // namespace

extern "C" {

// Tap ring rows start + i (start + rows.rows[i]) of R rows, `words` 32-bit words each, into OUT rows 0..n. Grid (n).
__global__ void __launch_bounds__(256)
tf_draft_gather(const unsigned* ring, int R, long long start, DraftRows rows, int words, unsigned* out) {
    const long long row = start + (rows.n > 0 ? rows.rows[blockIdx.x] : static_cast<int>(blockIdx.x));
    const unsigned* src = ring + (row % R) * words;
    unsigned* dst = out + static_cast<long long>(blockIdx.x) * words;
    for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
}

// Batched contiguous tap gather across up to 16 stream slices in one launch. Grid (total_rows).
__global__ void __launch_bounds__(256)
tf_draft_gather_batch(DraftGatherBatch batch, int words, unsigned* out) {
#if defined(__gfx942__)
    (void)batch; (void)words; (void)out;
    __builtin_trap();
    return;
#endif
    const int r = static_cast<int>(blockIdx.x);
    int idx = -1;
    for (int i = 0; i < batch.count; ++i) {
        if (r >= batch.items[i].out_row && r < batch.items[i].out_row + batch.items[i].n) {
            idx = i;
            break;
        }
    }
    if (idx < 0) return;
    const DraftGatherItem it = batch.items[idx];
    const long long row = it.start + (r - it.out_row);
    const unsigned* src = reinterpret_cast<const unsigned*>(it.ring) + (row % it.R) * words;
    unsigned* dst = out + static_cast<long long>(r) * words;
    if ((words & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 15) == 0 && (reinterpret_cast<uintptr_t>(dst) & 15) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const int n4 = words >> 2;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) d4[i] = s4[i];
    } else {
        for (int i = threadIdx.x; i < words; i += blockDim.x) dst[i] = src[i];
    }
}

// Batched ring put across up to 16 stream slices for one layer in one launch. Grid (total_rows).
__global__ void __launch_bounds__(256)
tf_draft_ring_put_batch(const float* K, const uint16_t* V, int kind, DraftRingPutBatch batch, int width, int W) {
#if defined(__gfx942__)
    (void)K; (void)V; (void)kind; (void)batch; (void)width; (void)W;
    __builtin_trap();
    return;
#endif
    const int r = static_cast<int>(blockIdx.x);
    int idx = -1;
    for (int i = 0; i < batch.count; ++i) {
        if (r >= batch.items[i].in_row && r < batch.items[i].in_row + batch.items[i].n) {
            idx = i;
            break;
        }
    }
    if (idx < 0) return;
    const DraftRingPutItem it = batch.items[idx];
    const long long slot = (it.pos0 + (r - it.in_row)) % W;
    void* RK = reinterpret_cast<void*>(it.rk);
    uint16_t* RV = reinterpret_cast<uint16_t*>(it.rv);
    const long long src_off = static_cast<long long>(r) * width;
    const long long dst_off = slot * width;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        store(RK, kind, dst_off + c, K[src_off + c]);
        RV[dst_off + c] = V[src_off + c];
    }
}

// fp32 keys (stored as `kind`) and values of positions pos0 + i into a layer's rings at pos % W. Grid (rows).
__global__ void __launch_bounds__(256)
tf_draft_ring_put(const float* K, const uint16_t* V, int kind, void* RK, uint16_t* RV, int width, long long pos0, int W) {
    const long long i = blockIdx.x;
    const long long slot = (pos0 + i) % W;
    for (int c = threadIdx.x; c < width; c += blockDim.x) {
        store(RK, kind, slot * width + c, K[i * width + c]);
        RV[slot * width + c] = V[i * width + c];
    }
}

// y[t, c] = sum of (BASE[b, l, c] + DYN[t, b, l, c / group]) * x[t - l, c] over its block's lags, + RES, CUDA's steps.
__global__ void __launch_bounds__(256)
tf_draft_dyn_conv(const void* X, const void* DYN, const float* BASE, const void* RES, void* OUT, int kind, int D,
                  int group, int branch, int block_rows) {
    const int t = blockIdx.x;
    const int groups = D / group;
    for (int c = blockIdx.y * blockDim.x + threadIdx.x; c < D; c += gridDim.y * blockDim.x) {
        const int g = c / group;
        float total = 0.0f;
#pragma unroll
        for (int l = 0; l < 2; l++) {
            if (t % block_rows - l < 0) continue;
            const float x = load(X, kind, static_cast<long long>(t - l) * D + c);
            const float base = BASE[(branch * 2 + l) * D + c];
            const float dyn = load(DYN, kind, static_cast<long long>(t) * (4 * groups) + (branch * 2 + l) * groups + g);
            total = rounded(total + rounded(base * x, kind), kind);
            total = rounded(total + rounded(dyn * x, kind), kind);
        }
        if (RES != nullptr) total = rounded(total + load(RES, kind, static_cast<long long>(t) * D + c), kind);
        store(OUT, kind, static_cast<long long>(t) * D + c, total);
    }
}

// Each stream's block rows but its first (the pending token), packed in stream order. Grid (rows out).
__global__ void __launch_bounds__(256) tf_draft_mask_rows(const uint16_t* X, uint16_t* OUT, int D, int block_rows) {
    const long long row = blockIdx.x;
    const long long source = row / (block_rows - 1) * block_rows + 1 + row % (block_rows - 1);
    for (int c = threadIdx.x; c < D; c += blockDim.x) OUT[row * D + c] = X[source * D + c];
}

// 256 shared keys for up to 16 (row, head) queries of one (stream, kv_head); grid (streams * q_tiles, kv_heads, 9).
__global__ void __launch_bounds__(128)
tf_draft_attn_partial(const float* Q, const float* KB, const uint16_t* VB, const unsigned* mask,
                      const DraftSegment* segments, int kind, int block_rows, int heads, int kv_heads, int W, int window,
                      int layer, float* PM, float* PL, float* PO) {
    alignas(16) __shared__ uint16_t skv[kKTile][kStride16];
    if (kind == 2) {
        draft_attn_partial_impl<2>(Q, KB, VB, mask, segments, block_rows, heads, kv_heads, W, window, layer, PM, PL, PO,
                                   skv);
    } else {
        draft_attn_partial_impl<1>(Q, KB, VB, mask, segments, block_rows, heads, kv_heads, W, window, layer, PM, PL, PO,
                                   skv);
    }
}

// Row m's nine partials for head h merged and normalized into OUT (rows, heads, 128) of `kind`. Grid (rows, heads).
__global__ void __launch_bounds__(32)
tf_draft_attn_merge(const float* PM, const float* PL, const float* PO, int heads, int kind, void* OUT) {
    const int lane = threadIdx.x, m = blockIdx.x, h = blockIdx.y;
    const long long base = (static_cast<long long>(m) * heads + h) * kChunks;
    float mx = -INFINITY, sum = 0.0f, out[kDpl];
#pragma unroll
    for (int i = 0; i < kDpl; ++i) out[i] = 0.0f;
    for (int chunk = 0; chunk < kChunks; ++chunk) {
        const long long slot = base + chunk;
        if (PL[slot] == 0.0f) continue;
        const float next = fmaxf(mx, PM[slot]), a = expf(mx - next), b = expf(PM[slot] - next);
        sum = sum * a + PL[slot] * b;
#pragma unroll
        for (int i = 0; i < kDpl; ++i) out[i] = fmaf(b, PO[slot * kHead + lane * kDpl + i], out[i] * a);
        mx = next;
    }
    const long long at = (static_cast<long long>(m) * heads + h) * kHead + lane * kDpl;
#pragma unroll
    for (int i = 0; i < kDpl; ++i) store(OUT, kind, at + i, out[i] / sum);
}

}  // extern "C"

#include "draft/fused.hpp"
#include "draft/chain.hpp"
