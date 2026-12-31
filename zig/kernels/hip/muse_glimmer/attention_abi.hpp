// Muse Glimmer BF16 attention launch arguments, page geometry and chunk split, shared by kernels and host launches.
#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "common/arch.hpp"

namespace mg_attn {

constexpr int kD = 128, kG = 16, kPage = 64, kHeads = 32;
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

// The served arithmetic; the contract's controls each break one piece.
struct Exact {
    static constexpr bool keep_masked_v = false;  // a masked key's V reaches the product (0 x NaN leaks)
    static constexpr bool drop_last_tile = false;  // a row skips its last visible tile
    static constexpr bool merge_drop_last = false; // the merge skips a row's last chunk
    static constexpr bool kv_plain_v = false;      // kv_write stores V in K's order
};

struct PrefillArgs {
    const __bf16* q;  // [rows][q_ld], head h at h * 128
    const __bf16* kpool;
    const __bf16* vpool;
    const unsigned* table;  // the sequence's pages, one a 64 positions
    const __bf16* gate;     // optional [rows][g_ld]: out = attention * sigmoid(gate)
    __bf16* out;            // [rows][o_ld]
    int q_ld, g_ld, o_ld;
    int wrap;        // ring: position p's page is table[(p / 64) % wrap]; 0: table[p / 64]
    unsigned count;  // pages a KV head in the pool
    int rows, p0, window;  // rows at positions p0 .. p0 + rows - 1; window 0 (full) or keys > pos - window
    float sm_scale;        // softmax scale 1 / sqrt(d)
    int pad;
    const int* p0_dev;  // optional device pointer holding p0 (for hipGraph capture); null: use p0
};

struct RowMeta {
    int pos;
    int seq;
};

struct DecodeArgs {
    const __bf16* q;  // [rows][q_ld]
    const __bf16* kpool;
    const __bf16* vpool;
    const unsigned* tables;  // [seqs][table_ld]
    const RowMeta* meta;     // [rows]
    const int2* groups;      // verify: (first row, rows) of consecutive rows of one sequence, at most 16
    float* part_o;           // [rows][32][max_chunks][128]
    float* part_ml;          // [rows][32][max_chunks][2]
    int q_ld, table_ld, wrap;
    unsigned count;
    int window, max_chunks;
    float sm_scale;
    int pad;
};

struct MergeArgs {
    const float* part_o;
    const float* part_ml;
    const RowMeta* meta;
    const __bf16* gate;  // optional [rows][g_ld]
    __bf16* out;         // [rows][o_ld]
    int g_ld, o_ld, window, max_chunks;
};

struct KvWriteArgs {
    const __bf16* k;  // [rows][ld], KV head h at h * 128
    const __bf16* v;
    const RowMeta* meta;
    const unsigned* tables;
    __bf16* kpool;
    __bf16* vpool;
    int ld, table_ld, wrap;
    unsigned count;
    int rows, pad;
};

struct QkParams {
    const __bf16* k;   // [rows][256], KV head h at h * 128
    const __bf16* v;   // [rows][256], KV head h at h * 128
    const float* inv;  // RoPE inv_freq [64] (sliding layers) or nullptr (global NoPE)
    float qk_scale;
    float eps;
};

constexpr int kVerifyWaves = 16;  // rows a verify group at most

// A row's split: chunks of chunk_keys keys at absolute positions (1024 on full layers from 64K, else 256).
constexpr int kLongPos = 65536;
__host__ __device__ __forceinline__ int chunk_keys(int pos, int window) { return window == 0 && pos >= kLongPos ? 1024 : 256; }
// Keys a verify block covers: matches chunk_keys of the group's last row (1024 on full layers from 64K, else 256).
__host__ __device__ __forceinline__ int super_keys_for(int window, int plast) { return window == 0 && plast >= kLongPos ? 1024 : 256; }
__host__ __device__ __forceinline__ int super_keys(int window) { return window == 0 ? 1024 : 256; }
__host__ __device__ __forceinline__ int row_lo(int pos, int window) {
    return window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
}
__host__ __device__ __forceinline__ int row_chunks(int pos, int window) {
    const int c = chunk_keys(pos, window);
    return pos / c - row_lo(pos, window) / c + 1;
}

}  // namespace mg_attn
