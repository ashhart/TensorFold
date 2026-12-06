#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define TF_INK2_STAGE_INLINE __host__ __device__ __forceinline__
#else
#define TF_INK2_STAGE_INLINE inline
#endif

namespace ink2_stage {

// A K128 tile of 32 input and 16 weight rows: 384 pieces of 8 columns c and their partners c + 32, two a thread.
constexpr int pieces = 2, live = 48 * 8;

struct Piece { int row, column; };

// Piece e: row e / 8, columns 64 * pair + 8 * (e % 4) on, pair = e / 4 % 2; pieces past `live` stay empty (row 48+).
TF_INK2_STAGE_INLINE Piece piece(int thread, int slot) {
    const int e = thread + slot * 256;
    return {e / 8, 64 * ((e / 4) % 2) + 8 * (e % 4)};
}

// The 8 columns at piece.column + 32 * half; empty pieces, invalid rows and the absent next tile read nothing.
template <typename Word>
TF_INK2_STAGE_INLINE Word load(const uint16_t* x, const uint16_t* w, int rows, int outs, int cols,
                              int r0, int j0, int c0, int thread, int slot, int half) {
    const Piece p = piece(thread, slot);
    const bool weight = p.row >= 32;
    const int row = weight ? j0 + p.row - 32 : r0 + p.row;
    if (p.row >= 48 || c0 >= cols || row >= (weight ? outs : rows)) return Word{};
    const uint16_t* src = (weight ? w : x) + static_cast<size_t>(row) * cols + c0 + p.column + 32 * half;
    return *reinterpret_cast<const Word*>(src);
}

}  // namespace ink2_stage

#undef TF_INK2_STAGE_INLINE
