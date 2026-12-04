#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define TF_INK2_STAGE_INLINE __host__ __device__ __forceinline__
#else
#define TF_INK2_STAGE_INLINE inline
#endif

namespace ink2_stage {

constexpr int pieces = 3;

struct Piece { int row, column; };

TF_INK2_STAGE_INLINE Piece piece(int thread, int slot) {
    const int e = thread + slot * 256;
    return {e / 16, (e % 16) * 8};
}

// The same three uint4 pieces each thread loaded in place; invalid rows and the absent next tile read nothing.
template <typename Word>
TF_INK2_STAGE_INLINE Word load(const uint16_t* x, const uint16_t* w, int rows, int outs, int cols,
                              int r0, int j0, int c0, int thread, int slot) {
    const Piece p = piece(thread, slot);
    const bool weight = p.row >= 32;
    const int row = weight ? j0 + p.row - 32 : r0 + p.row;
    if (c0 >= cols || row >= (weight ? outs : rows)) return Word{};
    return *reinterpret_cast<const Word*>((weight ? w : x) + static_cast<size_t>(row) * cols + c0 + p.column);
}

}  // namespace ink2_stage

#undef TF_INK2_STAGE_INLINE
