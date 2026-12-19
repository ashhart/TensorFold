// Keep the gfx1151 row pairs in their own image: even appending them to dot2_tiles moves its text in the ELF.

#include "quant/act.hpp"
#include "quant/mlx_decoder.hpp"
#include "tiles/matrix_gemm.hpp"

namespace tf {
namespace rocm {

template <int BITS>
__global__ void __launch_bounds__(256) affine_wmma_pair(Affine a) {
    static_assert(BITS == 4 || BITS == 8);
#if defined(__gfx1151__)
    wmma_gemm_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>, true, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
template __global__ void affine_wmma_pair<4>(Affine);
template __global__ void affine_wmma_pair<8>(Affine);

}  // namespace rocm
}  // namespace tf
