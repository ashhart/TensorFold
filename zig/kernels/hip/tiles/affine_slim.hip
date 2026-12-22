// Keep the gfx1151 narrow 8-bit tile in its own image: even appending it to dot2_tiles moves its text in the ELF.

#include "quant/act.hpp"
#include "quant/mlx_decoder.hpp"
#include "tiles/matrix_gemm.hpp"

namespace tf {
namespace rocm {

// For skinny 8-bit group-64 projections, hold two 16-column fragments per wave to fit eight waves per SIMD.
template <int BITS>
__global__ void __launch_bounds__(512) __attribute__((amdgpu_waves_per_eu(8)))
affine_wmma_slim(Affine a) {
    static_assert(BITS == 8);
#if defined(__gfx1151__)
    wmma_gemm_tile<MlxDecoder<BITS>, BF16Act, WmmaBF16, GemmOut<WmmaBF16>, true, false, true>(a);
#else
    (void)a;
    __builtin_trap();
#endif
}
template __global__ void affine_wmma_slim<8>(Affine);

}  // namespace rocm
}  // namespace tf
