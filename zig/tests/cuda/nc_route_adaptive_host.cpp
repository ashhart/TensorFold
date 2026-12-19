// The production adaptive top-k fold under a scalar host ABI; the zig test drives the rules.
#define __device__
#define __forceinline__ inline
#include "nemochonk/nc_route_adaptive.cuh"

extern "C" unsigned tf_nc_route_adaptive_host(unsigned* ids, float* w, unsigned topk,
                                              unsigned min_keep, float cover) {
    nc_adaptive::Args a{topk, min_keep, cover};
    return nc_adaptive::fold(ids, w, a);
}
