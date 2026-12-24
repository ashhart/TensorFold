#pragma once

// POD argument structs for exact-activation FP16 EXL3 mul24 prepack HIP kernels.

#include "exl3/exl3_m24_common.hpp"

namespace tf {
namespace exl3 {

struct Exl3F16PrepackGroupArgs {
    const uint32_t* t[kW8MaxGroup];
    uint32_t* b[kW8MaxGroup];
    long long stride_k[kW8MaxGroup];
    int n_nb[kW8MaxGroup];
    int n_k16;
    int count;
};

}  // namespace exl3
}  // namespace tf
