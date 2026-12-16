// AOT translation unit instantiating Nemotron routed expert_up and expert_down kernels.
#include "rowdot.h"
#include "expert_rows.metal"

template [[host_name("custom_kernel_nemotron_rows_expert_up_3c904b6b27dccc2b__2688_1856_64_4_2_6_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t")]] [[kernel]] decltype(nemotron_rows_expert<2688, 1856, 64, 4, 2, 6>) nemotron_rows_expert<2688, 1856, 64, 4, 2, 6>;
template [[host_name("custom_kernel_nemotron_rows_expert_down_7cd919f2cf068abd__1856_2688_64_4_2_bfloat16_t_uint32_t_int32_t_int32_t_int32_t_int32_tc_uint32_t_bfloat16_t_bfloat16_t_bfloat16_t")]] [[kernel]] decltype(nemotron_rows_expert<1856, 2688, 64, 4, 2>) nemotron_rows_expert<1856, 2688, 64, 4, 2>;
