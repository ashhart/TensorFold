#pragma once

// POD argument structs for EXL3-INT8 (mul24 0x00DCD12D) dense, MoE, and prepack HIP kernels.

#include "exl3/exl3_m24_common.hpp"

namespace tf {
namespace exl3 {

struct Exl3W4A8DenseMat {
    const int8_t* xq;
    const float* x_scale;
    const float* x_sum;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* y;
    int y_kind;
    int N;
};

struct Exl3W4A8DenseArgs {
    Exl3W4A8DenseMat mat;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3W4A8DenseGroupArgs {
    Exl3W4A8DenseMat mats[kW8MaxGroup];
    int count;
    int M;
    int K;
    int m0;
    int m_count;
    int nb0;
};

struct Exl3W4A8DenseHcArgs {
    const int8_t* xq;
    const float* x_scale;
    const float* x_sum;
    const uint32_t* T;
    long long stride_k;
    long long stride_nb;
    const __half* svh;
    void* h;
    const void* inject;
    float* part_sq;
    int kind;
    int streams;
    int M;
    int K;
    int N;
    int m0;
    int m_count;
    int nb0;
    int h_row_stride;
    int h_stream_stride;
};

struct Exl3W4A8PrepackGroupArgs {
    const uint32_t* t[kW8MaxGroup];
    uint32_t* q[kW8MaxGroup];
    long long stride_k[kW8MaxGroup];
    int n_nb[kW8MaxGroup];
    int n_k32;
    int count;
};

struct Exl3F16PrepackGroupArgs {
    const uint32_t* t[kW8MaxGroup];
    uint32_t* b[kW8MaxGroup];
    long long stride_k[kW8MaxGroup];
    int n_nb[kW8MaxGroup];
    int n_k16;
    int count;
};

struct Exl3W4A8MoeGateUpArgs {
    const int8_t* xg_q;
    const float* xg_scale;
    const float* xg_sum;
    const int8_t* xu_q;
    const float* xu_scale;
    const float* xu_sum;
    const uint32_t* tg_base;
    const uint32_t* tu_base;
    const uint64_t* tg_ptrs;
    const uint64_t* tu_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const __half* svh_g;
    const __half* svh_u;
    const __half* suh_d;
    void* xd;
    int K;
    int N;
    float limit;
    int act_mode;
    int item_start;
};

struct Exl3W4A8MoeDownArgs {
    const int8_t* xd_q;
    const float* xd_scale;
    const float* xd_sum;
    const uint32_t* td_base;
    const uint64_t* td_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const int* members;
    const __half* svh_d;
    void* y;
    int y_kind;
    int K;
    int D;
    int item_start;
};

struct Exl3W4A8MoeGateUpSplitArgs {
    const int8_t* xg_q;
    const float* xg_scale;
    const float* xg_sum;
    const int8_t* xu_q;
    const float* xu_scale;
    const float* xu_sum;
    const uint32_t* tg_base;
    const uint32_t* tu_base;
    const uint64_t* tg_ptrs;
    const uint64_t* tu_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const __half* svh_g;
    const __half* svh_u;
    void* g_out;
    void* u_out;
    int K;
    int N;
    int item_start;
};

struct Exl3W4A8MoeSiluRotArgs {
    const void* g_in;
    const void* u_in;
    const int* items;
    const int* item_count;
    const __half* suh_d;
    int8_t* dst_q;
    float* dst_scale;
    float* dst_sum;
    int N;
    float limit;
    int act_mode;
    int item_start;
};

struct Exl3W4A8MoeRotInTokArgs {
    const void* x;
    const int* pick;
    const int* inv_pos;
    const __half* suh_g;
    const __half* suh_u;
    int8_t* xg_q;
    float* xg_scale;
    float* xg_sum;
    int8_t* xu_q;
    float* xu_scale;
    float* xu_sum;
    int M;
    int K;
    int experts;
    int pick_stride;
    int top_k;
    int m0;
};

struct alignas(16) W8OvfEntry {
    long long val;
    uint32_t off;
    uint32_t pad;
};

struct Exl3W4A8MoeDownAccArgs {
    const int8_t* xd_q;
    const float* xd_scale;
    const float* xd_sum;
    const uint32_t* td_base;
    const uint64_t* td_ptrs;
    long long stride_e;
    long long stride_k;
    long long stride_nb;
    const int* items;
    const int* item_count;
    const int* members;
    const float* wts;
    const __half* svh_d;
    int* acc;
    W8OvfEntry* ovf_log;
    uint8_t* ovf_row;
    unsigned int* ovf_count;
    int K;
    int D;
    int M;
    int top_k;
    int wts_stride;
    int nb0;
    int nb_slice;
    int item_start;
    int slice_idx;
};

}  // namespace exl3
}  // namespace tf
