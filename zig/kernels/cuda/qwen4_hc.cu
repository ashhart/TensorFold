// Shared hyper-connection activation only; the original Flash Next image remains unchanged.
#include "common/glue_math.cuh"
#include "qwen4_moe_route.cuh"
#include "qwen4_exlr8.cuh"
#include <cuda_fp16.h>
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
#include "qwen4_hc_act.cuh"

// Warps reduce independent 64-element groups; lane zero adds them in stock order before BF16 activation.
template<int CONTROL>
__device__ __forceinline__ void qwen4_hcn_downact_run(
    const unsigned short* x, const unsigned char* weights, const unsigned char* scales,
    const unsigned char* biases, unsigned short* low, int mlx8) {
    const int row = blockIdx.y, col = blockIdx.x, lane = threadIdx.x & 31;
    __shared__ float groups[128];
    const TfWeightOnly p{1, 256, 8192, mlx8 ? 2 : 0, 64, 0, 0, 0, 1.0f};
    // Exactly 128 complete groups of 64. Each lane accumulates its two elements in the scalar projection's order.
    const unsigned short* wr = mlx8 || (reinterpret_cast<TF_INDEX>(weights) & 1u) ? nullptr :
        reinterpret_cast<const unsigned short*>(weights) + col * 8192;
    const unsigned short* xr = x + row * 8192;
    for (int group = threadIdx.x >> 5; group < 128; group += 8) {
        const int k = group * 64 + lane;
        const float a = wr ? tf_wo_bf(wr[k]) : tf_wo_weight(weights, scales, biases, p, col, k);
        const float b = wr ? tf_wo_bf(wr[k + 32]) : tf_wo_weight(weights, scales, biases, p, col, k + 32);
        float part = __fmaf_rn(tf_wo_bf(xr[k]), a, 0.0f);
        part = __fmaf_rn(tf_wo_bf(xr[k + 32]), b, part);
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, offset));
        if (!lane) groups[group] = CONTROL ? tf_wo_bf(tf_wo_round(part)) : part;
    }
    __syncthreads();
    if (!threadIdx.x) {
        float total = 0.0f;
        for (int group = 0; group < 128; ++group) total = __fadd_rn(total, groups[group]);
        low[row * 256 + col] = tf_hc_activation(tf_wo_round(total), 4, 0);
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_downact_k256(
    const unsigned short* x, const unsigned char* weights, const unsigned char* scales,
    const unsigned char* biases, unsigned short* low, int mlx8) {
    qwen4_hcn_downact_run<0>(x, weights, scales, biases, low, mlx8);
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_downact_k256_bad_sums(
    const unsigned short* x, const unsigned char* weights, const unsigned char* scales,
    const unsigned char* biases, unsigned short* low, int mlx8) {
    qwen4_hcn_downact_run<1>(x, weights, scales, biases, low, mlx8);
}

// Fused HC down + inject k=256 projection and activation in one launch (grid.x = 260: 0..255 down, 256..259 inject).
template<int CONTROL>
__device__ __forceinline__ void qwen4_hcn_down_inject_run(
    const unsigned short* x,
    const unsigned char* w_down, const unsigned char* s_down, const unsigned char* b_down,
    const unsigned char* w_inj, const unsigned char* s_inj, const unsigned char* b_inj,
    unsigned short* low, unsigned short* inj, int mlx8_down, int mlx8_inj) {
    const int row = blockIdx.y, bid = blockIdx.x, lane = threadIdx.x & 31;
    const bool is_inj = bid >= 256;
    const int col = is_inj ? (bid - 256) : bid;
    const int n_out = is_inj ? 4 : 256;
    const unsigned char* w = is_inj ? w_inj : w_down;
    const unsigned char* s = is_inj ? s_inj : s_down;
    const unsigned char* b = is_inj ? b_inj : b_down;
    const int fmt = (is_inj ? mlx8_inj : mlx8_down) ? 2 : 0;
    __shared__ float groups[128];
    const TfWeightOnly p{1, n_out, 8192, fmt, 64, 0, 0, 0, 1.0f};
    for (int group = threadIdx.x >> 5; group < 128; group += 8) {
        float part = tf_wo_partial(x, w, s, b, p, row, col, group * 64, lane, 0);
#pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            part = __fadd_rn(part, __shfl_xor_sync(0xffffffffu, part, offset));
        if (!lane) groups[group] = CONTROL ? tf_wo_bf(tf_wo_round(part)) : part;
    }
    __syncthreads();
    if (!threadIdx.x) {
        float total = 0.0f;
        for (int group = 0; group < 128; ++group) total = __fadd_rn(total, groups[group]);
        const unsigned short act = tf_hc_activation(tf_wo_round(total), 4, is_inj ? 1 : 0);
        if (is_inj) inj[row * 4 + col] = act;
        else low[row * 256 + col] = act;
    }
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_down_inject_k256(
    const unsigned short* x,
    const unsigned char* w_down, const unsigned char* s_down, const unsigned char* b_down,
    const unsigned char* w_inj, const unsigned char* s_inj, const unsigned char* b_inj,
    unsigned short* low, unsigned short* inj, int mlx8_down, int mlx8_inj) {
    qwen4_hcn_down_inject_run<0>(x, w_down, s_down, b_down, w_inj, s_inj, b_inj, low, inj, mlx8_down, mlx8_inj);
}
extern "C" __global__ void __launch_bounds__(256) tf_qwen4_hcn_down_inject_k256_bad_sums(
    const unsigned short* x,
    const unsigned char* w_down, const unsigned char* s_down, const unsigned char* b_down,
    const unsigned char* w_inj, const unsigned char* s_inj, const unsigned char* b_inj,
    unsigned short* low, unsigned short* inj, int mlx8_down, int mlx8_inj) {
    qwen4_hcn_down_inject_run<1>(x, w_down, s_down, b_down, w_inj, s_inj, b_inj, low, inj, mlx8_down, mlx8_inj);
}

template<int CONTROL>
__device__ __forceinline__ void hc_run(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*cols;
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits=tf_hc_activation(x[i],streams,injection);
    if(CONTROL==1 && isnan(tf_wo_bf(bits))) bits=0;
    if(CONTROL==2) bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_KERNEL(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) {hc_run<CONTROL>(x,out,rows,cols,streams,injection,repeat);}
TF_HC_KERNEL(qwen4_hc_activation,0)
TF_HC_KERNEL(qwen4_hc_activation_bad_nan,1)
TF_HC_KERNEL(qwen4_hc_activation_bad_repeat,2)
TF_HC_KERNEL(qwen4_hc_activation_bad_tail,3)

template<int CONTROL>
__device__ __forceinline__ void hc_pointwise(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,
    unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*hidden*(op==0?streams:1);
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits;
    if(op==0) {
        const unsigned long long row=i/(hidden*streams),d=i%hidden,s=(i/hidden)%streams;
        bits=tf_hc_branch(x[i],branch[row*hidden+d],gate[row*streams+s],round_mid);
    } else {
        const unsigned long long row=i/hidden,d=i%hidden;
        const unsigned long long at=gate_dim>0?row*gate_stride+(d/gate_dim)*(2*gate_dim)+gate_dim+d%gate_dim:i;
        bits=tf_hc_output_gate(x[i],branch[at],round_mid);
    }
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_POINTWISE(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) {hc_pointwise<CONTROL>(x,branch,gate,out,rows,hidden,streams,op,round_mid,gate_stride,gate_dim,repeat);}
TF_HC_POINTWISE(qwen4_hc_pointwise,0)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_nan,1)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_repeat,2)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_tail,3)

// One block saves the three consecutive input rows needed to restart from a GDN frame.
extern "C" __global__ void __launch_bounds__(1024) tf_qwen4_gdn_save_conv(
    uint4 *dest, const uint4 *projection, const uint4 *prior, unsigned long long stride,
    unsigned long long input_stride, unsigned width) {
    uint4 *frame = dest + blockIdx.x * stride;
#pragma unroll
    for (unsigned tap = 0; tap < 3; ++tap) {
        const unsigned at = blockIdx.x + tap + 1;
        const uint4 *src = at < 3 ? prior + at * width : projection + (at - 3) * input_stride;
        for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
            frame[tap * width + i] = src[i];
    }
}

// Dense activation preserves the BF16 SiLU node before the up product.
template<int CONTROL>
__device__ __forceinline__ void qwen4_dense_run(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    const int row=blockIdx.x,col=blockIdx.y*blockDim.x+threadIdx.x;
    if(col>=width || (CONTROL==3 && col==width-1))return;
    const unsigned long long at=(unsigned long long)row*width+col;
    unsigned short bits=tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gate[at]))))*tf_wo_bf(up[at]));
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[at]=bits;
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<0>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_nan(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<1>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_repeat(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<2>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_tail(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    qwen4_dense_run<3>(gate,up,out,width,repeat);
}

#ifdef __CUDACC__
#include "qwen4_hc_opt.cuh"
#endif
