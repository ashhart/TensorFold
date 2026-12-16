#pragma once
#include "common.cuh"
#include "mix_fast.cuh"
#include <type_traits>

namespace clef {
namespace expert_detail {
__device__ inline float f(B x) { return __bfloat162float(x); }
__device__ inline float round_bf(float x) { return f(__float2bfloat16_rn(x)); }
__device__ inline float sigmoid(float x) { return round_bf(1.0f / (1.0f + expf(-x))); }
__device__ inline float silu(float x) { return round_bf(x / (1.0f + expf(-x))); }

// The RMS reduction uses four independent accumulators per thread, then a descending tree.
__global__ void normalize(const float* h, const B* scale, float* norm, B* projected, bool first) {
    const int base = blockIdx.x * 2048;
    const int t = threadIdx.x;
    float acc[4] = {};
    for (int j = t * 4; j < 2048; j += blockDim.x * 4) {
        const auto x = *reinterpret_cast<const float4*>(h + base + j);
        acc[0] += __fmul_rn(x.x, x.x);
        acc[1] += __fmul_rn(x.y, x.y);
        acc[2] += __fmul_rn(x.z, x.z);
        acc[3] += __fmul_rn(x.w, x.w);
    }
    float ss = acc[0] + acc[1] + acc[2] + acc[3];
    __shared__ float sums[128];
    sums[t] = ss;
    for (int d = blockDim.x / 2; d; d /= 2) {
        __syncthreads();
        if (t < d) sums[t] += sums[t + d];
    }
    __syncthreads();
    const float inv = rsqrtf(sums[0] / 2048.0f + 1e-6f);
    for (int j = t; j < 2048; j += blockDim.x) {
        const int i = base + j;
        const float a = __fmul_rn(h[i], inv) * (1.0f + f(scale[i % 8192]));
        norm[i] = first ? round_bf(a) : a;
        projected[i] = __float2bfloat16_rn(a);
    }
}

__global__ void activate(B* low, B* inject, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    low[i] = silu(f(low[i]) * 0.25f);
    if (inject && i < n * 4) inject[i] = 2 * sigmoid(f(inject[i]) * 0.25f);
}

// normalize's 32-thread arithmetic with a warp per (row, stream); it stores only each item's inverse RMS.
__global__ void normalize_warp(const float* h, const B* scale, float* inv_out, B* projected, int items) {
    const int item = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
    if (item >= items) return;
    const int base = item * 2048;
    float acc[4] = {};
    for (int j = t * 4; j < 2048; j += 128) {
        const auto x = *reinterpret_cast<const float4*>(h + base + j);
        acc[0] += __fmul_rn(x.x, x.x);
        acc[1] += __fmul_rn(x.y, x.y);
        acc[2] += __fmul_rn(x.z, x.z);
        acc[3] += __fmul_rn(x.w, x.w);
    }
    float ss = acc[0] + acc[1] + acc[2] + acc[3];
    #pragma unroll
    for (int d = 16; d; d /= 2) ss += __shfl_down_sync(0xffffffffu, ss, d);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / 2048.0f + 1e-6f);
    if (t == 0) inv_out[item] = inv;
    for (int j = t; j < 2048; j += 32) {
        const int i = base + j;
        projected[i] = __float2bfloat16_rn(__fmul_rn(h[i], inv) * (1.0f + f(scale[i % 8192])));
    }
}

// The prior block's residual::inject, folded in: same values into h, same products in the same order, bit-identical.
template<class T>  // without x there is nothing to inject
__global__ void inject_normalize(float* h, const T* x, const B* coeff, bool first_inject, const B* scale,
                                 float* inv_out, B* projected, int items, const B* inject_w = nullptr,
                                 B* inject_out = nullptr) {
    const int item = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool valid = item < items;
    float dot[4] = {};
    if (valid) {
        const int base = item * 2048, row = item / 4;
        const float w = x ? f(coeff[item]) : 0.0f;
        float4 v[16];
        float acc[4] = {};
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int j = t * 4 + s * 128;
            float4 hv = *reinterpret_cast<const float4*>(h + base + j);
            if (x) {
                float* e = &hv.x;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float add = __fmul_rn(float(x[row * 2048 + j + q]), w);
                    if constexpr (std::is_same_v<T, B>) add = round_bf(add);
                    const float sum = e[q] + add;
                    e[q] = first_inject ? round_bf(sum) : sum;
                }
                *reinterpret_cast<float4*>(h + base + j) = hv;
            }
            acc[0] += __fmul_rn(hv.x, hv.x);
            acc[1] += __fmul_rn(hv.y, hv.y);
            acc[2] += __fmul_rn(hv.z, hv.z);
            acc[3] += __fmul_rn(hv.w, hv.w);
            v[s] = hv;
        }
        float ss = acc[0] + acc[1] + acc[2] + acc[3];
        #pragma unroll
        for (int d = 16; d; d /= 2) ss += __shfl_down_sync(0xffffffffu, ss, d);
        const float inv = rsqrtf(__shfl_sync(0xffffffffu, ss, 0) / 2048.0f + 1e-6f);
        if (t == 0) inv_out[item] = inv;
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const int j = t * 4 + s * 128, i = base + j;
            const float* e = &v[s].x;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const B p = __float2bfloat16_rn(__fmul_rn(e[q], inv) * (1.0f + f(scale[(i + q) % 8192])));
                projected[i + q] = p;
                if (inject_w) {
                    #pragma unroll
                    for (int o = 0; o < 4; ++o) dot[o] = fmaf(f(p), f(inject_w[o * 8192 + (i + q) % 8192]), dot[o]);
                }
            }
        }
    }
    // inject_w (fast tier): the mix's four inject coefficients, replacing the rank-4 GEMM: FP32 sums of these products
    if (!inject_w) return;
    __shared__ float part[8][4];  // in a fixed order that differs from cuBLAS's, then rounded to BF16
    #pragma unroll
    for (int o = 0; o < 4; ++o) {
        float d = dot[o];
        #pragma unroll
        for (int k = 16; k; k /= 2) d += __shfl_down_sync(0xffffffffu, d, k);
        if (t == 0) part[warp][o] = d;
    }
    __syncthreads();
    // Thread (row, output) adds its row's four stream parts in stream order.
    const int local = threadIdx.x / 4, o = threadIdx.x % 4, out_item = blockIdx.x * 8 + local * 4;
    if (threadIdx.x < 8 && out_item < items) {
        const float* p = &part[local * 4][0];
        inject_out[out_item + o] = __float2bfloat16_rn(((p[o] + p[4 + o]) + p[8 + o]) + p[12 + o]);
    }
}

template<class Out>
__global__ void combine_fused(const B* high, const float* h, const float* inv, const B* scale, Out* out, bool first) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int base = (i / 2048) * 8192 + i % 2048;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = base + j * 2048;
        const float a = __fmul_rn(h[k], inv[k / 2048]) * (1.0f + f(scale[k % 8192]));
        const float norm = first ? round_bf(a) : a;
        const float product = __fmul_rn(sigmoid(f(high[k])), norm);
        sum += first ? round_bf(product) : product;
    }
    out[i] = first ? round_bf(sum * 0.25f) : sum * 0.25f;
}

template<class Out>
__global__ void combine(const B* high, const float* norm, Out* out, bool first) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int base = (i / 2048) * 8192 + i % 2048;
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int k = base + j * 2048;
        const float product = __fmul_rn(sigmoid(f(high[k])), norm[k]);
        sum += first ? round_bf(product) : product;
    }
    out[i] = first ? round_bf(sum * 0.25f) : sum * 0.25f;
}

__global__ void gated(const B* gate, const B* up, B* out, int stride) {
    const int j = blockIdx.x * 512 + threadIdx.x;
    const int i = blockIdx.x * stride + threadIdx.x;
    out[j] = silu(f(gate[i])) * f(up[i]);
}

// One warp per row. Keep the lower index when equal logits meet the top-eight cutoff.
__global__ void route(const B* logits, int* ids, B* weights, int* counts) {
    const int row = blockIdx.x, lane = threadIdx.x;
    float p[8], hi = -INFINITY;
    bool invalid = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = f(logits[row * 256 + lane + i * 32]);
        invalid |= !isfinite(p[i]);
        hi = fmaxf(hi, p[i]);
    }
    // A short count rejects the row before the host can read uninitialized route slots.
    if (__any_sync(0xffffffffu, invalid)) return;
    for (int d=16; d; d/=2) hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, d));
    float total = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) {
        p[i] = expf(p[i] - hi);
        total += p[i];
    }
    for (int d=16; d; d/=2) total += __shfl_xor_sync(0xffffffff, total, d);
    float selected = 0;
    int expert = -1;
    for (int k=0; k<8; ++k) {
        float best = -1;
        int id = -1;
        #pragma unroll
        for (int i=0; i<8; ++i) {
            if (p[i] > best) { best=p[i]; id=lane + i*32; }
        }
        for (int d=16; d; d/=2) {
            float v=__shfl_xor_sync(0xffffffff, best, d);
            int idx=__shfl_xor_sync(0xffffffff, id, d);
            if (v>best || (v==best && idx<id)) { best=v; id=idx; }
        }
        if (lane==k) {
            selected = best / total;
            expert = id;
            atomicAdd(counts + id, 1);
        }
        if (lane==(id&31)) p[id>>5] = -1;
    }
    // Gather larger values before cutoff ties and preserve warp padding for three-way ties.
    const float cutoff = __shfl_sync(0xffffffff, selected, 7);
    const int key = expert + (selected == cutoff ? 256 : 0);
    int rank = 0;
    #pragma unroll
    for (int i=0; i<8; ++i) rank += __shfl_sync(0xffffffff, key, i) < key;
    __shared__ float values[8];
    __shared__ int experts[8];
    if (lane<8) {
        values[rank] = selected;
        experts[rank] = expert;
    }
    __syncwarp();
    selected = lane<8 ? values[lane] : -1;
    expert = lane<8 ? experts[lane] : -1;
    for (int size=2; size<=32; size*=2) {
        for (int gap=size/2; gap; gap/=2) {
            const float other = __shfl_xor_sync(0xffffffff, selected, gap);
            const int id = __shfl_xor_sync(0xffffffff, expert, gap);
            const bool swap = (lane & gap) ? other <= selected : selected <= other;
            if (swap != bool(lane & size)) { selected=other; expert=id; }
        }
    }
    if (lane >= 8) return;
    float norm=selected;
    for (int d=4; d; d/=2) norm += __shfl_down_sync(255, norm, d, 8);
    norm=__shfl_sync(255, norm, 0);
    ids[row*8+lane] = expert;
    weights[row*8+lane] = selected / norm;
}

// Stable expert order preserves the rounding of rows in partial GEMM tiles.
__global__ void positions(const int* ids, const int* offsets, int* position, int pairs) {
    const int expert=blockIdx.x, lane=threadIdx.x;
    int next=offsets[expert];
    for(int base=0; base<pairs; base+=32) {
        int i=base+lane;
        bool hit=i<pairs && ids[i]==expert;
        unsigned mask=__ballot_sync(0xffffffff,hit);
        if(hit) position[i]=next+__popc(mask & ((1u<<lane)-1));
        next+=__popc(mask);
    }
}

__global__ void gather(const B* x, const int* position, B* rows) {
    const int pair = blockIdx.x, dst=position[pair];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
        rows[dst*2048+i] = x[(pair/8)*2048+i];
}

// Decode one 32x32 packed tile per block into the reusable per-expert matrix.
__global__ void unpack(const B* src, B* dst, int k) {
    const int r=blockIdx.x/(k/32)*32+threadIdx.x/8;
    const int c=blockIdx.x%(k/32)*32+4*(threadIdx.x%8);
    const int idx=blockIdx.x*1024 + ((r%32)*4+c%16/4)*8 + (c%32/16)*4;
    *reinterpret_cast<uint2*>(dst+r*k+c) = *reinterpret_cast<const uint2*>(src+idx);
}

// Every rank holds every expert; each layer deals its routed experts out by load, alike on all ranks (same counts).
inline void balance(const int* counts,int* owner,int world) {
    int order[256];
    for(int i=0;i<256;++i) order[i]=i;
    std::stable_sort(order,order+256,[&](int a,int b){return counts[a]>counts[b];});  // largest count first
    long load[Split::max_world]={};
    for(int j=0;j<256;++j) {
        const int i=order[j];
        if(!counts[i]) break;
        int r=0;
        for(int q=1;q<world;++q) if(load[q]<load[r]) r=q;  // to the lightest rank, the lowest on ties
        owner[i]=r;  // an expert's rows and GEMM are the same wherever it runs
        load[r]+=counts[i]+16;  // its rows plus a fixed launch charge
    }
}

// Rank r's rows [first[r], first[r+1]) in Split::pieces near-equal parts, cut at expert boundaries alike on all ranks.
inline void cut_pieces(const int* counts,const int* owner,int world,const int* first,int at[][Split::pieces+1]) {
    for(int r=0;r<world;++r) {
        const long all=first[r+1]-first[r];
        int j=1, end=first[r];
        at[r][0]=first[r];  // at[r][p]: where rank r's part p starts; at[r][pieces] = first[r+1]
        for(int i=0;i<256;++i) if(owner[i]==r && counts[i]) {
            end+=counts[i];
            while(j<Split::pieces && long(end-first[r])*Split::pieces>=all*j) at[r][j++]=end;
        }
        while(j<=Split::pieces) at[r][j++]=first[r+1];
    }
}

template<class Out>
__global__ void reduce(const B* routed, const B* weights, const int* position,
                       const B* shared, const B* gate, Out* out) {
    const int i=blockIdx.x*256+threadIdx.x;
    const int row=i/2048;
    float acc[4]={};
    #pragma unroll
    for(int j=0; j<8; ++j) {
        const int pair = row*8+j;
        acc[j%4] += round_bf(f(routed[position[pair]*2048+i%2048]) * f(weights[pair]));
    }
    const float sum = round_bf(acc[0]+acc[1]+acc[2]+acc[3]);
    out[i] = sum + round_bf(sigmoid(f(gate[row])) * f(shared[i]));
}

// Token split: a rank's share of reduce, all rows; the shares' BF16 reduce-scatter is reduce up to add order, rounding.
__global__ void reduce_part(const B* routed, const B* weights, const int* position, const int* ids, int lo, int hi,
                            const B* shared, const B* gate, int own, int owned, B* out) {  // shared, gate: own rows
    const int i=blockIdx.x*256+threadIdx.x, row=i/2048, col=i%2048;
    // Experts [lo, hi): BF16 products summed in FP32 in slot order, plus own rows' gated shared expert, rounded once.
    float acc=0;
    #pragma unroll
    for(int j=0; j<8; ++j) {
        const int pair=row*8+j, e=ids[pair];
        if(e>=lo && e<hi) acc+=round_bf(f(routed[position[pair]*2048+col])*f(weights[pair]));
    }
    if(row>=own && row<own+owned) acc+=round_bf(sigmoid(f(gate[row-own]))*f(shared[(row-own)*2048+col]));
    out[i]=__float2bfloat16_rn(acc);
}
} // namespace expert_detail

// `pending`, when given, is the previous block's output still to be injected into h (see inject_normalize).
template<class Out,class P=B>
inline void mix(Ctx& c,const Weights& w,float* h,Out* out,B* inject,int n,
                const std::string& prefix,bool first,const P* pending=nullptr,const B* pending_coeff=nullptr,
                bool pending_first=false,bool fast=false) {
    namespace ex=expert_detail;
    // From four rows a warp per item reduces bit for bit, and combine recomputes the normalised values.
    const bool fused=n>=4;
    // Fast tier (n >= 4): mix_fast's two passes over h. FP32-row mixes run only when tracing, which never takes it.
    if constexpr(std::is_same_v<Out,B>) if(fast && fused){
        auto* inv=c.alloc<float>(n*4);
        auto* low=c.alloc<B>(n*256);
        mix_fast::run(h,out,inject,n,first,pending,pending_coeff,pending_first,w(prefix+"hc_norm.weight"),
                      w(prefix+"input_mix_weight_down.weight"),inject?w(prefix+"block_inject_weight.weight"):nullptr,
                      w(prefix+"input_mix_weight_up.weight"),inv,low);
        return;
    }
    auto* norm=fused?nullptr:c.alloc<float>(n*8192);
    auto* inv=fused?c.alloc<float>(n*4):nullptr;
    auto* projections=c.alloc<B>(n*8192);
    auto* low=c.alloc<B>(n*256);
    auto* high=c.alloc<B>(n*8192);
    if(pending && !fused)throw std::runtime_error("A pending inject needs at least four rows");
    if(pending)ex::inject_normalize<<<(n*4+7)/8,256>>>(h,pending,pending_coeff,pending_first,
        w(prefix+"hc_norm.weight"),inv,projections,n*4);
    else if(fused)ex::normalize_warp<<<(n*4+7)/8,256>>>(h,w(prefix+"hc_norm.weight"),inv,projections,n*4);
    else ex::normalize<<<n*4,n==1?128:64>>>(h,w(prefix+"hc_norm.weight"),norm,projections,first);
    c.linear(projections,w(prefix+"input_mix_weight_down.weight"),low,n,256,8192);
    if(inject) c.linear(projections,w(prefix+"block_inject_weight.weight"),inject,n,4,8192);
    ex::activate<<<n,256>>>(low,inject,n);
    c.linear(low,w(prefix+"input_mix_weight_up.weight"),high,n,8192,256);
    if(fused)ex::combine_fused<<<n*8,256>>>(high,h,inv,w(prefix+"hc_norm.weight"),out,first);
    else ex::combine<<<n*8,256>>>(high,norm,out,first);
    CUDA_TRY(cudaGetLastError());
}

template<class Out>
inline void moe(Ctx& c,const Weights& w,const B* x,Out* out,int n) {
    namespace ex=expert_detail;
    auto* shared=c.alloc<B>(n*2048);
    auto* gate=c.alloc<B>(n);
    auto* logits=c.alloc<B>(n*256);
    auto* weights=c.alloc<B>(n*8);
    auto* ids=c.alloc<int>(n*8);
    auto* position=c.alloc<int>(n*8);
    auto* offsets=c.alloc<int>(256);
    CUDA_TRY(cudaMemsetAsync(offsets,0,256*sizeof(int)));
    c.linear(x,w("mlp.gate.weight"),logits,n,256,2048);
    ex::route<<<n,32>>>(logits,ids,weights,offsets);
    int counts[256];
    CUDA_TRY(cudaMemcpy(counts,offsets,sizeof(counts),cudaMemcpyDeviceToHost));
    // Each rank's experts sit together in rank order, so one contiguous part per rank completes the routed rows.
    int owner[256]={}, starts[256]={}, width=0, total=0, first[Split::max_world+1]={};
    if(c.split.on()) ex::balance(counts,owner,c.split.world);
    for(int r=0;r<c.split.world;++r) {
        first[r]=total;
        for(int i=0;i<256;++i) {
            if(owner[i]!=r) continue;
            starts[i]=total;
            total+=counts[i];
            if(r==c.split.rank) width=std::max(width,counts[i]);
        }
    }
    first[c.split.world]=total;
    const int hi=first[c.split.rank+1];
    if(total!=n*8)throw Refused("Non-finite Clef-2 expert logits");
    CUDA_TRY(cudaMemcpy(offsets,starts,sizeof(starts),cudaMemcpyHostToDevice));
    auto* rows=c.alloc<B>(n*8*2048);
    ex::positions<<<256,32>>>(ids,offsets,position,n*8);
    ex::gather<<<n*8,256>>>(x,position,rows);
    const std::string u="mlp.experts.gate_up_proj", d="mlp.experts.down_proj";
    const B* up=w(u), *down=w(d);
    const bool pu=w.packed(u), pd=w.packed(d);
    // Split: rows go out in pieces cut at expert boundaries (cut_pieces), each once this rank's experts in it finish.
    int at[Split::max_world][Split::pieces+1]={};
    if(c.split.on()) ex::cut_pieces(counts,owner,c.split.world,first,at);
    const int* mine=at[c.split.rank];
    int sent=0;
    auto send_ready=[&](int done){
        for(;sent<Split::pieces && (mine[sent+1]<=done || done==hi);++sent) {
            void* parts[Split::max_world]={};
            uint64_t bytes[Split::max_world]={};
            for(int r=0;r<c.split.world;++r) {
                parts[r]=rows+size_t(at[r][sent])*2048;
                bytes[r]=uint64_t(at[r][sent+1]-at[r][sent])*4096;
            }
            c.split.gather_after(sent,parts,bytes);
        }
    };
    B* decoded=(pu||pd)?c.alloc<B>(1024*2048):nullptr;
    auto* product=c.alloc<B>(width*1024);
    auto* act=c.alloc<B>(width*512);
    for(int i=0;i<256;++i) {
        if(!counts[i] || owner[i]!=c.split.rank) continue;
        B* input=rows+starts[i]*2048;
        const B* ug=up+i*1024*2048;
        const B* dn=down+i*512*2048;
        if(pu) ex::unpack<<<2048,256>>>(ug,decoded,2048);
        c.linear(input,pu?decoded:ug,product,counts[i],1024,2048);
        ex::gated<<<counts[i],512>>>(product,product+512,act,1024);
        if(pd) ex::unpack<<<1024,256>>>(dn,decoded,512);
        c.linear(act,pd?decoded:dn,input,counts[i],2048,512);
        if(c.split.on()) send_ready(starts[i]+counts[i]);
    }
    if(c.split.on()) send_ready(hi);  // the shared expert below runs while the last piece is in flight
    c.linear(x,w("mlp.shared_expert_gate.weight"),gate,n,1,2048);
    auto* a=c.alloc<B>(n*512);
    auto* b=c.alloc<B>(n*512);
    c.linear(x,w("mlp.shared_expert.gate_proj.weight"),a,n,512,2048);
    c.linear(x,w("mlp.shared_expert.up_proj.weight"),b,n,512,2048);
    ex::gated<<<n,512>>>(a,b,a,512);
    c.linear(a,w("mlp.shared_expert.down_proj.weight"),shared,n,2048,512);
    if(c.split.on()) c.split.join();
    ex::reduce<<<n*8,256>>>(rows,weights,position,shared,gate,out);
    CUDA_TRY(cudaGetLastError());
}
} // namespace clef
