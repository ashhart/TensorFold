#pragma once
#include "common.cuh"
#include <array>
#include <cstring>

namespace clef {
namespace ple_detail {
// Round each stream's first two normalization results to BF16 before convolution.
__device__ inline float reduce(float v, float *shared){
    int t=threadIdx.x;
    for(int s=16;s;s>>=1)v+=__shfl_down_sync(~0u,v,s);
    if(!(t&31))shared[t>>5]=v;
    __syncthreads();
    v=t<blockDim.x/32?shared[t]:0;
    if(t<32){
        for(int s=16;s;s>>=1)v+=__shfl_down_sync(~0u,v,s);
        if(t==0)shared[0]=v;
    }
    __syncthreads();
    return shared[0];
}
template<typename T>
__global__ void norm(const T *x, const B *weight, B *out){
    __shared__ float shared[32];
    int base=blockIdx.x*2048;
    float partial[4]={};
    for(int start=threadIdx.x*4;start<2048;start+=blockDim.x*4){
        #pragma unroll
        for(int j=0;j<4;j++){
            float z=x[base+start+j];
            partial[j]=__fadd_rn(partial[j],__fmul_rn(z,z));
        }
    }
    float sum=partial[0]+partial[1]+partial[2]+partial[3];
    float r=rsqrtf(reduce(sum,shared)*(1.f/2048)+1e-6f);
    for(int k=threadIdx.x;k<2048;k+=blockDim.x)
        out[base+k]=B((float(x[base+k])*r)*(1.f+float(weight[(base&8191)+k])));
}
__global__ void gate(const B *key,const B *query,const B *value,float *out){
    __shared__ float shared[32];
    int base=blockIdx.x*2048;
    float partial[8]={};
    for(int start=threadIdx.x*8;start<2048;start+=blockDim.x*8){
        #pragma unroll
        for(int j=0;j<8;j++){
            int k=base+start+j;
            partial[j]+=float(__hmul(key[k],query[k]));
        }
    }
    float sum=partial[0]+partial[1]+partial[2]+partial[3]+partial[4]+partial[5]+partial[6]+partial[7];
    float score=reduce(sum,shared)*0.02209708691207961f;
    float arg=score==0?0:copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score);
    float alpha=1.f/(1.f+expf(-arg));
    for(int k=threadIdx.x;k<2048;k+=blockDim.x)
        out[base+k]=alpha*float(value[(blockIdx.x/4)*2048+k]);
}
__global__ void conv(const B *x,const B *kernel,float *change){
    int token=blockIdx.y, k=blockIdx.x*blockDim.x+threadIdx.x;
    float y=0;
    for(int tap=0;tap<4;tap++){
        int row=token-9+3*tap;
        if(row>=0)y=fmaf(float(x[row*8192+k]),float(kernel[k*4+tap]),y);
    }
    float z=float(B(y));
    change[token*8192+k]+=float(B(z/(1.f+expf(-z))));
}
inline void apply(Ctx& c,const Weights& w,const float* h,const B* embed,float* change,int n) {
    size_t start=c.mark();
    B* proj=c.alloc<B>(n*8192);
    B* key=c.alloc<B>(n*8192);
    B* query=c.alloc<B>(n*8192);
    B* value=c.alloc<B>(n*2048);
    c.linear(embed,w("ple.key_proj.weight"),proj,n,8192,2048);
    norm<<<4*n,32>>>(proj,w("ple.norm_key.weight"),key);
    norm<<<4*n,32>>>(h,w("ple.norm_query.weight"),query);
    c.linear(embed,w("ple.value_proj.weight"),value,n,2048,2048);
    gate<<<4*n,32>>>(key,query,value,change);
    norm<<<4*n,32>>>(change,w("ple.norm_conv.weight"),proj);
    conv<<<dim3(32,n),256>>>(proj,w("ple.conv1d.weight"),change);
    CUDA_TRY(cudaGetLastError());
    c.rewind(start);
}

// Rows [from, n) into dest: the n-gram history still runs from the first token.
inline void gather(const Weights& w,const uint32_t* tokens,B* dest,int n,int from=0){
    const std::string base="ple.ple_embedding.";
    auto metadata=[&](const std::string& name,int64_t* values,size_t count){
        const Entry& e=w.get(base+name);
        if(e.dtype!=2 || e.count!=count)throw std::runtime_error("Malformed PLE metadata");
        CUDA_TRY(cudaMemcpy(values,e.ptr,count*8,cudaMemcpyDefault));
    };
    int64_t multiplier[3],sizes[16],offsets[16];
    metadata("layer_multipliers",multiplier,3);
    metadata("ngram_heads_vocab_sizes",sizes,16);
    metadata("ngram_heads_offsets",offsets,16);
    std::array<const B*,128> shards{};
    size_t rows=0;
    for(int i=0;i<128;i++){
        const auto& e=w.get(base+"ngram_embedding.shard_"+std::to_string(i)+".weight");
        if(!i)rows=e.count/128;
        if(e.dtype || e.location!=0 || !rows || e.count!=rows*128)throw std::runtime_error("Invalid PLE table");
        shards[i]=static_cast<const B*>(e.ptr);
    }
    // Match the signed int64 hash and nonnegative remainder used in training.
    uint32_t prev=248044, older=248044;
    for(int t=0;t<n;t++){
        if(t<from){
            older=tokens[t]==248044?248044:prev;
            prev=tokens[t];
            continue;
        }
        uint64_t pair=(tokens[t]*uint64_t(multiplier[0]))^(prev*uint64_t(multiplier[1]));
        uint64_t triple=pair^(older*uint64_t(multiplier[2]));
        for(int j=0;j<16;j++){
            if(sizes[j]<=0 || offsets[j]<0 || uint64_t(offsets[j])+uint64_t(sizes[j])>rows*128)
                throw std::runtime_error("Invalid n-gram range");
            int64_t idx=int64_t(j<8?pair:triple)%sizes[j];
            size_t row=offsets[j]+(idx<0?idx+sizes[j]:idx);
            std::memcpy(dest+((t-from)*16+j)*128,shards[row/rows]+(row%rows)*128,128*sizeof(B));
        }
        older=tokens[t]==248044?248044:prev;
        prev=tokens[t];
    }
}
}
}
