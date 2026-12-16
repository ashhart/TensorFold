#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <type_traits>
#include "shares.h"

#define CUDA_TRY(expr) do { cudaError_t err_=(expr); if (err_!=cudaSuccess) throw std::runtime_error(std::string(#expr ": ")+cudaGetErrorString(err_)); } while(0)
#define BLAS_TRY(expr) do { cublasStatus_t err_=(expr); if (err_!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(#expr ": ")+cublasGetStatusString(err_)); } while(0)

#include "dense.cuh"

namespace clef {
using B = __nv_bfloat16;
// A record every rank refuses at the same point of its exchanges (its ids, its router scores): the ranks skip it alike.
struct Refused : std::runtime_error {using std::runtime_error::runtime_error;};
struct Entry {
    const void *ptr;
    bool packed=false;
    int dtype=0;
    int location=1;
    size_t count=0;
};
using Table = std::unordered_map<std::string, Entry>;
struct Weights {
    const Table& table;
    std::string prefix;
    const Entry& get(const std::string& name) const {
        auto it=table.find(prefix+name);
        if (it==table.end()) throw std::runtime_error("Missing "+prefix+name);
        return it->second;
    }
    const B* operator()(const std::string& name) const {
        const auto& e=get(name);
        if(e.dtype!=0) throw std::runtime_error("Expected BF16 "+prefix+name);
        return static_cast<const B*>(e.ptr);
    }
    const float* f(const std::string& name) const {
        const auto& e=get(name);
        if(e.dtype!=1) throw std::runtime_error("Expected FP32 "+prefix+name);
        return static_cast<const float*>(e.ptr);
    }
    bool packed(const std::string& name) const {return get(name).packed;}
};
// Gather ops, ordered on `stream`: 0 gather, 1 all-gather, 2/3 FP32/BF16 reduce-scatter, 4 grouped, 5 BF16 all-reduce.
using Gather=int (*)(void* ctx,int op,void* const* parts,const uint64_t* bytes,void* stream);
// Ranks split one record (shares of routed experts and attention heads) and exchange rows through the server's Gather.
struct Split {
    // Expert rows go out in this many pieces, each as soon as its experts finish, on the gather stream.
    static constexpr int pieces=4, max_world=4;
    int rank=0, world=1;
    Gather gather_fn=nullptr;
    void* ctx=nullptr;
    cudaStream_t stream=nullptr;
    cudaEvent_t ready[pieces+1]={};
    Split()=default;
    Split(const Split&)=delete;
    Split& operator=(const Split&)=delete;
    bool on() const {return world>1;}
    void open(int r,int w,Gather g,void* c){
        rank=r; world=w; gather_fn=g; ctx=c;
        if(!stream)CUDA_TRY(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(auto& e:ready) if(!e)CUDA_TRY(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    }
    ~Split(){
        for(auto e:ready) if(e)cudaEventDestroy(e);
        if(stream)cudaStreamDestroy(stream);
    }
    // Op 0: part r (`parts[r]`, `bytes[r]`, same offsets on all ranks; this rank's own in place) whole on every rank.
    void gather(void* const* parts,const uint64_t* bytes,cudaStream_t on_stream=nullptr) const {
        if(gather_fn(ctx,0,parts,bytes,on_stream)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // Op 1: every rank's `bytes` at buf + r * bytes, from each rank's own (in place).
    void all_gather(void* buf,size_t bytes,cudaStream_t on_stream=nullptr) const {
        void* parts[max_world]={buf};
        uint64_t sizes[max_world]={bytes};
        if(gather_fn(ctx,1,parts,sizes,on_stream)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // Op 4: up to max_world buffers all-gathered as one NCCL group; buffer i holds `bytes[i]` a rank (0: unused).
    void all_gather_many(void* const* bufs,const uint64_t* bytes,cudaStream_t on_stream=nullptr) const {
        if(gather_fn(ctx,4,bufs,bytes,on_stream)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // The gather stream waits for this point of the library's stream; exchanges on `stream` then overlap until join().
    void begin() const {
        CUDA_TRY(cudaEventRecord(ready[0],nullptr));
        CUDA_TRY(cudaStreamWaitEvent(stream,ready[0],0));
    }
    // Op 5: the BF16 sum over ranks of `count` values in place; every rank ends with the same bytes.
    void all_reduce(__nv_bfloat16* buf,size_t count) const {
        void* parts[max_world]={buf};
        uint64_t sizes[max_world]={count};
        if(gather_fn(ctx,5,parts,sizes,nullptr)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // Ops 2 (FP32), 3 (BF16): the sum over ranks of send's part `rank` (`count` values a part) into recv.
    template<class T> void reduce_scatter(const T* send,T* recv,size_t count) const {
        static_assert(std::is_same_v<T,float> || std::is_same_v<T,__nv_bfloat16>, "FP32 or BF16 sums");
        void* parts[max_world]={const_cast<T*>(send),recv};
        uint64_t sizes[max_world]={count};
        if(gather_fn(ctx,(std::is_same_v<T,float>)?2:3,parts,sizes,nullptr)!=0)throw std::runtime_error("Clef-2 rank exchange failed");
    }
    // Gather `piece` on the gather stream once the library's stream has reached this point.
    void gather_after(int piece,void* const* parts,const uint64_t* bytes) const {
        CUDA_TRY(cudaEventRecord(ready[piece],nullptr));
        CUDA_TRY(cudaStreamWaitEvent(stream,ready[piece],0));
        gather(parts,bytes,stream);
    }
    // The library's stream waits for every gather issued so far.
    void join() const {
        CUDA_TRY(cudaEventRecord(ready[pieces],stream));
        CUDA_TRY(cudaStreamWaitEvent(nullptr,ready[pieces],0));
    }
};
// The token split's shards: rank r owns rows [r * shard, (r + 1) * shard) of each per-token buffer (fast tier).
struct Tokens {
    bool on=false;
    int shard=0, row=0, rows=0, padded=0;
    // From layer 1 on, when every rank owns at least four rows (clef_token_shard).
    static Tokens of(int n,int rank,int world){
        Tokens t;
        t.on=clef_token_shard(n,rank,world,&t.shard,&t.row,&t.rows);
        t.padded=world*t.shard;  // all-gathered buffers' rows; the last rank's past n are padding
        return t;
    }
};
// One rank's block of a row-major matrix: `rows` rows from `row`, `width` bytes from byte column `col`.
struct Block {int row=0, rows=0; size_t col=0, width=0;};
struct Ctx {
    dense::Engine dense;
    Split split;
    cublasHandle_t blas=nullptr;
    unsigned char *base=nullptr;
    size_t capacity=0, used=0, peak=0;
    Ctx() { BLAS_TRY(cublasCreate(&blas)); }
    explicit Ctx(size_t bytes):Ctx(){reserve(bytes);}
    Ctx(const Ctx&)=delete;
    Ctx& operator=(const Ctx&)=delete;
    ~Ctx(){if(blas)cublasDestroy(blas);if(base)cudaFree(base);}
    void reserve(size_t bytes){
        if(used)throw std::runtime_error("Scratch in use");
        if(bytes<=capacity)return;
        if(base){CUDA_TRY(cudaFree(base));base=nullptr;capacity=0;}
        // Match the 32 MiB cuBLAS workspace because its size affects algorithm choice and BF16 rounding.
        CUDA_TRY(cudaMalloc(&base,bytes+workspace));
        BLAS_TRY(cublasSetWorkspace(blas,base+bytes,workspace));
        capacity=bytes;
    }
    static constexpr size_t workspace=32ull<<20;
    size_t mark() const {return used;}
    void rewind(size_t m) {
        if(m>used)throw std::runtime_error("Invalid scratch offset");
        used=m;
    }
    template<class T> T* alloc(size_t count) {
        if(count>(capacity-used)/sizeof(T))throw std::runtime_error("CUDA scratch exhausted at "+std::to_string(used)+" requesting "+std::to_string(count*sizeof(T)));
        T* p=reinterpret_cast<T*>(base+used);
        used=(used+sizeof(T)*count+255)&~size_t(255);
        peak=std::max(peak,used);
        if(used>capacity)throw std::runtime_error("CUDA scratch alignment");
        return p;
    }
    // Every rank's block of `m` (pitch `pitch` bytes) made whole on all ranks: blocks travel packed, copied in and out.
    void gather_blocks(void* m,size_t pitch,const Block* blocks){
        auto* bytes=static_cast<unsigned char*>(m);
        size_t at[Split::max_world+1]={};
        for(int r=0;r<split.world;++r) at[r+1]=at[r]+((blocks[r].rows*blocks[r].width+255)&~size_t(255));
        auto* packed=alloc<unsigned char>(at[split.world]);
        void* parts[Split::max_world]={};
        uint64_t sizes[Split::max_world]={};
        for(int r=0;r<split.world;++r){parts[r]=packed+at[r]; sizes[r]=blocks[r].rows*blocks[r].width;}
        const Block& mine=blocks[split.rank];
        if(sizes[split.rank])CUDA_TRY(cudaMemcpy2DAsync(parts[split.rank],mine.width,bytes+mine.row*pitch+mine.col,pitch,
                                                     mine.width,mine.rows,cudaMemcpyDeviceToDevice));
        split.gather(parts,sizes);
        for(int r=0;r<split.world;++r) if(r!=split.rank && sizes[r])
            CUDA_TRY(cudaMemcpy2DAsync(bytes+blocks[r].row*pitch+blocks[r].col,pitch,parts[r],blocks[r].width,
                                       blocks[r].width,blocks[r].rows,cudaMemcpyDeviceToDevice));
    }
    // out = x weight^T (m x k by n x k). Dense row strides by default; head shares pass full strides for a column band.
    void linear(const B* x,const B* weight,B* out,int m,int n,int k,int ldx=0,int ldw=0,int ldo=0){
        const float alpha=1, beta=0;
        BLAS_TRY(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,
            weight,CUDA_R_16BF,ldw?ldw:k,x,CUDA_R_16BF,ldx?ldx:k,&beta,out,CUDA_R_16BF,ldo?ldo:n,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    // Consecutive projections of one input use a single pack, valid until the next project() on this stream.
    auto project(const B* x,int m,int k,int ldx=0){
        if(dense.lt)dense.x.pack(x,m,k,ldx?ldx:k);
        return [=](const B* weight,B* out,int n,int ldw=0,int ldo=0){
            if(dense.lt)dense.multiply(weight,out,m,n,k,ldo?ldo:n,base+capacity,workspace);
            else linear(x,weight,out,m,n,k,ldx,ldw,ldo);
        };
    }
};
}
