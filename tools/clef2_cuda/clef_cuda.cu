// The server owns the checkpoint and consumes the final BF16 rows in order on its joint-head stream.
#include "common.cuh"
#include "ple.cuh"
#include "experts.cuh"
#include "moe_mx8.cuh"
#include "delta.cuh"
#include "delta_fused.cuh"
#include "attention.cuh"
#include <cstdio>
#include <cerrno>
#include <sys/mman.h>
#include <unistd.h>
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#endif
#include <cstdlib>
#include <dlfcn.h>
#include <type_traits>
#include <initializer_list>

namespace clef {
using Trace=void (*)(int,const char*,void*,int64_t,int);
namespace residual {
__global__ void embed(const B* rows,float* h){
    int i=blockIdx.x*256+threadIdx.x;
    h[i]=float(rows[(i/8192)*2048+(i%2048)]);
}
__global__ void add(float* h,const float* x){
    int i=blockIdx.x*256+threadIdx.x;
    h[i]+=x[i];
}
template<typename T> __global__ void inject(float* h,const T* x,const B* coeff,bool first) {
    int i=blockIdx.x*256+threadIdx.x;
    float b=float(x[(i/8192)*2048+(i%2048)]);
    float w=float(coeff[i/2048]);
    float v=__fmul_rn(b,w);
    if constexpr(std::is_same_v<T,B>)v=float(B(v));
    float sum=h[i]+v;
    h[i]=first?float(B(sum)):sum;
}
__global__ void cast(const float* x,B* y){
    int i=blockIdx.x*256+threadIdx.x;
    y[i]=B(x[i]);
}

}
// A tower result borrowed for this forward only. Its rows are contiguous BF16 on the current device.
struct Vision {
    const B* rows;
    int count;
    const int32_t* pos3;
    int end, delta;
    static bool pad(uint32_t id){return id==248056 || id==248057;}

    void check(const uint32_t* ids,int n) const {
        if(!rows || !pos3 || count<=0 || count>n || end<=0 || end>=n || delta>0 || delta<=-end)
            throw std::runtime_error("Invalid Clef vision frame");
        int matched=0,last=0;
        for(int i=0;i<n;i++){
            if(!pad(ids[i]))continue;
            if(i==0 || i+1>=n || (ids[i-1]!=ids[i] && ids[i-1]!=248053) ||
                (ids[i+1]!=ids[i] && ids[i+1]!=248054))throw std::runtime_error("Unframed image pad");
            matched++;
            last=i+1;
        }
        if(matched!=count || last!=end)throw std::runtime_error("Unmatched image rows");
        for(int i=0;i<3*end;i++)
            if(pos3[i]<0 || pos3[i]>=end+delta)throw std::runtime_error("Invalid Clef position");
    }

    // Permute the registered kernel's BF16 pairs once per record, reusing the embedding staging area.
    B* positions(Ctx& c,B* staging,int n) const {
        auto* cs=c.alloc<B>(n*64);
        full_attn::rotary<<<(n+7)/8,256>>>(cs,n);
        CUDA_TRY(cudaGetLastError());
        CUDA_TRY(cudaMemcpy(staging,cs,n*64*sizeof(B),cudaMemcpyDeviceToHost));
        B* mapped=staging+n*64;
        for(int i=0;i<n;i++){
            // Interleaved M-RoPE has 11 temporal, 11 height and 10 width frequencies.
            for(int j=0;j<32;j++){
                const int pos=i<end?pos3[i*3+j%3]:i+delta;
                std::memcpy(mapped+i*64+j*2,staging+pos*64+j*2,2*sizeof(B));
            }
        }
        CUDA_TRY(cudaMemcpy(cs,mapped,n*64*sizeof(B),cudaMemcpyHostToDevice));
        return cs;
    }

    void inject(const uint32_t* ids,B* x) const {
        int row=0;
        for(int i=0;i<end;){
            if(!pad(ids[i])){i++;continue;}
            const int begin=i;
            while(i<end && pad(ids[i]))i++;
            CUDA_TRY(cudaMemcpy(x+begin*2048,rows+row*2048,(i-begin)*4096,cudaMemcpyDeviceToDevice));
            row+=i-begin;
        }
    }
};

struct Model {
    Table table;
    Ctx c;
    std::vector<void*> owned;
    std::vector<std::pair<uintptr_t,uintptr_t>> host;
    size_t bound_bytes=0;
    bool busy=false;
    // Fast tier (clef_configure): bit 0 MXFP8 experts (own copies), 1 flash, 2 fused delta-net, 3 mix_fast, 4 MXFP4.
    uint32_t fast=0;  // bit 5 (with 0): a rank split runs the opt-in token split, not the exact gather-based split
    // The rank share the fast experts are prepared for (clef_share): rank `share` of `shares` keeps only its experts.
    int share=0, shares=1;
    std::vector<mx8::Experts> mx8=std::vector<mx8::Experts>(40);
    int* error=nullptr;
    ~Model(){
        for(auto p:owned)cudaFree(p);
        for(auto& e:mx8)for(void* p:{e.up.values,e.up.scales,e.down.values,e.down.scales})if(p)cudaFree(p);
        if(error)cudaFree(error);
    }
    // Every stream the library launches on (default and gather) ends its work before scratch is rewound or freed.
    void drain() noexcept{
        bool ok=cudaStreamSynchronize(nullptr)==cudaSuccess;
        if(c.split.stream && cudaStreamSynchronize(c.split.stream)!=cudaSuccess)ok=false;
        if(ok)return;
        const auto status=cudaDeviceSynchronize();
        if(status!=cudaSuccess){
            std::fprintf(stderr,"Clef-2 CUDA drain failed: %s\n",cudaGetErrorString(status));
            std::_Exit(1);
        }
    }
    void clear(){
        drain();
        c.rewind(0);
        busy=false;
    }
    B* forward(const uint32_t* ids,int n,Trace trace,const Vision* vision){
        if(busy)throw std::runtime_error("Clef-2 record while another runs");
        if(!ids || n<=0 || n>8192)throw Refused("Invalid Clef-2 record");
        if(vision)vision->check(ids,n);
        c.reserve((64ull<<20)+size_t(n)*(192ull<<10));
        busy=true;
        // Token split (opt-in TF_CLEF_FAST_TOKEN_SPLIT, fast experts): from layer 1, per-token work on own rows only.
        const Tokens shards=c.split.on() && (fast&1) && (fast&32) && !trace ? Tokens::of(n,c.split.rank,c.split.world) : Tokens{};
        // Mixes, output projections, shared expert, injects; layer 0 and PLE run as the exact split, so h is whole.
        const int padded=shards.on?shards.padded:n;  // records too short for four rows a rank stay exact
        auto* result=c.alloc<B>(padded*2048);
        auto* h=c.alloc<float>(n*8192);
        auto* mix32=c.alloc<float>(n*2048);
        auto* x=c.alloc<B>(padded*2048);
        auto* b=c.alloc<B>(padded*2048);
        auto* coeff=c.alloc<B>(n*4);
        // Rows this rank works on: all n, or its own shard once the split has sharded.
        bool sharded=false;
        auto first_row=[&]{return sharded?shards.row:0;};
        auto rows=[&]{return sharded?shards.rows:n;};
        auto show=[&](int layer,const char* stage,void* p,int width,bool fp32){
            if(trace)trace(layer,stage,p,int64_t(n)*width,fp32);
        };
        const Weights root{table,""};
        const auto& words=root.get("embed_tokens.weight");
        if(words.dtype!=0 || words.count!=248320ull*2048)throw std::runtime_error("Invalid embedding");
        std::vector<B> staging(n*2048);
        const B* cs=vision ? vision->positions(c,staging.data(),n) : nullptr;
        const auto start=c.mark();
        for(int i=0;i<n;i++){
            if(ids[i]>=248320)throw Refused("Token out of range");
            if(vision && Vision::pad(ids[i]))continue;
            const auto* row=static_cast<const B*>(words.ptr)+size_t(ids[i])*2048;
            if(words.location==0)std::memcpy(staging.data()+i*2048,row,4096);
            else CUDA_TRY(cudaMemcpy(staging.data()+i*2048,row,4096,cudaMemcpyDefault));
        }
        CUDA_TRY(cudaMemcpy(x,staging.data(),n*4096,cudaMemcpyHostToDevice));
        // Only the input embeddings change. Layer 1's PLE still consumes the original placeholder ids.
        if(vision)vision->inject(ids,x);
        residual::embed<<<n*32,256>>>(x,h);
        // Untraced, each block's inject folds into the next mix (bit-identical); mixes write BF16 rows, no FP32 + cast.
        const bool fold=!trace && n>=4;
        const void* pending=nullptr;
        bool pending_bf16=false, pending_first=false;
        auto launch_inject=[&](const void* out,bool bf16,bool first){
            if(bf16)residual::inject<<<n*32,256>>>(h,static_cast<const B*>(out),coeff,first);
            else residual::inject<<<n*32,256>>>(h,static_cast<const float*>(out),coeff,first);
        };
        auto inject=[&](const void* out,bool bf16,bool first){
            if(bf16)out=static_cast<const B*>(out)+size_t(first_row())*2048;
            else out=static_cast<const float*>(out)+size_t(first_row())*2048;
            if(fold){pending=out;pending_bf16=bf16;pending_first=first;}
            else launch_inject(out,bf16,first);
        };
        auto fold_mix=[&](const Weights& w,auto* out,B* inject_out,const std::string& prefix,bool first,bool gather=true){
            const bool fuse=fast&8;
            const int r0=first_row(), m=rows();
            float* hr=h+size_t(r0)*8192;
            B* cr=coeff+size_t(r0)*4;
            auto* o=out+size_t(r0)*2048;
            B* io=inject_out?cr:nullptr;
            if(pending && pending_bf16)mix(c,w,hr,o,io,m,prefix,first,static_cast<const B*>(pending),cr,pending_first,fuse);
            else if(pending)mix(c,w,hr,o,io,m,prefix,first,static_cast<const float*>(pending),cr,pending_first,fuse);
            else mix<std::remove_pointer_t<decltype(out)>,B>(c,w,hr,o,io,m,prefix,first,nullptr,nullptr,false,fuse);
            pending=nullptr;
            // Each rank needs a block's whole input: all-gather shards (token-split experts gather theirs quantized).
            if(sharded && gather)c.split.all_gather(out,size_t(shards.shard)*2048*sizeof(*out));
        };
        for(int layer=0;layer<40;layer++){
            const Weights w{table,"layers."+std::to_string(layer)+"."};
            if(layer==1){
                // Token split: PLE for own rows and the 9 before them its causal conv reads (each rank holds all h).
                const int own=shards.on?shards.row:0, mine=shards.on?shards.rows:n, halo=std::min(9,own);
                const int p0=own-halo, pn=mine+halo;
                ple_detail::gather(w,ids,staging.data(),p0+pn,p0);
                CUDA_TRY(cudaMemcpy(x,staging.data(),size_t(pn)*4096,cudaMemcpyHostToDevice));
                auto* change=c.alloc<float>(size_t(pn)*8192);
                // The PLE block reads h, so a pending inject lands first.
                if(pending)launch_inject(pending,pending_bf16,pending_first);
                pending=nullptr;
                ple_detail::apply(c,w,h+size_t(p0)*8192,x,change,pn);
                show(layer,"p",change,8192,true);
                residual::add<<<mine*32,256>>>(h+size_t(own)*8192,change+size_t(halo)*8192);
                c.rewind(start);
                sharded=shards.on;
            }
            auto project=[&](const char* prefix,const char* name,bool gather=true){
                if(layer==0){
                    fold_mix(w,x,coeff,prefix,true);
                    show(layer,name,x,2048,false);
                }else if(fold){
                    fold_mix(w,x,coeff,prefix,false,gather);
                }else{
                    mix(c,w,h,mix32,coeff,n,prefix,false);
                    show(layer,name,mix32,2048,true);
                    residual::cast<<<n*8,256>>>(mix32,x);
                }
                c.rewind(start);
            };
            // The token split's delta block gathers its input itself, alongside its own rows' projections.
            project("attn_hyper_connection.","a",!(sharded && layer%4!=3 && (fast&4)));
            if(layer%4==3)attention(c,w,x,b,n,cs,fast&2,first_row(),rows(),sharded && (fast&2)?&shards:nullptr);
            else if(fast&4)delta_fused(c,w,x,b,n,first_row(),rows(),sharded?&shards:nullptr);
            else delta(c,w,x,b,n,first_row(),rows());
            c.rewind(start);
            show(layer,"b",b,2048,false);
            inject(b,true,layer==0);
            project("mlp_hyper_connection.","m",!(layer && (fast&1) && sharded));
            if(layer && (fast&1) && sharded){
                // The token split's experts leave each rank its own rows' BF16 sum.
                moe_mx8(c,w,mx8[layer],x,b,n,error,&shards);
                inject(b,true,false);
            }else if(layer && (fast&1)){
                moe_mx8(c,w,mx8[layer],x,mix32,n,error);
                show(layer,"e",mix32,2048,true);
                inject(mix32,false,false);
                show(layer,"out",h,8192,true);
            }else if(layer){
                moe(c,w,x,mix32,n);
                show(layer,"e",mix32,2048,true);
                inject(mix32,false,false);
                show(layer,"out",h,8192,true);
            }else{
                // The token split's layer 0: each rank's experts for every row, then an all-reduce of BF16 sums.
                if((fast&1) && shards.on)moe_mx8(c,w,mx8[layer],x,b,n,error,&shards,true);
                else if(fast&1)moe_mx8(c,w,mx8[layer],x,b,n,error);
                else moe(c,w,x,b,n);
                show(layer,"e",b,2048,false);
                inject(b,true,true);
                if(trace){
                    auto* rounded=c.alloc<B>(n*8192);
                    residual::cast<<<n*32,256>>>(h,rounded);
                    show(layer,"out",rounded,8192,false);
                }
            }
            CUDA_TRY(cudaGetLastError());
            c.rewind(start);
        }
        if(fold){
            fold_mix(root,result,nullptr,"hyper_connection_mixer.",false);
        }else{
            mix(c,root,h,mix32,nullptr,n,"hyper_connection_mixer.",false);
            show(40,"f",mix32,2048,true);
            residual::cast<<<n*8,256>>>(mix32,result);
        }
        CUDA_TRY(cudaGetLastError());
        CUDA_TRY(cudaStreamSynchronize(nullptr));
        if(c.split.on())CUDA_TRY(cudaStreamSynchronize(c.split.stream));
        if(error){
            int bad=0;
            CUDA_TRY(cudaMemcpy(&bad,error,sizeof(bad),cudaMemcpyDeviceToHost));
            if(bad){
                CUDA_TRY(cudaMemset(error,0,sizeof(bad)));
                throw Refused("Non-finite Clef-2 expert logits");
            }
        }
        return result;
    }
};
// 0 done, 1 a record refused alike on every rank (Refused), -1 any other failure.
template<class Fn> static int protect(Fn fn) noexcept{
    try{fn();return 0;}
    catch(const Refused& ex){std::fprintf(stderr,"Clef-2 CUDA refused a record: %s\n",ex.what());return 1;}
    catch(const std::exception& ex){std::fprintf(stderr,"Clef-2 CUDA: %s\n",ex.what());}
    catch(...){std::fprintf(stderr,"Clef-2 CUDA failure\n");}
    return -1;
}
// 3 since the split's Gather callback takes an exchange op (token split); a server and library of other ABIs refuse.
extern "C" uint32_t clef_precision_abi() noexcept{return 3;}
extern "C" Model* clef_create() noexcept{
    Model* p=nullptr;
    protect([&]{p=new Model;});
    return p;
}
extern "C" void clef_drop(Model* m) noexcept{delete m;}
// After binding, fault the host tables (embedding, PLE n-grams) in so that no request reads them from disk.
extern "C" int clef_finish_bind(Model* m) noexcept{
    return protect([&]{
        if(!m)throw std::runtime_error("Invalid model");
        for(const auto& [lo,hi]:m->host){
            void* p=reinterpret_cast<void*>(lo);
            if(madvise(p,hi-lo,MADV_WILLNEED)!=0 || madvise(p,hi-lo,MADV_POPULATE_READ)!=0)
                std::fprintf(stderr,"Clef-2: could not prefault a host table (errno=%d)\n",errno);
        }
    });
}
// What decides this rank's arithmetic besides the code and weights; split ranks refuse to meet unless theirs agree.
struct Environment {int runtime, driver, cublas, cublaslt, major, minor, sms, l2; char device[64];};
// cublasLt comes in with cuBLAS (same release); its version is read from the loaded library, 0 when it is absent.
static int cublaslt_version(){
    int major=0;
    if(cublasGetProperty(MAJOR_VERSION,&major)!=CUBLAS_STATUS_SUCCESS)return 0;
    void* lib=dlopen(("libcublasLt.so."+std::to_string(major)).c_str(),RTLD_NOW|RTLD_NOLOAD);
    if(!lib)return 0;
    auto get=reinterpret_cast<size_t(*)()>(dlsym(lib,"cublasLtGetVersion"));
    const int version=get?int(get()):0;
    dlclose(lib);
    return version;
}
// The CUDA runtime, driver, cuBLAS and cublasLt versions and the GPU (name, compute capability, SMs, L2 bytes).
extern "C" int clef_environment(Model* m,Environment* e) noexcept{
    return protect([&]{
        if(!m||!e)throw std::runtime_error("Invalid environment query");
        *e={};
        CUDA_TRY(cudaRuntimeGetVersion(&e->runtime));
        CUDA_TRY(cudaDriverGetVersion(&e->driver));
        BLAS_TRY(cublasGetVersion(m->c.blas,&e->cublas));
        e->cublaslt=cublaslt_version();
        int device=0;
        CUDA_TRY(cudaGetDevice(&device));
        cudaDeviceProp p{};
        CUDA_TRY(cudaGetDeviceProperties(&p,device));
        e->major=p.major;
        e->minor=p.minor;
        e->sms=p.multiProcessorCount;
        e->l2=p.l2CacheSize;
        std::snprintf(e->device,sizeof(e->device),"%.*s",int(sizeof(e->device)-1),p.name);
    });
}
extern "C" void clef_clear(Model* m) noexcept{if(m)m->clear();}
// Fast tier, set before binding (0: exact): bit 0 MXFP8 experts, 1 flash, 2 fused delta-net, 3 mix_fast, 4 MXFP4.
extern "C" int clef_configure(Model* m,uint32_t fast) noexcept{
    return protect([&]{
        if(!m || !m->table.empty() || (fast&~63u) || ((fast&16) && !(fast&1)))throw std::runtime_error("Invalid Clef-2 configuration");
        m->fast=fast;  // bit 5: a rank split runs the opt-in token split (approximate), not the exact split
        if(fast&1){
            CUDA_TRY(cudaMalloc(&m->error,sizeof(int)));
            CUDA_TRY(cudaMemset(m->error,0,sizeof(int)));
        }
    });
}
// Before binding, with the fast experts: the rank split to come (clef_split), so this rank quantizes only its experts.
extern "C" int clef_share(Model* m,int rank,int world) noexcept{
    return protect([&]{
        if(!m || !m->table.empty() || (world!=1&&world!=2&&world!=4) || rank<0 || rank>=world)throw std::runtime_error("Invalid Clef-2 rank share");
        m->share=rank;  // its experts: [rank * 256 / world, (rank + 1) * 256 / world)
        m->shares=world;
    });
}
// 1 when the library keeps its own copies of the routed experts, so the engine may free the BF16 originals.
extern "C" uint32_t clef_copies_experts(Model* m) noexcept{return m && (m->fast&1)?1:0;}
// Two or four ranks split every record from here on: all bind the whole checkpoint and run the same ids in order.
constexpr uint32_t split_fast=1|2|4|8|16|32;  // fast-tier bits a split allows: kernels that know their rank's share
extern "C" int clef_split(Model* m,int rank,int world,Gather gather,void* ctx) noexcept{
    return protect([&]{
        if(!m||m->busy||(world!=2&&world!=4)||rank<0||rank>=world||!gather)throw std::runtime_error("Invalid Clef-2 rank split");
        if(m->fast&~split_fast)throw std::runtime_error("This Clef-2 fast tier setting runs on one rank");
        if((m->fast&1)&&(m->share!=rank||m->shares!=world))throw std::runtime_error("Clef-2 fast experts were prepared for another rank");
        m->c.split.open(rank,world,gather,ctx);  // `gather`: all ranks' rows whole on every rank, on the library stream
    });
}
// Reject mismatched shapes before launching any fixed-width kernels.
static void check_shape(const std::string& name,const int64_t* shape,int rank,int dtype,int loc){
    const auto dot=name.find('.',7);
    const auto key=name.rfind("layers.",0)==0?name.substr(dot+1):name;
    auto expect=[&](std::initializer_list<int64_t> dims,int type=0){
        if(dtype!=type || size_t(rank)!=dims.size() || !std::equal(dims.begin(),dims.end(),shape))
            throw std::runtime_error("Unexpected dimensions for "+name);
    };
    if(key=="embed_tokens.weight")return expect({248320,2048});
    if(key.find("ple.ple_embedding.ngram_embedding.shard_")==0)return expect({1250028,128});
    if(key=="ple.ple_embedding.layer_multipliers")return expect({3},2);
    if(key=="ple.ple_embedding.ngram_heads_vocab_sizes" || key=="ple.ple_embedding.ngram_heads_offsets")
        return expect({16},2);
    if(!loc)throw std::runtime_error("Unexpected host parameter "+name);
    if(key=="mlp.experts.gate_up_proj")return expect({256,1024,2048});
    if(key=="mlp.experts.down_proj")return expect({256,2048,512});
    if(loc==2)throw std::runtime_error("Unexpected packed parameter "+name);
    const auto sub=key.substr(key.find('.')+1);
    if(sub=="hc_norm.weight" || key=="ple.norm_conv.weight" || key=="ple.norm_key.weight" ||
       key=="ple.norm_query.weight")return expect({8192});
    if(sub=="input_mix_weight_down.weight")return expect({256,8192});
    if(sub=="input_mix_weight_up.weight")return expect({8192,256});
    if(sub=="block_inject_weight.weight")return expect({4,8192});
    if(key=="ple.key_proj.weight" || key=="linear_attn.in_proj_qkv.weight" ||
       key=="self_attn.q_proj.weight")return expect({8192,2048});
    if(key=="ple.value_proj.weight")return expect({2048,2048});
    if(key=="ple.conv1d.weight" || key=="linear_attn.conv1d.weight")return expect({8192,1,4});
    if(key=="linear_attn.A_log" || key=="linear_attn.dt_bias")return expect({32});
    if(key=="linear_attn.in_proj_a.weight" || key=="linear_attn.in_proj_b.weight")return expect({32,2048});
    if(key=="linear_attn.in_proj_z.weight")return expect({4096,2048});
    if(key=="linear_attn.norm.weight" || key=="self_attn.indexer.q_layernorm.weight" ||
       key=="self_attn.indexer.k_layernorm.weight")return expect({128});
    if(key=="linear_attn.out_proj.weight" || key=="self_attn.o_proj.weight")return expect({2048,4096});
    if(key=="self_attn.k_norm.weight" || key=="self_attn.q_norm.weight")return expect({256});
    if(key=="self_attn.indexer.index_qk_proj.weight")return expect({640,2048});
    if(key=="self_attn.k_proj.weight" || key=="self_attn.v_proj.weight" ||
       key=="mlp.shared_expert.gate_proj.weight" || key=="mlp.shared_expert.up_proj.weight")
        return expect({512,2048});
    if(key=="mlp.shared_expert.down_proj.weight")return expect({2048,512});
    if(key=="mlp.shared_expert_gate.weight")return expect({1,2048});
    if(key=="mlp.gate.weight")return expect({256,2048});
    throw std::runtime_error("Unexpected parameter "+name);
}
extern "C" int clef_bind(Model* m,const char* key,int64_t length,void* ptr,
                           const int64_t* shape,int rank,int dtype,int loc) noexcept{
    return protect([&]{
        if(!m||!key||length<=0||length>512||!ptr||!shape||rank<1||rank>4||dtype<0||dtype>3||loc<0||loc>3)
            throw std::runtime_error("Invalid checkpoint binding");
        check_shape(std::string(key,length),shape,rank,dtype,loc);
        size_t count=1;
        for(int j=0;j<rank;j++){
            if(shape[j]<=0||size_t(shape[j])>(1ull<<32)/count)throw std::runtime_error("Invalid checkpoint shape");
            count*=shape[j];
        }
        if(loc==2 && (rank!=3||shape[0]!=256||shape[1]%32||shape[2]%32||dtype!=0))
            throw std::runtime_error("Invalid expert layout");
        if(loc==3){
            size_t bytes=count*(dtype==0?2:dtype==2?8:4);
            if(m->bound_bytes+bytes>(256ull<<20))throw std::runtime_error("Auxiliary weights exceed admission");
            m->owned.push_back(nullptr);
            CUDA_TRY(cudaMalloc(&m->owned.back(),bytes));
            CUDA_TRY(cudaMemcpy(m->owned.back(),ptr,bytes,cudaMemcpyHostToDevice));
            ptr=m->owned.back();
            m->bound_bytes+=bytes;
        }
        if(loc==0){
            // Host tables are read row by row at random; clef_finish_bind faults them in.
            const long ps=sysconf(_SC_PAGESIZE);
            const uintptr_t page=ps>0?uintptr_t(ps):4096, lo=reinterpret_cast<uintptr_t>(ptr)&~(page-1);
            const size_t bytes=count*(dtype==0?2:dtype==2?8:4);
            m->host.push_back({lo,(reinterpret_cast<uintptr_t>(ptr)+bytes+page-1)&~(page-1)});
        }
        const std::string name(key,length);
        const bool up=name.size()>24 && name.compare(name.size()-24,24,"mlp.experts.gate_up_proj")==0;
        const bool down=name.size()>21 && name.compare(name.size()-21,21,"mlp.experts.down_proj")==0;
        if((m->fast&1) && (up||down)){
            // The fast tier quantizes the routed experts now; the BF16 originals are not used again.
            const int layer=std::stoi(name.substr(7));
            if(layer<0 || layer>=40)throw std::runtime_error("Invalid expert layer");
            auto& e=m->mx8[layer];
            e.w4=m->fast&16;
            e.first=m->share*256/m->shares;
            e.count=256/m->shares;
            if(up)mx8_prepare(static_cast<const B*>(ptr),loc==2,1024,2048,true,e.up,e.w4,e.first,e.count);
            else mx8_prepare(static_cast<const B*>(ptr),loc==2,2048,512,false,e.down,e.w4,e.first,e.count);
            ptr=nullptr;
        }
        if(!m->table.emplace(name,Entry{ptr,loc==2,dtype,loc,count}).second)
            throw std::runtime_error("Duplicate parameter");
    });
}
// 0 with the rows in *out; 1 when every rank refuses the record alike (the ranks go on); -1 on any other failure.
static int run(Model* m,const uint32_t* ids,int64_t n,void** out,Trace trace,const Vision* vision) noexcept{
    return protect([&]{
        if(!m||!out||m->busy)throw std::runtime_error("Invalid record");
        if(!ids||n<1||n>8192)throw Refused("Invalid record");
        *out=nullptr;
        try{
            *out=m->forward(ids,int(n),trace,vision);
        }catch(const Refused&){
            // A refusal meets every rank at one exchange: every stream drains (the gather stream too) before reuse.
            if(m->busy)m->drain();
            throw;
        }catch(...){
            // A split's failure may leave an exchange wedged: Zig ends every rank (fail-fast), never reusing scratch.
            if(m->busy && !m->c.split.on())m->drain();
            throw;
        }
    });
}
extern "C" int clef_forward(Model* m,const uint32_t* ids,int64_t n,void** out,Trace trace) noexcept{
    return run(m,ids,n,out,trace,nullptr);
}
extern "C" int clef_forward_vision_v1(Model* m,const uint32_t* ids,int64_t n,void** out,Trace trace,
        const B* rows,int count,const int32_t* pos3,int end,int delta) noexcept{
    const Vision vision{rows,count,pos3,end,delta};
    return run(m,ids,n,out,trace,&vision);
}
}
