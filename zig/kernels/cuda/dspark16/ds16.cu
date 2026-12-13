// Forward scheduling adapted from ALDRISE Engine V5.9.2, src/q4_engine.cu.

// Copyright 2026 Aldridge Research in Intelligent Systems Engineering (ALDRISE).

// SPDX-License-Identifier: Apache-2.0
#include "ds16.h"
#include <cerrno>
#include <stdexcept>
#include <memory>
#include <sys/stat.h>
#include <cublas_v2.h>
#include "q4_arch_kernels.cuh"
namespace {
using namespace q4_eng;
using B = __nv_bfloat16;
using H = __half2;
constexpr int R = ENG_DR_RING_CAP;
constexpr int S = ENG_DR_ATTN_SPLIT_K;
constexpr int W = 2048;
constexpr int V = 32768;
constexpr int Max = 16;
constexpr int Context = 1048576;
thread_local char message[512];
void require(bool valid, const char* why) { if (!valid) throw std::runtime_error(why); }
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void blas(cublasStatus_t e) { if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(e)); }
void remember(const std::exception& e) { snprintf(message,sizeof message,"%s",e.what()); }
void size_check(const std::string& path, const char* name, off_t bytes) {
    struct stat st{};
    require(!stat((path+"/"+name).c_str(),&st) && S_ISREG(st.st_mode) && st.st_size==bytes, name);
}
}

extern "C" __global__ void tf_ds16_fill_embeddings(const B* a, const B* m, B* out) {
    int i=threadIdx.x;
    reinterpret_cast<uint4*>(out+blockIdx.x*W)[i]=reinterpret_cast<const uint4*>(blockIdx.x ? m : a)[i];
}
extern "C" __global__ void tf_ds16_set_pos(int* to,int p,int first) { to[0]=p; to[1]=first; }

namespace {
struct Work {
    B k[5][R*256],v[5][R*256];
    B fc[768*W],hc[768*W],qkv[768*512];
    B x[Max*W],norm[Max*W],conv[Max*W],dyn[Max*512],out[Max*W];
    B q[Max*W],kb[Max*256],vb[Max*256],gu[Max*12288],lm[Max*V];
    H h[Max*1024], attn[Max*1024], act[Max*3072], prerot[24*5120];
    float sk3[3*Max*W],scale[Max],part_o[Max*16*S*128],part_m[Max*16*S],part_l[Max*16*S];
    float hp[Max*256],q34[Max*64],q56[Max*64],esc[4];
    alignas(16) int8_t vec[256];
    int pos[2],initial[5],history[5],bids[128*8],ids[Max*16],selected[Max],tokens[Max],qi[Max*32],ql[Max];
    float bvals[128*8],bmax[128],bsum[128],lp[Max*16],top1[Max];
    double qp[Max*32];
};
struct Shared {
    DrafterModelWeights w{};
    ~Shared(){ w.free_all(); }
};
struct DS {
    std::shared_ptr<Shared> shared;
    DrafterModelWeights& w;
    explicit DS(std::shared_ptr<Shared> shared_ = std::make_shared<Shared>())
        : shared(std::move(shared_)), w(shared->w) {}
    Work* d=nullptr;
    cudaStream_t stream=nullptr;
    DynLtFp8 lt{};
    int lo=0,end=0;
    ~DS(){
        if(d) {cudaStreamSynchronize(stream);cudaFree(d);}
        lt.destroy_cache();
        if(lt.ws)cudaFree(lt.ws);
        if(lt.lt)cublasLtDestroy(lt.lt);
    }
    void open(const char* dir, void* st){
        require(st, "missing DSpark CUDA stream");
        require(dir && *dir, "missing drafter folder");
        struct stat info{};
        require(stat((std::string(dir)+"/model.safetensors.index.json").c_str(), &info) != 0 && errno==ENOENT,
            "unexpected DSpark-16 shard index");
        size_check(dir,"config.json",4896);
        size_check(dir,"model.safetensors",2996204552LL);
        size_check(dir,"q4_dspark16_3bit_had32.bin",138447520);
        size_check(dir,"q4_dspark16_markov_int8.bin",8519704);
        size_check(dir,"vocab_q4_dspark_32768.bin",131072);
        int device;
        cudaDeviceProp gpu{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&gpu, device));
        require(gpu.major==12 && gpu.minor==1, "DSpark-16 requires sm_121");
        require(load_dspark16_weights(dir,w,false,8,""),"DSpark-16 weight loading failed");
        require(w.is_dspark16 && w.draft_vocab_size==V && w.markov_vocab_size==V &&
            w.num_layers==5 && w.block_size==16 && w.mask_token_id==248077 &&
            w.sliding_window==2048 && w.selector_rank==256 && w.has_engram56 &&
            w.fc_hc4_w && w.fc_hc4_q3 && w.weights_3bit,"unexpected drafter profile");
        int map[V];
        check(cudaMemcpy(map,w.d_sub_ids,sizeof map,cudaMemcpyDeviceToHost));
        for(int i:map) require(i>=0 && i<248320,"invalid sub-vocabulary map");
        init(static_cast<cudaStream_t>(st));
    }
    void init(cudaStream_t owner){
        stream = owner;
        check(cudaMalloc(&d,sizeof(Work)));
        blas(cublasLtCreate(&lt.lt));
        lt.ws_bytes=32ull*1024*1024;
        check(cudaMalloc(&lt.ws,lt.ws_bytes));

    }
    void gemm(const B* x,const B* matrix,B* out,int m,int n,int k){
        lt.run_bf16(matrix,x,out,m,n,k,stream);
    }
    void absorb(int base,int n,const B* taps,const B* hc4){
        require(n>0&&n<=768&&base>=0&&base<=Context-n&&taps&&hc4,"invalid absorb geometry");
        if(base!=end) lo=base;
        tf_ds16_set_pos<<<1,1,0,stream>>>(d->pos,base,lo);
        if(n<=24) {
            launch_had32_prerot(taps,d->prerot,n,10240,stream);
            launch_dense_3bit_had32_bf16(d->prerot,w.fc_w_q3,w.fc_w_s3,d->fc,n,W,10240,W,W,
                w.fc_w_ws2_3b,w.fc_w_ws2_3b,w.fc_w_ws2_3b,stream);
            launch_had32_prerot(hc4,d->prerot,n,8192,stream);
            launch_dense_3bit_had32_bf16(d->prerot,w.fc_hc4_q3,w.fc_hc4_s3,d->hc,n,W,8192,W,W,
                w.fc_hc4_ws2_3b,w.fc_hc4_ws2_3b,w.fc_hc4_ws2_3b,stream);
        } else {
            gemm(taps,w.fc_w,d->fc,n,W,10240);
            gemm(hc4,w.fc_hc4_w,d->hc,n,W,8192);
        }
        q4_dspark_add_bf16_k<<<n,256,0,stream>>>(d->fc,d->hc,int64_t(n)*W);
        rmsnorm_h2048_k<<<n,256,0,stream>>>(d->fc,w.hidden_norm_w,d->fc,nullptr,n,1.e-6f,0.f,1.f);
        if(n<=24)launch_had32_prerot(d->fc,d->prerot,n,W,stream);
        for(int i=0;i<5;i++){
            auto& l=w.layers[i];
            if(n<=24) launch_dense_3bit_had32_bf16(d->prerot,l.w_qkv_q3+64*16*3*32,
                l.w_qkv_s3+64*16*32,d->qkv,n,512,W,512,512,
                l.w_qkv_ws2_3b,l.w_qkv_ws2_3b,l.w_qkv_ws2_3b,stream);
            else gemm(d->fc,l.w_qkv+W*W,d->qkv,n,512,W);
            q4_draft_prep_qkv_rope_bf16_ring_k<<<dim3(n,2),128,0,stream>>>(d->qkv,l.q_norm_w,
                l.k_norm_w,nullptr,d->k[i],d->v[i],d->pos,n,16,2,R,1,0);
        }
        check(cudaGetLastError());
        end=base+n;
        lo=std::max(lo,end-(R-1));
    }
    void prepare(int n,B* proj,B* kernel) {
        dflash2_conv_proj_k<<<512,128,0,stream>>>(d->norm,proj,d->dyn,n);
        dflash2_conv_prepare_k<<<n,256,0,stream>>>(d->norm,kernel,d->dyn,d->conv,nullptr,d->h,d->scale,n,2);
    }
    void finish(int n,B* kernel,B* norm) {
        dflash2_conv_finish_res_norm_k<<<n,256,0,stream>>>(d->out,d->sk3,kernel,d->dyn,d->x,norm,d->norm,n,1.e-6f);
    }
    void forward(int n,const B* anchor,const B* mask) {
        tf_ds16_fill_embeddings<<<n,256,0,stream>>>(anchor,mask,d->x);
        rmsnorm_h2048_k<<<n,256,0,stream>>>(d->x,w.layers[0].input_ln_w,d->norm,nullptr,n,1.e-6f,0.f,1.f);
        for(int i=0;i<5;i++){
            auto& l=w.layers[i];
            prepare(n,l.attn_conv_proj,l.attn_conv_base);
            launch_dense_3bit_had32_bf16(d->h,l.w_qkv_q3,l.w_qkv_s3,d->qkv,n,2560,W,2560,2560,
                l.w_qkv_ws2_3b,l.w_qkv_ws2_3b,l.w_qkv_ws2_3b,stream,d->scale);
            q4_draft_prep_qkv_rope_bf16_ring_k<<<dim3(n,18),128,0,stream>>>(d->qkv,l.q_norm_w,l.k_norm_w,
                d->q,d->kb,d->vb,d->pos,n,16,2,16,0,0);
            q4_draft_attn_bf16_splitk_gqa8_ring_k<<<dim3(S,2,(n+7)/8),256,0,stream>>>(
                d->q,d->k[i],d->v[i],d->kb,d->vb,d->part_o,d->part_m,d->part_l,d->pos,n,16,2,R,1,S);
            draft_attn_fp8_merge_k<<<dim3(n,16),32,0,stream>>>(d->part_o,d->part_m,d->part_l,nullptr,nullptr,16,d->attn,S);
            launch_dense_3bit_had32_bf16(d->attn,l.w_o_q3,l.w_o_s3,d->out,n,W,W,W,W,
                l.w_o_ws2_3b,l.w_o_ws2_3b,l.w_o_ws2_3b,stream,nullptr,d->sk3);
            finish(n,l.attn_conv_base,l.post_attn_ln_w);
            prepare(n,l.mlp_conv_proj,l.mlp_conv_base);
            launch_dense_3bit_had32_bf16(d->h,l.w_gu_q3,l.w_gu_s3,d->gu,n,12288,W,6144,12288,
                l.w_gu_ws2_3b[0],l.w_gu_ws2_3b[1],l.w_gu_ws2_3b[1],stream,d->scale);
            draft_swiglu_bf16_k<<<n*24,256,0,stream>>>(d->gu,nullptr,nullptr,n,6144,d->act);
            launch_dense_3bit_had32_bf16(d->act,l.w_dn_q3,l.w_dn_s3,d->out,n,W,6144,W,W,
                l.w_dn_ws2_3b,l.w_dn_ws2_3b,l.w_dn_ws2_3b,stream,nullptr,d->sk3);
            finish(n,l.mlp_conv_base,i==4?w.norm_w:w.layers[i+1].input_ln_w);
        }
    }
    void score(int count) {
        auto hidden=d->norm+W;
        if(count>=2)prescale_bf16_to_h2_k<<<count,256,0,stream>>>(hidden,d->h,d->scale,count,W);
        q4_dspark_prep_slot_projs_k<<<dim3(count,384),128,0,stream>>>(hidden,w.sel_hidden_proj,
            w.eng_q_proj,w.eng_q_proj_56,d->hp,d->q34,d->q56,count);
        launch_dense_nvfp4_u4_bf16(hidden,w.lm32k_q,w.lm32k_s,d->lm,count,V,W,V,V,
            w.lm32k_ws2,w.lm32k_ws2,w.lm32k_ws2,stream,count>=2?d->h:nullptr,count>=2?d->scale:nullptr);
        auto t=w.eng_tables;
        for(int j=0;j<count;j++){
            q4_dspark_engram56_markov_vec_k<<<1,256,0,stream>>>(d->hp,d->q34,d->q56,w.sel_pred_cb,
                t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7],w.eng_k_proj,w.eng_k_proj_56,
                w.eng_gate_scale,w.eng_gate_bias,w.eng_gate_scale_56,w.eng_gate_bias_56,
                w.engram_slots_34,w.engram_slots_56,d->initial,d->history,d->vec,d->esc,j);
            q4_dspark_dp4a_score_topk_k<<<128,256,0,stream>>>(d->lm,w.sel_succ_i8,w.sel_succ_sc,
                d->vec,d->esc,d->bids,d->bvals,d->bmax,d->bsum,j,V,1.f,V,0.f);
            q4_dspark_topk_reduce_k<<<1,128,0,stream>>>(nullptr,d->bids,d->bvals,d->bmax,d->bsum,
                w.d_sub_ids,d->history,d->ids,nullptr,d->lp,d->selected,d->tokens,
                d->qi,d->qp,d->ql,d->top1,j,16,0.f,1,1.f,0);
        }
    }
    void propose(int base,int n,const int* hist,const B* a,const B* m,int* out){
        require(n>=2&&n<=16&&base>=0&&base<=Context-n&&hist&&a&&m&&out,"invalid proposal parameters");
        for(int i=0;i<5;i++)require(hist[i]>=0&&hist[i]<248320,"invalid history ID");
        if(base!=end) lo=end=base;
        tf_ds16_set_pos<<<1,1,0,stream>>>(d->pos,base,lo);
        check(cudaMemcpyAsync(d->initial,hist,5*sizeof(int),cudaMemcpyHostToDevice,stream));
        forward(n,a,m);
        score(n-1);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(out,d->tokens,(n-1)*sizeof(int),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        for(int j=0;j<n-1;j++) require(out[j]>=0 && out[j]<248320,"out-of-range proposal");
    }
};
template<class F> int dispatch(void* handle,F f){
    try { message[0]=0; require(handle,"null DSpark handle"); f(*static_cast<DS*>(handle));return 0; }
    catch(const std::exception& e){ remember(e);return -1; }
}
}
extern "C" void* ds16_open(const char* dir,void* stream) {
    try {message[0]=0;auto h=std::make_unique<DS>();h->open(dir,stream);return h.release();}
    catch(const std::exception& e){ remember(e);return nullptr; }
}
extern "C" void* ds16_fork(void* h) {
    try {
        message[0]=0;
        require(h, "null DSpark handle");
        DS& owner=*static_cast<DS*>(h);
        auto lane=std::make_unique<DS>(owner.shared);
        lane->init(owner.stream);
        return lane.release();
    } catch(const std::exception& e){remember(e);return nullptr;}
}
extern "C" int ds16_reset(void* h,int next) {
    return dispatch(h,[&](DS& s){require(next>=0&&next<=Context,"invalid start");s.lo=s.end=next;});
}
extern "C" int ds16_absorb(void* h,int base,int n,const void* taps,const void* hc4) {
    return dispatch(h,[&](DS& s){s.absorb(base,n,static_cast<const B*>(taps),static_cast<const B*>(hc4));});
}
extern "C" int ds16_propose(void* h,int p,int b,const int* hist,const void* a,const void* m,int* out){
    return dispatch(h,[&](DS& s){s.propose(p,b,hist,static_cast<const B*>(a),static_cast<const B*>(m),out);});
}
extern "C" void ds16_close(void* h){delete static_cast<DS*>(h);}
extern "C" const char* ds16_error(void){return message;}
