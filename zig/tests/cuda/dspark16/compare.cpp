template<class T>
int differs(const T* a,const T* b,size_t n,const char* label) {
    std::vector<unsigned char> x(n*sizeof(T)),y(n*sizeof(T));
    ck(cudaMemcpy(x.data(),a,x.size(),cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(y.data(),b,y.size(),cudaMemcpyDeviceToHost));
    size_t cnt=0;
    for(size_t i=0;i<n;++i)if(memcmp(x.data()+i*sizeof(T),y.data()+i*sizeof(T),sizeof(T)))++cnt;
    if(cnt)printf("mismatch %s=%zu/%zu\n",label,cnt,n);
    return cnt;
}
int main(int argc,char** argv) try {
    if(argc==1)return workspace();
    if(argc!=2)return 2;
    cudaStream_t s,aux;
    cudaEvent_t fork,join;
    ck(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
    ck(cudaStreamCreateWithFlags(&aux,cudaStreamNonBlocking));
    ck(cudaEventCreateWithFlags(&fork,cudaEventDisableTiming));
    ck(cudaEventCreateWithFlags(&join,cudaEventDisableTiming));
    auto taps=(B*)init(768*10240,1.f),hc=(B*)init(768*8192,1.f),emb=(B*)init(4096,.025f);
    int tok[16]={};
    for(int i=1;i<16;i++)tok[i]=1;
    int *dtok;ck(cudaMalloc(&dtok,sizeof tok));ck(cudaMemcpy(dtok,tok,sizeof tok,cudaMemcpyHostToDevice));
    Work* r;
    ck(cudaMalloc(&r,sizeof(Work)));
    int mismatches=0,cases=0,total_ids=0;
    {
      DS p;p.open(argv[1],s);
      Work *d=p.d;
      expect(p.w.total_gpu_bytes==2894383616ULL, "weight size");
      std::unique_ptr<void, decltype(&ds16_close)> other(ds16_fork(&p), &ds16_close);
      ok(!other);
      ck(cudaMemsetAsync(d,0,sizeof(Work),s));
      ck(cudaMemsetAsync(r,0,sizeof(Work),s));
      oracle::Ref ref{p.w,r,p.lt,s,aux,fork,join,taps,hc,dtok,{emb}};
      int pos=0;
      for(int n: {0,1,7,16,17,24,25,128,768,768,768,1}){
        if(n){
          p.absorb(pos,n,taps,hc);
          ref.enqueue_drafter_store_ctx_kv(n,pos);
          pos+=n;
          ck(cudaStreamSynchronize(s));
          mismatches+=differs(d->k[0],r->k[0],5*R*256,"K");
          mismatches+=differs(d->v[0],r->v[0],5*R*256,"V");
        }
        for(int block:{2,3,5,8,12,16}){
          int hist[5]={198,892+pos,100,210+block,112};
          int out[16]={};
          p.propose(pos,block,hist,emb,emb+W,out);
          tf_ds16_set_pos<<<1,1,0,s>>>(r->pos,pos,0);
          ck(cudaMemcpyAsync(r->initial,hist,sizeof hist,cudaMemcpyHostToDevice,s));
          ref.enqueue_drafter_step(block,0,0,0,0,0,nullptr,nullptr,nullptr,false,1,1,0);
          ck(cudaStreamSynchronize(s));
          if(getenv("DS16_NEGATIVE_CONTROL") && !cases) ck(cudaMemset(r->tokens,0xff,sizeof(int)));
          int errs=0;
          errs+=differs(d->norm,r->norm,block*W,"norm");
          errs+=differs(d->lm,r->lm,(block-1)*V,"lm");
          errs+=differs(d->vec,r->vec,256,"Markov");
          errs+=differs(d->tokens,r->tokens,block-1,"tokens");
          errs+=differs(d->ids,r->ids,16*(block-1),"top16");
          if(errs)printf("at pos=%d block=%d\n",pos,block);
          mismatches+=errs;
          total_ids+=block-1;cases++;
        }
        printf("absorbed %d, pos %d: cumulative mismatches=%d\n",n,pos,mismatches);
      }
      int first[15],second[15],repeated[15],hist[5]={198,100,892,210,112};
      ok(ds16_propose(&p,pos,16,hist,emb,emb+W,first));
      ok(ds16_reset(other.get(),1048576-64));
      ok(ds16_absorb(other.get(),1048576-64,24,taps,hc));
      ok(ds16_propose(other.get(),1048576-40,16,hist,emb,emb+W,second));
      ok(ds16_propose(&p,pos,16,hist,emb,emb+W,repeated));
      expect(!memcmp(first,repeated,sizeof first),"interleaved proposal changed the other lane");
      expect(memcmp(first,second,sizeof first),"context-independent output");
      if(!getenv("DS16_NEGATIVE_CONTROL")) expect(cases==72 && total_ids==480,"missing coverage");
    }
    ck(cudaFree(taps));ck(cudaFree(hc));ck(cudaFree(emb));ck(cudaFree(r));ck(cudaFree(dtok));
    ck(cudaEventDestroy(fork));ck(cudaEventDestroy(join));ck(cudaStreamDestroy(aux));ck(cudaStreamDestroy(s));
    printf("cases=%d tokens=%d mismatches=%d\n",cases,total_ids,mismatches);
    return !!mismatches;
} catch(const std::exception& e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
