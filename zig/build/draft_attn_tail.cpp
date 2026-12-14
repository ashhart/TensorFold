extern "C" int tf_attn_host_contract() {
    constexpr int W=4096,window=2048,chunks=9,streams=2;
    const int counts[]={8,16}; const int positions[]={0,63,255,2047,4100}; const int kvs[]={1,2,8};
    int cases=0;
    for(int kv:kvs)for(int B:counts)for(int position:positions) {
        const int heads=4*kv;
        const int rows=B*streams,slots=rows*heads*chunks;
        auto* ring=(bfloat*)malloc(2*W*kv*HD*2*streams);
        auto* q=(bfloat*)malloc(rows*heads*HD*2);
        auto* kb=(bfloat*)malloc(rows*kv*HD*2);auto* vb=(bfloat*)malloc(rows*kv*HD*2);
        auto* old=(float*)malloc((size_t)slots*(HD+2)*4);auto* now=(float*)malloc((size_t)slots*(HD+2)*4);
        for(int i=0;i<2*W*kv*HD*streams;++i)ring[i]=bfloat(float((i*17)%71-35)*0.015625f);
        for(int i=0;i<rows*heads*HD;++i)q[i]=bfloat(float((i*29)%89-44)*0.03125f);
        for(int i=0;i<rows*kv*HD;++i){kb[i]=bfloat(float((i*7)%59-29)*0.03125f);vb[i]=bfloat(float((i*13)%41-20)*0.0625f);}
        DraftSegment sg[2]={{(unsigned long long)ring,position>2048?position-2048:0,position},{(unsigned long long)(ring+2*W*kv*HD),position>1024?position-1024:0,position}};
        memset(old,0x5a,(size_t)slots*(HD+2)*4);memset(now,0x5a,(size_t)slots*(HD+2)*4);
        for(int row=0;row<rows;++row)for(int h=0;h<heads;++h)for(int ck=0;ck<chunks;++ck){
            blockIdx={(uint)row,(uint)h,(uint)ck};Task tasks[128];
            for(int t=0;t<128;++t){cpu_lane=t;tasks[t]=tf_q35d_attn_partial(q,kb,vb,sg,B,heads,kv,W,window,0,chunks,0,old,old+slots,old+2*slots);}run_tasks(tasks,128);
        }
        for(int g=0;g<rows/4;++g)for(int kh=0;kh<kv;++kh)for(int ck=0;ck<chunks;++ck){
            blockIdx={(uint)g,(uint)kh,(uint)ck};Task tasks[256];
            for(int t=0;t<256;++t){cpu_lane=t;tasks[t]=tf_q35d_kv::partial64<4>(q,kb,vb,sg,B,heads,kv,W,window,0,chunks,now,now+slots,now+2*slots);}run_tasks(tasks,256);
        }
        for(int slot=0;slot<slots;++slot){
            if(memcmp(old+slot,now+slot,4)||memcmp(old+slots+slot,now+slots+slot,4))return -1;
            if(old[slots+slot]>0 && memcmp(old+2*slots+slot*HD,now+2*slots+slot*HD,HD*4))return -2;
        }
        ((unsigned*)now)[0]^=1;if(!memcmp(old,now,(size_t)slots*(HD+2)*4))return -3;
        free(ring);free(q);free(kb);free(vb);free(old);free(now);++cases;
    }
    return cases;
}
