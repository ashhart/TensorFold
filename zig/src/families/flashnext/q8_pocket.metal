#define PK_MAP 0
#define PK_X 1
#define PK_NATIVE 1
// Narrow specialization for the two-head kernel, one group per partition.
#include <metal_stdlib>
using namespace metal;
inline float scale_add(float a,float x,float w){
    #pragma clang fp contract(off)
    return a+x*w;
}
inline uint slot(uint d) {
#if PK_MAP == 1
    return (d%8)*32+d/8;
#elif PK_MAP == 2
    return (d%8)*32+((d/8)^((d%8)*4));
#elif PK_MAP == 3
    return d^((d/32)%8);
#else
    return d;
#endif
}
kernel void pocket(
    const device bfloat *Q [[buffer(0)]], const device bfloat *K [[buffer(1)]],
    constant int *shape [[buffer(2)]], const device bfloat *V [[buffer(3)]],
    const device int *ID [[buffer(4)]], constant int *stride [[buffer(5)]],
    const device int *counts [[buffer(6)]], const device int *sparse [[buffer(7)]],
    constant float *scale [[buffer(8)]], device float *PO [[buffer(9)]],
    device float *PM [[buffer(10)]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]) {
    constexpr uint H=16,P=16,D=256,A=2;
#if PK_NATIVE
    const uint r=group.y,h=group.x*2,part=group.z;
#else
    const uint r=group.y,h=group.x/16*2,part=group.x%16;
#endif
    const uint n=counts[r],lo=part*n/16,hi=(part+1)*n/16;
    const size_t base=size_t(h/8)*uint(shape[2])*D+lane*8;
    const device int* ids=ID+size_t(r)*stride[1];
    const bool indexed=sparse[r]!=0;
    float q[2][8],o[2][8]={};
    float2 m=float2(-INFINITY),l=float2(0);
    for(uint a=0;a<2;a++)
        for(uint i=0;i<8;i++)q[a][i]=scale[0]*float(Q[(r*H+h+a)*D+lane*8+i]);
    for(uint j=lo+sg;j<hi;j+=8) {
        size_t pos=base+size_t(indexed?uint(ids[j]):j)*D;
        float2 sc=float2(0);
        for(uint i=0;i<8;i++)sc=fma(float2(q[0][i],q[1][i]),float2(float(K[pos+i])),sc);
        sc=simd_sum(sc);
        float2 top=metal::max(m,sc);
        float2 f=metal::exp(m-top),e=metal::exp(sc-top);
        l=fma(l,f,e);
        for(uint i=0;i<8;i++) {
            float v=float(V[pos+i]);
            for(uint a=0;a<2;a++)o[a][i]=fma(e[a],v,o[a][i]*f[a]);
        }
        m=top;
    }
    threadgroup float tile[A][8][D];
    threadgroup float2 maxes[8],sums[8];
    if(lane==0){maxes[sg]=m;sums[sg]=l;}
    for(uint i=0;i<8;i++)
        for(uint a=0;a<2;a++)tile[a][sg][slot(lane*8+i)]=o[a][i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d=sg*32+lane;
    const size_t at=((size_t(r)*H+h)*P+part);
    float2 top=float2(-INFINITY),total=float2(0),acc=float2(0);
#if PK_X
    float2 mt=lane<8?maxes[lane]:float2(-INFINITY);
    top=simd_max(mt);
    float2 weight=select(metal::exp(mt-top),float2(0),mt==-INFINITY);
#else
    for(uint t=0;t<8;t++)top=metal::max(top,maxes[t]);
#endif
    #pragma clang loop unroll(full)
    for(uint t=0;t<8;t++) {
#if PK_X
        float2 w=simd_shuffle(weight,t);
#else
        float2 w=select(metal::exp(maxes[t]-top),float2(0),maxes[t]==-INFINITY);
#endif
        for(uint a=0;a<2;a++) {
            acc[a]=scale_add(acc[a],tile[a][t][slot(d)],w[a]);
            total[a]=scale_add(total[a],sums[t][a],w[a]);
        }
    }
    for(uint a=0;a<2;a++){
        PO[(at+a*P)*D+d]=acc[a];
        if(!d){ PM[(at+a*P)*2]=top[a]; PM[(at+a*P)*2+1]=total[a]; }
    }
}


// Audit one partition per SIMD group, counting even positions rejected by Q8.
kernel void pocket_compare(const device uint *ref [[buffer(0)]], const device uint *ms [[buffer(1)]],
    const device uint *y [[buffer(2)]], const device uint *ys [[buffer(3)]],
    device atomic_uint *stats [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]], uint part [[threadgroup_position_in_grid]]) {
    uint wrong = 0;
    for(uint i=0;i<256;i+=32) {
        uint j=part*256+i+lane;
        wrong+=ref[j]!=y[j];
    }
    if(lane<2)wrong+=ms[part*2+lane]!=ys[part*2+lane];
    uint total=simd_sum(wrong);
    if(!lane) {
        atomic_fetch_add_explicit(stats,1,memory_order_relaxed);
        if(total)atomic_fetch_add_explicit(stats+1,total,memory_order_relaxed);
    }
}
