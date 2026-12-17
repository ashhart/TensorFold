// Coarse vocabulary search on M4; every token able to make the cut is rescored by the original Q8 target.
#include <metal_stdlib>
using namespace metal;
constant constexpr uint SV_N=248320, SV_K=2048, SV_BIN=512, SV_PARTS=SV_N/SV_BIN;
#ifndef SV_ROWS
#define SV_ROWS 3
#endif
#ifndef SV_TILES
#define SV_TILES 2
#endif
#ifndef SV_CUT
#define SV_CUT 20
#endif
#define SV_FULL _Pragma("clang loop unroll(full)")

inline float sv_exact(const device bfloat* x,const device uchar* w,const device bfloat *s,
                      const device bfloat *b,uint id,uint lane){
    float acc=0;
    for(uint i=lane*8;i<SV_K;i+=256){
        uint2 a=*(const device uint2*)(w+id*SV_K+i);
        float sum=0, dot=0;
        SV_FULL
        for(uint j=0;j<8;j++){
            float v=float(x[i+j]);
            sum+=v;
            uint q=(a[j/4]>>((j%4)*8))&255;
            dot=fma(as_type<float>(0x4b000000u|q)-8388608.0f,v,dot);
        }
        uint ix=id*32+i/64;
        acc+=fma(float(s[ix]),dot,float(b[ix])*sum);
    }
    return float(bfloat(simd_sum(acc)));
}

// Append to sv_exact. All costs, including rescoring, are on the draft side.
kernel void om_axes(const device bfloat4 *x [[buffer(0)]], const device half4 *w [[buffer(1)]],
    device float4 *q [[buffer(2)]],uint i [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint r=i/32;
    float sum=0;
    for(uint k=l;k<512;k+=32)
        sum+=dot(float4(x[k]),float4(w[r*512+k]));
    float value=simd_sum(sum);
    if(!l)((device float*)q)[r]=value;
}
template<uint K>
inline void coarse(const device float4 *x,const device ushort *w,const device half2 *aff,
    device float *z,uint t,uint l){
    uint row=t/32;
    float v=0;
    #pragma unroll
    for(uint j=0;j<K/128;j++){
        uint i=j*32+l;
        ushort q=w[row*(K/4)+i];
        float4 val=float4(ushort4(q,q>>4,q>>8,q>>12)&ushort4(15));
        float2 sb=float2(aff[row*(K/64)+i/16]);
        v+=dot(x[i],fma(val,sb.x,sb.y));
    }
    float total=simd_sum(v);
    if(!l)z[row]=total;
}
#define OM_MATRIX(NAME,WIDTH) \
kernel void NAME(const device float4 *x [[buffer(0)]],const device ushort *w [[buffer(1)]], \
    const device half2 *aff [[buffer(2)]],device float *z [[buffer(3)]], \
    uint t [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){coarse<WIDTH>(x,w,aff,z,t,l);}
OM_MATRIX(om_128,128)
OM_MATRIX(om_256,256)
OM_MATRIX(om_512,512)

kernel void om_pick(const device bfloat *x [[buffer(0)]],const device uchar *w [[buffer(1)]],
    const device bfloat *s [[buffer(2)]],const device bfloat *b [[buffer(3)]],
    const device float *est [[buffer(4)]],constant uint &bins [[buffer(5)]],
    device uint *ids [[buffer(6)]],device bfloat *scores [[buffer(7)]],
    uint t [[thread_position_in_grid]],uint l [[thread_index_in_simdgroup]]){
    uint r=t/32;
    float v=-INFINITY;
    uint id=r;
    for(uint j=r+bins*l;j<SV_N;j+=32*bins){
        float a=est[j];
        if(a>v){v=a;id=j;}
    }
    float best=simd_max(v);
    id=simd_min(v==best?id:0xffffffff);
    float score=sv_exact(x,w,s,b,id,l);
    if(!l){ids[r]=id;scores[r]=bfloat(score);}
}

// Diagnostic only. One vote per candidate and per draft draw.
kernel void om_check(const device uint *ids [[buffer(0)]],const device bfloat *scores [[buffer(1)]],
    const device bfloat *ref [[buffer(2)]],const device uint *word [[buffer(3)]],
    const device uint *dense [[buffer(4)]],device atomic_uint *stats [[buffer(5)]],
    uint t [[thread_position_in_grid]],uint n [[threads_per_grid]]){
    uint id=ids[t];
    bool invalid=id>=SV_N || id%n!=t || scores[t]!=ref[id];
    if(invalid)atomic_fetch_add_explicit(stats,1,memory_order_relaxed);
    if(*dense==id)atomic_fetch_add_explicit(stats+1,1,memory_order_relaxed);
    if(!t)atomic_fetch_add_explicit(stats+3,1,memory_order_relaxed);
    if(!t && *dense==*word)atomic_fetch_add_explicit(stats+2,1,memory_order_relaxed);
}
// A lane takes 16 contiguous Q4 codes; aligned lane groups reduce a 64-, 128- or 256-coordinate score with a butterfly.
template<uint K>
inline void compact_dot(const device float4 *query, const device uint2 *words,
                        const device half2 *params, device float *scores,uint t){
    constexpr uint L=K/16;
    uint row=t/L, lane=t%L;
    float2 affine=float2(params[t/4]);
    uint2 packed=words[t];
    float sum=0;
    #pragma unroll
    for(uint i=0;i<4;i++){
        uint q=packed[i/2]>>((i&1)*16);
        float4 w=float4(uint4(q,q>>4,q>>8,q>>12)&uint4(15));
        sum+=dot(query[lane*4+i],fma(w,affine.x,affine.y));
    }
    #pragma unroll
    for(uint offset=L/2;offset!=0;offset/=2)
        sum+=simd_shuffle_xor(sum,ushort(offset));
    if(!lane)scores[row]=sum;
}
#define SHORT_DOT(NAME,RANK) \
kernel void NAME(const device float4 *x [[buffer(0)]], const device uint2 *w [[buffer(1)]], \
 const device half2 *params [[buffer(2)]],device float *z [[buffer(3)]], \
 uint t [[thread_position_in_grid]]){compact_dot<RANK>(x,w,params,z,t);}
SHORT_DOT(ot_64,64)
SHORT_DOT(ot_128,128)
SHORT_DOT(ot_256,256)


// One group per proposal: chosen-word probability in the shortlist before truncation; element two is the maximum.
kernel void om_switch(const device uint *ids [[buffer(0)]],
    const device bfloat *scores [[buffer(1)]], const device uint *word [[buffer(2)]],
    device float2 *out [[buffer(3)]], uint t [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint g [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 tmp[8];
    float best=-1e30f, chosen=-1e30f;
    for (uint j=t;j<4096;j+=256) {
        float s=float(scores[j]);
        best=max(best,s);
        if (ids[j]==word[0]) chosen=s;
    }
    best=simd_max(best);
    chosen=simd_max(chosen);
    if (!lane) tmp[g]=float2(best,chosen);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 pair=tmp[lane&7];
    best=simd_max(pair.x);
    chosen=simd_max(pair.y);
    float den=0.0f;
    for(uint j=t;j<4096;j+=256) den+=exp(float(scores[j])-best);
    den=simd_sum(den);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) tmp[g].x=den;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g==0) {
        den=simd_sum(lane<8?tmp[lane&7].x:0.0f);
        if (!lane) out[0]=float2(exp(chosen-best)/den,1.0f/den);
    }
}


// The ICB's last section is the optional second proposal; it runs only after the first proposal of the next round.
kernel void om_play(device float4 *v [[buffer(0)]],constant uint4 &table [[buffer(1)]],
    device uint2 *selection [[buffer(2)]]) {
    const float a=v[0].x;
    const uint mode=table.w & 127u;
    const float low=mode==115u ? 0.8f : (mode==113u || mode==114u ? 0.7f : 0.6f);
    if(table.w>=128u){
        const bool skip=a<low;
        if(skip) v[0].zw=float2(-1.0f);
        selection[0]=skip ? uint2(0,0) : table.xy;
        return;
    }
    const float b=v[0].z;
    uint k;
    if(mode==114u) {
        v[0].zw=float2(-1.0f);
        k=a<low?0u:(a>=0.95f?2u:1u);
    } else if(mode>=112u) {
        k=a<low?0u:(a*b>=0.8f?2u:1u);
    } else {
        k=mode==109u ? 1u : (mode==110u ? 2u :
            (mode==108u && a<0.6f ? 0u : (a*b>=0.8f?2u:1u)));
    }
    selection[0]=uint2(k==0?0:(k==1?table.x:table.x+table.y),table[k]);
}
