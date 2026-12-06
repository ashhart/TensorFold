// Owned CPU execution of CUDA block/warp collectives; no device or performance emulation.
#pragma once
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <ucontext.h>
#define __device__
#define __global__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
struct Dim { unsigned x=0,y=0,z=0; };
static Dim threadIdx,blockIdx,blockDim{256,1,1};
struct alignas(16) float4 { float x,y,z,w; };
struct float2 { float x,y; };
struct alignas(8) uint2 { uint32_t x,y; };
static float4 make_float4(float x,float y,float z,float w){return {x,y,z,w};}
static float2 make_float2(float x,float y){return {x,y};}
static uint2 make_uint2(uint32_t x,uint32_t y){return {x,y};}
static uint32_t host_bits(float f){uint32_t u;memcpy(&u,&f,4);return u;}
static float __uint_as_float(uint32_t u){float f;memcpy(&f,&u,4);return f;}
struct __half {uint16_t bits;};
struct __half2 {__half x,y;};
struct __nv_bfloat16 {uint16_t bits;};
struct __nv_bfloat162 {__nv_bfloat16 x,y;};
static float __half2float(__half h){
    unsigned e=(h.bits>>10)&31,m=h.bits&1023;
    float v=e==31?__uint_as_float(0x7f800000u|(m?0x400000u:0)):
        e?ldexpf(float(1024+m),int(e)-25):ldexpf(float(m),-24);
    return h.bits&32768?-v:v;
}
static float2 __half22float2(__half2 h){return {__half2float(h.x),__half2float(h.y)};}
static float __bfloat162float(__nv_bfloat16 h){return __uint_as_float(uint32_t(h.bits)<<16);}
static __nv_bfloat16 __float2bfloat16_rn(float f){
    uint32_t u=host_bits(f);
    // CUDA cvt.rn.bf16.f32 canonicalizes NaNs; CPU arithmetic may choose a different NaN sign.
    if((u&0x7fffffff)>0x7f800000) return {0x7fff};
    return {uint16_t((u+0x7fff+((u>>16)&1))>>16)};
}
static __nv_bfloat16 __float2bfloat16(float f){return __float2bfloat16_rn(f);}
static __nv_bfloat162 __float22bfloat162_rn(float2 v){return {__float2bfloat16_rn(v.x),__float2bfloat16_rn(v.y)};}
static float2 __bfloat1622float2(__nv_bfloat162 v){return {__bfloat162float(v.x),__bfloat162float(v.y)};}
template<class T> static T __ldg(const T* p){return *p;}
template<class T> static T min(T a,T b){return a<b?a:b;}
template<class T> static T max(T a,T b){return a>b?a:b;}
static uint32_t __funnelshift_l(uint32_t lo,uint32_t hi,unsigned n){n&=31;return n?(hi<<n)|(lo>>(32-n)):hi;}
static float __fdiv_rn(float a,float b){return a/b;}
static bool host_bad_round;
static int __float2int_rn(float f){
    float v=host_bad_round?truncf(f):nearbyintf(f);
    return !isfinite(v)||v>=2147483648.0f||v<-2147483648.0f?INT_MIN:int(v);
}
static int __dp4a(int av,int bv,int c){
    uint32_t a=uint32_t(av),b=uint32_t(bv);
    for(int i=0;i<4;++i)c+=int(int8_t(a>>(8*i)))*int(int8_t(b>>(8*i)));return c;
}
static unsigned __dp4a(unsigned a,unsigned b,unsigned c){
    for(int i=0;i<4;++i)c+=((a>>(8*i))&255)*((b>>(8*i))&255);return c;
}
namespace block_cpu {
static ucontext_t scheduler,contexts[256];
static unsigned char stacks[256][16384];
static int state[256],current;
static uint32_t input[256],output[256],index[256];
static uint32_t ma[256][4],mb[256][2];
static int32_t md[256][4];
static void (*body)();
static void pause(int kind){state[current]=kind;swapcontext(&contexts[current],&scheduler);}
static void entry(){body();state[current]=3;}
static int8_t byte(uint32_t v,unsigned b){return int8_t(v>>(8*b));}
static void mma(int first){
    // PTX m16n8k32 row.col fragment mapping, independent scalar integer products.
    for(int l=0;l<32;++l)for(int z=0;z<4;++z){
        int row=(l>>2)+(z>=2?8:0),col=(l&3)*2+(z&1),sum=md[first+l][z];
        for(int k=0;k<32;++k){
            int al=first+(row&7)*4+((k&15)/4),ai=(row>=8?1:0)+(k>=16?2:0);
            int bl=first+col*4+((k&15)/4),bi=k>=16?1:0;
            sum+=int(byte(ma[al][ai],k&3))*int(byte(mb[bl][bi],k&3));
        }
        md[first+l][z]=sum;
    }
}
static void run(void (*fn)()){
    body=fn;memset(state,0,sizeof(state));
    for(int t=0;t<256;++t){
        getcontext(&contexts[t]);contexts[t].uc_stack.ss_sp=stacks[t];
        contexts[t].uc_stack.ss_size=sizeof(stacks[t]);contexts[t].uc_link=&scheduler;
        makecontext(&contexts[t],entry,0);
    }
    for(;;){
        bool progress=false;int done=0,barrier=0;
        for(int t=0;t<256;++t){
            if(state[t]==0){current=t;threadIdx.x=t;swapcontext(&scheduler,&contexts[t]);progress=true;}
            done+=state[t]==3;barrier+=state[t]==2;
        }
        if(done==256)return;
        if(barrier==256){memset(state,0,sizeof(state));progress=true;}
        for(int w=0;w<256;w+=32){
            int kind=state[w];bool all=kind==1||kind==4;
            for(int l=0;l<32;++l)all=all&&state[w+l]==kind;
            if(all){
                if(kind==4)mma(w);
                else for(int l=0;l<32;++l)output[w+l]=input[w+(index[w+l]&31)];
                for(int l=0;l<32;++l)state[w+l]=0;
                progress=true;
            }
        }
        if(!progress){fprintf(stderr,"divergent CUDA collective\n");abort();}
    }
}
}
static void __syncthreads(){block_cpu::pause(2);}
template<class T> static T __shfl_sync(unsigned mask,T v,unsigned i){
    if(mask!=0xffffffffu||sizeof(T)!=4)abort();
    int t=block_cpu::current;memcpy(&block_cpu::input[t],&v,4);block_cpu::index[t]=i;
    block_cpu::pause(1);memcpy(&v,&block_cpu::output[t],4);return v;
}
template<class T> static T __shfl_xor_sync(unsigned m,T v,unsigned d){return __shfl_sync(m,v,(threadIdx.x&31)^d);}
static void host_mma(int32_t (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2]){
    int t=block_cpu::current;memcpy(block_cpu::ma[t],a,16);memcpy(block_cpu::mb[t],b,8);
    memcpy(block_cpu::md[t],d,16);block_cpu::pause(4);memcpy(d,block_cpu::md[t],16);
}
