// Coarse vocabulary search on M4; every token able to make the cut is recomputed in original Q8 order.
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

#define FD_COLUMN 1
#define FD_FIT 1
constant ushort fd_rms[2048]={
227,206,465,274,202,210,206,195,227,177,404,365,232,198,226,335,200,247,202,242,213,393,208,355,207,336,248,208,197,207,218,213,
398,219,171,183,341,239,212,468,220,248,185,294,379,200,536,206,213,216,185,194,181,213,457,187,386,198,181,362,229,199,231,226,
235,280,185,369,197,166,385,287,208,215,210,187,210,204,185,463,219,212,195,188,325,211,204,236,228,214,278,183,212,195,223,190,
318,280,333,447,196,204,204,271,202,179,197,219,226,413,206,179,208,482,253,511,180,196,327,403,226,199,250,419,197,251,170,202,
197,210,204,196,221,213,211,416,276,209,230,220,302,185,218,214,194,211,256,217,194,463,203,446,171,201,305,290,188,396,247,190,
504,250,187,210,219,189,171,175,214,182,164,228,179,214,199,208,200,193,477,336,239,214,204,219,206,395,350,464,219,203,213,247,
198,208,196,378,205,226,436,229,258,214,328,226,198,283,182,260,216,199,251,232,198,227,207,241,234,327,433,224,466,206,351,204,
203,205,260,205,202,220,361,198,219,189,228,176,199,218,289,430,198,198,203,200,231,208,207,201,228,213,198,205,243,214,209,248,
216,192,242,185,202,219,191,205,194,196,218,181,200,198,216,205,248,188,195,240,191,220,257,219,196,267,190,312,167,499,182,601,
411,201,382,509,215,204,235,245,239,220,235,214,221,218,331,217,152,242,195,222,209,238,166,204,223,220,181,250,203,213,407,218,
293,186,199,216,183,193,219,244,184,243,386,172,216,217,230,494,203,257,199,413,319,176,275,400,493,214,199,355,202,312,285,197,
175,273,188,286,234,210,218,269,199,263,201,189,278,242,189,226,421,219,295,187,380,216,241,843,211,206,310,213,266,329,875,223,
205,249,187,520,309,305,615,220,249,505,201,203,213,226,173,265,226,194,176,381,224,248,210,451,196,242,217,199,185,193,178,211,
202,208,199,202,228,221,238,171,445,793,215,210,209,190,198,218,212,264,211,209,200,207,211,192,208,213,237,336,230,181,212,217,
179,232,237,197,326,236,211,185,253,320,208,233,224,288,201,227,215,186,184,184,256,210,203,253,227,200,217,206,248,235,198,477,
184,256,384,222,230,210,194,277,199,214,209,201,213,196,203,211,203,359,247,225,232,214,185,266,654,230,223,203,259,190,256,229,
460,250,483,305,469,197,255,254,185,549,257,192,222,410,243,635,245,208,212,297,234,234,227,231,416,203,191,221,200,224,213,223,
175,454,178,393,280,233,201,205,225,243,272,232,439,252,249,292,216,204,382,255,203,376,177,236,185,269,294,225,206,181,220,208,
436,195,223,535,217,212,209,396,197,302,245,191,192,204,208,220,469,389,211,174,268,248,263,191,215,242,226,227,226,203,232,202,
228,209,206,211,209,227,255,312,216,190,209,196,295,219,275,200,255,196,206,227,199,201,187,214,204,237,300,250,300,190,239,204,
213,208,313,188,185,292,184,244,216,291,444,179,202,196,356,197,187,208,443,215,403,212,231,234,495,201,279,191,218,221,192,219,
219,193,411,239,215,464,213,232,210,234,203,220,247,195,206,355,189,215,194,202,177,204,209,189,222,219,425,222,205,322,229,317,
209,202,197,332,317,226,218,200,209,207,215,252,213,250,222,212,180,219,223,255,226,199,417,410,206,356,208,246,191,306,241,257,
200,316,317,194,196,312,251,218,185,479,250,214,198,188,198,227,200,507,230,378,188,197,213,285,185,498,199,207,377,198,230,303,
183,229,389,334,204,279,447,430,222,420,216,351,209,213,234,194,201,230,338,196,578,190,216,332,185,202,201,195,211,219,219,204,
218,223,243,174,195,210,182,300,185,218,225,383,422,273,216,181,225,225,201,208,213,209,244,220,468,260,218,185,208,184,191,257,
265,251,211,191,193,213,204,213,173,210,205,212,206,221,215,182,217,504,284,285,268,187,302,498,246,207,508,220,210,212,319,198,
219,225,212,1008,463,191,213,200,229,179,201,251,207,214,222,378,195,409,209,279,211,418,206,244,229,273,305,482,288,227,182,233,
246,231,211,182,202,194,201,190,191,205,193,200,484,273,200,229,438,229,261,227,204,212,358,214,192,365,233,204,285,219,211,210,
426,173,206,422,187,194,322,191,192,249,236,205,225,181,167,211,190,218,236,200,185,254,323,252,207,208,236,225,212,199,222,226,
368,212,258,187,269,173,503,213,211,198,214,291,311,237,190,236,478,329,204,190,186,195,226,197,229,175,411,420,205,372,352,194,
256,211,220,223,211,245,389,724,300,224,216,183,298,310,231,240,217,211,178,216,256,213,1024,313,200,207,223,199,227,225,221,191,
377,189,218,234,220,197,176,1024,220,216,425,204,188,220,361,218,205,248,347,246,204,207,395,206,280,467,233,217,212,226,197,185,
464,528,214,215,233,195,360,219,236,199,210,207,214,230,211,230,210,181,195,312,335,256,252,203,210,189,220,207,220,195,227,212,
230,214,501,185,358,208,199,187,198,205,226,230,292,194,241,409,184,275,216,215,199,223,174,289,192,241,210,507,221,223,220,251,
185,354,192,226,242,216,260,172,167,241,533,989,253,195,385,261,427,203,442,234,195,463,189,210,214,225,184,299,197,527,183,204,
216,249,218,224,424,454,194,218,281,281,283,319,304,196,456,275,180,226,228,180,243,254,308,368,279,197,195,196,220,287,202,186,
208,196,204,211,385,206,648,202,213,233,203,198,215,190,313,181,250,209,428,210,187,208,220,262,479,282,222,199,240,237,201,188,
206,343,212,219,205,245,264,189,216,205,469,196,239,272,208,248,250,231,171,208,206,351,213,210,397,265,377,220,188,242,360,283,
220,231,267,190,184,293,437,198,221,272,415,182,217,241,182,197,206,233,183,215,222,208,233,216,217,358,196,200,200,381,191,324,
235,200,177,402,323,264,225,205,210,237,206,220,316,208,292,219,227,185,193,226,213,222,194,689,387,290,215,382,188,378,214,232,
233,209,217,206,308,231,201,475,269,409,191,220,177,202,271,219,189,203,218,247,238,197,445,198,282,226,191,200,277,320,237,665,
323,428,338,196,205,221,407,183,212,221,236,195,199,178,284,200,372,220,199,232,199,331,206,429,204,183,450,231,214,202,486,219,
213,226,547,212,216,510,260,304,185,199,197,204,181,194,198,193,210,182,207,348,500,215,201,401,196,361,355,224,288,215,234,211,
188,400,440,220,206,224,310,254,185,218,244,583,171,254,256,260,296,195,258,193,236,216,214,195,175,212,183,230,195,264,185,205,
218,480,186,215,300,230,371,374,214,228,395,426,199,235,276,552,225,228,382,195,480,202,210,208,190,441,221,222,201,455,218,315,
198,209,227,191,208,456,231,413,323,205,195,229,216,277,204,207,210,288,235,185,228,200,198,190,381,171,332,250,401,190,218,208,
205,286,202,221,209,336,232,260,282,191,210,207,197,198,250,203,188,195,433,217,221,274,567,308,222,182,394,275,286,201,190,318,
205,219,203,205,283,217,355,193,348,179,449,253,296,180,224,373,250,361,344,270,193,513,184,207,212,230,215,281,245,311,225,372,
210,176,255,394,428,322,218,223,183,209,240,226,197,323,440,255,200,214,219,249,401,189,193,249,148,269,501,228,192,542,214,200,
206,390,201,323,211,212,203,388,206,243,183,323,187,510,451,246,199,226,216,198,307,283,182,199,249,204,254,995,210,194,245,246,
196,226,372,190,216,195,200,242,177,211,254,209,270,188,246,202,224,212,288,249,313,180,204,213,247,196,229,236,199,244,229,201,
188,176,282,266,225,314,197,208,210,184,250,194,507,318,210,192,167,271,205,404,460,253,195,205,185,230,216,303,212,250,238,196,
220,216,685,191,209,222,250,202,192,246,370,370,211,208,265,179,234,367,214,262,371,198,185,295,201,482,192,467,174,357,256,213,
554,372,288,371,309,197,211,166,219,207,458,196,445,260,193,216,163,339,176,212,203,189,206,203,246,404,241,293,165,189,210,233,
192,397,457,220,220,240,205,237,195,484,314,209,463,279,330,195,536,196,178,190,215,228,217,224,226,166,478,181,213,178,226,183,
206,281,187,200,236,213,196,222,263,179,222,203,216,476,209,421,180,253,243,182,746,195,323,471,203,274,547,332,193,340,206,206,
235,231,480,407,402,200,209,190,210,242,191,197,400,216,190,322,430,189,198,211,192,213,196,412,208,341,203,237,225,199,203,285,
199,197,207,187,245,369,228,191,424,237,206,302,226,394,242,197,174,193,328,314,205,266,196,168,199,372,210,229,199,232,326,213,
309,387,196,257,268,215,524,187,201,190,238,232,223,187,288,378,279,267,181,260,436,488,218,224,230,193,206,426,194,184,226,189,
479,285,500,172,205,180,379,191,223,232,375,373,245,204,262,214,242,214,210,256,203,197,214,178,623,203,180,188,387,194,199,206,
203,243,222,214,427,204,260,214,432,208,183,266,312,255,343,199,356,210,224,213,238,200,236,249,269,217,463,228,206,196,214,242,
224,215,398,212,258,310,480,260,199,451,238,467,194,194,226,222,264,183,198,202,186,192,217,184,413,204,221,201,203,200,212,187,
495,217,203,190,215,410,221,214,184,225,201,566,336,199,199,215,387,372,184,232,220,221,196,178,205,196,202,200,223,199,336,400,
};
// Fit one four-bit affine screen per 64-value group and use its rounded parameters for the dual-norm certificate.
inline float fd_weight(uint k) {
#if FD_COLUMN
    return float(fd_rms[k]) * (1.0f / 256.0f);
#else
    return 1.0f;
#endif
}

inline float fd_digit(float code, float inv, float offset) {
    return clamp(floor(fma(code - offset, inv, 0.5f)), 0.f, 15.f);
}

kernel void sv_pack(const device uchar* w [[buffer(0)]], const device bfloat *s [[buffer(1)]],
    const device bfloat *b [[buffer(2)]], device uchar *q [[buffer(3)]],device float *rad [[buffer(4)]],
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint n=tid/32;
    if(n>=SV_N) return;
    float sc=float(s[tid]), z=float(b[tid]);
    float envelope=255*abs(sc)+abs(z);
    float step=17.0f, offset=0.f;
    float slope=17*sc, base=z;
#if FD_FIT
    // Include (17, 0). The grid search costs one startup pass per checkpoint.
    float loss=INFINITY;
    for(uint candidate=0;candidate<49;candidate++){
        float a=14.5f+0.5f*float(candidate/7);
        float c=0.5f*(255.f-15*a)+(float(candidate%7)-3.f)*2;
        float inv=1.f/a, total=0.f;
        for(uint i=0;i<64;i++){
            float u=float(w[tid*64+i]);
            float residual=u-fma(a,fd_digit(u,inv,c),c);
            total=fma(fd_weight(64*lane+i),residual*residual,total);
        }
        if(total<loss){loss=total;step=a;offset=c;}
    }
    half2 params=half2(step*sc,fma(offset,sc,z));
    ((device half2*)(q+SV_N*1024))[tid]=params;
    slope=float(params.x);
    base=float(params.y);
    envelope=max(envelope,15*abs(slope)+abs(base));
#endif
    float err=0.f, mass=0.f;
    for(uint i=0;i<32;i++){
        uint cp=0;
        for(uint j=0;j<2;j++){
            uint k=i*2+j;
            float u=float(w[tid*64+k]);
            float a=fd_digit(u,1.f/step,offset);
            cp|=uint(a)<<(4*j);
            float residual=fma(u,sc,z)-fma(a,slope,base);
            float scale=fd_weight(64*lane+k);
            err=fma(scale,residual*residual,err);
            mass+=scale;
        }
        q[tid*32+i]=uchar(cp);
    }
    float residual=simd_sum(err);
    float absolute=simd_sum(mass*envelope*envelope);
    bool ok=simd_all(isfinite(envelope) && envelope<=1024.f && isfinite(err));
    if(!lane) rad[n]=ok ? 1.002f*sqrt(residual)+0.0001f*sqrt(absolute) : INFINITY;
}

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

kernel void sv_approx(const device bfloat* x [[buffer(0)]],const device uchar *q [[buffer(1)]],
    const device bfloat *s [[buffer(2)]],const device bfloat *b [[buffer(3)]],
    device float *scores [[buffer(4)]],uint tid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]){
    constexpr uint R=SV_ROWS, T=SV_TILES;
    uint start=(tid/32)*T;
    float accum[T][R]={};
    for(uint i=16*lane;i<SV_K;i+=512){
        float xv[R][16],sum[R];
        SV_FULL
        for(uint j=0;j<R;j++){
            float total=0;
            SV_FULL
            for(uint k=0;k<16;k++){
                float v=float(x[SV_K*j+i+k]);
                xv[j][k]=v;
                total+=v;
            }
            sum[j]=total;
        }
        SV_FULL
        for(uint y=0;y<T;y++){
            uint id=start+y;
            uint2 packed=*(const device uint2*)(q+id*1024+i/2);
            uint idx=id*32+i/64;
            half2 affine=((const device half2*)(q+SV_N*1024))[idx];
            float sc=float(affine.x), z=float(affine.y);
            float vals[16];
            SV_FULL
            for(uint a=0;a<8;a++){
                uint bits=(packed[a/4]>>(4*(a%4)))&0x000f000fu;
                half2 digits=as_type<half2>(bits|0x64006400u)-half2(1024);
                vals[8*(a/4)+a%4]=float(digits.x);
                vals[8*(a/4)+a%4+4]=float(digits.y);
            }
            SV_FULL
            for(uint j=0;j<R;j++){
                float dot=0;
                SV_FULL
                for(uint k=0;k<16;k++)dot=fma(vals[k],xv[j][k],dot);
                accum[y][j]+=fma(sc,dot,z*sum[j]);
            }
        }
    }
    SV_FULL
    for(uint y=0;y<T;y++){
        SV_FULL
        for(uint j=0;j<R;j++){
            float score=simd_sum(accum[y][j]);
            if(!lane)scores[j*SV_N+start+y]=score;
        }
    }
}

// One independently rescored token per bin gives a safe cutoff; coarse winners may be wrong and arbitrarily inaccurate.
kernel void sv_seeds(const device bfloat* x [[buffer(0)]],const device uchar *w [[buffer(1)]],
    const device bfloat *s [[buffer(2)]],const device bfloat *b [[buffer(3)]],
    const device float *scores [[buffer(4)]],device float *leaders [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint part=tid.x/32,row=tid.y;
    if(part>=SV_PARTS) return;
    uint best=part*SV_BIN+lane;
    float hi=-INFINITY;
    SV_FULL
    for(uint i=0;i<SV_BIN;i+=32){
        uint id=part*SV_BIN+i+lane;
        float z=scores[row*SV_N+id];
        if(z>hi){hi=z;best=id;}
    }
    float peak=simd_max(hi);
    uint id=simd_min(hi==peak?best:SV_N);
    float seed=sv_exact(x+row*SV_K,w,s,b,id,lane);
    if(!lane)leaders[row*SV_PARTS+part]=seed;
}

kernel void sv_cut(const device bfloat* x [[buffer(0)]],const device float* leaders [[buffer(1)]],
                   device float2 *guard [[buffer(2)]], uint2 tid [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]){
    uint row=tid.y;
    float sum=0;
    for(uint i=lane;i<SV_K;i+=32){
        float v=float(x[row*SV_K+i]);
        sum+=(v*v)/fd_weight(i);
    }
    float norm=sqrt(simd_sum(sum));
    constexpr uint C=(SV_PARTS+31)/32;
    float elems[C],kth=-INFINITY;
    SV_FULL
    for(uint j=0;j<C;j++){
        uint part=j*32+lane;
        elems[j]=part<SV_PARTS?leaders[row*SV_PARTS+part]:-INFINITY;
    }
    for(uint it=0;it<SV_CUT;it++){
        float peak=-INFINITY;
        SV_FULL
        for(uint j=0;j<C;j++)peak=max(peak,elems[j]);
        kth=simd_max(peak);
        bool first=lane==simd_min(peak==kth?lane:32u);
        SV_FULL
        for(uint j=0;j<C;j++){
            bool use=first && elems[j]==kth;
            if(use) elems[j]=-INFINITY;
            first=first&&!use;
        }
    }
    if(!lane)guard[row]=float2(kth,norm);
}

inline bool sv_keep(float score,float radius,float2 g) {
    // All ties at the BF16 boundary remain available to the original sampler.
    if(!isfinite(score)||!isfinite(radius)||!isfinite(g.x)||!(g.y<=65536.f))return true;
    return float(bfloat(score+radius*g.y+0.0001f))>=g.x;
}

kernel void sv_finish(const device bfloat* x [[buffer(0)]],const device uchar *w [[buffer(1)]],
    const device bfloat *s [[buffer(2)]],const device bfloat *b [[buffer(3)]],
    const device float *scores [[buffer(4)]],const device float *rad [[buffer(5)]],
    const device float2 *guard [[buffer(6)]],device bfloat *out [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=tid.y,n=tid.x;
    uint where=row*SV_N+n;
    bool keep=sv_keep(scores[where],rad[n],guard[row]);
    if(!keep)out[where]=bfloat(-INFINITY);
    uint mask=simd_sum(keep?(1u<<lane):0u);
    while(mask!=0){
        uint id=(n&~31u)+ctz(mask);
        float a=sv_exact(x+row*SV_K,w,s,b,id,lane);
        if(!lane)out[row*SV_N+id]=bfloat(a);
        mask&=mask-1;
    }
}

// Qualification only: count words at or above the cutoff in untouched logits and compare every retained score.
kernel void sv_audit(const device bfloat *ref [[buffer(0)]], const device bfloat *out [[buffer(1)]],
    const device float *scores [[buffer(2)]],const device float *rad [[buffer(3)]],
    const device float2 *guard [[buffer(4)]],device atomic_uint *stat [[buffer(5)]],
    uint2 tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint r=tid.y,n=tid.x,where=r*SV_N+n;
    float2 g=guard[r];
    float v=float(ref[where]),u=float(out[where]);
    bool kept=u!=-INFINITY;
    float bound=rad[n]*g.y+0.0001f;
    float y=scores[where];
    bool bad=!isfinite(v) || !isfinite(y) || !isfinite(g.x) || !isfinite(g.y) || !isfinite(bound)
      || v>float(bfloat(y+bound)) || v<float(bfloat(y-bound));
    uint add[5]={uint(kept),uint(v>=g.x),uint(kept && as_type<ushort>(ref[where])!=as_type<ushort>(out[where])),
                 uint(!kept && v>=g.x),uint(bad)};
    for(uint i=0;i<5;i++){
        uint z=simd_sum(add[i]);
        if(!lane && z)atomic_fetch_add_explicit(stat+i,z,memory_order_relaxed);
    }
    if(n<32){
        uint tally=0;
        for(uint i=lane;i<SV_N;i+=32)tally+=uint(float(ref[r*SV_N+i])>=g.x);
        uint count=simd_sum(tally);
        if(!lane && count<SV_CUT)atomic_fetch_add_explicit(stat+5,1u,memory_order_relaxed);
    }
}
