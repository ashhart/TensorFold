#define Q4_EXLR8_CONST const
#define Q4_EXLR8_WRITE
#include "../../src/families/qwen4/exlr8_jobs.h"
extern "C" void qwen4_exlr8_jobs_host(const Q4Exlr8Descriptor* d,const int* picks,Q4Exlr8Job* gu,Q4Exlr8Job* down,
    unsigned* members,unsigned* suh,unsigned* sv,unsigned slots) {
    for(unsigned i=0;i<slots;++i)q4_exlr8_select(d,picks,gu,down,members,suh,sv,i,slots);
}
#include <math.h>
#include <string.h>
static unsigned short bf(float x) {unsigned b;__builtin_memcpy(&b,&x,4);return (b+0x7fff+((b>>16)&1))>>16;}
static float val(unsigned short b) {unsigned x=unsigned(b)<<16;float y;__builtin_memcpy(&y,&x,4);return y;}
// Plain decoded MoE: the one-hot input still visits all 512 intermediate and 2048 output channels.
extern "C" void qwen4_exlr8_plain_host(const float* matrices,const int* ids,const unsigned short* weights,
    unsigned short* out,unsigned rows,unsigned start) {
    for(unsigned row=0;row<rows;++row) {
        float sum[2048]={};
        for(unsigned slot=0;slot<8;++slot) {
            const unsigned e=unsigned(ids[row*8+slot])%2;const float* w=matrices+e*3*2048*512;
            float acts[512];const unsigned input=((row+start)*127+5)%2048;
            for(unsigned i=0;i<512;++i) {
                const float gate=val(bf(w[i*2048+input]));const float up=val(bf(w[2048*512+i*2048+input]));
                acts[i]=val(bf(val(bf(gate/(1+expf(-gate))))*up));
            }
            for(unsigned d=0;d<2048;++d) {
                float z=0;for(unsigned i=0;i<512;++i)z+=w[2*2048*512+d*512+i]*acts[i];
                sum[d]+=val(bf(val(bf(z))*val(weights[row*8+slot])));
            }
        }
        for(unsigned d=0;d<2048;++d)out[row*2048+d]=bf(val(bf(sum[d]))+val(bf(float(int(d%7)-3)/32)));
    }
}
// An independent slot-major traversal consumes expert choices reconstructed from the actual GPU jobs.
extern "C" void qwen4_exlr8_selected_host(const float* matrices,const int* selected,const unsigned short* weights,
    unsigned short* out,unsigned rows,unsigned start) {
    float sums[16*2048]={};
    for(unsigned flat=0;flat<rows*8;++flat) {
        const unsigned row=flat/8;const float* w=matrices+selected[flat]*3*2048*512;float acts[512];
        for(unsigned unit=0;unit<4;++unit)for(unsigned c=0;c<128;++c) {
            const unsigned i=unit*128+c,input=((row+start)*127+5)%2048;
            const float gate=val(bf(w[i*2048+input])),up=val(bf(w[2048*512+i*2048+input]));
            acts[i]=val(bf(val(bf(gate/(1+expf(-gate))))*up));
        }
        for(unsigned block=0;block<16;++block)for(unsigned c=0;c<128;++c) {
            const unsigned d=block*128+c;float z=0;
            for(unsigned unit=0;unit<4;++unit)for(unsigned i=0;i<128;++i)z+=acts[unit*128+i]*w[2*2048*512+d*512+unit*128+i];
            sums[row*2048+d]+=val(bf(val(bf(z))*val(weights[flat])));
        }
    }
    for(unsigned row=0;row<rows;++row)for(unsigned d=0;d<2048;++d)out[row*2048+d]=bf(val(bf(sums[row*2048+d]))+val(bf(float(int(d%7)-3)/32)));
}
