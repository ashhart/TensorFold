#include <metal_stdlib>
using namespace metal;
// Compare FP32 intermediate, BF16 injection and BF16 mixed results by bit pattern; one counter increment per match.
kernel void q8_hc_compare(
    const device uint *refA [[buffer(0)]], const device uint *refI [[buffer(1)]],
    const device uint *refM [[buffer(2)]], const device uint *a [[buffer(3)]],
    const device uint *inj [[buffer(4)]], const device uint *m [[buffer(5)]],
    constant int &live [[buffer(6)]], device atomic_uint *stats [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
    const uint na=256u*uint(live), ni=2u*uint(live), nm=1024u*uint(live);
    if(i==0) atomic_fetch_add_explicit(&stats[0], na+ni+nm, memory_order_relaxed);
    bool changed=false;
    if(i<na) changed=refA[i]!=a[i];
    else if(i<na+ni) changed=refI[i-na]!=inj[i-na];
    else if(i<na+ni+nm) changed=refM[i-na-ni]!=m[i-na-ni];
    if(changed) atomic_fetch_add_explicit(&stats[1],1u,memory_order_relaxed);
}
