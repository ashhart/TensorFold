// PLE fused() bit-parity + ABBA bench: candidate vs the pre-PR norm/norm/gate/norm sequence.
// nvcc -gencode=arch=compute_121a,code=sm_121a -std=c++17 -O3 ple_bench.cu -o ple_bench -lcublas
// ./ple_bench [rows=64] [iters=200]
#include "ple.cuh"
#include <cstdio>
#include <vector>
#include <algorithm>
#include <numeric>

using clef::B;

namespace base {

__device__ inline float reduce(float v, float *shared){
    int t=threadIdx.x;
    for(int s=16;s;s>>=1)v+=__shfl_down_sync(~0u,v,s);
    if(!(t&31))shared[t>>5]=v;
    __syncthreads();
    v=t<blockDim.x/32?shared[t]:0;
    if(t<32){
        for(int s=16;s;s>>=1)v+=__shfl_down_sync(~0u,v,s);
        if(t==0)shared[0]=v;
    }
    __syncthreads();
    return shared[0];
}
template<typename T>
__global__ void norm(const T *x, const B *weight, B *out){
    __shared__ float shared[32];
    int base=blockIdx.x*2048;
    float partial[4]={};
    for(int start=threadIdx.x*4;start<2048;start+=blockDim.x*4){
        #pragma unroll
        for(int j=0;j<4;j++){
            float z=x[base+start+j];
            partial[j]=__fadd_rn(partial[j],__fmul_rn(z,z));
        }
    }
    float sum=partial[0]+partial[1]+partial[2]+partial[3];
    float r=rsqrtf(reduce(sum,shared)*(1.f/2048)+1e-6f);
    for(int k=threadIdx.x;k<2048;k+=blockDim.x)
        out[base+k]=B((float(x[base+k])*r)*(1.f+float(weight[(base&8191)+k])));
}
__global__ void gate(const B *key,const B *query,const B *value,float *out){
    __shared__ float shared[32];
    int base=blockIdx.x*2048;
    float partial[8]={};
    for(int start=threadIdx.x*8;start<2048;start+=blockDim.x*8){
        #pragma unroll
        for(int j=0;j<8;j++){
            int k=base+start+j;
            partial[j]+=float(__hmul(key[k],query[k]));
        }
    }
    float sum=partial[0]+partial[1]+partial[2]+partial[3]+partial[4]+partial[5]+partial[6]+partial[7];
    float score=reduce(sum,shared)*0.02209708691207961f;
    float arg=score==0?0:copysignf(sqrtf(fmaxf(fabsf(score),1e-6f)),score);
    float alpha=1.f/(1.f+expf(-arg));
    for(int k=threadIdx.x;k<2048;k+=blockDim.x)
        out[base+k]=alpha*float(value[(blockIdx.x/4)*2048+k]);
}

}  // namespace base

static unsigned rng_s = 0x9e3779b9u;
static float frand() {
    rng_s ^= rng_s << 13; rng_s ^= rng_s >> 17; rng_s ^= rng_s << 5;
    return (rng_s >> 8) * (1.f / 16777216.f) * 4.f - 2.f;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 64;
    int iters = argc > 2 ? atoi(argv[2]) : 200;

    std::vector<B> h_proj(n * 8192), h_wk(8192), h_wq(8192), h_wc(8192), h_cw(8192 * 4), h_val(n * 2048);
    std::vector<float> h_h(n * 8192);
    for (auto& v : h_proj) v = __float2bfloat16_rn(frand());
    for (auto& v : h_wk) v = __float2bfloat16_rn(frand() * 0.1f);
    for (auto& v : h_wq) v = __float2bfloat16_rn(frand() * 0.1f);
    for (auto& v : h_wc) v = __float2bfloat16_rn(frand() * 0.1f);
    for (auto& v : h_cw) v = __float2bfloat16_rn(frand() * 0.1f);
    for (auto& v : h_val) v = __float2bfloat16_rn(frand());
    for (auto& v : h_h) v = frand();

    B *d_proj, *d_wk, *d_wq, *d_wc, *d_cw, *d_val, *d_key_a, *d_query_a, *d_pa, *d_pb;
    float *d_h, *d_ca, *d_cb;
    cudaMalloc(&d_proj, n * 8192 * sizeof(B)); cudaMalloc(&d_wk, 8192 * sizeof(B));
    cudaMalloc(&d_wq, 8192 * sizeof(B)); cudaMalloc(&d_wc, 8192 * sizeof(B));
    cudaMalloc(&d_cw, 8192 * 4 * sizeof(B)); cudaMalloc(&d_val, n * 2048 * sizeof(B));
    cudaMalloc(&d_key_a, n * 8192 * sizeof(B)); cudaMalloc(&d_query_a, n * 8192 * sizeof(B));
    cudaMalloc(&d_pa, n * 8192 * sizeof(B)); cudaMalloc(&d_pb, n * 8192 * sizeof(B));
    cudaMalloc(&d_h, n * 8192 * sizeof(float));
    cudaMalloc(&d_ca, n * 8192 * sizeof(float)); cudaMalloc(&d_cb, n * 8192 * sizeof(float));
    cudaMemcpy(d_proj, h_proj.data(), n * 8192 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wk, h_wk.data(), 8192 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wq, h_wq.data(), 8192 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wc, h_wc.data(), 8192 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cw, h_cw.data(), 8192 * 4 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_val, h_val.data(), n * 2048 * sizeof(B), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h_h.data(), n * 8192 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_ca, 0, n * 8192 * sizeof(float)); cudaMemset(d_cb, 0, n * 8192 * sizeof(float));

    base::norm<<<4 * n, 32>>>(d_proj, d_wk, d_key_a);
    base::norm<<<4 * n, 32>>>(d_h, d_wq, d_query_a);
    base::gate<<<4 * n, 32>>>(d_key_a, d_query_a, d_val, d_ca);
    base::norm<<<4 * n, 32>>>(d_ca, d_wc, d_pa);
    clef::ple_detail::conv<<<dim3(32, n), 256>>>(d_pa, d_cw, d_ca);

    clef::ple_detail::fused<<<4 * n, 32>>>(d_proj, d_h, d_wk, d_wq, d_val, d_wc, d_cb, d_pb);
    clef::ple_detail::conv<<<dim3(32, n), 256>>>(d_pb, d_cw, d_cb);
    cudaDeviceSynchronize();

    std::vector<float> ca(n * 8192), cb(n * 8192);
    std::vector<B> pa(n * 8192), pb(n * 8192);
    cudaMemcpy(ca.data(), d_ca, ca.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cb.data(), d_cb, cb.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(pa.data(), d_pa, pa.size() * sizeof(B), cudaMemcpyDeviceToHost);
    cudaMemcpy(pb.data(), d_pb, pb.size() * sizeof(B), cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < n * 8192; ++i) {
        if (*(unsigned*)&ca[i] != *(unsigned*)&cb[i]) {
            if (bad < 8) printf("change mismatch at %d: %08x vs %08x\n", i,
                                *(unsigned*)&ca[i], *(unsigned*)&cb[i]);
            ++bad;
        }
        if (*(unsigned short*)&pa[i] != *(unsigned short*)&pb[i]) {
            if (bad < 8) printf("proj mismatch at %d: %04x vs %04x\n", i,
                                *(unsigned short*)&pa[i], *(unsigned short*)&pb[i]);
            ++bad;
        }
    }
    if (bad) { printf("PARITY FAIL: %d mismatches\n", bad); return 1; }
    printf("PARITY OK: %d rows bit-identical (change, proj)\n", n);

    // ABBA timing: per-iteration events over the whole kernel sequence, alternating arm order.
    cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
    std::vector<float> ta, tb;
    auto run_a = [&] {
        base::norm<<<4 * n, 32>>>(d_proj, d_wk, d_key_a);
        base::norm<<<4 * n, 32>>>(d_h, d_wq, d_query_a);
        base::gate<<<4 * n, 32>>>(d_key_a, d_query_a, d_val, d_ca);
        base::norm<<<4 * n, 32>>>(d_ca, d_wc, d_pa);
        clef::ple_detail::conv<<<dim3(32, n), 256>>>(d_pa, d_cw, d_ca);
    };
    auto run_b = [&] {
        clef::ple_detail::fused<<<4 * n, 32>>>(d_proj, d_h, d_wk, d_wq, d_val, d_wc, d_cb, d_pb);
        clef::ple_detail::conv<<<dim3(32, n), 256>>>(d_pb, d_cw, d_cb);
    };
    for (int it = 0; it < iters; ++it) {
        const bool first_a = (it & 1) == 0;
        cudaEventRecord(t0); if (first_a) run_a(); else run_b();
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        float ms; cudaEventElapsedTime(&ms, t0, t1); (first_a ? ta : tb).push_back(ms);
        cudaEventRecord(t0); if (first_a) run_b(); else run_a();
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        cudaEventElapsedTime(&ms, t0, t1); (first_a ? tb : ta).push_back(ms);
    }
    auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    const float ma = med(ta), mb = med(tb);
    printf("ABBA %d iters: baseline %.4f ms  candidate %.4f ms  speedup %.2fx\n",
           iters, ma, mb, ma / mb);
    return 0;
}
