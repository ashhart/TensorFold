/*
nvcc -std=c++20 -O3 -arch=sm_121 --fmad=false --ftz=false --prec-div=true --prec-sqrt=true -Xptxas=-v \
  -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ \
  -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr -Izig/kernels/cuda tools/q4wide_dense_bench.cu \
  zig/kernels/cuda/{qwen4_projection,q4wide_dense}.cu -o tools/q4wide_dense_bench
tools/q4wide_dense_bench [weighted|packed|check|bf16|mlx4|mlx8|fp8|nvfp4|f16] [rounds]
*/
#include <chrono>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../zig/kernels/metal/core/weight_only.h"
#include "q4wide_dense_cases.h"

using namespace cases;
#define DECLARE(name) \
    extern "C" __global__ void name(const Word*,const Byte*,const Byte*,const Byte*,Word*,TfWeightOnly,int)
DECLARE(tf_q4wide_dense);
DECLARE(tf_q4wide_bf16_64);
DECLARE(tf_q4wide_bf16_32);
DECLARE(tf_q4wide_bf16_tiny);
DECLARE(tf_qwen4_projection);
DECLARE(tf_qwen4_fast_bf16_k512_m1_n2);
DECLARE(tf_qwen4_fast_bf16_k512_m16);
DECLARE(tf_qwen4_fast_bf16_k256_m16);
DECLARE(tf_qwen4_fast_fp8_m1);
DECLARE(tf_qwen4_fast_fp8_m4);
DECLARE(tf_qwen4_fast_mlx4_m1);
DECLARE(tf_qwen4_fast_mlx4_m4);
DECLARE(tf_qwen4_fast_mlx8_m1);
DECLARE(tf_qwen4_fast_mlx8_m4);
DECLARE(tf_qwen4_fast_nvfp4_m1);
DECLARE(tf_qwen4_fast_nvfp4_m4);
#undef DECLARE

static void check_cuda(cudaError_t status, int line) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr,"CUDA line %d %s\n",line,cudaGetErrorString(status));
    std::exit(2);
}
#define CUDA(call) check_cuda((call),__LINE__)

__global__ void wrong_order(const Word* x, const Byte* w, Word* out, TfWeightOnly p) {
    float sum = 0;
    for (int i = 0; i < p.k; ++i)
        sum = __fmaf_rn(tf_wo_bf(x[i]),tf_wo_weight(w,nullptr,nullptr,p,0,i),sum);
    *out = tf_wo_round(sum);
}

__global__ void evict(unsigned* buffer, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buffer[i] = buffer[i]*1664525u + i + 1013904223u;
}

template<class T>
struct Device {
    T* data = nullptr;
    explicit Device(size_t n) {
        if (n) CUDA(cudaMalloc(&data,n*sizeof(T)));
    }
    explicit Device(const std::vector<T>& src) : Device(src.size()) {
        if (data) CUDA(cudaMemcpy(data,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Device() { if (data) CUDA(cudaFree(data)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    std::vector<T> read(size_t n) const {
        std::vector<T> out(n);
        CUDA(cudaMemcpy(out.data(),data,n*sizeof(T),cudaMemcpyDeviceToHost));
        return out;
    }
};

// Match cuda_prompt.zig for multi-row calls. M=1 remains a raw-kernel micro.
static bool sm121;
static const char* prompt(const Word* x, const Byte* w, const Byte* s, const Byte* b,
                          Word* y, TfWeightOnly p, int stride, bool use_tiles) {
    if (use_tiles && sm121 && p.rows > 1 && p.format == 0 && p.group == 64 && p.k%64 == 0) {
        if (p.n == 1 || p.n == 4) {
            tf_q4wide_bf16_tiny<<<dim3(1,(p.rows+3)/4),128>>>(x,w,s,b,y,p,stride);
            return "tf_q4wide_bf16_tiny";
        }
        if (p.rows%64 == 0 && ((uintptr_t(x)|uintptr_t(w)) & 15) == 0) {
            if (p.n == 32) {
                tf_q4wide_bf16_32<<<dim3(1,p.rows/64),128>>>(x,w,s,b,y,p,stride);
                return "tf_q4wide_bf16_32";
            }
            if (p.n%64 == 0 && p.rows%128 == 0) {
                tf_q4wide_bf16_64<<<dim3(p.n/64,p.rows/128),256>>>(x,w,s,b,y,p,stride);
                return "tf_q4wide_bf16_64";
            }
        }
    }
    tf_q4wide_dense<<<dim3((p.n+31)/32,(p.rows+127)/128),256>>>(x,w,s,b,y,p,stride);
    return "tf_q4wide_dense";
}

enum Arm { baseline, fast, wide, parent };
const char* names[] = {"main","fast","wide","parent"};

struct Job {
    const Data& d;
    const char* kernel = nullptr;
    Device<Word> x, ref, out;
    Device<Byte> w, s, b;
    explicit Job(const Data& a) : d(a), x(d.x), ref(size_t(d.p.rows)*d.p.n),
        out(size_t(d.stride)*d.p.rows+2), w(d.w), s(d.s), b(d.b) {}

    void launch(Arm arm) {
        auto p = d.p;
        const auto* weights = w.data+d.offset;
        const auto* scales = s.data ? s.data+d.offset : nullptr;
        const auto* biases = b.data ? b.data+d.offset : nullptr;
        if (arm == wide || arm == parent) {
            kernel = prompt(x.data+d.offset,weights,scales,biases,out.data+1,p,d.stride,arm == wide);
            CUDA(cudaGetLastError());
            return;
        }
        // Mirror weight_only.fastPlan for the aligned benchmark shapes and main's maximum 128-row views.
        for (int r = 0; r < d.p.rows; r += 128) {
            p.rows = std::min(128,d.p.rows-r);
            const auto* src = x.data+d.offset+size_t(r)*p.k;
            auto* dst = (arm == baseline ? ref.data : out.data+1)+size_t(r)*p.n;
#define RUN(fn,gx,gy,threads) fn<<<dim3(gx,gy),threads>>>(src,weights,scales,biases,dst,p,0)
            if (arm == baseline) {
                RUN(tf_qwen4_projection,(p.n+3)/4,p.rows,128);
            } else if (p.format == 0) {
                const int warps = p.n <= 512 ? 1 : 4;
                if (p.rows == 1) {
                    RUN(tf_qwen4_fast_bf16_k512_m1_n2,(p.n+7)/8,1,128);
                } else if (p.k >= 512) {
                    RUN(tf_qwen4_fast_bf16_k512_m16,(p.n+warps-1)/warps,p.rows/16,warps*32);
                } else {
                    RUN(tf_qwen4_fast_bf16_k256_m16,(p.n+2*warps-1)/(2*warps),p.rows/16,warps*32);
                }
            } else {
#define SPEC(id,fmt) case id: if (p.rows == 1) { RUN(tf_qwen4_fast_##fmt##_m1,(p.n+3)/4,1,128); } \
    else { RUN(tf_qwen4_fast_##fmt##_m4,(p.n+3)/4,p.rows/4,128); } break
                switch (p.format) {
                    SPEC(1,mlx4);
                    SPEC(2,mlx8);
                    SPEC(3,fp8);
                    SPEC(4,nvfp4);
                    default: std::abort();
                }
#undef SPEC
            }
#undef RUN
            CUDA(cudaGetLastError());
        }
    }

    size_t output_size() const { return size_t(d.stride)*d.p.rows+2; }
    void reset() { CUDA(cudaMemset(out.data,0xa5,output_size()*sizeof(Word))); }
    void compare(Arm arm) const {
        d.check(ref.read(size_t(d.p.rows)*d.p.n),out.read(output_size()),names[arm]);
    }
};

static void parity(const Data& d, bool control) {
    Job job(d);
    job.reset();
    job.launch(baseline);
    job.launch(parent);
    job.compare(parent);
    job.reset();
    job.launch(wide);
    job.compare(wide);
    if (control) {
        wrong_order<<<1,1>>>(job.x.data+d.offset,job.w.data+d.offset,job.out.data,d.p);
        CUDA(cudaGetLastError());
        if (job.ref.read(1)[0] != 0 || job.out.read(1)[0] != 0x3f80) std::abort();
        std::puts("cancellation main=wide=0000 wrong=3f80");
    }
}

static void bench(TfWeightOnly p, int rounds, Device<unsigned>& scratch, int count) {
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    for (int rep = 0; rep < rounds; ++rep) {
        Data d(p,0,normal,0,42+rep);
        Job job(d);
        const size_t bytes = d.x.size()*2 + d.w.size()+d.s.size()+d.b.size()+size_t(p.rows)*p.n*2;
        if (rep == 0 || rep%2) job.launch(baseline);
        if (rep == 0) {
            job.launch(wide);
            if (p.format != 5) job.launch(fast);
        }
        const int arms = p.format == 5 ? 2 : 3;
        for (int index = 0; index < arms; ++index) {
            const int pos = rep%2 ? arms-1-index : index;
            Arm arm = pos == 0 ? baseline : pos == arms-1 ? wide : fast;
            if (arm != baseline) job.reset();
            evict<<<(count+255)/256,256>>>(scratch.data,count);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            using Clock = std::chrono::steady_clock;
            const auto begin = Clock::now();
            CUDA(cudaEventRecord(start));
            job.launch(arm);
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            const double wall = std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
            float ms;
            CUDA(cudaEventElapsedTime(&ms,start,stop));
            if (arm != baseline) job.compare(arm);
            std::printf("%d,%d,%d,%d,%d,%s,%.5f,%.5f,%zu,%.6f,%.4f\n",p.format,p.rows,p.n,p.k,rep,
                names[arm],ms,wall,bytes,bytes/273e6,2.0*p.rows*p.n*p.k/(ms*1e9));
            std::fflush(stdout);
        }
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

// One cold 2048-ID Qwen4-35B-A3B-FP8 pass without the head: both kernels, one tf_q4wide_dense reference.
static void weighted(int rounds, Device<unsigned>& scratch, int count) {
    if (!sm121) std::abort();
    struct Shape { int n, k, calls; };
    const Shape shapes[] = {
        {8192,2048,41},{8192,256,81},{4096,2048,30},{2048,4096,40},
        {2048,512,40},{2048,2048,1},{640,2048,10},{512,2048,100},
        {256,2048,40},{256,8192,81},{32,2048,60},{4,8192,80},{1,2048,40},
    };
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    for (int rep = 0; rep < rounds; ++rep) {
        double totals[2]{}, work = 0;
        int calls = 0;
        for (auto shape : shapes) {
            const auto [n,k,mult] = shape;
            Data d({2048,n,k,0,64,0,0,0,1},0,normal,0,42+rep);
            Job job(d);
            job.launch(baseline);
            job.launch(parent);
            job.launch(wide);
            calls += mult;
            work += 2.0*2048*n*k*mult;
            for (int i = 0; i < 2; ++i) {
                const int idx = i ^ (rep & 1);
                const Arm arm = idx ? wide : parent;
                job.reset();
                evict<<<(count+255)/256,256>>>(scratch.data,count);
                CUDA(cudaGetLastError());
                CUDA(cudaDeviceSynchronize());
                CUDA(cudaEventRecord(start));
                job.launch(arm);
                CUDA(cudaEventRecord(stop));
                CUDA(cudaEventSynchronize(stop));
                float ms;
                CUDA(cudaEventElapsedTime(&ms,start,stop));
                job.compare(arm);
                if (idx && std::strcmp(job.kernel,"tf_q4wide_dense") == 0) std::abort();
                totals[idx] += double(ms)*mult;
                std::printf("rep=%d N=%d K=%d calls=%d %s %s %.6f ms\n",rep,n,k,mult,names[arm],job.kernel,ms);
            }
        }
        if (calls != 644) std::abort();
        std::printf("weighted rep=%d parent=%.3f ms candidate=%.3f ms speedup=%.3f TF/s=%.3f\n",
            rep,totals[0],totals[1],totals[0]/totals[1],work/(totals[1]*1e9));
        std::fflush(stdout);
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
}

#include "q4wide_dispatch.cuh"

int main(int argc, char** argv) {
    cudaDeviceProp prop{};
    int dev = 0;
    CUDA(cudaGetDevice(&dev));
    CUDA(cudaGetDeviceProperties(&prop, dev));
    sm121 = prop.major == 12 && prop.minor == 1;
    if (argc == 2 && std::strcmp(argv[1],"packed") == 0) {
        for (int m : {1,15,16,17,127,128,129,512,1024,2048,4096,8192}) packed(m,4);
        return 0;
    }
    const char* formats[] = {"bf16","mlx4","mlx8","fp8","nvfp4","f16","check"};
    int fmt = 0;
    if (argc > 1) while (fmt < 7 && std::strcmp(argv[1],formats[fmt])) ++fmt;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 2;
    const bool mix = argc > 1 && std::strcmp(argv[1],"weighted") == 0;
    if ((fmt == 7 && !mix) || rounds < 1 || argc > 3) {
        std::fprintf(stderr,"usage %s [weighted|packed|check|bf16|mlx4|mlx8|fp8|nvfp4|f16] [rounds]\n",argv[0]);
        return 2;
    }
    cudaFuncAttributes attr{};
    int active;
    CUDA(cudaFuncGetAttributes(&attr,tf_q4wide_dense));
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,tf_q4wide_dense,256,0));
    std::printf("%s L2=%d regs=%d shared=%zu local=%zu blocks/SM=%d\n",
        prop.name,prop.l2CacheSize,attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,active);
    if (sm121) {
#define REPORT(name, threads) do { \
    CUDA(cudaFuncGetAttributes(&attr,name)); \
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,name,threads,0)); \
    std::printf(#name " regs=%d shared=%zu local=%zu blocks/SM=%d\n",attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,active); \
    if (active == 0) std::abort(); \
} while (false)
        REPORT(tf_q4wide_bf16_64,256);
        REPORT(tf_q4wide_bf16_32,128);
        REPORT(tf_q4wide_bf16_tiny,128);
#undef REPORT
    }
    sweep(parity);
    std::puts("all format and tail checks passed");
    if (fmt == 6) return 0;
    const int count = std::max(prop.l2CacheSize,1<<20)/2;
    Device<unsigned> scratch(count);
    CUDA(cudaMemset(scratch.data,0,count*sizeof(unsigned)));
    if (mix) { weighted(rounds,scratch,count); return 0; }
    std::puts("format,M,N,K,round,arm,event_ms,wall_ms,min_bytes,GB10_floor_ms,TFLOPs");
    // PLE key/value at ple_embed_dim=2048 share the QKV shape and add 2048x2048 respectively.
    const int shapes[][2] = {{8192,2048},{4096,2048},{640,2048},{512,2048},{256,2048},{32,2048},
        {1,2048},{2048,4096},{2048,512},{256,8192},{8192,256},{4,8192},{2048,2048}};
    for (int m : {512,1024,2048,4096,8192}) for (const auto& nk : shapes)
        bench({m,nk[0],nk[1],fmt,64,0,0,0,0.0137f},rounds,scratch,count);
    bench({1,248320,2048,fmt,64,0,0,0,0.0137f},rounds,scratch,count);
}
