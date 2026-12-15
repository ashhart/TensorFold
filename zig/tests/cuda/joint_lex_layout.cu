// Exercise both layouts against independent host indexing and a wrong-layout control.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "../../kernels/cuda/joint_schema.cu"

static void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template<class T> static T* upload(const std::vector<T>& v) {
    T* p;
    check(cudaMalloc(&p, v.size()*sizeof(T)));
    check(cudaMemcpy(p, v.data(), v.size()*sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

int main() {
    const std::vector<int> ids{0, 63, 64, 127, 63, 7, 8, 65};
    const std::vector<int> spans{0, 1, 1, 5, 2, 8, 7, 8};
    const int n = static_cast<int>(spans.size()/2);
    int* ix = upload(ids);
    int* ranges = upload(spans);
    for (int dim : {2048, 4096}) {
        std::vector<__nv_bfloat16> plain(128*dim), packed(128*dim);
        for (int r=0; r<128; ++r) for (int c=0; c<dim; ++c)
            plain[r*dim+c] = __float2bfloat16(float((r*41+c*17)%503-251)/16.f);
        // Invert the tile layout by iterating storage in physical order.
        int p=0;
        for (int row=0; row<128; row+=64) for (int col=0; col<dim; col+=64)
            for (int i=0; i<8; ++i) for (int j=0; j<4; ++j)
                for (int lane=0; lane<32; ++lane) for (int e=0; e<4; ++e) {
                    int r=row+i*8+lane/4, c=col+j*16+(lane%4)*2+e%2+(e/2)*8;
                    packed[p++] = plain[r*dim+c];
                }
        std::vector<float> expected(n*dim, 0.25f);
        for (int s=0; s<n; ++s) for (int k=spans[2*s]; k<spans[2*s+1]; ++k)
            for (int d=0; d<dim; ++d) expected[s*dim+d] += __bfloat162float(plain[ids[k]*dim+d]);
        for (int mode : {0, 1, 2}) {
            std::vector<float> got(n*dim, 0.25f);
            auto* table = upload(mode == 1 ? plain : packed);
            auto* out = upload(got);
            tf_js_lex_sums_v2<<<dim3(dim/256,n),256>>>(reinterpret_cast<uint16_t*>(table), ix, dim, ranges, out, mode!=0);
            check(cudaGetLastError());
            check(cudaMemcpy(got.data(), out, got.size()*sizeof(float), cudaMemcpyDeviceToHost));
            check(cudaFree(table));
            check(cudaFree(out));
            if ((got==expected) != (mode!=2)) {
                std::fprintf(stderr, "width %d mode %d failed\n",dim,mode);
                return 1;
            }
        }
        std::printf("width %d: packed and row-major exact, wrong layout detected\n",dim);
    }
    check(cudaFree(ix));
    check(cudaFree(ranges));
}
