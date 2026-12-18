#pragma once
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <map>
#include <tuple>

namespace clef::dense {
using B = __nv_bfloat16;

// One quad owns 32 inputs. cuBLASLt packs a 128 x 4 scale tile as [row % 32][row / 32][group % 4].
__global__ void quantize(const B* src, uint8_t* values, uint8_t* scales, int rows, int k, int stride) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const int row = i / k, col = i % k;
    const int tile = (row / 128) * (k / 128) + col / 128;
    const int sf = tile * 512 + row % 32 * 16 + row % 128 / 32 * 4 + col % 128 / 32;
    if (row >= rows) {
        if (col % 32 == 0) scales[sf] = 0;
        return;
    }
    const B* p = src + row * stride + col;
    alignas(16) B v[8];
    if (reinterpret_cast<uintptr_t>(p) % 16 == 0) {
        *reinterpret_cast<uint4*>(v) = *reinterpret_cast<const uint4*>(p);
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = p[j];
    }
    float amax = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(float(v[j])));
    const unsigned mask = 15u << (threadIdx.x % 32 & ~3);
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
    // ceil(log2(amax / 448)), biased by 127: 448 = 1.75 * 2^8.
    const int bits = __float_as_int(amax);
    int e = max(1, (bits >> 23) - 8 + ((bits & 0x7fffff) > 0x600000));
    if (amax == 0) e = 0;
    if (isinf(amax)) e = 127;
    const float mul = __int_as_float((254 - e) << 23);
    alignas(8) uint16_t q[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 x = make_float2(float(v[2*j]) * mul, float(v[2*j+1]) * mul);
        q[j] = __nv_cvt_float2_to_fp8x2(x, __NV_SATFINITE, __NV_E4M3);
    }
    *reinterpret_cast<uint2*>(values + i) = *reinterpret_cast<const uint2*>(q);
    if (col % 32 == 0) scales[sf] = uint8_t(e);
}

struct Matrix {
    uint8_t *values, *scales;
    void pack(const B* src, int rows, int k, int stride) const {
        const int padded = (rows + 127) & ~127;
        quantize<<<padded * k / 2048, 256>>>(src, values, scales, rows, k, stride);
        CUDA_TRY(cudaGetLastError());
    }
};

// Single stream, one record at a time. Adjacent projections of the same input can share its packed rows.
struct Engine {
    cublasLtHandle_t lt = nullptr;
    Matrix x{};
    std::map<std::tuple<const B*, int, int>, Matrix> weights;
    ~Engine() {
        if (lt) cublasLtDestroy(lt);
        if (x.values) cudaFree(x.values);
        for (auto& item : weights) if (item.second.values) cudaFree(item.second.values);
    }
    static void allocate(Matrix& a, size_t bytes) {
        CUDA_TRY(cudaMalloc(&a.values, bytes + bytes / 32));
        a.scales = a.values + bytes;
    }
    void open() {
        BLAS_TRY(cublasLtCreate(&lt));
        allocate(x, 8192 * 4096);
    }
    void bind(const std::string& name, const B* w, int n, int k, int rank, int world) {
        if (name.rfind("layers.", 0) != 0) return;
        const auto key = name.substr(name.find('.', 7) + 1);
        const bool qkv = key == "linear_attn.in_proj_qkv.weight", z = key == "linear_attn.in_proj_z.weight";
        const bool q = key == "self_attn.q_proj.weight", o = key == "self_attn.o_proj.weight";
        if (!qkv && !z && !q && !o && key != "linear_attn.out_proj.weight") return;
        auto save = [&](const B* p, int rows, int width) {
            auto entry = weights.try_emplace(std::make_tuple(p, rows, width), Matrix{});
            if (!entry.second) return;
            auto& a = entry.first->second;
            allocate(a, size_t(rows) * width);
            a.pack(p, rows, width, k);
        };
        // Layer zero, tracing and records too short to shard still need the complete matrices.
        save(w, n, k);
        if (world == 1) return;
        if (qkv) {
            const int d = 2048 / world;
            for (int start : {0, 2048}) save(w + (start + rank * d) * k, d, k);
            save(w + (4096 + rank * 2 * d) * k, 2 * d, k);
        } else if (z || q) {
            const int rows = n / (q ? 2 : world);
            save(w + (q ? rank % 2 : rank) * rows * k, rows, k);
        } else {
            const int width = k / (o ? 2 : world);
            save(w + (o ? rank % 2 : rank) * width, n, width);
        }
    }
    void multiply(const B* w, B* out, int m, int n, int k, int ldo, void* workspace, size_t bytes) const {
        const Matrix a = weights.at({w, n, k});
        cublasLtMatmulDescOpaque_t desc;
        BLAS_TRY(cublasLtMatmulDescInit(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto set = [&](cublasLtMatmulDescAttributes_t attr, auto value) {
            BLAS_TRY(cublasLtMatmulDescSetAttribute(&desc, attr, &value, sizeof(value)));
        };
        set(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        set(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
        set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a.scales);
        set(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, x.scales);
        cublasLtMatrixLayoutOpaque_t wa, xb, yc;
        // A 2048-row band keeps whole scale tiles in L2; 16 CTAs across fill 48 SMs only in triples of row tiles.
        const int tiles = (m + 127) / 128;
        const int band = n == 8192 && tiles <= 9 && tiles % 3 == 0 ? 2048 : n;
        BLAS_TRY(cublasLtMatrixLayoutInit(&wa, CUDA_R_8F_E4M3, k, band, k));
        BLAS_TRY(cublasLtMatrixLayoutInit(&xb, CUDA_R_8F_E4M3, k, m, k));
        BLAS_TRY(cublasLtMatrixLayoutInit(&yc, CUDA_R_16BF, band, m, ldo));
        cublasLtMatmulPreferenceOpaque_t pref;
        BLAS_TRY(cublasLtMatmulPreferenceInit(&pref));
        BLAS_TRY(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
        cublasLtMatmulHeuristicResult_t choice;
        int found = 0;
        BLAS_TRY(cublasLtMatmulAlgoGetHeuristic(lt, &desc, &wa, &xb, &yc, &yc, &pref, 1, &choice, &found));
        if (!found) throw std::runtime_error("No Clef-2 MXFP8 dense algorithm");
        const float one = 1, zero = 0;
        for (int start = 0; start < n; start += band) {
            if (start) set(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, a.scales + start * k / 32);
            BLAS_TRY(cublasLtMatmul(lt, &desc, &one, a.values + start * k, &wa, x.values, &xb, &zero,
                                   out + start, &yc, out + start, &yc, &choice.algo, workspace, bytes, nullptr));
        }
    }
};
} // namespace clef::dense
