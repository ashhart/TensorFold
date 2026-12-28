// The two-Spark 100K trial gained 2% with tiled logits. Keep the FMA chain and XOR order for near-tied picks.
namespace dsv41_rg {

__device__ __forceinline__ uint64_t ldg_evict_last_pol() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint4 ldg_evict_last(const uint16_t* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint4*>(p));
#endif
}

}  // namespace dsv41_rg

extern "C" __global__ void __launch_bounds__(512, 1)
tf_dsv41_router_gemm_exact(const dsv41_rg::Args a) {
    using namespace dsv41_rg;
    static_assert(NV % 2 == 0, "even NV for 2-stage double buffer");
    // Each ping-pong buffer holds 32 rows and 32 experts, striped by word to avoid bank conflicts.
    extern __shared__ __align__(16) uint32_t smem_u32[];
    auto xsh_at = [&](int buf, int w, int row, int col) -> uint32_t& {
        return smem_u32[(((buf * 4 + w) * 32 + row) * 32) + col];
    };
    auto wsh_at = [&](int buf, int w, int exp, int col) -> uint32_t& {
        return smem_u32[8192 + (((buf * 4 + w) * 32 + exp) * 32) + col];
    };

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;                       // 0..3 (row warp)
    const int wn = warp & 3;                        // 0..3 (expert warp)
    const int mr = wm * 8;                          // local row base in CTA [0..24]
    const int ne = wn * 8;                          // local expert base in CTA [0..24]

    const int r0 = (int)blockIdx.y * 32;
    const int e0 = (int)blockIdx.x * 32;
    const int nr = min(32, a.R - r0);
    const int ne_cta = min(32, a.E - e0);

    const uint64_t wpol = ldg_evict_last_pol();

    // Load the same eight consecutive BF16 values per lane as GEMV, then reuse each across eight outputs.
    const int xr0 = warp;
    const int xr1 = warp + 16;
    const int we0 = warp;
    const int we1 = warp + 16;
    const uint16_t* xp0 = (xr0 < nr) ? (a.x + (size_t)(r0 + xr0) * (size_t)a.xs + (size_t)lane * 8) : nullptr;
    const uint16_t* xp1 = (xr1 < nr) ? (a.x + (size_t)(r0 + xr1) * (size_t)a.xs + (size_t)lane * 8) : nullptr;
    const uint16_t* wp0 = (we0 < ne_cta) ? (a.w + (size_t)(e0 + we0) * (size_t)D + (size_t)lane * 8) : nullptr;
    const uint16_t* wp1 = (we1 < ne_cta) ? (a.w + (size_t)(e0 + we1) * (size_t)D + (size_t)lane * 8) : nullptr;

    auto load_tile = [&](int j, uint4& xv0, uint4& xv1, uint4& wv0, uint4& wv1) {
        const size_t koff = (size_t)j * 256;
        xv0 = xp0 ? __ldg(reinterpret_cast<const uint4*>(xp0 + koff)) : make_uint4(0u, 0u, 0u, 0u);
        xv1 = xp1 ? __ldg(reinterpret_cast<const uint4*>(xp1 + koff)) : make_uint4(0u, 0u, 0u, 0u);
        wv0 = wp0 ? ldg_evict_last(wp0 + koff, wpol) : make_uint4(0u, 0u, 0u, 0u);
        wv1 = wp1 ? ldg_evict_last(wp1 + koff, wpol) : make_uint4(0u, 0u, 0u, 0u);
    };

    auto store_tile = [&](int buf, const uint4& xv0, const uint4& xv1, const uint4& wv0, const uint4& wv1) {
        xsh_at(buf, 0, xr0, lane) = xv0.x; xsh_at(buf, 1, xr0, lane) = xv0.y;
        xsh_at(buf, 2, xr0, lane) = xv0.z; xsh_at(buf, 3, xr0, lane) = xv0.w;
        xsh_at(buf, 0, xr1, lane) = xv1.x; xsh_at(buf, 1, xr1, lane) = xv1.y;
        xsh_at(buf, 2, xr1, lane) = xv1.z; xsh_at(buf, 3, xr1, lane) = xv1.w;
        wsh_at(buf, 0, we0, lane) = wv0.x; wsh_at(buf, 1, we0, lane) = wv0.y;
        wsh_at(buf, 2, we0, lane) = wv0.z; wsh_at(buf, 3, we0, lane) = wv0.w;
        wsh_at(buf, 0, we1, lane) = wv1.x; wsh_at(buf, 1, we1, lane) = wv1.y;
        wsh_at(buf, 2, we1, lane) = wv1.z; wsh_at(buf, 3, we1, lane) = wv1.w;
    };

    float acc[8][8];
#pragma unroll
    for (int e = 0; e < 8; ++e)
#pragma unroll
        for (int r = 0; r < 8; ++r) acc[e][r] = 0.0f;

    uint4 xv0, xv1, wv0, wv1;
    load_tile(0, xv0, xv1, wv0, wv1);
    store_tile(0, xv0, xv1, wv0, wv1);
    __syncthreads();

    auto step = [&](int cur, int nxt, int j, bool has_next) {
        if (has_next) load_tile(j + 1, xv0, xv1, wv0, wv1);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t xw[8], ww[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) xw[r] = xsh_at(cur, w, mr + r, lane);
#pragma unroll
            for (int e = 0; e < 8; ++e) ww[e] = wsh_at(cur, w, ne + e, lane);
            // Low bf16 (i = 2*w): exact widen8 low-half bit shift
            float wf[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) wf[e] = __uint_as_float(ww[e] << 16);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float xf = __uint_as_float(xw[r] << 16);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e][r] = __fmaf_rn(xf, wf[e], acc[e][r]);
            }
            // High bf16 (i = 2*w + 1): exact widen8 high-half bit mask
#pragma unroll
            for (int e = 0; e < 8; ++e) wf[e] = __uint_as_float(ww[e] & 0xffff0000u);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float xf = __uint_as_float(xw[r] & 0xffff0000u);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[e][r] = __fmaf_rn(xf, wf[e], acc[e][r]);
            }
        }
        if (has_next) {
            store_tile(nxt, xv0, xv1, wv0, wv1);
            __syncthreads();
        }
    };

#pragma unroll 1
    for (int j = 0; j < NV; j += 2) {
        step(0, 1, j, true);
        step(1, 0, j + 1, j + 2 < NV);
    }

    // Exact 5-stage XOR butterfly (identical to gemv_kernel) + coalesced 8-lane store per row.
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int rg = r0 + mr + r;
        float out_v = 0.0f;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            float v = acc[e][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == e) out_v = v;
        }
        if (lane < 8 && rg < a.R && (e0 + ne + lane) < a.E) {
            a.lg[(size_t)rg * a.E + (e0 + ne + lane)] = out_v;
        }
    }
    // After the last barrier, reuse the tile storage for up to 32 x 9 picks. Grouping uses a separate kernel.
    if (a.select) tail<16, false>(a, r0, nr, tid, reinterpret_cast<int*>(smem_u32));
}
