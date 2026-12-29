// router_gemv.cu's narrow_kernel over a gate in 12 bits (TF_DSV41_PACK12): the same sums in the same order.
#pragma once
#include "pack12.cuh"

constexpr int P_GROUPS = NV / 4;                                       // a row's groups: 4 vectors, 3 reads a lane
// the packed gate (pack12.zig) in bytes: a head a row, a row's codes, then the groups kept in BF16
constexpr int P_HEAD = 64, P_CODES = P_GROUPS * 3 * 512, P_KEPT = 4 * 512;

// one lane's share of a packed row: two groups in flight, handed out in order
struct PackedRow {
    const uint8_t* codes;
    const uint8_t* kept;
    uint64_t pol;
    float scale;                                                       // a head's bytes 0..31: its exponent, by lane
    uint2 wide;                                                        // bytes 32..39: groups kept, the first's place
    uint4 ring[2][3];

    __device__ __forceinline__ void ask(int g) {
#pragma unroll
        for (int q = 0; q < 3; ++q)
            ring[g & 1][q] = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(codes + (3 * g + q) * 512), pol);
    }
    __device__ __forceinline__ void open(const uint16_t* w, int E, int e, int lane) {
        const uint8_t* at = reinterpret_cast<const uint8_t*>(w);
        const uint8_t* head = at + (size_t)e * P_HEAD;
        codes = at + (size_t)E * P_HEAD + (size_t)e * P_CODES + lane * 16;
        kept = at + (size_t)E * (P_HEAD + P_CODES) + lane * 16;
        pol = tf_common::ld_nc_evict_pol();
        scale = __uint_as_float((uint32_t)__ldg(head + lane) << 23);
        wide = __ldg(reinterpret_cast<const uint2*>(head + 32));
        ask(0);
        ask(1);
    }
    // group g's 4 x 8 weights; groups are taken in order
    __device__ __forceinline__ void next(int g, float (&f)[4][8]) {
        const uint4 (&c)[3] = ring[g & 1];
        dsv41_p12::widen8(c[0].x, c[0].y, c[0].z, scale, f[0]);
        dsv41_p12::widen8(c[0].w, c[1].x, c[1].y, scale, f[1]);
        dsv41_p12::widen8(c[1].z, c[1].w, c[2].x, scale, f[2]);
        dsv41_p12::widen8(c[2].y, c[2].z, c[2].w, scale, f[3]);
        if (g + 2 < P_GROUPS) ask(g + 2);
        if (__builtin_expect((wide.x >> g) & 1u, 0)) {                 // a handful a gate, one warp in fifty
            const uint8_t* at = kept + (size_t)(wide.y + __popc(wide.x & ((1u << g) - 1u))) * P_KEPT;
#pragma unroll
            for (int v = 0; v < 4; ++v)
                widen8(ldg_stream(reinterpret_cast<const uint16_t*>(at + v * 512)), f[v]);
        }
    }
};

template <int RT, int NW>
__global__ void __launch_bounds__(NW * 32) packed_kernel(const Args a) {
    constexpr int T = NW * 32;
    constexpr bool USE_SHX = (RT >= 4 && NW >= 4);
    union Smem {
        uint16_t xsh[USE_SHX ? 2 : 1][USE_SHX ? RT : 1][USE_SHX ? CK : 1];
        int tail_sh[GROUP_INTS];
    };
    __shared__ __align__(16) Smem smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.y * RT;
    const int nr = min(RT, a.R - r0);
    const int e = blockIdx.x * NW + warp;
    const bool live = e < a.E;

    float bias_warm = 0.0f;                                            // as narrow_kernel: warm for the tail
    if (a.select && lane == 0 && live) bias_warm = __ldg(a.bias + e);
    PackedRow w;
    w.open(a.w, a.E, live ? e : 0, lane);

    float acc[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = 0.0f;
    auto load_xchunk = [&](int c) {
        constexpr int XU = RT * (CK / 8);
        for (int u = tid; u < XU; u += T) {
            const int row = u >> 6, col8 = u & 63;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (row < nr)
                v = __ldg(reinterpret_cast<const uint4*>(a.x + (size_t)(r0 + row) * a.xs + c * CK + col8 * 8));
            *reinterpret_cast<uint4*>(&smem.xsh[c & 1][row][col8 * 8]) = v;
        }
    };
    if constexpr (USE_SHX) {
        load_xchunk(0);
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < P_GROUPS; ++g) {
        float wf[4][8];
        w.next(g, wf);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int j = g * 4 + v, c = j / JC, jj = j % JC;
            if constexpr (USE_SHX) if (jj == 0 && c + 1 < NC) load_xchunk(c + 1);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                float xf[8];
                if constexpr (USE_SHX) {
                    widen8(*reinterpret_cast<const uint4*>(&smem.xsh[c & 1][r][(jj * 32 + lane) * 8]), xf);
                } else {
                    if (!(live && r < nr)) continue;
                    widen8(ldg_keep(a.x + (size_t)(r0 + r) * a.xs + (size_t)(j * 32 + lane) * 8), xf);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[v][i], acc[r]);
            }
            if constexpr (USE_SHX) if (jj == JC - 1 && c + 1 < NC) __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < RT; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == r && r < nr && live) {
            a.lg[(size_t)(r0 + r) * a.E + e] = v;
        }
    }
    if (a.select) {
        tail<NW, true>(a, r0, nr, tid, smem.tail_sh);
    }
    (void)bias_warm;
}

// how many of a packed gate's values, read as packed_kernel reads them, are not the BF16 gate's bit for bit
extern "C" __global__ void __launch_bounds__(32)
tf_dsv41_router_pack12_check(const uint16_t* gate, const uint16_t* packed, int* bad, int E) {
    const int lane = threadIdx.x, e = blockIdx.x;
    PackedRow w;
    w.open(packed, E, e, lane);
    int lost = 0;
#pragma unroll
    for (int g = 0; g < P_GROUPS; ++g) {
        float wf[4][8], want[8];
        w.next(g, wf);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            widen8(__ldg(reinterpret_cast<const uint4*>(gate + (size_t)e * D + ((g * 4 + v) * 32 + lane) * 8)), want);
#pragma unroll
            for (int i = 0; i < 8; ++i) lost += __float_as_uint(want[i]) != __float_as_uint(wf[v][i]);
        }
    }
    if (lost) atomicAdd(bad, lost);
}
