// SM120 4-warp collaborative sliding-window decode attention (BF16 KV, 36.25 KiB smem = 2 CTAs/SM).
namespace ink2 {

__device__ __forceinline__ void attnSlideV2(const uint16_t* __restrict__ q, const uint16_t* __restrict__ kc,
                                            const uint16_t* __restrict__ vc, const uint16_t* __restrict__ tab,
                                            const Seg* __restrict__ segs, const int2* __restrict__ tiles,
                                            float* __restrict__ part_o, float2* __restrict__ part_ml, int heads,
                                            int kv_heads, int ring, int window, int chunk, int chunks, float scale) {
    __shared__ __align__(16) uint16_t ks[kKeys * kPad];
    __shared__ __align__(16) uint16_t vs[kKeys * kPad];
    __shared__ float sh_mx[4][16];
    __shared__ uint32_t sh_p[8][32][2];

    const int2 tile = tiles[blockIdx.x];
    const Seg s = segs[tile.x];
    const int group = heads / kv_heads;
    const int total = s.n * group;
    const int m0 = tile.y;
    const int m_last = min(m0 + 63, total - 1);
    const int tile_hi = s.p0 + m_last / group;
    const int tile_lo = max(0, s.p0 + m0 / group - window + 1);
    const int kvh = blockIdx.y;
    const int c = tile_lo / chunk + static_cast<int>(blockIdx.z);
    const int b_lo = c * chunk, b_hi = b_lo + chunk - 1;
    if (b_lo > tile_hi || b_hi < tile_lo) return;

    const int k_lo = max(b_lo, tile_lo), k_hi = min(b_hi, tile_hi);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const size_t head_base = s.off + static_cast<size_t>(kvh) * ring * kDim;

    auto loadTile = [&](int kt) {
        const size_t slot0 = static_cast<size_t>(kt % ring);
        for (int e = threadIdx.x; e < kKeys * (kDim / 8); e += 128) {
            const int key = e >> 4, col = (e & 15) * 8;
            const int kp = kt + key;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (kp >= k_lo && kp <= k_hi) {
                const size_t at = head_base + (slot0 + key) * kDim + col;
                kv = *reinterpret_cast<const uint4*>(kc + at);
                vv = *reinterpret_cast<const uint4*>(vc + at);
            }
            *reinterpret_cast<uint4*>(ks + key * kPad + col) = kv;
            *reinterpret_cast<uint4*>(vs + key * kPad + col) = vv;
        }
    };

    auto compute64 = [&](int kt, const uint32_t qa[8][4], const bool ok[2], const int pos[2], const int lo[2],
                         const size_t prow[2], float acc[4][4], float m[2], float l[2]) {
        // Split Q*K^T across all 4 warps: warp w computes j = 2*w, 2*w+1 (16 keys of the 64-key tile).
        float sc[2][4];
        float mx_w[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * warp + jj;
            sc[jj][0] = sc[jj][1] = sc[jj][2] = sc[jj][3] = 0.0f;
            const uint16_t* krow = ks + (8 * j + g) * kPad + 2 * t;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(krow + 16 * k);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(krow + 16 * k + 8);
                qmm_frag::mma(sc[jj], qa[k][0], qa[k][1], qa[k][2], qa[k][3], b0, b1);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = e >> 1;
                const int kp = kt + 8 * j + 2 * t + (e & 1);
                const bool live = ok[i] && kp >= lo[i] && kp <= pos[i] && kp >= b_lo && kp <= b_hi;
                const int d = pos[i] - kp;
                const float bias = live && d < kExtent ? bf(tab[prow[i] * kExtent + d]) : 0.0f;
                sc[jj][e] = live ? (sc[jj][e] * scale + bias) * kLog2e : -INFINITY;
                mx_w[i] = fmaxf(mx_w[i], sc[jj][e]);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mx_w[i] = fmaxf(mx_w[i], __shfl_xor_sync(0xffffffffu, mx_w[i], 1));
            mx_w[i] = fmaxf(mx_w[i], __shfl_xor_sync(0xffffffffu, mx_w[i], 2));
            if (t == 0) sh_mx[warp][g + 8 * i] = mx_w[i];
        }
        __syncthreads();

        // Exact cross-warp max reduction, online softmax rescale, and split bf16 P packing.
        float alpha[2], mu[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = g + 8 * i;
            const float mx = fmaxf(fmaxf(sh_mx[0][r], sh_mx[1][r]), fmaxf(sh_mx[2][r], sh_mx[3][r]));
            const float mn = fmaxf(m[i], mx);
            mu[i] = mn == -INFINITY ? 0.0f : mn;
            alpha[i] = exp2f(m[i] - mu[i]);
            m[i] = mn;
        }
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * warp + jj;
            uint16_t pv[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) pv[e] = tobf(exp2f(sc[jj][e] - mu[e >> 1]));
            sh_p[j][lane][0] = pack(pv[0], pv[1]);
            sh_p[j][lane][1] = pack(pv[2], pv[3]);
        }
#pragma unroll
        for (int nl = 0; nl < 4; ++nl) {
            acc[nl][0] *= alpha[0];
            acc[nl][1] *= alpha[0];
            acc[nl][2] *= alpha[1];
            acc[nl][3] *= alpha[1];
        }
        __syncthreads();

        // The denominator in tf_ink2_attn's order: scale l first, then add each row's 16 probabilities in j, e order.
        if (warp == 0) {
            l[0] *= alpha[0];
            l[1] *= alpha[1];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t p0 = sh_p[j][lane][0], p1 = sh_p[j][lane][1];
                l[0] += bf(static_cast<uint16_t>(p0 & 0xffffu));
                l[0] += bf(static_cast<uint16_t>(p0 >> 16));
                l[1] += bf(static_cast<uint16_t>(p1 & 0xffffu));
                l[1] += bf(static_cast<uint16_t>(p1 >> 16));
            }
        }

        // Split P*V across all 4 warps: warp w owns 4 output N-tiles (32 dims: 32*w .. 32*w + 31).
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t a0 = sh_p[2 * u][lane][0];
            const uint32_t a1 = sh_p[2 * u][lane][1];
            const uint32_t a2 = sh_p[2 * u + 1][lane][0];
            const uint32_t a3 = sh_p[2 * u + 1][lane][1];
            const uint16_t* v0 = vs + (16 * u + 2 * t) * kPad + g;
#pragma unroll
            for (int nl = 0; nl < 4; ++nl) {
                const uint16_t* vp = v0 + 8 * (4 * warp + nl);
                const uint32_t b0 = pack(vp[0], vp[kPad]);
                const uint32_t b1 = pack(vp[8 * kPad], vp[9 * kPad]);
                qmm_frag::mma(acc[nl], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    };

    const bool single_tile = (chunk == kKeys);
    const int kt0 = k_lo & ~(kKeys - 1);
    if (single_tile) {
        loadTile(kt0);
        __syncthreads();
    }

    for (int m_sub = 0; m_sub < 64 && m0 + m_sub < total; m_sub += 16) {
        int mr[2], pos[2], lo[2];
        bool ok[2];
        size_t prow[2];
        uint32_t qa[8][4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mr[i] = m0 + m_sub + g + i * 8;
            ok[i] = mr[i] < total;
            const int lr = ok[i] ? mr[i] / group : 0;
            pos[i] = ok[i] ? s.p0 + lr : -1;
            lo[i] = max(0, pos[i] - window + 1);
            prow[i] = static_cast<size_t>(s.row0 + lr) * heads + kvh * group + (ok[i] ? mr[i] % group : 0);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(q + prow[i] * kDim + 16 * k + 2 * t);
                qa[k][i] = ok[i] ? src[0] : 0u;
                qa[k][i + 2] = ok[i] ? src[4] : 0u;
            }
        }
        float acc[4][4];
#pragma unroll
        for (int nl = 0; nl < 4; ++nl) acc[nl][0] = acc[nl][1] = acc[nl][2] = acc[nl][3] = 0.0f;
        float m[2] = {-INFINITY, -INFINITY};
        float l[2] = {0.0f, 0.0f};

        if (single_tile) {
            compute64(kt0, qa, ok, pos, lo, prow, acc, m, l);
        } else {
            for (int kt = kt0; kt <= k_hi; kt += kKeys) {
                loadTile(kt);
                __syncthreads();
                compute64(kt, qa, ok, pos, lo, prow, acc, m, l);
            }
        }

        if (warp == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
                l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!ok[i] || c < lo[i] / chunk || c > pos[i] / chunk || b_lo > pos[i]) continue;
            const size_t at = prow[i] * chunks + (c - lo[i] / chunk);
            if (warp == 0 && t == 0) part_ml[at] = make_float2(m[i], l[i]);
            float* o = part_o + at * kDim + 2 * t;
#pragma unroll
            for (int nl = 0; nl < 4; ++nl) {
                const int n = 4 * warp + nl;
                *reinterpret_cast<float2*>(o + 8 * n) = make_float2(acc[nl][2 * i], acc[nl][2 * i + 1]);
            }
        }
    }
}

}  // namespace ink2
