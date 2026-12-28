// Fast single-CTA TOK=16 selfplan, register-only SiLU+rot256, and occ=4 TOK=64 mixed MoE kernels.
#pragma once

// Single-CTA self-plan and TOK=16 segment builder for experts <= 256 via fused prefix scan.
extern "C" __global__ void __launch_bounds__(256) tf_fitq_moe_selfplan_t16_fast(
    MoePlan p, MoeSide gu, MoeSide dn, MoeMix mx_gu, MoeMix mx_dn,
    int single_gu, int single_dn, uint8_t* codes_gu, uint8_t* codes_dn, int* live_out) {
    using namespace tf_fitq;
    __shared__ int s_cnt[256];
    __shared__ int s_run[256];
    __shared__ int s_wsum[8];
    __shared__ int s_picks[1024];
    const int tid = int(threadIdx.x);
    const int E = p.experts;
    const int P = p.npairs;
    s_cnt[tid] = 0;
    __syncthreads();
    if (P <= 1024) {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            s_picks[i] = e;
            if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
        }
    } else {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();
    const int c = (tid < E) ? s_cnt[tid] : 0;
    const int nch = (c > 0) ? ((c + 15) >> 4) : 0;
    int first = 0, seg0 = 0, tot_seg = 0;
    if (P < 65536) {
        int tot_pk = 0;
        const int pk_excl = w6_scan256_excl((nch << 16) | c, s_wsum, &tot_pk);
        first = pk_excl & 0xFFFF;
        seg0 = pk_excl >> 16;
        tot_seg = tot_pk >> 16;
    } else {
        int tot_p = 0;
        first = w6_scan256_excl(c, s_wsum, &tot_p);
        __syncthreads();
        seg0 = w6_scan256_excl(nch, s_wsum, &tot_seg);
    }
    s_run[tid] = first;
    __syncthreads();
    const int slots = p.slots;
    const bool p2 = (slots > 0) && ((slots & (slots - 1)) == 0);
    const int sh = p2 ? (__ffs(slots) - 1) : 0;
    if (P <= 1024) {
        for (int i = tid; i < P; i += 256) {
            const int e = s_picks[i];
            if (e >= 0 && e < E) {
                const int pos = atomicAdd(&s_run[e], 1);
                const_cast<int*>(p.members)[pos] = i;
                p.tok[pos] = p2 ? (i >> sh) : (i / slots);
                p.sidx[pos] = e;
            }
        }
    } else {
        for (int i = tid; i < P; i += 256) {
            const int e = p.picks[i];
            if (e >= 0 && e < E) {
                const int pos = atomicAdd(&s_run[e], 1);
                const_cast<int*>(p.members)[pos] = i;
                p.tok[pos] = p2 ? (i >> sh) : (i / slots);
                p.sidx[pos] = e;
            }
        }
    }
    if (c > 0) {
        const int per_gu = gu.n128 >> 7, per_dn = dn.n128 >> 7;
        const uint8_t cd_gu = single_gu >= 0 ? uint8_t(single_gu) : mx_gu.code[mx_gu.of[tid]];
        const uint8_t cd_dn = single_dn >= 0 ? uint8_t(single_dn) : mx_dn.code[mx_dn.of[tid]];
        for (int ch = 0; ch < nch; ++ch) {
            const int si = seg0 + ch;
            if (si < p.nitems) {
                const int cf = first + 16 * ch;
                const int cc = min(16, c - 16 * ch);
                moe_seg(gu.segs[si], gu, gu.w + tid, cc, p.tok + cf, 0, cf, si * per_gu);
                moe_seg(dn.segs[si], dn, dn.w + tid, cc, nullptr, cf, cf, si * per_dn);
                codes_gu[si] = cd_gu;
                codes_dn[si] = cd_dn;
            }
        }
    }
    if (tid == 0) {
        const int live = min(tot_seg, p.nitems);
        live_out[0] = live;
        live_out[1] = live;
    }
}

// Register-only 64-thread SiLU*mul + FWHT-256 + int8 quant for width=512, rot_in=256.
extern "C" __global__ void __launch_bounds__(64, 8) tf_fitq_moe_act_r256_fast(
    const __nv_bfloat16* __restrict__ H, int ldh,
    const uint32_t* __restrict__ signs, const int* __restrict__ sidx, int sstride,
    int8_t* __restrict__ xq, int ldx, float* __restrict__ amax_out, int* __restrict__ sum_out) {
    using namespace tf_fitq;
    __shared__ float r_mx[2];
    __shared__ int r_sum[2];
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x), lane = tid & 31, w = tid >> 5, base = tid * 8;
    const __nv_bfloat16* g = H + size_t(row) * ldh;
    const __nv_bfloat16* u = g + 512;
    const uint4 g8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(g + base));
    const uint4 u8 = w6_ldg_cs4(reinterpret_cast<const uint4*>(u + base));
    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(&g8);
    const __nv_bfloat16* ub = reinterpret_cast<const __nv_bfloat16*>(&u8);
    float x[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float gf = __bfloat162float(gb[k]);
        const __nv_bfloat16 ob = __float2bfloat16_rn(gf / (1.0f + expf(-gf)) * __bfloat162float(ub[k]));
        x[k] = __bfloat162float(ob);
    }
    if (signs) {
        const int si = sidx ? sidx[row] : 0;
        const uint32_t sw = __ldg(signs + size_t(si) * sstride + (base >> 5)) >> (base & 31);
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fneg_if(x[j], (sw >> j) & 1u);
    }
#pragma unroll
    for (int h = 1; h < 8; h <<= 1)
#pragma unroll
        for (int j = 0; j < 8; ++j)
            if (!(j & h)) {
                const float a = x[j], b = x[j + h];
                x[j] = fadd(a, b);
                x[j + h] = fsub(a, b);
            }
#pragma unroll
    for (int dl = 1; dl < 32; dl <<= 1) {
        const uint32_t up = (lane & dl) ? 1u : 0u;
#pragma unroll
        for (int j = 0; j < 8; ++j) x[j] = fadd(__shfl_xor_sync(0xffffffffu, x[j], dl), fneg_if(x[j], up));
    }
    float m = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = fabsf(x[j]);
        m = fmaxf(m, a == a ? a : __int_as_float(0x7F800000));
    }
    m = warp_max(m);
    if (lane == 0) r_mx[w] = m;
    __syncthreads();
    const float amax = fmaxf(r_mx[0], r_mx[1]);
    const bool bad = amax == __int_as_float(0x7F800000);
    const float s = amax > 0.f && !bad ? fdiv(127.f, amax) : 0.f;
    int sum = 0;
    uint32_t pck[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t r[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            r[q] = f2u(fadd(fmul(bad ? 0.f : x[4 * k + q], s), 12582912.f));
            sum += int(int8_t(r[q] & 255u));
        }
        pck[k] = __byte_perm(__byte_perm(r[0], r[1], 0x0040), __byte_perm(r[2], r[3], 0x0040), 0x5410);
    }
    w7_st_cs2(reinterpret_cast<uint2*>(xq + size_t(row) * ldx + base), make_uint2(pck[0], pck[1]));
    sum = warp_isum(sum);
    if (lane == 0) r_sum[w] = sum;
    __syncthreads();
    if (tid == 0) {
        amax_out[row] = bad ? __int_as_float(0x7FFFFFFF) : amax;
        sum_out[row] = r_sum[0] + r_sum[1];
    }
}

// High-occupancy (128 regs -> occ=4 sm_80 / occ=3 sm_86, 0 spills) mixed-code t2..t6 TOK=64 prefill MoE kernels.
extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_moe_pre4_mix_t6_o4_rf(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(64, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_w3_seg<tf_fitq::SyAv4f4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 1: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 2: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 3: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T3p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 4: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T4, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 5: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 6: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 8: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq2, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 9: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq2p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 10: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq3, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 11: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq6, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        case 12: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq5p5, false>(segs, per_u, nth, nullptr, 0, nullptr, nullptr); break;
        default: break;
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_fitq_moe_pre4_mix_t6_o4_out(
    const tf_fitq::Seg* segs, const uint8_t* codes, const int* live, int per_u,
    float* y_f32, int ldy, const int* members, const uint16_t* hdn_base) {
    const int nseg = *live, si = int(blockIdx.x) / per_u;
    if (si >= nseg) return;
    const int nth = min(64, segs[si].ntok);
    if (nth <= 0) return;
    switch (codes[si]) {
        case 0: tf_fitq::gpre4_w3_seg<tf_fitq::SyAv4f4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 1: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 2: tf_fitq::gpre4_w3_seg<tf_fitq::SyAvT3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 3: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T3p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 4: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T4, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 5: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 6: tf_fitq::gpre4_w3_seg<tf_fitq::Fq10T6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 8: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq2, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 9: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq2p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 10: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq3, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 11: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq6, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        case 12: tf_fitq::gpre4_w3_seg<tf_fitq::Fq20Fq5p5, true>(segs, per_u, nth, y_f32, ldy, members, hdn_base); break;
        default: break;
    }
}
