// Metal 4 NAX dense FITQ 2.0 kernels: 0-atomic L2 Split-K GEMV + epi, m1_128, fused shared GU, m16, p64.

// BF16 -> sign_in + H128 -> half x_rot for dense decode/verify/prefill.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_dense_fitq2_rot_in_h16(
    const device bfloat* x [[buffer(0)]],
    device half* x_rot [[buffer(1)]],
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.y, blk = tg.x * 4u + uint(sg), base = blk * 128u;
    if (row >= a.rows || base >= a.k) return;
    const device bfloat* xr = x + ulong(row) * a.x_stride;
    device half* yd = x_rot + ulong(row) * a.k;
    float v[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint c = base + uint(lane) + 32u * j;
        v[j] = float(xr[c]) * ((a.rot_in > 1u) ? q4_fq2_sign(a.sign_in, c) : 1.0f);
    }
    if (a.rot_in == 128u) {
        q4_fq2_hadamard128(v, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) yd[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) yd[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j]);
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
template <uint NSG>
inline void q4_fq2_rot_in_tg_r1(
    const device bfloat* x, const device uint* sign_in, uint rot_in, uint k,
    ushort sg, ushort lane, threadgroup half* x_rot
) {
    const uint blocks = k >> 7u;
    for (uint blk = uint(sg); blk < blocks; blk += NSG) {
        const uint base = blk * 128u;
        float v[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = base + uint(lane) + 32u * j;
            v[j] = float(x[c]) * ((rot_in > 1u) ? q4_fq2_sign(sign_in, c) : 1.0f);
        }
        if (rot_in == 128u) {
            q4_fq2_hadamard128(v, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) x_rot[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) x_rot[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j]);
        }
    }
}

// 0-atomic, 0-K-barrier, 1KB-SRAM 1-row dense GEMV for huge N (lm_head): 1 TG = 128 rows (4 N x 2 K).
template <uint FIXED_CODE>
inline void q4_fq2_dense_m1_128_impl(
    const device half* x_rot, device bfloat* y_out, constant Qwen4Fitq2DenseArgs& a,
    uint tg_x, ushort sg, ushort lane, threadgroup float* part
) {
    const uint base = tg_x * 128u;
    if (base >= a.n) return;
    const uint n_grp = uint(sg) & 3u, k_grp = uint(sg) >> 2u;
    const uint tile_n = tg_x * 4u + n_grp, k_tiles = a.k >> 4u;
    const uint kt0 = (k_tiles * k_grp) >> 1u, kt1 = (k_tiles * (k_grp + 1u)) >> 1u, steps = kt1 - kt0;
    const device uint* r0 = a.payload + ulong(tile_n) * a.tile_n_stride + ulong(kt0) * ulong(2u * a.words);
    const device half* x0 = x_rot + 16u * kt0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FIXED_CODE != 0u) q4_fq2_gemv_m1_kloop<FIXED_CODE>(r0, x0, steps, lane, acc0, acc1);
    else q4_fq2_gemv_m1_dispatch(a.code, a.words, r0, x0, steps, lane, acc0, acc1);
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    if ((lane & 1u) == 0u) {
        const uint b = uint(sg) * 32u + (uint(lane) >> 1u);
        part[b] = acc0;
        part[b + 16u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, col = base + c;
            v[j] = ((part[c] + part[128u + c]) * a.unit) * a.s_row[col];
        }
        if (a.rot_out == 128u) {
            q4_fq2_hadamard128(v, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = base + uint(lane) + 32u * j;
                y_out[a.y_col_off + col] = bfloat((v[j] * 0.08838834764831845f) * q4_fq2_sign(a.sign_out, col));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = base + uint(lane) + 32u * j;
                y_out[a.y_col_off + col] = bfloat(v[j]);
            }
        }
    }
}

#define Q4_FQ2_DENSE_M1_128(NAME, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device half* x_rot [[buffer(0)]], device bfloat* y_out [[buffer(1)]], \
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]], uint tg_x [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float part[256u]; \
    q4_fq2_dense_m1_128_impl<FIXED_CODE>(x_rot, y_out, a, tg_x, sg, lane, part); \
}

Q4_FQ2_DENSE_M1_128(qwen4_dense_fitq2_nax_m1_128, 0u)
Q4_FQ2_DENSE_M1_128(qwen4_dense_fitq2_nax_m1_128_fq6, 14u)
#undef Q4_FQ2_DENSE_M1_128

// 0-atomic L2-cached Split-K GEMV stage 1: grid [N/32, ks, 1], 128 threads (inline 2KB x_tg slice or prerot half).
template <uint FIXED_CODE>
inline void q4_fq2_dense_m1_split_impl(
    const device uchar* x_in, device float* sums, constant Qwen4Fitq2DenseArgs& a,
    uint2 tg, ushort sg, ushort lane, threadgroup half* x_tg, threadgroup float* part
) {
    const uint w0 = 32u * tg.x;
    if (w0 >= a.n) return;
    const uint ks = a.ks_flags & 0xFFFFu;
    const bool prerot = (a.ks_flags & 0x10000u) != 0u;
    const uint k_tiles = a.k >> 4u, total_s = ks * 4u, slice = tg.y * 4u + uint(sg);
    const uint tg_kt0 = (k_tiles * tg.y) / ks;
    const uint kt0 = (k_tiles * slice) / total_s, kt1 = (k_tiles * (slice + 1u)) / total_s, steps = kt1 - kt0;
    const device uint* r0 = a.payload + ulong(tg.x) * a.tile_n_stride + ulong(kt0) * ulong(2u * a.words);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (!prerot) {
        const uint tg_kt1 = (k_tiles * (tg.y + 1u)) / ks;
        const uint k_off = tg_kt0 << 4u, chunk_k = (tg_kt1 - tg_kt0) << 4u, blocks = chunk_k >> 7u;
        const device bfloat* xr = reinterpret_cast<const device bfloat*>(x_in);
        for (uint blk = uint(sg); blk < blocks; blk += 4u) {
            const uint loc = blk * 128u, glb = k_off + loc;
            float v[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint c = glb + uint(lane) + 32u * j;
                v[j] = float(xr[c]) * ((a.rot_in > 1u) ? q4_fq2_sign(a.sign_in, c) : 1.0f);
            }
            if (a.rot_in == 128u) {
                q4_fq2_hadamard128(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) x_tg[loc + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j] * 0.08838834764831845f);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) x_tg[loc + uint(lane) + 32u * j] = q4_fq2_clamp_half(v[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup half* x0 = x_tg + 16u * (kt0 - tg_kt0);
        if constexpr (FIXED_CODE != 0u) q4_fq2_gemv_m1_kloop<FIXED_CODE>(r0, x0, steps, lane, acc0, acc1);
        else q4_fq2_gemv_m1_dispatch(a.code, a.words, r0, x0, steps, lane, acc0, acc1);
    } else {
        const device half* x0 = reinterpret_cast<const device half*>(x_in) + 16u * kt0;
        if constexpr (FIXED_CODE != 0u) q4_fq2_gemv_m1_kloop<FIXED_CODE>(r0, x0, steps, lane, acc0, acc1);
        else q4_fq2_gemv_m1_dispatch(a.code, a.words, r0, x0, steps, lane, acc0, acc1);
    }
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    if ((lane & 1u) == 0u) {
        const uint b = uint(sg) * 32u + (uint(lane) >> 1u);
        part[b] = acc0;
        part[b + 16u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        sums[ulong(tg.y) * a.n + w0 + lane] = part[lane] + part[32u + lane] + part[64u + lane] + part[96u + lane];
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_dense_fitq2_m1_split(
    const device uchar* x_in [[buffer(0)]], device float* sums [[buffer(1)]],
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half x_tg[1024u];
    threadgroup float part[128u];
    q4_fq2_dense_m1_split_impl<0u>(x_in, sums, a, tg, sg, lane, x_tg, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_dense_fitq2_m1_split_fq6(
    const device uchar* x_in [[buffer(0)]], device float* sums [[buffer(1)]],
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
) {
    threadgroup half x_tg[1024u];
    threadgroup float part[128u];
    q4_fq2_dense_m1_split_impl<14u>(x_in, sums, a, tg, sg, lane, x_tg, part);
}

// 0-atomic L2-cached Split-K epilogue stage 2: grid [N/128, 1, 1], 32 threads (1 SG per 128-wide H128 block).
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_dense_fitq2_m1_epi(
    const device float* sums [[buffer(0)]], device bfloat* y_out [[buffer(1)]],
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]], uint tg_x [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]
) {
    const uint base = tg_x * 128u;
    if (base >= a.n) return;
    const uint ks = a.ks_flags & 0xFFFFu;
    float v[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint col = base + uint(lane) + 32u * j;
        float acc_k = 0.0f;
        for (uint ki = 0u; ki < ks; ++ki) acc_k += sums[ulong(ki) * a.n + col];
        v[j] = (acc_k * a.unit) * a.s_row[col];
    }
    if (a.rot_out == 128u) {
        q4_fq2_hadamard128(v, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + uint(lane) + 32u * j;
            y_out[a.y_col_off + col] = bfloat((v[j] * 0.08838834764831845f) * q4_fq2_sign(a.sign_out, col));
        }
    } else {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + uint(lane) + 32u * j;
            y_out[a.y_col_off + col] = bfloat(v[j]);
        }
    }
}

// Multi-row (2 <= rows <= 16) Split-K dense FITQ 2.0 NAX verify/decode kernel.
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_dense_fitq2_nax_m16(
    const device half* x_rot [[buffer(0)]], coherent(device) device float* sums [[buffer(1)]],
    device bfloat* y_out [[buffer(2)]], device atomic_uint* cnt [[buffer(3)]],
    constant Qwen4Fitq2DenseArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup union { uint tbuf[4u * 128u]; float part[4u * 16u * 32u]; } sm;
    threadgroup uint flag;
    const uint w0 = 32u * tg.x;
    if (w0 >= a.n) return;
    const uint ks = a.ks_flags & 0xFFFFu;
    const uint k_tiles = a.k >> 4u, total_s = ks * 4u, slice = tg.y * 4u + uint(sg);
    const uint kt0 = (k_tiles * slice) / total_s, kt1 = (k_tiles * (slice + 1u)) / total_s, steps = kt1 - kt0;
    const short2 home = q4_fq2_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y), s = hx >> 2u;
    const device uint* r0 = a.payload + ulong(tg.x) * a.tile_n_stride + ulong(kt0) * ulong(2u * a.words);
    const bool live0 = hy < a.rows, live1 = (hy + 8u) < a.rows;
    const device half* x0 = x_rot + ulong(live0 ? hy : 0u) * a.k + hx + 16u * kt0;
    const device half* x1 = x_rot + ulong(live1 ? (hy + 8u) : 0u) * a.k + hx + 16u * kt0;
    threadgroup uint* st = sm.tbuf + uint(sg) * 128u;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    q4_fq2_vec_kloop_dispatch<true>(a.code, a.words, r0, x0, x1, steps, hy, s, live0, live1, lane, st, op, left, right, acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live0) {
        const uint p = (uint(sg) * 16u + hy) * 32u + hx;
        for (short e = 0; e < 4; ++e) { sm.part[p + uint(e)] = acc[e]; sm.part[p + 16u + uint(e)] = acc[8 + e]; }
    }
    if (live1) {
        const uint p1 = (uint(sg) * 16u + hy + 8u) * 32u + hx;
        for (short e = 0; e < 4; ++e) { sm.part[p1 + uint(e)] = acc[4 + e]; sm.part[p1 + 16u + uint(e)] = acc[12 + e]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = uint(sg); r < a.rows; r += 4u) {
        const float v = sm.part[r * 32u + lane] + sm.part[(16u + r) * 32u + lane]
                      + sm.part[(32u + r) * 32u + lane] + sm.part[(48u + r) * 32u + lane];
        sums[(ulong(tg.y) * a.rows + r) * a.n + w0 + lane] = v;
    }
    const uint block = tg.x >> 2u;
    if (!q4_fq2_last_tg(cnt + block, 4u * ks, tid, &flag)) return;
    const uint base = block * 128u;
    for (uint r = uint(sg); r < a.rows; r += 4u) {
        float v[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint col = base + uint(lane) + 32u * j;
            float acc_k = 0.0f;
            for (uint ki = 0u; ki < ks; ++ki) acc_k += sums[(ulong(ki) * a.rows + r) * a.n + col];
            v[j] = (acc_k * a.unit) * a.s_row[col];
        }
        if (a.rot_out == 128u) {
            q4_fq2_hadamard128(v, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = base + uint(lane) + 32u * j;
                y_out[ulong(r) * a.y_stride + a.y_col_off + col] = bfloat((v[j] * 0.08838834764831845f) * q4_fq2_sign(a.sign_out, col));
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const uint col = base + uint(lane) + 32u * j;
                y_out[ulong(r) * a.y_stride + a.y_col_off + col] = bfloat(v[j]);
            }
        }
    }
}

// Fused 1-row shared-expert gate + up + H128 + SwiGLU + down.sign_in + H128 -> half act_rot (0-K-barrier GEMV).
template <uint FIXED_CODE>
inline void q4_fq2_shared_gu_m1_impl(
    const device bfloat* x_raw, coherent(device) device float* sums_g, coherent(device) device float* sums_u,
    device half* act_rot, device atomic_uint* cnt, constant Qwen4Fitq2SharedGuArgs& a,
    uint3 tg, ushort sg, ushort lane, uint tid, threadgroup half* x_tg, threadgroup float* part, threadgroup float* tmp, threadgroup uint* flag
) {
    const bool is_u = (tg.z != 0u);
    constant Qwen4Fitq2DenseArgs& d = is_u ? a.u : a.g;
    q4_fq2_rot_in_tg_r1<8u>(x_raw, d.sign_in, d.rot_in, d.k, sg, lane, x_tg);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint w0 = 32u * tg.x, k_tiles = d.k >> 4u;
    const uint kt0 = (k_tiles * uint(sg)) >> 3u, kt1 = (k_tiles * (uint(sg) + 1u)) >> 3u, steps = kt1 - kt0;
    const device uint* r0 = d.payload + ulong(tg.x) * d.tile_n_stride + ulong(kt0) * ulong(2u * d.words);
    const threadgroup half* x0 = x_tg + 16u * kt0;
    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (FIXED_CODE != 0u) q4_fq2_gemv_m1_kloop<FIXED_CODE>(r0, x0, steps, lane, acc0, acc1);
    else q4_fq2_gemv_m1_dispatch(d.code, d.words, r0, x0, steps, lane, acc0, acc1);
    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);
    if ((lane & 1u) == 0u) {
        const uint b = uint(sg) * 32u + (uint(lane) >> 1u);
        part[b] = acc0;
        part[b + 16u] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = part[lane];
        #pragma unroll
        for (uint o = 1u; o < 8u; ++o) v += part[o * 32u + lane];
        (is_u ? sums_u : sums_g)[w0 + lane] = v;
    }
    const uint block = tg.x >> 2u;
    if (!q4_fq2_last_tg(cnt + block, 8u, tid, flag)) return;
    const uint base = block * 128u;
    if (sg == 0u) {
        float vg[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { const uint n = base + uint(lane) + 32u * j; vg[j] = (sums_g[n] * a.g.unit) * a.g.s_row[n]; }
        if (a.g.rot_out == 128u) q4_fq2_hadamard128(vg, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            const float gv = float(bfloat((a.g.rot_out == 128u) ? ((vg[j] * 0.08838834764831845f) * q4_fq2_sign(a.g.sign_out, n)) : vg[j]));
            const float ex = precise::exp(-abs(gv));
            tmp[c] = float(bfloat((gv < 0.0f ? gv * ex : gv) / (1.0f + ex)));
        }
    } else if (sg == 1u) {
        float vu[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) { const uint n = base + uint(lane) + 32u * j; vu[j] = (sums_u[n] * a.u.unit) * a.u.s_row[n]; }
        if (a.u.rot_out == 128u) q4_fq2_hadamard128(vu, lane);
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            tmp[128u + c] = float(bfloat((a.u.rot_out == 128u) ? ((vu[j] * 0.08838834764831845f) * q4_fq2_sign(a.u.sign_out, n)) : vu[j]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float dv[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            const uint c = uint(lane) + 32u * j, n = base + c;
            dv[j] = float(bfloat(tmp[c] * tmp[128u + c])) * ((a.down_rot_in > 1u) ? q4_fq2_sign(a.down_sign_in, n) : 1.0f);
        }
        if (a.down_rot_in == 128u) {
            q4_fq2_hadamard128(dv, lane);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) act_rot[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(dv[j] * 0.08838834764831845f);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) act_rot[base + uint(lane) + 32u * j] = q4_fq2_clamp_half(dv[j]);
        }
    }
}

#define Q4_FQ2_SHARED_GU_M1(NAME, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    const device bfloat* x_raw [[buffer(0)]], coherent(device) device float* sums_g [[buffer(1)]], \
    coherent(device) device float* sums_u [[buffer(2)]], device half* act_rot [[buffer(3)]], \
    device atomic_uint* cnt [[buffer(4)]], constant Qwen4Fitq2SharedGuArgs& a [[buffer(5)]], \
    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup half x_tg[2048u]; \
    threadgroup union { float part[256u]; float tmp[256u]; } sm; \
    threadgroup uint flag; \
    q4_fq2_shared_gu_m1_impl<FIXED_CODE>(x_raw, sums_g, sums_u, act_rot, cnt, a, tg, sg, lane, tid, x_tg, sm.part, sm.tmp, &flag); \
}

Q4_FQ2_SHARED_GU_M1(qwen4_dense_fitq2_gu_swiglu_m1, 0u)
Q4_FQ2_SHARED_GU_M1(qwen4_dense_fitq2_gu_swiglu_m1_fq6, 14u)
#undef Q4_FQ2_SHARED_GU_M1

// Double-buffered dense FITQ 2.0 NAX prefill GEMM reading pre-rotated half x_rot (BM=64, BN=128, 9.2 KB TG SRAM).
template <uint FIXED_CODE>
inline void q4_fq2_dense_p64_impl(
    const device half* x_rot, device bfloat* y_out, constant Qwen4Fitq2DenseArgs& a,
    uint2 tg, ushort sg, ushort lane, uint tid, threadgroup half* Xs, threadgroup float* Ys
) {
    constexpr uint XLD = 36u;
    const uint m0 = tg.y * 64u, n0 = tg.x * 128u;
    if (m0 >= a.rows || n0 >= a.n) return;
    const uint count = min(64u, a.rows - m0), k_tiles = a.k >> 4u;
    const uint tile_n = tg.x * 4u + uint(sg), w0 = tile_n * 32u;
    const bool active_sg = w0 < a.n;
    const short2 home = q4_fq2_frag_home(lane);
    const uint hx = uint(home.x), hy = uint(home.y), s = hx >> 2u;
    const device uint* r0 = active_sg ? (a.payload + ulong(tile_n) * a.tile_n_stride) : a.payload;
    const bool has_m1 = count > 16u, has_m2 = count > 32u, has_m3 = count > 48u;
    using namespace mpp::tensor_ops;
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    #pragma clang loop unroll(full)
    for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; acc2[e] = 0.0f; acc3[e] = 0.0f; }
    const uint load_r0 = tid >> 2u, load_r1 = load_r0 + 32u, load_c = (tid & 3u) << 3u;
    const bool load_ok0 = load_r0 < count, load_ok1 = load_r1 < count;
    const device half* x_base0 = x_rot + ulong(m0 + (load_ok0 ? load_r0 : 0u)) * a.k + load_c;
    const device half* x_base1 = x_rot + ulong(m0 + (load_ok1 ? load_r1 : 0u)) * a.k + load_c;
    auto load_x = [&](threadgroup half* Xb, uint step) {
        const uint k0 = step * 16u;
        const bool has_s1 = (step + 1u) < k_tiles;
        *(threadgroup half4*)(Xb + load_r0 * XLD + load_c) = load_ok0 ? *(const device half4*)(x_base0 + k0) : half4(half(0.0h));
        *(threadgroup half4*)(Xb + load_r0 * XLD + load_c + 4u) = (load_ok0 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base0 + k0 + 4u) : half4(half(0.0h));
        if (has_m2) {
            *(threadgroup half4*)(Xb + load_r1 * XLD + load_c) = load_ok1 ? *(const device half4*)(x_base1 + k0) : half4(half(0.0h));
            *(threadgroup half4*)(Xb + load_r1 * XLD + load_c + 4u) = (load_ok1 && (has_s1 || load_c < 16u)) ? *(const device half4*)(x_base1 + k0 + 4u) : half4(half(0.0h));
        }
    };
    if (k_tiles > 0u) load_x(Xs, 0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 0u; step < k_tiles; step += 2u) {
        const uint cur = (step >> 1u) & 1u, nxt = cur ^ 1u;
        const uint sub_n = ((step + 1u) < k_tiles) ? 2u : 1u;
        const bool has_next = (step + 2u) < k_tiles;
        if (has_next) load_x(Xs + nxt * (64u * XLD), step + 2u);
        if (active_sg) {
            if constexpr (FIXED_CODE != 0u) q4_fq2_pre_sub<FIXED_CODE, true, XLD>(r0, Xs + cur * (64u * XLD), sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
            else q4_fq2_pre_dispatch<true, XLD>(a.code, a.words, r0, Xs + cur * (64u * XLD), sub_n, hx, hy, s, has_m1, has_m2, has_m3, op, left, right, acc0, acc1, acc2, acc3);
        }
        if (has_next) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint blk16 = 0u; blk16 < 4u; ++blk16) {
        const uint m_base = blk16 * 16u;
        if (m_base >= count) break;
        const uint rem = min(16u, count - m_base);
        if (active_sg) {
            const uint sg_col = uint(sg) * 32u + hx;
            auto emit_acc = [&](const thread decltype(acc0)& cc) {
                if (hy < rem) {
                    #pragma unroll
                    for (short e = 0; e < 4; ++e) {
                        const uint c0 = sg_col + uint(e), c1 = c0 + 16u;
                        Ys[hy * 128u + c0] = (cc[e] * a.unit) * a.s_row[n0 + c0];
                        Ys[hy * 128u + c1] = (cc[8 + e] * a.unit) * a.s_row[n0 + c1];
                    }
                }
                if (hy + 8u < rem) {
                    #pragma unroll
                    for (short e = 0; e < 4; ++e) {
                        const uint c0 = sg_col + uint(e), c1 = c0 + 16u;
                        Ys[(hy + 8u) * 128u + c0] = (cc[4 + e] * a.unit) * a.s_row[n0 + c0];
                        Ys[(hy + 8u) * 128u + c1] = (cc[12 + e] * a.unit) * a.s_row[n0 + c1];
                    }
                }
            };
            if (blk16 == 0u) emit_acc(acc0);
            else if (blk16 == 1u) emit_acc(acc1);
            else if (blk16 == 2u) emit_acc(acc2);
            else emit_acc(acc3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = uint(sg); r < rem; r += 4u) {
            float v[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) v[j] = Ys[r * 128u + uint(lane) + 32u * j];
            if (a.rot_out == 128u) {
                q4_fq2_hadamard128(v, lane);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint col = n0 + uint(lane) + 32u * j;
                    y_out[ulong(m0 + m_base + r) * a.y_stride + a.y_col_off + col] = bfloat((v[j] * 0.08838834764831845f) * q4_fq2_sign(a.sign_out, col));
                }
            } else {
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const uint col = n0 + uint(lane) + 32u * j;
                    y_out[ulong(m0 + m_base + r) * a.y_stride + a.y_col_off + col] = bfloat(v[j]);
                }
            }
        }
        if (m_base + 16u < count) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define Q4_FQ2_DENSE_P64(NAME, FIXED_CODE) \
[[kernel, max_total_threads_per_threadgroup(128)]] void NAME( \
    const device half* x_rot [[buffer(0)]], device bfloat* y_out [[buffer(1)]], \
    constant Qwen4Fitq2DenseArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) { \
    threadgroup union { half Xs[2u * 64u * 36u]; float Ys[16u * 128u]; } sm; \
    q4_fq2_dense_p64_impl<FIXED_CODE>(x_rot, y_out, a, tg, sg, lane, tid, sm.Xs, sm.Ys); \
}

Q4_FQ2_DENSE_P64(qwen4_dense_fitq2_nax_p64_prerot, 0u)
Q4_FQ2_DENSE_P64(qwen4_dense_fitq2_nax_p64_fq6, 14u)
#undef Q4_FQ2_DENSE_P64
#endif
