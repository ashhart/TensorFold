// Volta (sm_70) BM == 16 small-row fast path for qmmf_body.cuh: bit-exact per-k16 tree with row weight reuse.
{
    const int rmax = min(M - m0, 16);
    const int g = lane >> 2, t = lane & 3;
    constexpr int TILE_BYTES = MODE == FP4 ? 64 * GS / 2 : MODE == BF16 ? 64 * GS * 2 : 64 * GS;
    constexpr int SCALE_TILE = (MODE == FP4 || MODE == FP8G) ? 64 * 4 : 64 * 2;
    const int sub_w = BN == 32 ? ((n0 % 64) / 32) * (TILE_BYTES / 2)
                               : BN == 16 ? ((n0 % 64) / 16) * (TILE_BYTES / 4) : 0;
    const int sub_s = BN == 32 ? ((n0 % 64) / 32) * (SCALE_TILE / 2) : 0;
    if (rmax == 1) {
        float racc[T::NT];
        [[maybe_unused]] float rtot[FUSE ? T::NT : 1];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) racc[j] = 0.0f;
        for (int it = 0; it < per; ++it) {
            if constexpr (FUSE) {
                if (it > 0 && it % slice_groups == 0) {
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        rtot[j] = it == slice_groups ? racc[j] : __fadd_rn(rtot[j], racc[j]);
                        racc[j] = 0.0f;
                    }
                }
            }
            const int grp = g0 + it;
            const size_t tile_idx = static_cast<size_t>(n0 / 64) * KG + grp;
            const unsigned char* pw = w + tile_idx * TILE_BYTES + sub_w;
            const uint8_t* ps = bs + tile_idx * SCALE_TILE + sub_s;
            const uint32_t* xr = reinterpret_cast<const uint32_t*>(x + static_cast<size_t>(m0) * ldx + grp * GS);
            uint4 wq[T::NT];
            uint32_t sq_g[T::NT];
            [[maybe_unused]] float pd[(MODE == MXFP8 || MODE == FP8G) ? T::NT : 1];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int jj = wn * T::NT + j;
                const int col_g = wn * (BN / WN) + j * 8 + g;
                if constexpr (MODE == FP4 || MODE == FP8G) {
                    sq_g[j] = __ldg(reinterpret_cast<const uint32_t*>(ps + col_g * 4));
                } else if constexpr (MODE == MXFP8) {
                    sq_g[j] = __ldg(reinterpret_cast<const uint16_t*>(ps + col_g * 2));
                }
                if constexpr (MODE == FP4) {
                    const uint2 u = __ldg(reinterpret_cast<const uint2*>(pw) + jj * 32 + lane);
                    wq[j] = make_uint4(u.x, u.y, 0u, 0u);
                } else if constexpr (MODE != BF16) {
                    wq[j] = __ldg(reinterpret_cast<const uint4*>(pw) + jj * 32 + lane);
                }
                if constexpr (MODE == MXFP8 || MODE == FP8G) pd[j] = 0.0f;
            }
#pragma unroll
#if defined(TF_QMMF_REVERSE_K16)
            for (int reverse = 0; reverse < GS / 16; ++reverse) {
                const int kt = GS / 16 - 1 - reverse;
#else
            for (int kt = 0; kt < GS / 16; ++kt) {
#endif
                const uint32_t ra0 = __ldg(xr + kt * 8 + t);
                const uint32_t ra2 = __ldg(xr + kt * 8 + 4 + t);
                [[maybe_unused]] uint2 vb[MODE == BF16 ? T::NT : 1];
                if constexpr (MODE == BF16) {
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
                        vb[j] = __ldg(reinterpret_cast<const uint2*>(pw) + ((wn * T::NT + j) * 4 + kt) * 32 + lane);
                }
                const float fa0l = __uint_as_float(ra0 << 16), fa0h = __uint_as_float(ra0 & 0xFFFF0000u);
                const float fa2l = __uint_as_float(ra2 << 16), fa2h = __uint_as_float(ra2 & 0xFFFF0000u);
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    uint32_t b0, b1;
                    if constexpr (MODE == FP4) {
                        const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                        b0 = fp4pair(word, (kt & 1) * 8);
                        b1 = fp4pair(word, (kt & 1) * 8 + 4);
                    } else if constexpr (MODE == BF16) {
                        b0 = vb[j].x;
                        b1 = vb[j].y;
                    } else {
                        const uint32_t word = comp(wq[j], kt);
                        b0 = fp8pair(word & 0xFFFFu);
                        b1 = fp8pair(word >> 16);
                    }
                    float p = fmaf(fa0l, __uint_as_float(b0 << 16),
                              fmaf(fa0h, __uint_as_float(b0 & 0xFFFF0000u),
                              fmaf(fa2l, __uint_as_float(b1 << 16),
                                   __fmul_rn(fa2h, __uint_as_float(b1 & 0xFFFF0000u)))));
                    p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
                    p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
                    if constexpr (MODE == FP8 || MODE == BF16) {
                        racc[j] = __fadd_rn(racc[j], p);
                    } else if constexpr (MODE == FP4) {
                        const float s = e4m3f(static_cast<uint8_t>(sq_g[j] >> (8 * kt)));
                        racc[j] = __fmaf_rn(p, s, racc[j]);
                    } else {
                        pd[j] = ((MODE == MXFP8 && (kt & 1) == 0) || (MODE == FP8G && kt == 0)) ? p : __fadd_rn(pd[j], p);
                        if ((MODE == MXFP8 && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1)) {
                            const float s = MODE == FP8G ? __uint_as_float(sq_g[j])
                                                         : e8m0f(static_cast<uint8_t>(sq_g[j] >> (8 * (kt / 2))));
                            racc[j] = __fmaf_rn(pd[j], s, racc[j]);
                        }
                    }
                }
            }
        }
        if constexpr (FUSE) {
            if (SK > 1) {
#pragma unroll
                for (int j = 0; j < T::NT; ++j) racc[j] = __fadd_rn(rtot[j], racc[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const float c0 = __shfl_sync(0xffffffffu, racc[j], t << 3);
            const float c1 = __shfl_sync(0xffffffffu, racc[j], (t << 3) | 4);
            if (g == 0) {
                acc[0][j][0] = c0;
                acc[0][j][1] = c1;
            }
        }
    } else if (rmax > 1) {
        constexpr int MR = (MODE == MXFP8 || MODE == FP8G) ? 4 : 9;
        static_assert(!FUSE || sizeof(float) * MR * T::NT * T::THREADS <= T::SMEM, "rtot fits in buf");
        float* rtot_s = reinterpret_cast<float*>(buf);
        for (int rb = 0; rb < rmax; rb += MR) {
            const int rcnt = min(MR, rmax - rb);
            float racc[MR][T::NT];
#pragma unroll
            for (int r = 0; r < MR; ++r)
#pragma unroll
                for (int j = 0; j < T::NT; ++j) racc[r][j] = 0.0f;
            for (int it = 0; it < per; ++it) {
                if constexpr (FUSE) {
                    if (it > 0 && it % slice_groups == 0) {
#pragma unroll
                        for (int r = 0; r < MR; ++r)
                            if (r < rcnt)
#pragma unroll
                                for (int j = 0; j < T::NT; ++j) {
                                    const int idx = (r * T::NT + j) * T::THREADS + tid;
                                    rtot_s[idx] = it == slice_groups ? racc[r][j] : __fadd_rn(rtot_s[idx], racc[r][j]);
                                    racc[r][j] = 0.0f;
                                }
                    }
                }
                const int grp = g0 + it;
                const size_t tile_idx = static_cast<size_t>(n0 / 64) * KG + grp;
                const unsigned char* pw = w + tile_idx * TILE_BYTES + sub_w;
                const uint8_t* ps = bs + tile_idx * SCALE_TILE + sub_s;
                uint4 wq[T::NT];
                uint32_t sq_g[T::NT];
                [[maybe_unused]] float pd[(MODE == MXFP8 || MODE == FP8G) ? MR : 1][T::NT];
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    const int jj = wn * T::NT + j;
                    const int col_g = wn * (BN / WN) + j * 8 + g;
                    if constexpr (MODE == FP4 || MODE == FP8G) {
                        sq_g[j] = __ldg(reinterpret_cast<const uint32_t*>(ps + col_g * 4));
                    } else if constexpr (MODE == MXFP8) {
                        sq_g[j] = __ldg(reinterpret_cast<const uint16_t*>(ps + col_g * 2));
                    }
                    if constexpr (MODE == FP4) {
                        const uint2 u = __ldg(reinterpret_cast<const uint2*>(pw) + jj * 32 + lane);
                        wq[j] = make_uint4(u.x, u.y, 0u, 0u);
                    } else if constexpr (MODE != BF16) {
                        wq[j] = __ldg(reinterpret_cast<const uint4*>(pw) + jj * 32 + lane);
                    }
                    if constexpr (MODE == MXFP8 || MODE == FP8G) {
#pragma unroll
                        for (int r = 0; r < MR; ++r) pd[r][j] = 0.0f;
                    }
                }
#pragma unroll
#if defined(TF_QMMF_REVERSE_K16)
                for (int reverse = 0; reverse < GS / 16; ++reverse) {
                    const int kt = GS / 16 - 1 - reverse;
#else
                for (int kt = 0; kt < GS / 16; ++kt) {
#endif
                    uint32_t b0[T::NT], b1[T::NT];
                    [[maybe_unused]] float sc[T::NT];
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        if constexpr (MODE == FP4) {
                            const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
                            b0[j] = fp4pair(word, (kt & 1) * 8);
                            b1[j] = fp4pair(word, (kt & 1) * 8 + 4);
                            sc[j] = e4m3f(static_cast<uint8_t>(sq_g[j] >> (8 * kt)));
                        } else if constexpr (MODE == BF16) {
                            const uint2 v = __ldg(reinterpret_cast<const uint2*>(pw) + ((wn * T::NT + j) * 4 + kt) * 32 + lane);
                            b0[j] = v.x;
                            b1[j] = v.y;
                        } else {
                            const uint32_t word = comp(wq[j], kt);
                            b0[j] = fp8pair(word & 0xFFFFu);
                            b1[j] = fp8pair(word >> 16);
                            if constexpr (MODE == MXFP8 || MODE == FP8G) {
                                if ((MODE == MXFP8 && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1))
                                    sc[j] = MODE == FP8G ? __uint_as_float(sq_g[j])
                                                         : e8m0f(static_cast<uint8_t>(sq_g[j] >> (8 * (kt / 2))));
                            }
                        }
                    }
                    const __nv_bfloat16* x_base = x + static_cast<size_t>(m0 + rb) * ldx + grp * GS;
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        if (r < rcnt) {
                            const uint32_t* xr = reinterpret_cast<const uint32_t*>(x_base + static_cast<size_t>(r) * ldx);
                            const uint32_t ra0 = __ldg(xr + kt * 8 + t);
                            const uint32_t ra2 = __ldg(xr + kt * 8 + 4 + t);
                            const float fa0l = __uint_as_float(ra0 << 16);
                            const float fa0h = __uint_as_float(ra0 & 0xFFFF0000u);
                            const float fa2l = __uint_as_float(ra2 << 16);
                            const float fa2h = __uint_as_float(ra2 & 0xFFFF0000u);
#pragma unroll
                            for (int j = 0; j < T::NT; ++j) {
                                float p = fmaf(fa0l, __uint_as_float(b0[j] << 16),
                                          fmaf(fa0h, __uint_as_float(b0[j] & 0xFFFF0000u),
                                          fmaf(fa2l, __uint_as_float(b1[j] << 16),
                                               __fmul_rn(fa2h, __uint_as_float(b1[j] & 0xFFFF0000u)))));
                                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 1));
                                p = __fadd_rn(p, __shfl_xor_sync(0xffffffffu, p, 2));
                                if constexpr (MODE == FP8 || MODE == BF16) {
                                    racc[r][j] = __fadd_rn(racc[r][j], p);
                                } else if constexpr (MODE == FP4) {
                                    racc[r][j] = __fmaf_rn(p, sc[j], racc[r][j]);
                                } else {
                                    pd[r][j] = ((MODE == MXFP8 && (kt & 1) == 0) || (MODE == FP8G && kt == 0))
                                                   ? p : __fadd_rn(pd[r][j], p);
                                    if ((MODE == MXFP8 && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1))
                                        racc[r][j] = __fmaf_rn(pd[r][j], sc[j], racc[r][j]);
                                }
                            }
                        }
                    }
                }
            }
            if constexpr (FUSE) {
                if (SK > 1) {
#pragma unroll
                    for (int r = 0; r < MR; ++r)
                        if (r < rcnt)
#pragma unroll
                            for (int j = 0; j < T::NT; ++j) {
                                const int idx = (r * T::NT + j) * T::THREADS + tid;
                                racc[r][j] = __fadd_rn(rtot_s[idx], racc[r][j]);
                            }
                }
            }
#pragma unroll
            for (int r = 0; r < MR; ++r) {
                if (r < rcnt) {
                    const int ro = rb + r;
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        const float c0 = __shfl_sync(0xffffffffu, racc[r][j], t << 3);
                        const float c1 = __shfl_sync(0xffffffffu, racc[r][j], (t << 3) | 4);
                        if (g == (ro & 7)) {
                            if (ro < 8) {
                                acc[0][j][0] = c0;
                                acc[0][j][1] = c1;
                            } else {
                                acc[0][j][2] = c0;
                                acc[0][j][3] = c1;
                            }
                        }
                    }
                }
            }
        }
    }
}
