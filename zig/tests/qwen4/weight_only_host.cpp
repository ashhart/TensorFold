// Execute the shared device arithmetic over owned CPU buffers with the kernels' exact shuffle tree.
#include <stdint.h>
#include <math.h>
#include <string.h>
static float from_bits(unsigned x) { float out; memcpy(&out,&x,4);return out; }
static unsigned to_bits(float x) { unsigned out;memcpy(&out,&x,4);return out; }
static float half_value(unsigned short bits) {
    const unsigned sign=unsigned(bits&0x8000)<<16, exp=(bits>>10)&31, mant=bits&1023;
    if(exp==31) return from_bits(sign|0x7f800000u|(mant?0x400000u:0));
    const float v=exp?ldexpf(float(1024+mant),int(exp)-25):ldexpf(float(mant),-24);
    return (bits&0x8000)?-v:v;
}
#define TF_INLINE inline
#define TF_DATA
#define TF_INDEX uint64_t
#define TF_FROM_BITS from_bits
#define TF_TO_BITS to_bits
#define TF_LDEXP ldexpf
#define TF_FMA fmaf
#define TF_HALF half_value
#include "../../kernels/metal/core/weight_only.h"
#include "../../kernels/cuda/torch_ops/argmax_order.h"
extern "C" int tf_weight_only_params_size() {return sizeof(TfWeightOnly);}
extern "C" void tf_weight_only_cpu(const unsigned short* x,const unsigned char* w,const unsigned char* s,
    const unsigned char* b,unsigned short* out,TfWeightOnly p,int control,int repetition) {
    for(int row=0;row<p.rows;++row) for(int col=0;col<p.n;++col) {
        float total=0;
        for(int first=0;first<p.k;first+=p.group) {
            float partial[32];
            for(int lane=0;lane<32;++lane) partial[lane]=tf_wo_partial(x,w,s,b,p,row,col,first,lane,control);
            for(int offset=16;offset;offset>>=1) {
                float next[32];for(int lane=0;lane<32;++lane) {
                    next[lane]=partial[lane]+partial[lane^offset];
                    if(control==4) next[lane]=tf_wo_bf(tf_wo_round(next[lane]));
                }
                memcpy(partial,next,sizeof(partial));
            }
            total+=partial[0];if(control==4) total=tf_wo_bf(tf_wo_round(total));
        }
        if(control==1&&isnan(total)) total=0;
        if(control==2) total+=float(repetition);
        out[uint64_t(row)*p.n+col]=tf_wo_round(total);
    }
}

struct HostU4 { uint32_t x, y, z, w; };
static inline HostU4 host_load_u4(const void* ptr, int idx) {
    HostU4 out;
    memcpy(&out, static_cast<const unsigned char*>(ptr) + uint64_t(idx) * 16ull, 16);
    return out;
}
static inline float host_pair_fma(float a0, float w0, float a1, float w1, int control) {
    float s = fmaf(a0, w0, 0.0f);
    if (control == 4) s = tf_wo_bf(tf_wo_round(s));
    s = fmaf(a1, w1, s);
    if (control == 4) s = tf_wo_bf(tf_wo_round(s));
    return s;
}
static inline float host_add_group(float total, float g, int control) {
    total += g;
    if (control == 4) total = tf_wo_bf(tf_wo_round(total));
    return total;
}
static inline float host_reduce32(float partial[32], int control) {
    for (int offset = TF_WO_REDUCE32; offset; offset >>= 1) {
        float next[32];
        for (int lane = 0; lane < 32; ++lane) {
            next[lane] = partial[lane] + partial[lane ^ offset];
            if (control == 4) next[lane] = tf_wo_bf(tf_wo_round(next[lane]));
        }
        memcpy(partial, next, sizeof(next));
    }
    return partial[0];
}
// Simulates the exact 4-thread-per-group uint4 butterfly reduction (tf_wo_m_bf16_group4t / tf_wo_c_bf16_group4t).
static inline float host_bf16_group4t(const unsigned short* x_row, const unsigned char* w_col, int first, int control) {
    float p[4][8];
    for (int t = 0; t < 4; ++t) {
        const int idx0 = (first >> 3) + t;
        const int idx1 = idx0 + 4;
        const HostU4 x0 = host_load_u4(x_row, idx0);
        const HostU4 x1 = host_load_u4(x_row, idx1);
        const HostU4 w0 = host_load_u4(w_col, idx0);
        const HostU4 w1 = host_load_u4(w_col, idx1);
        p[t][0] = host_pair_fma(tf_wo_bf_lo(x0.x), tf_wo_bf_lo(w0.x), tf_wo_bf_lo(x1.x), tf_wo_bf_lo(w1.x), control);
        p[t][1] = host_pair_fma(tf_wo_bf_hi(x0.x), tf_wo_bf_hi(w0.x), tf_wo_bf_hi(x1.x), tf_wo_bf_hi(w1.x), control);
        p[t][2] = host_pair_fma(tf_wo_bf_lo(x0.y), tf_wo_bf_lo(w0.y), tf_wo_bf_lo(x1.y), tf_wo_bf_lo(w1.y), control);
        p[t][3] = host_pair_fma(tf_wo_bf_hi(x0.y), tf_wo_bf_hi(w0.y), tf_wo_bf_hi(x1.y), tf_wo_bf_hi(w1.y), control);
        p[t][4] = host_pair_fma(tf_wo_bf_lo(x0.z), tf_wo_bf_lo(w0.z), tf_wo_bf_lo(x1.z), tf_wo_bf_lo(w1.z), control);
        p[t][5] = host_pair_fma(tf_wo_bf_hi(x0.z), tf_wo_bf_hi(w0.z), tf_wo_bf_hi(x1.z), tf_wo_bf_hi(w1.z), control);
        p[t][6] = host_pair_fma(tf_wo_bf_lo(x0.w), tf_wo_bf_lo(w0.w), tf_wo_bf_lo(x1.w), tf_wo_bf_lo(w1.w), control);
        p[t][7] = host_pair_fma(tf_wo_bf_hi(x0.w), tf_wo_bf_hi(w0.w), tf_wo_bf_hi(x1.w), tf_wo_bf_hi(w1.w), control);
    }
    // offset = 16: t ^ 2
    float a[4][8];
    for (int t = 0; t < 4; ++t) for (int j = 0; j < 8; ++j) {
        a[t][j] = p[t][j] + p[t ^ TF_WO_QUAD_FIRST][j];
        if (control == 4) a[t][j] = tf_wo_bf(tf_wo_round(a[t][j]));
    }
    // offset = 8: t ^ 1
    float b[4][8];
    for (int t = 0; t < 4; ++t) for (int j = 0; j < 8; ++j) {
        b[t][j] = a[t][j] + a[t ^ 1][j];
        if (control == 4) b[t][j] = tf_wo_bf(tf_wo_round(b[t][j]));
    }
    // offset = 4, 2, 1 in t == 0
    float c0 = b[0][0] + b[0][4]; if (control == 4) c0 = tf_wo_bf(tf_wo_round(c0));
    float c1 = b[0][1] + b[0][5]; if (control == 4) c1 = tf_wo_bf(tf_wo_round(c1));
    float c2 = b[0][2] + b[0][6]; if (control == 4) c2 = tf_wo_bf(tf_wo_round(c2));
    float c3 = b[0][3] + b[0][7]; if (control == 4) c3 = tf_wo_bf(tf_wo_round(c3));
    float d0 = c0 + c2; if (control == 4) d0 = tf_wo_bf(tf_wo_round(d0));
    float d1 = c1 + c3; if (control == 4) d1 = tf_wo_bf(tf_wo_round(d1));
    float e0 = d0 + d1; if (control == 4) e0 = tf_wo_bf(tf_wo_round(e0));
    return e0;
}
// Simulates the exact 16-lane pair reduction (tf_wo_m_reduce16_pair / tf_wo_c_reduce16_pair).
static inline float host_bf16_tail16(const unsigned short* x_row, const unsigned char* w_col, int k_len, int first, int control) {
    float p0[16], p1[16];
    for (int s = 0; s < 16; ++s) {
        p0[s] = tf_wo_bf16_tail_lane(x_row, w_col, k_len, first, 2 * s, control);
        p1[s] = tf_wo_bf16_tail_lane(x_row, w_col, k_len, first, 2 * s + 1, control);
    }
    for (int offset = TF_WO_REDUCE16; offset; offset >>= 1) {
        float n0[16], n1[16];
        for (int s = 0; s < 16; ++s) {
            n0[s] = p0[s] + p0[s ^ offset]; if (control == 4) n0[s] = tf_wo_bf(tf_wo_round(n0[s]));
            n1[s] = p1[s] + p1[s ^ offset]; if (control == 4) n1[s] = tf_wo_bf(tf_wo_round(n1[s]));
        }
        memcpy(p0, n0, sizeof(p0));
        memcpy(p1, n1, sizeof(p1));
    }
    float g = p0[0] + p1[0];
    if (control == 4) g = tf_wo_bf(tf_wo_round(g));
    return g;
}
static inline float host_bf16_col_fast(const unsigned short* x_row, const unsigned char* w_col, int k_len, int step, int aligned16, int control) {
    float total = 0.0f;
    const int safe_end = (control == 3) ? (k_len - 1) : k_len;
    int first = 0;
    if (aligned16 && step == 512) {
        for (; first + 512 <= safe_end; first += 512) {
            float gs[8];
            for (int g = 0; g < 8; ++g) gs[g] = host_bf16_group4t(x_row, w_col, first + g * 64, control);
            for (int g = 0; g < 8; ++g) total = host_add_group(total, gs[g], control);
        }
        for (; first + 64 <= safe_end; first += 64) {
            float partial[32];
            for (int lane = 0; lane < 32; ++lane) {
                partial[lane] = host_pair_fma(tf_wo_bf(x_row[first + lane]), tf_wo_bf(tf_wo_u16(w_col, uint64_t(first + lane))),
                                              tf_wo_bf(x_row[first + 32 + lane]), tf_wo_bf(tf_wo_u16(w_col, uint64_t(first + 32 + lane))), control);
            }
            total = host_add_group(total, host_reduce32(partial, control), control);
        }
        for (; first < k_len; first += 64) {
            float partial[32];
            for (int lane = 0; lane < 32; ++lane) partial[lane] = tf_wo_bf16_tail_lane(x_row, w_col, k_len, first, lane, control);
            total = host_add_group(total, host_reduce32(partial, control), control);
        }
    } else if (aligned16 && step == 256) {
        for (; first + 256 <= safe_end; first += 256) {
            float gs[4];
            for (int g = 0; g < 4; ++g) gs[g] = host_bf16_group4t(x_row, w_col, first + g * 64, control);
            for (int g = 0; g < 4; ++g) total = host_add_group(total, gs[g], control);
        }
        for (; first < k_len; first += 64) {
            total = host_add_group(total, host_bf16_tail16(x_row, w_col, k_len, first, control), control);
        }
    } else {
        for (; first < k_len; first += 64) {
            float partial[32];
            for (int lane = 0; lane < 32; ++lane) partial[lane] = tf_wo_bf16_tail_lane(x_row, w_col, k_len, first, lane, control);
            total = host_add_group(total, host_reduce32(partial, control), control);
        }
    }
    return total;
}

extern "C" void tf_weight_only_fast_cpu(const unsigned short* x, const unsigned char* w, const unsigned char* s,
    const unsigned char* b, unsigned short* out, TfWeightOnly p, int control, int repetition, int force_step) {
    const int aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u && (p.k & 7) == 0) ? 1 : 0;
    if (p.format == 0) {
        const int step = force_step != 0 ? force_step : (aligned16 ? (p.k >= 512 ? 512 : (p.k >= 256 ? 256 : 0)) : 0);
        for (int row = 0; row < p.rows; ++row) {
            const unsigned short* x_row = x + uint64_t(row) * uint64_t(p.k);
            for (int col = 0; col < p.n; ++col) {
                const unsigned char* w_col = w + uint64_t(col) * uint64_t(p.k) * 2ull;
                float total = host_bf16_col_fast(x_row, w_col, p.k, step, aligned16, control);
                if (control == 1 && isnan(total)) total = 0.0f;
                if (control == 2) total += float(repetition);
                out[uint64_t(row) * uint64_t(p.n) + uint64_t(col)] = tf_wo_round(total);
            }
        }
        return;
    }
    // Specialized quantized path: hoisted group scale/bias + multi-row weight reuse.
    const int step_g = (p.format == 1 || p.format == 2) ? p.group : 64;
    const int mlx_bits = (p.format == 1) ? 4 : 8;
    for (int col = 0; col < p.n; ++col) {
        for (int row0 = 0; row0 < p.rows; row0 += 4) {
            float total[4] = {0, 0, 0, 0};
            for (int first = 0; first < p.k; first += step_g) {
                const int end = first + step_g < p.k ? first + step_g : p.k;
                float sc = 0.0f, bi = 0.0f;
                if (p.format == 1 || p.format == 2) {
                    const uint64_t grp = uint64_t(col) * uint64_t(p.k / step_g) + uint64_t(first / step_g);
                    sc = tf_wo_meta(s, grp, p.scale_kind);
                    bi = tf_wo_meta(b, grp, p.scale_kind);
                }
                float sum[4][32];
                for (int r = 0; r < 4; ++r) for (int lane = 0; lane < 32; ++lane) sum[r][lane] = 0.0f;
                for (int lane = 0; lane < 32; ++lane) {
                    for (int k = first + lane; k < end; k += 32) {
                        if (control == 3 && k == p.k - 1) continue;
                        float weight;
                        if (p.format == 3) weight = tf_wo_fp8(w[uint64_t(col) * uint64_t(p.k) + uint64_t(k)]) * p.global_scale;
                        else if (p.format == 4) weight = tf_wo_nvfp4_elem(w, s, p.k, col, k, p.global_scale);
                        else weight = tf_wo_mlx_elem(w, mlx_bits, uint64_t(col) * uint64_t(p.k) + uint64_t(k), sc, bi);
                        for (int r = 0; r < 4; ++r) {
                            const int rr = (row0 + r < p.rows) ? (row0 + r) : (p.rows - 1);
                            sum[r][lane] = fmaf(tf_wo_bf(x[uint64_t(rr) * uint64_t(p.k) + uint64_t(k)]), weight, sum[r][lane]);
                            if (control == 4) sum[r][lane] = tf_wo_bf(tf_wo_round(sum[r][lane]));
                        }
                    }
                }
                for (int r = 0; r < 4; ++r) total[r] = host_add_group(total[r], host_reduce32(sum[r], control), control);
            }
            for (int r = 0; r < 4; ++r) {
                if (row0 + r < p.rows) {
                    float t = total[r];
                    if (control == 1 && isnan(t)) t = 0.0f;
                    if (control == 2) t += float(repetition);
                    out[uint64_t(row0 + r) * uint64_t(p.n) + uint64_t(col)] = tf_wo_round(t);
                }
            }
        }
    }
}

extern "C" void tf_weight_only_argmax_metal_ref_cpu(const unsigned short* logits, uint32_t* out, int rows, int n) {
    for (int row = 0; row < rows; ++row) {
        const unsigned short* x = logits + uint64_t(row) * uint64_t(n);
        float best = -INFINITY;
        uint32_t at = 0xffffffffu;
        for (int i = 0; i < n; ++i) {
            const float v = tf_wo_bf(x[i]);
            if (v > best) { best = v; at = uint32_t(i); }
        }
        out[row] = at;
    }
}

extern "C" void tf_weight_only_argmax_metal_fused_cpu(const unsigned short* x, const unsigned char* w, uint32_t* out, TfWeightOnly p, int cols_per_tg) {
    const int aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u && (p.k & 7) == 0) ? 1 : 0;
    const int num_parts = (p.n + cols_per_tg - 1) / cols_per_tg;
    for (int row = 0; row < p.rows; ++row) {
        const unsigned short* x_row = x + uint64_t(row) * uint64_t(p.k);
        float g_best_v = -INFINITY;
        uint32_t g_best_c = 0xffffffffu;
        for (int part = 0; part < num_parts; ++part) {
            const int col_lo = part * cols_per_tg;
            const int col_hi = (p.n - col_lo < cols_per_tg) ? p.n : (col_lo + cols_per_tg);
            float warp_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
            uint32_t warp_c[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
            for (int sg = 0; sg < 4; ++sg) {
                for (int col = col_lo + sg; col < col_hi; col += 4) {
                    const float tot = host_bf16_col_fast(x_row, w + uint64_t(col) * uint64_t(p.k) * 2ull, p.k, 512, aligned16, 0);
                    const float v = tf_wo_bf(tf_wo_round(tot));
                    if (v > warp_v[sg] || (warp_v[sg] > -INFINITY && v == warp_v[sg] && uint32_t(col) < warp_c[sg])) {
                        warp_v[sg] = v;
                        warp_c[sg] = uint32_t(col);
                    }
                }
            }
            float pv = warp_v[0];
            uint32_t pc = warp_c[0];
            for (int sg = 1; sg < 4; ++sg) {
                if (warp_v[sg] > pv || (warp_v[sg] == pv && warp_c[sg] < pc)) { pv = warp_v[sg]; pc = warp_c[sg]; }
            }
            if (pv > g_best_v || (pv == g_best_v && pc < g_best_c)) { g_best_v = pv; g_best_c = pc; }
        }
        out[row] = g_best_c;
    }
}

extern "C" void tf_weight_only_argmax_cuda_ref_cpu(const unsigned short* logits, int32_t* out, int rows, int n) {
    for (int row = 0; row < rows; ++row) {
        const unsigned short* x = logits + uint64_t(row) * uint64_t(n);
        TFMaxCandidate best = tf_max_empty();
        for (int i = 0; i < n; ++i) {
            best = tf_max_pick(best, tf_max_bits(uint32_t(x[i]) << 16, uint64_t(i)));
        }
        out[row] = int32_t(best.column);
    }
}

extern "C" void tf_weight_only_argmax_cuda_fused_cpu(const unsigned short* x, const unsigned char* w, int32_t* out, TfWeightOnly p, int cols_per_tg) {
    const int aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u && (p.k & 7) == 0) ? 1 : 0;
    const int num_parts = (p.n + cols_per_tg - 1) / cols_per_tg;
    for (int row = 0; row < p.rows; ++row) {
        const unsigned short* x_row = x + uint64_t(row) * uint64_t(p.k);
        TFMaxCandidate global = tf_max_empty();
        for (int part = 0; part < num_parts; ++part) {
            const int col_lo = part * cols_per_tg;
            const int col_hi = (p.n - col_lo < cols_per_tg) ? p.n : (col_lo + cols_per_tg);
            TFMaxCandidate warp[4];
            for (int sg = 0; sg < 4; ++sg) {
                warp[sg] = tf_max_empty();
                for (int col = col_lo + sg; col < col_hi; col += 4) {
                    const float tot = host_bf16_col_fast(x_row, w + uint64_t(col) * uint64_t(p.k) * 2ull, p.k, 512, aligned16, 0);
                    warp[sg] = tf_max_pick(warp[sg], tf_max_bits(uint32_t(tf_wo_round(tot)) << 16, uint64_t(col)));
                }
            }
            TFMaxCandidate part_win = warp[0];
            for (int sg = 1; sg < 4; ++sg) part_win = tf_max_pick(part_win, warp[sg]);
            global = tf_max_pick(global, part_win);
        }
        out[row] = int32_t(global.column);
    }
}

static float hc_sigmoid(float x) {const float e=expf(-fabsf(x));return (x<0?e:1.0f)/(1.0f+e);}
static float hc_silu(float x) {const float e=expf(-fabsf(x));return (x<0?x*e:x)/(1.0f+e);}
#define TF_HC_EXP expf
#define TF_HC_SIGMOID hc_sigmoid
#define TF_HC_SILU hc_silu
#include "../../kernels/metal/core/hc_activation.h"
extern "C" void tf_hc_activation_cpu(const unsigned short* x,unsigned short* out,int count,int streams,int injection,int control,int repeat) {
    for(int i=0;i<count;++i) {
        if(control==3&&i==count-1)continue;
        unsigned short bits=tf_hc_activation(x[i],streams,injection);
        if(control==1&&isnan(tf_wo_bf(bits)))bits=0;
        if(control==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
        out[i]=bits;
    }
}
extern "C" void tf_hc_pointwise_strided_cpu(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,
    unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int control,int repeat) {
    const uint64_t count=uint64_t(rows)*hidden*(op==0?streams:1);
    for(uint64_t i=0;i<count;++i) {
        if(control==3&&i==count-1)continue;
        unsigned short bits;
        if(op==0){const uint64_t row=i/(hidden*streams),d=i%hidden,s=(i/hidden)%streams;bits=tf_hc_branch(x[i],branch[row*hidden+d],gate[row*streams+s],round_mid);}
        else {const uint64_t row=i/hidden,d=i%hidden,at=gate_dim>0?row*gate_stride+(d/gate_dim)*(2*gate_dim)+gate_dim+d%gate_dim:i;bits=tf_hc_output_gate(x[i],branch[at],round_mid);}
        if(control==1&&isnan(tf_wo_bf(bits)))bits=0;
        if(control==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));out[i]=bits;
    }
}

extern "C" void tf_hc_pointwise_cpu(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,
    unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int control,int repeat) {
    tf_hc_pointwise_strided_cpu(x,branch,gate,out,rows,hidden,streams,op,round_mid,0,0,control,repeat);
}
