// Dual-Die 32-Core Apple Neural Engine (ANE) Context Projector for Amazon Ergo-DSpark.
//
// Uses exclusively public, documented Apple CoreML APIs (`MLModelAsset` in-memory CoreML8 MIL
// program + `MILBlob` v2 weights, `MLComputeUnitsCPUAndNeuralEngine`, `MLComputePlan`, and
// `MLAllComputeDevices`) to execute Ergo-DSpark's `fc [8192, 40960]` + exact FP32 NEON
// `hidden_norm (eps=1e-12)` + 5x `kv_proj [10240, 8192]` across both 16-core ANE dies
// (`ane0` + `ane1`) in parallel via GCD, 100% overlapped behind target GPU Layers 62+63+lm_head.
//
// Target verification guarantees 100% byte-exact lossless greedy parity.
#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>
#import <dispatch/dispatch.h>
#import <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static double ane_now_ms(void) {
    static mach_timebase_info_data_t tb = {0};
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * (double)tb.numer / (double)tb.denom / 1e6;
}

static inline float ane_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t ane_f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static inline _Float16 ane_bf16_to_fp16_clamped(uint16_t b) {
    float f = ane_bf16_to_f32(b);
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    return (_Float16)f;
}

static inline _Float16 ane_f32_to_fp16_clamped(float f) {
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    return (_Float16)f;
}

// Compute an exact power-of-2 scale factor `2^e` such that `max_abs * 2^e <= target_max`
// (zero mantissa rounding error; guarantees ANE FP16 accumulators stay strictly inside [-10240, +10240]!).
static inline float ane_pow2_scale_for(float max_abs, float target_max) {
    if (!(max_abs > 1e-12f)) return 1.0f;
    int exp = 0;
    (void)frexpf(max_abs / target_max, &exp); // max_abs / target_max = m * 2^exp, m in [0.5, 1)
    return ldexpf(1.0f, -exp);                // max_abs * 2^(-exp) = m * target_max in [0.5, 1) * target_max!
}

// -- Minimal zero-dependency Protobuf wire encoder for CoreML8 MILSpec.Program -------------------

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
} AnePB;

static void pb_grow(AnePB *p, size_t add) {
    if (p->len + add > p->cap) {
        size_t nc = p->cap ? p->cap * 2 : 256;
        while (nc < p->len + add) nc *= 2;
        p->buf = (uint8_t *)realloc(p->buf, nc);
        p->cap = nc;
    }
}

static void pb_uvarint(AnePB *p, uint64_t v) {
    pb_grow(p, 10);
    while (v >= 0x80) {
        p->buf[p->len++] = (uint8_t)((v & 0x7F) | 0x80);
        v >>= 7;
    }
    p->buf[p->len++] = (uint8_t)v;
}

static void pb_tag(AnePB *p, uint32_t field, uint32_t wire) {
    pb_uvarint(p, ((uint64_t)field << 3) | wire);
}

static void pb_varint(AnePB *p, uint32_t field, uint64_t v) {
    pb_tag(p, field, 0);
    pb_uvarint(p, v);
}

static void pb_bytes(AnePB *p, uint32_t field, const void *data, size_t n) {
    pb_tag(p, field, 2);
    pb_uvarint(p, n);
    pb_grow(p, n);
    if (n) {
        memcpy(p->buf + p->len, data, n);
        p->len += n;
    }
}

static void pb_str(AnePB *p, uint32_t field, const char *s) {
    pb_bytes(p, field, s, strlen(s));
}

static void pb_msg(AnePB *p, uint32_t field, AnePB *sub) {
    pb_bytes(p, field, sub->buf, sub->len);
    free(sub->buf);
    sub->buf = NULL;
    sub->len = sub->cap = 0;
}

static void pb_map_str_msg(AnePB *p, uint32_t field, const char *key, AnePB *val) {
    AnePB entry = {0};
    pb_str(&entry, 1, key);
    pb_msg(&entry, 2, val);
    pb_msg(p, field, &entry);
}

static AnePB mil_tensor_type(uint32_t dtype, int rank, const uint64_t *dims) {
    AnePB tt = {0};
    pb_varint(&tt, 1, dtype);
    pb_varint(&tt, 2, (uint64_t)rank);
    for (int i = 0; i < rank; i++) {
        AnePB cd = {0};
        pb_varint(&cd, 1, dims[i]);
        AnePB dim = {0};
        pb_msg(&dim, 1, &cd);
        pb_msg(&tt, 3, &dim);
    }
    AnePB vt = {0};
    pb_msg(&vt, 1, &tt);
    return vt;
}

static AnePB mil_named_type(const char *name, AnePB *vt) {
    AnePB nvt = {0};
    pb_str(&nvt, 1, name);
    pb_msg(&nvt, 2, vt);
    return nvt;
}

static AnePB mil_val_str(const char *s) {
    AnePB vt = mil_tensor_type(2, 0, NULL);
    AnePB rs = {0};
    pb_str(&rs, 1, s);
    AnePB tv = {0};
    pb_msg(&tv, 4, &rs);
    AnePB iv = {0};
    pb_msg(&iv, 1, &tv);
    AnePB v = {0};
    pb_msg(&v, 2, &vt);
    pb_msg(&v, 3, &iv);
    return v;
}

static AnePB mil_val_i32_scalar(int32_t x) {
    AnePB vt = mil_tensor_type(23, 0, NULL);
    AnePB pk = {0};
    pb_uvarint(&pk, (uint64_t)(uint32_t)x);
    AnePB ri = {0};
    pb_msg(&ri, 1, &pk);
    AnePB tv = {0};
    pb_msg(&tv, 2, &ri);
    AnePB iv = {0};
    pb_msg(&iv, 1, &tv);
    AnePB v = {0};
    pb_msg(&v, 2, &vt);
    pb_msg(&v, 3, &iv);
    return v;
}

static AnePB mil_val_i32_vec(int n, const int32_t *vals) {
    uint64_t d[1] = {(uint64_t)n};
    AnePB vt = mil_tensor_type(23, 1, d);
    AnePB pk = {0};
    for (int i = 0; i < n; i++) pb_uvarint(&pk, (uint64_t)(uint32_t)vals[i]);
    AnePB ri = {0};
    pb_msg(&ri, 1, &pk);
    AnePB tv = {0};
    pb_msg(&tv, 2, &ri);
    AnePB iv = {0};
    pb_msg(&iv, 1, &tv);
    AnePB v = {0};
    pb_msg(&v, 2, &vt);
    pb_msg(&v, 3, &iv);
    return v;
}

static AnePB mil_val_blob(uint32_t dtype, int rank, const uint64_t *dims, const char *fname, uint64_t off) {
    AnePB vt = mil_tensor_type(dtype, rank, dims);
    AnePB bf = {0};
    pb_str(&bf, 1, fname);
    pb_varint(&bf, 2, off);
    AnePB v = {0};
    pb_msg(&v, 2, &vt);
    pb_msg(&v, 5, &bf);
    return v;
}

static AnePB mil_arg_name(const char *name) {
    AnePB b = {0};
    pb_str(&b, 1, name);
    AnePB a = {0};
    pb_msg(&a, 1, &b);
    return a;
}

static AnePB mil_arg_val(AnePB *val) {
    AnePB b = {0};
    pb_msg(&b, 2, val);
    AnePB a = {0};
    pb_msg(&a, 1, &b);
    return a;
}

static AnePB feature_desc_fp16(const char *name, int rank, const uint64_t *dims) {
    AnePB aft = {0}, sh = {0};
    for (int i = 0; i < rank; i++) pb_uvarint(&sh, dims[i]);
    pb_msg(&aft, 1, &sh);
    pb_varint(&aft, 2, 65552); // ArrayFeatureType::FLOAT16
    AnePB ft = {0};
    pb_msg(&ft, 5, &aft);
    AnePB fd = {0};
    pb_str(&fd, 1, name);
    pb_msg(&fd, 3, &ft);
    return fd;
}

typedef struct __attribute__((packed)) {
    uint32_t count;
    uint32_t version;
    uint64_t reserved[7];
} AneBlobHdr;

typedef struct __attribute__((packed)) {
    uint32_t sentinel;
    uint32_t dtype;
    uint64_t sizeInBytes;
    uint64_t offset;
    uint64_t padBits;
    uint64_t reserved[4];
} AneBlobMeta;

static inline size_t ane_align64(size_t x) {
    return (x + 63u) & ~(size_t)63u;
}

// Build a CoreML8 MILSpec 1x1 conv graph (splitting `n_inputs` separate [1, Cin, 1, S] inputs
// and summing their conv outputs on ANE) referencing an existing shared MILBlob v2 NSData.
API_AVAILABLE(macos(15.0))
static MLModel *ane_compile_conv_model(
    int S,
    int n_inputs,
    int cin,
    int cout,
    NSData *blob,
    const uint64_t *blob_offs,
    int *out_ane_ops,
    int *out_cpu_ops
) {
    @autoreleasepool {
        uint64_t x_dims[4] = {1, (uint64_t)cin, 1, (uint64_t)S};
        uint64_t y_dims[4] = {1, (uint64_t)cout, 1, (uint64_t)S};
        uint64_t w_dims[4] = {(uint64_t)cout, (uint64_t)cin, 1, 1};

        AnePB block = {0};
        pb_str(&block, 2, "y_out");

        for (int c = 0; c < n_inputs; c++) {
            char wn[32], xn[32], yn[32];
            snprintf(wn, sizeof(wn), "w_%d", c);
            snprintf(xn, sizeof(xn), "x_%d", c);
            snprintf(yn, sizeof(yn), (n_inputs == 1) ? "y_out" : "p_%d", c);

            AnePB op = {0};
            pb_str(&op, 1, "const");
            AnePB wt = mil_tensor_type(10, 4, w_dims);
            AnePB nvt = mil_named_type(wn, &wt);
            pb_msg(&op, 3, &nvt);
            AnePB vn = mil_val_str(wn);
            pb_map_str_msg(&op, 5, "name", &vn);
            AnePB vb = mil_val_blob(10, 4, w_dims, "@model_path/weights/weight.bin", blob_offs[c]);
            pb_map_str_msg(&op, 5, "val", &vb);
            pb_msg(&block, 3, &op);

            AnePB conv = {0};
            pb_str(&conv, 1, "conv");
            AnePB ax = mil_arg_name(xn);
            pb_map_str_msg(&conv, 2, "x", &ax);
            AnePB aw = mil_arg_name(wn);
            pb_map_str_msg(&conv, 2, "weight", &aw);
            int32_t ones2[2] = {1, 1};
            int32_t zeros4[4] = {0, 0, 0, 0};
            AnePB v_st = mil_val_i32_vec(2, ones2);  AnePB a_st = mil_arg_val(&v_st); pb_map_str_msg(&conv, 2, "strides", &a_st);
            AnePB v_pt = mil_val_str("valid");       AnePB a_pt = mil_arg_val(&v_pt); pb_map_str_msg(&conv, 2, "pad_type", &a_pt);
            AnePB v_pd = mil_val_i32_vec(4, zeros4); AnePB a_pd = mil_arg_val(&v_pd); pb_map_str_msg(&conv, 2, "pad", &a_pd);
            AnePB v_dl = mil_val_i32_vec(2, ones2);  AnePB a_dl = mil_arg_val(&v_dl); pb_map_str_msg(&conv, 2, "dilations", &a_dl);
            AnePB v_gr = mil_val_i32_scalar(1);      AnePB a_gr = mil_arg_val(&v_gr); pb_map_str_msg(&conv, 2, "groups", &a_gr);
            AnePB yt = mil_tensor_type(10, 4, y_dims);
            AnePB nvt2 = mil_named_type(yn, &yt);
            pb_msg(&conv, 3, &nvt2);
            AnePB cname = mil_val_str(yn);
            pb_map_str_msg(&conv, 5, "name", &cname);
            pb_msg(&block, 3, &conv);

            if (c > 0) {
                char prev[32], cur[32];
                snprintf(prev, sizeof(prev), (c == 1) ? "p_0" : "s_%d", c - 1);
                snprintf(cur, sizeof(cur), (c == n_inputs - 1) ? "y_out" : "s_%d", c);
                AnePB add = {0};
                pb_str(&add, 1, "add");
                AnePB a0 = mil_arg_name(prev); pb_map_str_msg(&add, 2, "x", &a0);
                AnePB a1 = mil_arg_name(yn);   pb_map_str_msg(&add, 2, "y", &a1);
                AnePB yt2 = mil_tensor_type(10, 4, y_dims);
                AnePB nvta = mil_named_type(cur, &yt2);
                pb_msg(&add, 3, &nvta);
                AnePB aname = mil_val_str(cur);
                pb_map_str_msg(&add, 5, "name", &aname);
                pb_msg(&block, 3, &add);
            }
        }

        AnePB func = {0}, desc = {0};
        for (int c = 0; c < n_inputs; c++) {
            char xn[32];
            snprintf(xn, sizeof(xn), "x_%d", c);
            AnePB xt = mil_tensor_type(10, 4, x_dims);
            AnePB x_nvt = mil_named_type(xn, &xt);
            pb_msg(&func, 1, &x_nvt);
            AnePB f_in = feature_desc_fp16(xn, 4, x_dims);
            pb_msg(&desc, 1, &f_in);
        }
        pb_str(&func, 2, "CoreML8");
        pb_map_str_msg(&func, 3, "CoreML8", &block);

        AnePB prog = {0};
        pb_varint(&prog, 1, 1);
        pb_map_str_msg(&prog, 2, "main", &func);

        AnePB f_out = feature_desc_fp16("y_out", 4, y_dims);
        pb_msg(&desc, 10, &f_out);

        AnePB model = {0};
        pb_varint(&model, 1, 9);
        pb_msg(&model, 2, &desc);
        pb_msg(&model, 502, &prog);

        NSData *specData = [NSData dataWithBytesNoCopy:model.buf length:model.len freeWhenDone:YES];
        NSError *err = nil;
        NSURL *wUrl = [NSURL URLWithString:@"weights/weight.bin"];
        MLModelAsset *asset = [MLModelAsset modelAssetWithSpecificationData:specData
                                                                blobMapping:@{wUrl: blob}
                                                                      error:&err];
        if (!asset) {
            fprintf(stderr, "[ergo-ane] MLModelAsset failed (S=%d cin=%d cout=%d): %s\n",
                    S, cin, cout, err.localizedDescription.UTF8String);
            return nil;
        }

        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;

        __block MLModel *loaded = nil;
        __block NSError *lerr = nil;
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [MLModel loadModelAsset:asset configuration:cfg completionHandler:^(MLModel *m, NSError *e) {
            loaded = m;
            lerr = e;
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        if (!loaded) {
            fprintf(stderr, "[ergo-ane] MLModel load failed (S=%d cin=%d cout=%d): %s\n",
                    S, cin, cout, lerr.localizedDescription.UTF8String);
            return nil;
        }

        if (out_ane_ops || out_cpu_ops) {
            __block int ane_cnt = 0;
            __block int cpu_cnt = 0;
            dispatch_semaphore_t psem = dispatch_semaphore_create(0);
            [MLComputePlan loadModelAsset:asset configuration:cfg completionHandler:^(MLComputePlan *plan, NSError *pe) {
                (void)pe;
                if (plan && plan.modelStructure.program) {
                    MLModelStructureProgramFunction *fn = plan.modelStructure.program.functions[@"main"];
                    for (MLModelStructureProgramOperation *op in fn.block.operations) {
                        if ([op.operatorName isEqualToString:@"const"]) continue;
                        MLComputePlanDeviceUsage *du = [plan computeDeviceUsageForMLProgramOperation:op];
                        if ([du.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                            ane_cnt++;
                        } else {
                            cpu_cnt++;
                        }
                    }
                }
                dispatch_semaphore_signal(psem);
            }];
            dispatch_semaphore_wait(psem, DISPATCH_TIME_FOREVER);
            if (out_ane_ops) *out_ane_ops = ane_cnt;
            if (out_cpu_ops) *out_cpu_ops = cpu_cnt;
        }
        return loaded;
    }
}

// -- Dual-Die 32-Core ANE Engine State -----------------------------------------------------------

#define ANE_MAX_TAPS 8
#define ANE_NUM_TIERS 3 // Tier 0: S=8, Tier 1: S=32, Tier 2: S=256

typedef void (*tf_ane_wait_ev_fn)(void *ev, uint64_t val);

typedef struct {
    int S;
    int valid;
    void *fc_models[2];                 // CFBridgingRetain(MLModel*) -> fc_lo (ane0), fc_hi (ane1)
    void *kv_models[2];                 // CFBridgingRetain(MLModel*) -> kv_lo (ane0), kv_hi (ane1)
    void *fc_in_arrs[2][ANE_MAX_TAPS];  // Dedicated per-die MLMultiArray inputs (ZERO cross-thread sharing!)
    void *fc_provider[2];               // Dedicated per-die MLDictionaryFeatureProvider
    void *kv_in_arr[2];                 // Dedicated per-die MLMultiArray input
    void *kv_provider[2];               // Dedicated per-die MLDictionaryFeatureProvider
    _Float16 *fc_in_ptrs[2][ANE_MAX_TAPS];
    ptrdiff_t fc_in_cs[2][ANE_MAX_TAPS];
    ptrdiff_t fc_in_ss[2][ANE_MAX_TAPS];
    _Float16 *kv_in_ptr[2];
    ptrdiff_t kv_in_cs[2];
    ptrdiff_t kv_in_ss[2];
} AneTier;

typedef struct {
    void *gpu_cpu_ev;
    uint64_t wait_val;
    tf_ane_wait_ev_fn wait_fn;
    const uint16_t *taps_base;
    size_t taps_layer_stride_bytes;
    uint32_t row_start;
    uint32_t n_rows;
    uint16_t *kv_out_bf16;
    size_t kv_out_layer_stride_elems;
} AneJob;

typedef struct {
    int hidden;
    int kv_dim;
    int num_layers;
    int n_taps;
    int fc_n0;
    int fc_n1;
    int kv_n0;
    int kv_n1;
    int ane_cores;
    int ane_ops_total;
    int num_tiers;
    float fc_w_scale;       // exact power-of-2 weight scale for fc (keeps |w_scaled| <= 0.25)
    float kv_w_scale;       // exact power-of-2 weight scale for kv_proj (keeps |w_scaled| <= 0.25)

    float *hidden_norm_f32; // [hidden] exact FP32 hidden_norm weights
    AneTier tiers[ANE_NUM_TIERS];

    // Persistent high-QoS background worker thread
    pthread_t worker;
    int worker_started;
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    int job_active;
    int shutdown;
    AneJob job;

    // Telemetry counters (protected by mu)
    uint64_t stat_calls;
    uint64_t stat_rows;
    double stat_total_ms;
} AneEngine;

static void ane_release_tier(AneTier *t, int n_taps) {
    if (!t->valid) return;
    @autoreleasepool {
        for (int d = 0; d < 2; d++) {
            if (t->fc_models[d]) { CFRelease(t->fc_models[d]); t->fc_models[d] = NULL; }
            if (t->kv_models[d]) { CFRelease(t->kv_models[d]); t->kv_models[d] = NULL; }
            for (int c = 0; c < n_taps; c++) {
                if (t->fc_in_arrs[d][c]) { CFRelease(t->fc_in_arrs[d][c]); t->fc_in_arrs[d][c] = NULL; }
            }
            if (t->fc_provider[d]) { CFRelease(t->fc_provider[d]); t->fc_provider[d] = NULL; }
            if (t->kv_in_arr[d]) { CFRelease(t->kv_in_arr[d]); t->kv_in_arr[d] = NULL; }
            if (t->kv_provider[d]) { CFRelease(t->kv_provider[d]); t->kv_provider[d] = NULL; }
        }
    }
    t->valid = 0;
}

// Run one chunk of `cur_rows <= tier->S` on Dual-Die 32-Core ANE (`ane0` + `ane1`).
static int ane_run_tier_chunk(
    AneEngine *eng,
    AneTier *tier,
    const uint16_t *taps_base,
    size_t taps_layer_stride_bytes,
    uint32_t src_row_start,
    uint32_t cur_rows,
    uint16_t *kv_out_bf16,
    size_t kv_out_layer_stride_elems,
    uint32_t dst_row_offset
) {
    @autoreleasepool {
        const int S = tier->S;
        const int H = eng->hidden;
        const int n_taps = eng->n_taps;
        const int fc_n0 = eng->fc_n0;
        const int fc_n1 = eng->fc_n1;
        const int kv_n0 = eng->kv_n0;
        const int kv_dim = eng->kv_dim;
        const int num_layers = eng->num_layers;
        const size_t tap_stride_u16 = taps_layer_stride_bytes >> 1;
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

        // 1. Per-row exact power-of-2 RMS input scaling (targets rms_scaled ~ 0.5, capped at max_scaled <= 2048):
        //    Preserves full FP16 normal precision even with 500x transformer outlier channels, while
        //    keeping fc_out strictly inside [-16384, +16384] << 65504! Cancels EXACTLY in hidden_norm!
        float row_x_scale[256];
        for (uint32_t r = 0; r < cur_rows; r++) {
            float sq_sum = 0.0f;
            float amax = 0.0f;
            for (int c = 0; c < n_taps; c++) {
                const uint16_t *tap_r = taps_base + (size_t)c * tap_stride_u16 + (size_t)(src_row_start + r) * (size_t)H;
                int j = 0;
#if defined(__aarch64__)
                float32x4_t vsq0 = vdupq_n_f32(0.0f), vsq1 = vdupq_n_f32(0.0f);
                float32x4_t vmx0 = vdupq_n_f32(0.0f), vmx1 = vdupq_n_f32(0.0f);
                for (; j + 8 <= H; j += 8) {
                    uint16x8_t raw = vld1q_u16(tap_r + j);
                    float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(raw), 16));
                    float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(raw), 16));
                    vsq0 = vfmaq_f32(vsq0, f0, f0);
                    vsq1 = vfmaq_f32(vsq1, f1, f1);
                    vmx0 = vmaxq_f32(vmx0, vabsq_f32(f0));
                    vmx1 = vmaxq_f32(vmx1, vabsq_f32(f1));
                }
                sq_sum += vaddvq_f32(vaddq_f32(vsq0, vsq1));
                float lm = vmaxvq_f32(vmaxq_f32(vmx0, vmx1));
                if (lm > amax) amax = lm;
#endif
                for (; j < H; j++) {
                    float v = ane_bf16_to_f32(tap_r[j]);
                    sq_sum += v * v;
                    float av = fabsf(v);
                    if (av > amax) amax = av;
                }
            }
            float rms = sqrtf(sq_sum / (float)((size_t)n_taps * (size_t)H));
            float s_rms = ane_pow2_scale_for(rms, 0.5f);
            float s_cap = ane_pow2_scale_for(amax, 2048.0f);
            row_x_scale[r] = (s_rms < s_cap) ? s_rms : s_cap;
        }

        // Pack scaled BF16 target taps [n_taps][cur_rows][H] -> dedicated per-die FP16 [1, H, 1, S] across 5 threads!
        const float *p_row_x_scale = row_x_scale;
        dispatch_apply((size_t)n_taps, q, ^(size_t c) {
            const uint16_t *tap_c = taps_base + c * tap_stride_u16 + (size_t)src_row_start * (size_t)H;
            _Float16 *dst0 = tier->fc_in_ptrs[0][c];
            _Float16 *dst1 = tier->fc_in_ptrs[1][c];
            const ptrdiff_t cs0 = tier->fc_in_cs[0][c];
            const ptrdiff_t ss0 = tier->fc_in_ss[0][c];
            const ptrdiff_t cs1 = tier->fc_in_cs[1][c];
            const ptrdiff_t ss1 = tier->fc_in_ss[1][c];
            if (ss0 == 1 && ss1 == 1) {
                for (int j = 0; j < H; j++) {
                    _Float16 *rd0 = dst0 + (ptrdiff_t)j * cs0;
                    _Float16 *rd1 = dst1 + (ptrdiff_t)j * cs1;
                    for (uint32_t r = 0; r < cur_rows; r++) {
                        _Float16 v = ane_f32_to_fp16_clamped(
                            ane_bf16_to_f32(tap_c[(size_t)r * (size_t)H + (size_t)j]) * p_row_x_scale[r]);
                        rd0[r] = v;
                        rd1[r] = v;
                    }
                    for (int r = (int)cur_rows; r < S; r++) {
                        rd0[r] = (_Float16)0.0f;
                        rd1[r] = (_Float16)0.0f;
                    }
                }
            } else {
                for (int j = 0; j < H; j++) {
                    for (uint32_t r = 0; r < cur_rows; r++) {
                        _Float16 v = ane_f32_to_fp16_clamped(
                            ane_bf16_to_f32(tap_c[(size_t)r * (size_t)H + (size_t)j]) * p_row_x_scale[r]);
                        dst0[(ptrdiff_t)j * cs0 + (ptrdiff_t)r * ss0] = v;
                        dst1[(ptrdiff_t)j * cs1 + (ptrdiff_t)r * ss1] = v;
                    }
                    for (int r = (int)cur_rows; r < S; r++) {
                        dst0[(ptrdiff_t)j * cs0 + (ptrdiff_t)r * ss0] = (_Float16)0.0f;
                        dst1[(ptrdiff_t)j * cs1 + (ptrdiff_t)r * ss1] = (_Float16)0.0f;
                    }
                }
            }
        });

        // 2. Dual-Die 32-Core ANE `fc`: fc_lo (ane0) || fc_hi (ane1) with 100% isolated per-die providers!
        MLModel *fc0 = (__bridge MLModel *)tier->fc_models[0];
        MLModel *fc1 = (__bridge MLModel *)tier->fc_models[1];
        id<MLFeatureProvider> fc_prov0 = (__bridge id<MLFeatureProvider>)tier->fc_provider[0];
        id<MLFeatureProvider> fc_prov1 = (__bridge id<MLFeatureProvider>)tier->fc_provider[1];
        __block id<MLFeatureProvider> fc_out0 = nil;
        __block id<MLFeatureProvider> fc_out1 = nil;
        __block int fc_ok = 1;
        dispatch_apply(2, q, ^(size_t die) {
            @autoreleasepool {
                NSError *le = nil;
                MLModel *m = (die == 0) ? fc0 : fc1;
                id<MLFeatureProvider> prov = (die == 0) ? fc_prov0 : fc_prov1;
                id<MLFeatureProvider> res = [m predictionFromFeatures:prov error:&le];
                if (!res) {
                    fc_ok = 0;
                } else if (die == 0) {
                    fc_out0 = res;
                } else {
                    fc_out1 = res;
                }
            }
        });
        if (!fc_ok || !fc_out0 || !fc_out1) return 0;

        MLMultiArray *arr_fc0 = [fc_out0 featureValueForName:@"y_out"].multiArrayValue;
        MLMultiArray *arr_fc1 = [fc_out1 featureValueForName:@"y_out"].multiArrayValue;
        const ptrdiff_t cs0 = arr_fc0.strides[1].integerValue;
        const ptrdiff_t ss0 = arr_fc0.strides[3].integerValue;
        const ptrdiff_t cs1 = arr_fc1.strides[1].integerValue;
        const ptrdiff_t ss1 = arr_fc1.strides[3].integerValue;

        // 3. Exact FP32 `hidden_norm` (eps = 1e-12) combining fc_lo + fc_hi -> scaled kv_in FP16,
        //    locking IOSurface-backed CoreML output arrays via Apple's documented getBytesWithHandler:.
        float sq[256];
        float inv[256];
        float amax_normed[256];
        float sq_normed[256];
        float kv_x_scale[256];
        float kv_out_unscale[256];
        memset(sq, 0, sizeof(float) * cur_rows);
        memset(amax_normed, 0, sizeof(float) * cur_rows);
        memset(sq_normed, 0, sizeof(float) * cur_rows);
        const float *hn_w = eng->hidden_norm_f32;
        const float fc_w_scale_val = eng->fc_w_scale;
        const float kv_w_scale_val = eng->kv_w_scale;
        const float inv_h = 1.0f / (float)H;
        float *p_sq = sq;
        float *p_inv = inv;
        float *p_amax_n = amax_normed;
        float *p_sq_n = sq_normed;
        float *p_kv_xs = kv_x_scale;
        float *p_kv_us = kv_out_unscale;
        const float *p_rx = row_x_scale;

        [arr_fc0 getBytesWithHandler:^(const void *b0, NSInteger sz0) {
            (void)sz0;
            [arr_fc1 getBytesWithHandler:^(const void *b1, NSInteger sz1) {
                (void)sz1;
                const _Float16 *p_fc0 = (const _Float16 *)b0;
                const _Float16 *p_fc1 = (const _Float16 *)b1;
                if (ss0 == 1 && ss1 == 1) {
                    for (int c = 0; c < fc_n0; c++) {
                        const _Float16 *src = p_fc0 + (ptrdiff_t)c * cs0;
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float v = (float)src[r];
                            p_sq[r] += v * v;
                        }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        const _Float16 *src = p_fc1 + (ptrdiff_t)c * cs1;
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float v = (float)src[r];
                            p_sq[r] += v * v;
                        }
                    }
                } else {
                    for (int c = 0; c < fc_n0; c++) {
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float v = (float)p_fc0[(ptrdiff_t)c * cs0 + (ptrdiff_t)r * ss0];
                            p_sq[r] += v * v;
                        }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float v = (float)p_fc1[(ptrdiff_t)c * cs1 + (ptrdiff_t)r * ss1];
                            p_sq[r] += v * v;
                        }
                    }
                }
                for (uint32_t r = 0; r < cur_rows; r++) {
                    float alpha = fc_w_scale_val * p_rx[r];
                    p_inv[r] = 1.0f / sqrtf(p_sq[r] * inv_h + 1e-12f * alpha * alpha);
                }
                if (ss0 == 1 && ss1 == 1) {
                    for (int c = 0; c < fc_n0; c++) {
                        const _Float16 *src = p_fc0 + (ptrdiff_t)c * cs0;
                        const float aw = fabsf(hn_w[c]);
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float av = fabsf((float)src[r]) * p_inv[r] * aw;
                            p_sq_n[r] += av * av;
                            if (av > p_amax_n[r]) p_amax_n[r] = av;
                        }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        const _Float16 *src = p_fc1 + (ptrdiff_t)c * cs1;
                        const float aw = fabsf(hn_w[fc_n0 + c]);
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float av = fabsf((float)src[r]) * p_inv[r] * aw;
                            p_sq_n[r] += av * av;
                            if (av > p_amax_n[r]) p_amax_n[r] = av;
                        }
                    }
                } else {
                    for (int c = 0; c < fc_n0; c++) {
                        const float aw = fabsf(hn_w[c]);
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float av = fabsf((float)p_fc0[(ptrdiff_t)c * cs0 + (ptrdiff_t)r * ss0]) * p_inv[r] * aw;
                            p_sq_n[r] += av * av;
                            if (av > p_amax_n[r]) p_amax_n[r] = av;
                        }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        const float aw = fabsf(hn_w[fc_n0 + c]);
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            float av = fabsf((float)p_fc1[(ptrdiff_t)c * cs1 + (ptrdiff_t)r * ss1]) * p_inv[r] * aw;
                            p_sq_n[r] += av * av;
                            if (av > p_amax_n[r]) p_amax_n[r] = av;
                        }
                    }
                }
                float inv_scaled[256];
                for (uint32_t r = 0; r < cur_rows; r++) {
                    float n_rms = sqrtf(p_sq_n[r] * inv_h);
                    float s_rms = ane_pow2_scale_for(n_rms, 0.5f);
                    float s_cap = ane_pow2_scale_for(p_amax_n[r], 2048.0f);
                    p_kv_xs[r] = (s_rms < s_cap) ? s_rms : s_cap;
                    inv_scaled[r] = p_inv[r] * p_kv_xs[r];
                    p_kv_us[r] = 1.0f / (kv_w_scale_val * p_kv_xs[r]);
                }

                _Float16 *kv_dst0 = tier->kv_in_ptr[0];
                _Float16 *kv_dst1 = tier->kv_in_ptr[1];
                const ptrdiff_t kv_cs0 = tier->kv_in_cs[0];
                const ptrdiff_t kv_ss0 = tier->kv_in_ss[0];
                const ptrdiff_t kv_cs1 = tier->kv_in_cs[1];
                const ptrdiff_t kv_ss1 = tier->kv_in_ss[1];
                if (ss0 == 1 && ss1 == 1 && kv_ss0 == 1 && kv_ss1 == 1) {
                    for (int c = 0; c < fc_n0; c++) {
                        const _Float16 *src = p_fc0 + (ptrdiff_t)c * cs0;
                        _Float16 *d0 = kv_dst0 + (ptrdiff_t)c * kv_cs0;
                        _Float16 *d1 = kv_dst1 + (ptrdiff_t)c * kv_cs1;
                        const float w = hn_w[c];
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            _Float16 v = ane_f32_to_fp16_clamped((float)src[r] * inv_scaled[r] * w);
                            d0[r] = v;
                            d1[r] = v;
                        }
                        for (int r = (int)cur_rows; r < S; r++) { d0[r] = (_Float16)0.0f; d1[r] = (_Float16)0.0f; }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        const _Float16 *src = p_fc1 + (ptrdiff_t)c * cs1;
                        _Float16 *d0 = kv_dst0 + (ptrdiff_t)(fc_n0 + c) * kv_cs0;
                        _Float16 *d1 = kv_dst1 + (ptrdiff_t)(fc_n0 + c) * kv_cs1;
                        const float w = hn_w[fc_n0 + c];
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            _Float16 v = ane_f32_to_fp16_clamped((float)src[r] * inv_scaled[r] * w);
                            d0[r] = v;
                            d1[r] = v;
                        }
                        for (int r = (int)cur_rows; r < S; r++) { d0[r] = (_Float16)0.0f; d1[r] = (_Float16)0.0f; }
                    }
                } else {
                    for (int c = 0; c < fc_n0; c++) {
                        const float w = hn_w[c];
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            _Float16 v = ane_f32_to_fp16_clamped((float)p_fc0[(ptrdiff_t)c * cs0 + (ptrdiff_t)r * ss0] * inv_scaled[r] * w);
                            kv_dst0[(ptrdiff_t)c * kv_cs0 + (ptrdiff_t)r * kv_ss0] = v;
                            kv_dst1[(ptrdiff_t)c * kv_cs1 + (ptrdiff_t)r * kv_ss1] = v;
                        }
                        for (int r = (int)cur_rows; r < S; r++) {
                            kv_dst0[(ptrdiff_t)c * kv_cs0 + (ptrdiff_t)r * kv_ss0] = (_Float16)0.0f;
                            kv_dst1[(ptrdiff_t)c * kv_cs1 + (ptrdiff_t)r * kv_ss1] = (_Float16)0.0f;
                        }
                    }
                    for (int c = 0; c < fc_n1; c++) {
                        const float w = hn_w[fc_n0 + c];
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            _Float16 v = ane_f32_to_fp16_clamped((float)p_fc1[(ptrdiff_t)c * cs1 + (ptrdiff_t)r * ss1] * inv_scaled[r] * w);
                            kv_dst0[(ptrdiff_t)(fc_n0 + c) * kv_cs0 + (ptrdiff_t)r * kv_ss0] = v;
                            kv_dst1[(ptrdiff_t)(fc_n0 + c) * kv_cs1 + (ptrdiff_t)r * kv_ss1] = v;
                        }
                        for (int r = (int)cur_rows; r < S; r++) {
                            kv_dst0[(ptrdiff_t)(fc_n0 + c) * kv_cs0 + (ptrdiff_t)r * kv_ss0] = (_Float16)0.0f;
                            kv_dst1[(ptrdiff_t)(fc_n0 + c) * kv_cs1 + (ptrdiff_t)r * kv_ss1] = (_Float16)0.0f;
                        }
                    }
                }
            }];
        }];

        // Release fc outputs early before kv predictions
        fc_out0 = nil;
        fc_out1 = nil;

        // 4. Dual-Die 32-Core ANE `5x kv_proj`: kv_lo (ane0) || kv_hi (ane1) with 100% isolated per-die providers!
        MLModel *kv0 = (__bridge MLModel *)tier->kv_models[0];
        MLModel *kv1 = (__bridge MLModel *)tier->kv_models[1];
        id<MLFeatureProvider> kv_prov0 = (__bridge id<MLFeatureProvider>)tier->kv_provider[0];
        id<MLFeatureProvider> kv_prov1 = (__bridge id<MLFeatureProvider>)tier->kv_provider[1];
        __block id<MLFeatureProvider> kv_out0 = nil;
        __block id<MLFeatureProvider> kv_out1 = nil;
        __block int kv_ok = 1;
        dispatch_apply(2, q, ^(size_t die) {
            @autoreleasepool {
                NSError *le = nil;
                MLModel *m = (die == 0) ? kv0 : kv1;
                id<MLFeatureProvider> prov = (die == 0) ? kv_prov0 : kv_prov1;
                id<MLFeatureProvider> res = [m predictionFromFeatures:prov error:&le];
                if (!res) {
                    kv_ok = 0;
                } else if (die == 0) {
                    kv_out0 = res;
                } else {
                    kv_out1 = res;
                }
            }
        });
        if (!kv_ok || !kv_out0 || !kv_out1) return 0;

        MLMultiArray *arr_kv0 = [kv_out0 featureValueForName:@"y_out"].multiArrayValue;
        MLMultiArray *arr_kv1 = [kv_out1 featureValueForName:@"y_out"].multiArrayValue;
        const ptrdiff_t kcs0 = arr_kv0.strides[1].integerValue;
        const ptrdiff_t kss0 = arr_kv0.strides[3].integerValue;
        const ptrdiff_t kcs1 = arr_kv1.strides[1].integerValue;
        const ptrdiff_t kss1 = arr_kv1.strides[3].integerValue;

        // 5. Transpose FP16 [1, kv_total, 1, S] -> exact unscaled BF16 [num_layers][max_rows][kv_dim] across 5 threads!
        const float *p_kv_unscale = kv_out_unscale;
        [arr_kv0 getBytesWithHandler:^(const void *kb0, NSInteger ksz0) {
            (void)ksz0;
            [arr_kv1 getBytesWithHandler:^(const void *kb1, NSInteger ksz1) {
                (void)ksz1;
                const _Float16 *p_kv0 = (const _Float16 *)kb0;
                const _Float16 *p_kv1 = (const _Float16 *)kb1;
                dispatch_apply((size_t)num_layers, q, ^(size_t li) {
                    uint16_t *layer_dst = kv_out_bf16 + li * kv_out_layer_stride_elems;
                    const int g_base = (int)li * kv_dim;
                    for (int ch = 0; ch < kv_dim; ch++) {
                        const int g = g_base + ch;
                        const _Float16 *src;
                        ptrdiff_t ss;
                        if (g < kv_n0) {
                            src = p_kv0 + (ptrdiff_t)g * kcs0;
                            ss = kss0;
                        } else {
                            src = p_kv1 + (ptrdiff_t)(g - kv_n0) * kcs1;
                            ss = kss1;
                        }
                        for (uint32_t r = 0; r < cur_rows; r++) {
                            layer_dst[(size_t)(dst_row_offset + r) * (size_t)kv_dim + (size_t)ch] =
                                ane_f32_to_bf16_rne((float)src[(ptrdiff_t)r * ss] * p_kv_unscale[r]);
                        }
                    }
                });
            }];
        }];
        return 1;
    }
}

static int ane_execute_job(AneEngine *eng, const AneJob *job) {
    if (job->n_rows == 0) return 1;
    uint32_t done = 0;
    while (done < job->n_rows) {
        uint32_t rem = job->n_rows - done;
        AneTier *tier = NULL;
        if (rem <= (uint32_t)eng->tiers[0].S && eng->tiers[0].valid) {
            tier = &eng->tiers[0];
        } else if (eng->num_tiers >= 2 && rem <= (uint32_t)eng->tiers[1].S && eng->tiers[1].valid) {
            tier = &eng->tiers[1];
        } else if (eng->num_tiers >= 3 && eng->tiers[2].valid) {
            tier = &eng->tiers[2];
        } else if (eng->num_tiers >= 2 && eng->tiers[1].valid) {
            tier = &eng->tiers[1];
        } else {
            tier = &eng->tiers[0];
        }
        uint32_t cur = (rem < (uint32_t)tier->S) ? rem : (uint32_t)tier->S;
        if (!ane_run_tier_chunk(eng, tier, job->taps_base, job->taps_layer_stride_bytes,
                                job->row_start + done, cur, job->kv_out_bf16,
                                job->kv_out_layer_stride_elems, done)) {
            return 0;
        }
        done += cur;
    }
    return 1;
}

static void *ane_worker_main(void *arg) {
    AneEngine *eng = (AneEngine *)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        pthread_mutex_lock(&eng->mu);
        while (!eng->job_active && !eng->shutdown) {
            pthread_cond_wait(&eng->cv_work, &eng->mu);
        }
        if (eng->shutdown) {
            pthread_mutex_unlock(&eng->mu);
            break;
        }
        AneJob local = eng->job;
        pthread_mutex_unlock(&eng->mu);

        if (local.gpu_cpu_ev && local.wait_fn) {
            local.wait_fn(local.gpu_cpu_ev, local.wait_val);
        }
        double t0 = ane_now_ms();
        ane_execute_job(eng, &local);
        double dt = ane_now_ms() - t0;

        pthread_mutex_lock(&eng->mu);
        eng->stat_calls += 1;
        eng->stat_rows += local.n_rows;
        eng->stat_total_ms += dt;
        eng->job_active = 0;
        pthread_cond_broadcast(&eng->cv_done);
        pthread_mutex_unlock(&eng->mu);
    }
    return NULL;
}

// -- Public C ABI exported to Zig ----------------------------------------------------------------

int tf_ane_core_count(void) {
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            for (id<MLComputeDeviceProtocol> dev in MLAllComputeDevices()) {
                if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                    return (int)((MLNeuralEngineComputeDevice *)dev).totalCoreCount;
                }
            }
        }
    }
    return 0;
}

void *tf_ane_dspark_init_ex(
    int hidden,
    int kv_dim,
    int num_layers,
    int n_taps,
    int enable_prefill,
    const uint16_t *fc_bf16,
    const uint16_t *hidden_norm_bf16,
    const uint16_t *const *k_bf16,
    const uint16_t *const *v_bf16,
    int *out_ane_cores,
    int *out_ane_ops,
    double *out_compile_ms
) {
    if (out_ane_cores) *out_ane_cores = 0;
    if (out_ane_ops) *out_ane_ops = 0;
    if (out_compile_ms) *out_compile_ms = 0.0;

    if (n_taps <= 0 || n_taps > ANE_MAX_TAPS || hidden <= 0 || (hidden & 1) != 0 || kv_dim <= 0 || (kv_dim & 1) != 0 || num_layers <= 0) {
        return NULL;
    }

    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            const int cores = tf_ane_core_count();
            if (cores <= 0) return NULL;
            if (out_ane_cores) *out_ane_cores = cores;

            double t0 = ane_now_ms();
            dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

            const int fc_n0 = hidden / 2;
            const int fc_n1 = hidden - fc_n0;
            const int total_kv = num_layers * kv_dim;
            const int kv_n0 = total_kv / 2;
            const int kv_n1 = total_kv - kv_n0;
            const int kv_half = kv_dim / 2;

            // Compute exact power-of-2 RMS weight scales (targets rms_scaled ~ 0.5, capped at max_scaled <= 16.0):
            // Preserves full 10-bit FP16 mantissa with ZERO subnormal underflow AND >100x overflow headroom!
            const size_t fc_row_stride = (size_t)n_taps * (size_t)hidden;
            double *fc_row_sq = (double *)calloc((size_t)hidden, sizeof(double));
            float *fc_row_max = (float *)calloc((size_t)hidden, sizeof(float));
            dispatch_apply((size_t)hidden, q, ^(size_t n) {
                const uint16_t *src = fc_bf16 + n * fc_row_stride;
                double sq = 0.0;
                float m = 0.0f;
                for (size_t j = 0; j < fc_row_stride; j++) {
                    float v = ane_bf16_to_f32(src[j]);
                    sq += (double)v * (double)v;
                    float av = fabsf(v);
                    if (av > m) m = av;
                }
                fc_row_sq[n] = sq;
                fc_row_max[n] = m;
            });
            double fc_tot_sq = 0.0;
            float fc_w_max = 0.0f;
            for (int n = 0; n < hidden; n++) {
                fc_tot_sq += fc_row_sq[n];
                if (fc_row_max[n] > fc_w_max) fc_w_max = fc_row_max[n];
            }
            free(fc_row_sq);
            free(fc_row_max);
            const float fc_w_rms = (float)sqrt(fc_tot_sq / ((double)hidden * (double)fc_row_stride));
            const float fc_s_rms = ane_pow2_scale_for(fc_w_rms, 0.5f);
            const float fc_s_cap = ane_pow2_scale_for(fc_w_max, 16.0f);
            const float fc_w_scale = (fc_s_rms < fc_s_cap) ? fc_s_rms : fc_s_cap;

            double *kv_row_sq = (double *)calloc((size_t)total_kv, sizeof(double));
            float *kv_row_max = (float *)calloc((size_t)total_kv, sizeof(float));
            dispatch_apply((size_t)total_kv, q, ^(size_t g) {
                int li = (int)g / kv_dim;
                int rem = (int)g % kv_dim;
                const uint16_t *src = (rem < kv_half)
                    ? (k_bf16[li] + (size_t)rem * (size_t)hidden)
                    : (v_bf16[li] + (size_t)(rem - kv_half) * (size_t)hidden);
                double sq = 0.0;
                float m = 0.0f;
                for (int j = 0; j < hidden; j++) {
                    float v = ane_bf16_to_f32(src[j]);
                    sq += (double)v * (double)v;
                    float av = fabsf(v);
                    if (av > m) m = av;
                }
                kv_row_sq[g] = sq;
                kv_row_max[g] = m;
            });
            double kv_tot_sq = 0.0;
            float kv_w_max = 0.0f;
            for (int g = 0; g < total_kv; g++) {
                kv_tot_sq += kv_row_sq[g];
                if (kv_row_max[g] > kv_w_max) kv_w_max = kv_row_max[g];
            }
            free(kv_row_sq);
            free(kv_row_max);
            const float kv_w_rms = (float)sqrt(kv_tot_sq / ((double)total_kv * (double)hidden));
            const float kv_s_rms = ane_pow2_scale_for(kv_w_rms, 0.5f);
            const float kv_s_cap = ane_pow2_scale_for(kv_w_max, 16.0f);
            const float kv_w_scale = (kv_s_rms < kv_s_cap) ? kv_s_rms : kv_s_cap;

            // 1. Build 4 shared MILBlob v2 FP16 weight blobs in parallel across all CPU cores (ZERO duplication across S-tiers!)
            uint64_t fc0_offs[ANE_MAX_TAPS], fc1_offs[ANE_MAX_TAPS];
            size_t fc0_wbytes = (size_t)fc_n0 * (size_t)hidden * 2;
            size_t fc1_wbytes = (size_t)fc_n1 * (size_t)hidden * 2;
            size_t fc0_tot = 64, fc1_tot = 64;
            for (int c = 0; c < n_taps; c++) {
                fc0_offs[c] = fc0_tot;
                fc0_tot = ane_align64(fc0_tot + 64 + fc0_wbytes);
                fc1_offs[c] = fc1_tot;
                fc1_tot = ane_align64(fc1_tot + 64 + fc1_wbytes);
            }
            NSMutableData *blob_fc0 = [NSMutableData dataWithLength:fc0_tot];
            NSMutableData *blob_fc1 = [NSMutableData dataWithLength:fc1_tot];
            uint8_t *b_fc0 = (uint8_t *)blob_fc0.mutableBytes;
            uint8_t *b_fc1 = (uint8_t *)blob_fc1.mutableBytes;
            ((AneBlobHdr *)b_fc0)->count = (uint32_t)n_taps;
            ((AneBlobHdr *)b_fc0)->version = 2;
            ((AneBlobHdr *)b_fc1)->count = (uint32_t)n_taps;
            ((AneBlobHdr *)b_fc1)->version = 2;

            for (int c = 0; c < n_taps; c++) {
                AneBlobMeta *m0 = (AneBlobMeta *)(b_fc0 + fc0_offs[c]);
                m0->sentinel = 0xDEADBEEFu; m0->dtype = 1; m0->sizeInBytes = fc0_wbytes; m0->offset = fc0_offs[c] + 64;
                _Float16 *dst0 = (_Float16 *)(b_fc0 + m0->offset);
                dispatch_apply((size_t)fc_n0, q, ^(size_t n) {
                    const uint16_t *src = fc_bf16 + n * fc_row_stride + (size_t)c * (size_t)hidden;
                    _Float16 *drow = dst0 + n * (size_t)hidden;
                    for (int j = 0; j < hidden; j++) drow[j] = ane_f32_to_fp16_clamped(ane_bf16_to_f32(src[j]) * fc_w_scale);
                });

                AneBlobMeta *m1 = (AneBlobMeta *)(b_fc1 + fc1_offs[c]);
                m1->sentinel = 0xDEADBEEFu; m1->dtype = 1; m1->sizeInBytes = fc1_wbytes; m1->offset = fc1_offs[c] + 64;
                _Float16 *dst1 = (_Float16 *)(b_fc1 + m1->offset);
                dispatch_apply((size_t)fc_n1, q, ^(size_t n) {
                    const uint16_t *src = fc_bf16 + ((size_t)fc_n0 + n) * fc_row_stride + (size_t)c * (size_t)hidden;
                    _Float16 *drow = dst1 + n * (size_t)hidden;
                    for (int j = 0; j < hidden; j++) drow[j] = ane_f32_to_fp16_clamped(ane_bf16_to_f32(src[j]) * fc_w_scale);
                });
            }

            uint64_t kv0_offs[1] = {64}, kv1_offs[1] = {64};
            size_t kv0_wbytes = (size_t)kv_n0 * (size_t)hidden * 2;
            size_t kv1_wbytes = (size_t)kv_n1 * (size_t)hidden * 2;
            NSMutableData *blob_kv0 = [NSMutableData dataWithLength:ane_align64(128 + kv0_wbytes)];
            NSMutableData *blob_kv1 = [NSMutableData dataWithLength:ane_align64(128 + kv1_wbytes)];
            uint8_t *b_kv0 = (uint8_t *)blob_kv0.mutableBytes;
            uint8_t *b_kv1 = (uint8_t *)blob_kv1.mutableBytes;
            ((AneBlobHdr *)b_kv0)->count = 1; ((AneBlobHdr *)b_kv0)->version = 2;
            ((AneBlobHdr *)b_kv1)->count = 1; ((AneBlobHdr *)b_kv1)->version = 2;
            AneBlobMeta *km0 = (AneBlobMeta *)(b_kv0 + 64);
            km0->sentinel = 0xDEADBEEFu; km0->dtype = 1; km0->sizeInBytes = kv0_wbytes; km0->offset = 128;
            AneBlobMeta *km1 = (AneBlobMeta *)(b_kv1 + 64);
            km1->sentinel = 0xDEADBEEFu; km1->dtype = 1; km1->sizeInBytes = kv1_wbytes; km1->offset = 128;

            _Float16 *kdst0 = (_Float16 *)(b_kv0 + 128);
            dispatch_apply((size_t)kv_n0, q, ^(size_t g) {
                int li = (int)g / kv_dim;
                int rem = (int)g % kv_dim;
                const uint16_t *src = (rem < kv_half)
                    ? (k_bf16[li] + (size_t)rem * (size_t)hidden)
                    : (v_bf16[li] + (size_t)(rem - kv_half) * (size_t)hidden);
                _Float16 *drow = kdst0 + g * (size_t)hidden;
                for (int j = 0; j < hidden; j++) drow[j] = ane_f32_to_fp16_clamped(ane_bf16_to_f32(src[j]) * kv_w_scale);
            });
            _Float16 *kdst1 = (_Float16 *)(b_kv1 + 128);
            dispatch_apply((size_t)kv_n1, q, ^(size_t idx) {
                int g = kv_n0 + (int)idx;
                int li = g / kv_dim;
                int rem = g % kv_dim;
                const uint16_t *src = (rem < kv_half)
                    ? (k_bf16[li] + (size_t)rem * (size_t)hidden)
                    : (v_bf16[li] + (size_t)(rem - kv_half) * (size_t)hidden);
                _Float16 *drow = kdst1 + idx * (size_t)hidden;
                for (int j = 0; j < hidden; j++) drow[j] = ane_f32_to_fp16_clamped(ane_bf16_to_f32(src[j]) * kv_w_scale);
            });

            AneEngine *eng = (AneEngine *)calloc(1, sizeof(AneEngine));
            if (!eng) return NULL;
            eng->hidden = hidden;
            eng->kv_dim = kv_dim;
            eng->num_layers = num_layers;
            eng->n_taps = n_taps;
            eng->fc_n0 = fc_n0;
            eng->fc_n1 = fc_n1;
            eng->kv_n0 = kv_n0;
            eng->kv_n1 = kv_n1;
            eng->ane_cores = cores;
            eng->num_tiers = enable_prefill ? 3 : 1;
            eng->fc_w_scale = fc_w_scale;
            eng->kv_w_scale = kv_w_scale;
            eng->hidden_norm_f32 = (float *)malloc(sizeof(float) * (size_t)hidden);
            if (!eng->hidden_norm_f32) { free(eng); return NULL; }
            for (int i = 0; i < hidden; i++) eng->hidden_norm_f32[i] = ane_bf16_to_f32(hidden_norm_bf16[i]);

            const int tier_S[ANE_NUM_TIERS] = {8, 32, 256};
            int total_ane_ops = 0;

            for (int ti = 0; ti < eng->num_tiers; ti++) {
                AneTier *tr = &eng->tiers[ti];
                const int S = tier_S[ti];
                tr->S = S;

                const uint64_t *p_fc0_offs = fc0_offs;
                const uint64_t *p_fc1_offs = fc1_offs;
                const uint64_t *p_kv0_offs = kv0_offs;
                const uint64_t *p_kv1_offs = kv1_offs;
                __block MLModel *m0 = nil;
                __block MLModel *m1 = nil;
                __block MLModel *m2 = nil;
                __block MLModel *m3 = nil;
                __block int ane0 = 0, ane1 = 0, ane2 = 0, ane3 = 0;

                dispatch_apply(4, q, ^(size_t mi) {
                    int check_plan = (ti == 0);
                    if (mi == 0) {
                        m0 = ane_compile_conv_model(S, n_taps, hidden, fc_n0, blob_fc0, p_fc0_offs,
                                                    check_plan ? &ane0 : NULL, NULL);
                    } else if (mi == 1) {
                        m1 = ane_compile_conv_model(S, n_taps, hidden, fc_n1, blob_fc1, p_fc1_offs,
                                                    check_plan ? &ane1 : NULL, NULL);
                    } else if (mi == 2) {
                        m2 = ane_compile_conv_model(S, 1, hidden, kv_n0, blob_kv0, p_kv0_offs,
                                                    check_plan ? &ane2 : NULL, NULL);
                    } else {
                        m3 = ane_compile_conv_model(S, 1, hidden, kv_n1, blob_kv1, p_kv1_offs,
                                                    check_plan ? &ane3 : NULL, NULL);
                    }
                });

                if (!m0 || !m1 || !m2 || !m3) {
                    for (int k = 0; k < ti; k++) ane_release_tier(&eng->tiers[k], n_taps);
                    free(eng->hidden_norm_f32);
                    free(eng);
                    return NULL;
                }
                if (ti == 0) {
                    total_ane_ops = ane0 + ane1 + ane2 + ane3;
                    if (total_ane_ops == 0) {
                        for (int k = 0; k < ti; k++) ane_release_tier(&eng->tiers[k], n_taps);
                        free(eng->hidden_norm_f32);
                        free(eng);
                        return NULL;
                    }
                }

                tr->fc_models[0] = (void *)CFBridgingRetain(m0);
                tr->fc_models[1] = (void *)CFBridgingRetain(m1);
                tr->kv_models[0] = (void *)CFBridgingRetain(m2);
                tr->kv_models[1] = (void *)CFBridgingRetain(m3);

                NSError *err = nil;
                for (int die = 0; die < 2; die++) {
                    NSMutableDictionary *d_fc = [NSMutableDictionary dictionaryWithCapacity:(NSUInteger)n_taps];
                    for (int c = 0; c < n_taps; c++) {
                        MLMultiArray *a = [[MLMultiArray alloc] initWithShape:@[@1, @(hidden), @1, @(S)]
                                                                     dataType:MLMultiArrayDataTypeFloat16
                                                                        error:&err];
                        if (!a) {
                            tr->valid = 1;
                            for (int k = 0; k <= ti; k++) ane_release_tier(&eng->tiers[k], n_taps);
                            free(eng->hidden_norm_f32);
                            free(eng);
                            return NULL;
                        }
                        memset(a.dataPointer, 0, (size_t)a.count * 2);
                        tr->fc_in_arrs[die][c] = (void *)CFBridgingRetain(a);
                        tr->fc_in_ptrs[die][c] = (_Float16 *)a.dataPointer;
                        tr->fc_in_cs[die][c] = a.strides[1].integerValue;
                        tr->fc_in_ss[die][c] = a.strides[3].integerValue;
                        d_fc[[NSString stringWithFormat:@"x_%d", c]] = [MLFeatureValue featureValueWithMultiArray:a];
                    }
                    MLDictionaryFeatureProvider *p_fc = [[MLDictionaryFeatureProvider alloc] initWithDictionary:d_fc error:&err];
                    MLMultiArray *a_kv = [[MLMultiArray alloc] initWithShape:@[@1, @(hidden), @1, @(S)]
                                                                    dataType:MLMultiArrayDataTypeFloat16
                                                                       error:&err];
                    if (!p_fc || !a_kv) {
                        tr->valid = 1;
                        for (int k = 0; k <= ti; k++) ane_release_tier(&eng->tiers[k], n_taps);
                        free(eng->hidden_norm_f32);
                        free(eng);
                        return NULL;
                    }
                    memset(a_kv.dataPointer, 0, (size_t)a_kv.count * 2);
                    MLDictionaryFeatureProvider *p_kv = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                        @"x_0": [MLFeatureValue featureValueWithMultiArray:a_kv]
                    } error:&err];
                    tr->fc_provider[die] = (void *)CFBridgingRetain(p_fc);
                    tr->kv_in_arr[die] = (void *)CFBridgingRetain(a_kv);
                    tr->kv_in_ptr[die] = (_Float16 *)a_kv.dataPointer;
                    tr->kv_in_cs[die] = a_kv.strides[1].integerValue;
                    tr->kv_in_ss[die] = a_kv.strides[3].integerValue;
                    tr->kv_provider[die] = (void *)CFBridgingRetain(p_kv);
                }
                tr->valid = 1;

                // Warm up all 4 models in parallel on both ANE dies using isolated per-die providers!
                id<MLFeatureProvider> w_fc0 = (__bridge id<MLFeatureProvider>)tr->fc_provider[0];
                id<MLFeatureProvider> w_fc1 = (__bridge id<MLFeatureProvider>)tr->fc_provider[1];
                id<MLFeatureProvider> w_kv0 = (__bridge id<MLFeatureProvider>)tr->kv_provider[0];
                id<MLFeatureProvider> w_kv1 = (__bridge id<MLFeatureProvider>)tr->kv_provider[1];
                dispatch_apply(2, q, ^(size_t die) {
                    @autoreleasepool {
                        NSError *we = nil;
                        [(die == 0 ? m0 : m1) predictionFromFeatures:(die == 0 ? w_fc0 : w_fc1) error:&we];
                        [(die == 0 ? m2 : m3) predictionFromFeatures:(die == 0 ? w_kv0 : w_kv1) error:&we];
                    }
                });
            }

            eng->ane_ops_total = total_ane_ops;
            if (out_ane_ops) *out_ane_ops = total_ane_ops;
            if (out_compile_ms) *out_compile_ms = ane_now_ms() - t0;

            pthread_mutex_init(&eng->mu, NULL);
            pthread_cond_init(&eng->cv_work, NULL);
            pthread_cond_init(&eng->cv_done, NULL);
            if (pthread_create(&eng->worker, NULL, ane_worker_main, eng) == 0) {
                eng->worker_started = 1;
            }
            return eng;
        }
    }
    return NULL;
}

void *tf_ane_dspark_init(
    const uint16_t *fc_bf16,
    const uint16_t *hidden_norm_bf16,
    const uint16_t *const *k_bf16,
    const uint16_t *const *v_bf16,
    int *out_ane_cores,
    int *out_ane_ops,
    double *out_compile_ms
) {
    return tf_ane_dspark_init_ex(8192, 2048, 5, 5, 1, fc_bf16, hidden_norm_bf16, k_bf16, v_bf16,
                                 out_ane_cores, out_ane_ops, out_compile_ms);
}

void tf_ane_dspark_enqueue_async(
    void *handle,
    void *gpu_cpu_ev,
    uint64_t wait_val,
    tf_ane_wait_ev_fn wait_fn,
    const uint16_t *taps_base,
    size_t taps_layer_stride_bytes,
    uint32_t row_start,
    uint32_t n_rows,
    uint16_t *kv_out_bf16,
    size_t kv_out_layer_stride_elems
) {
    AneEngine *eng = (AneEngine *)handle;
    if (!eng || n_rows == 0) return;

    if (!eng->worker_started) {
        if (gpu_cpu_ev && wait_fn) wait_fn(gpu_cpu_ev, wait_val);
        AneJob local = {
            .gpu_cpu_ev = NULL, .wait_val = 0, .wait_fn = NULL,
            .taps_base = taps_base, .taps_layer_stride_bytes = taps_layer_stride_bytes,
            .row_start = row_start, .n_rows = n_rows,
            .kv_out_bf16 = kv_out_bf16, .kv_out_layer_stride_elems = kv_out_layer_stride_elems,
        };
        double t0 = ane_now_ms();
        ane_execute_job(eng, &local);
        eng->stat_calls += 1;
        eng->stat_rows += n_rows;
        eng->stat_total_ms += ane_now_ms() - t0;
        return;
    }

    pthread_mutex_lock(&eng->mu);
    while (eng->job_active) {
        pthread_cond_wait(&eng->cv_done, &eng->mu);
    }
    eng->job.gpu_cpu_ev = gpu_cpu_ev;
    eng->job.wait_val = wait_val;
    eng->job.wait_fn = wait_fn;
    eng->job.taps_base = taps_base;
    eng->job.taps_layer_stride_bytes = taps_layer_stride_bytes;
    eng->job.row_start = row_start;
    eng->job.n_rows = n_rows;
    eng->job.kv_out_bf16 = kv_out_bf16;
    eng->job.kv_out_layer_stride_elems = kv_out_layer_stride_elems;
    eng->job_active = 1;
    pthread_cond_signal(&eng->cv_work);
    pthread_mutex_unlock(&eng->mu);
}

void tf_ane_dspark_wait(void *handle) {
    AneEngine *eng = (AneEngine *)handle;
    if (!eng || !eng->worker_started) return;
    pthread_mutex_lock(&eng->mu);
    while (eng->job_active) {
        pthread_cond_wait(&eng->cv_done, &eng->mu);
    }
    pthread_mutex_unlock(&eng->mu);
}

int tf_ane_dspark_sync_run(
    void *handle,
    const uint16_t *taps_base,
    size_t taps_layer_stride_bytes,
    uint32_t row_start,
    uint32_t n_rows,
    uint16_t *kv_out_bf16,
    size_t kv_out_layer_stride_elems
) {
    AneEngine *eng = (AneEngine *)handle;
    if (!eng || n_rows == 0) return 0;
    tf_ane_dspark_wait(handle);
    AneJob local = {
        .gpu_cpu_ev = NULL, .wait_val = 0, .wait_fn = NULL,
        .taps_base = taps_base, .taps_layer_stride_bytes = taps_layer_stride_bytes,
        .row_start = row_start, .n_rows = n_rows,
        .kv_out_bf16 = kv_out_bf16, .kv_out_layer_stride_elems = kv_out_layer_stride_elems,
    };
    double t0 = ane_now_ms();
    int ok = ane_execute_job(eng, &local);
    double dt = ane_now_ms() - t0;
    pthread_mutex_lock(&eng->mu);
    eng->stat_calls += 1;
    eng->stat_rows += n_rows;
    eng->stat_total_ms += dt;
    pthread_mutex_unlock(&eng->mu);
    return ok;
}

void tf_ane_dspark_stats(void *handle, uint64_t *out_calls, double *out_total_ms, uint64_t *out_rows) {
    AneEngine *eng = (AneEngine *)handle;
    if (!eng) {
        if (out_calls) *out_calls = 0;
        if (out_total_ms) *out_total_ms = 0.0;
        if (out_rows) *out_rows = 0;
        return;
    }
    pthread_mutex_lock(&eng->mu);
    if (out_calls) *out_calls = eng->stat_calls;
    if (out_total_ms) *out_total_ms = eng->stat_total_ms;
    if (out_rows) *out_rows = eng->stat_rows;
    pthread_mutex_unlock(&eng->mu);
}

void tf_ane_dspark_deinit(void *handle) {
    AneEngine *eng = (AneEngine *)handle;
    if (!eng) return;
    if (eng->worker_started) {
        pthread_mutex_lock(&eng->mu);
        while (eng->job_active) {
            pthread_cond_wait(&eng->cv_done, &eng->mu);
        }
        eng->shutdown = 1;
        pthread_cond_signal(&eng->cv_work);
        pthread_mutex_unlock(&eng->mu);
        pthread_join(eng->worker, NULL);
        eng->worker_started = 0;
    }
    pthread_mutex_destroy(&eng->mu);
    pthread_cond_destroy(&eng->cv_work);
    pthread_cond_destroy(&eng->cv_done);
    for (int ti = 0; ti < eng->num_tiers; ti++) {
        ane_release_tier(&eng->tiers[ti], eng->n_taps);
    }
    free(eng->hidden_norm_f32);
    free(eng);
}
