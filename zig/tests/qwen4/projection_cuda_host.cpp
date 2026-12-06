// Compile the serving translation unit, including all five scalar and 105 wide entry points.
#include "../../kernels/cuda/qwen4_projection.cu"
using Kernel = void (*)(const unsigned short*, const unsigned char*, const unsigned char*, const unsigned char*,
                       unsigned short*, TfWeightOnly, int);
static Kernel scalar[] = {tf_qwen4_projection, tf_qwen4_projection_bad_nan, tf_qwen4_projection_bad_repeat,
                          tf_qwen4_projection_bad_tail, tf_qwen4_projection_bad_sums};
struct Entry { const char* name; Kernel function; };
#undef TF_WO_CU_BF16_M1_N2
#undef TF_WO_CU_BF16_K512
#undef TF_WO_CU_BF16_K256
#undef TF_WO_CU_SPEC
#define ENTRY(NAME) {#NAME, NAME},
#define TF_WO_CU_BF16_M1_N2(NAME, CONTROL) ENTRY(NAME)
#define TF_WO_CU_BF16_K512(NAME, RM, CONTROL) ENTRY(NAME)
#define TF_WO_CU_BF16_K256(NAME, RM, CONTROL) ENTRY(NAME)
#define TF_WO_CU_SPEC(NAME, FORMAT, RM, CONTROL) ENTRY(NAME)
static Entry wide[5][21] = {
    {TF_WO_CU_FAST_SET(, 0)}, {TF_WO_CU_FAST_SET(_bad_nan, 1)}, {TF_WO_CU_FAST_SET(_bad_repeat, 2)},
    {TF_WO_CU_FAST_SET(_bad_tail, 3)}, {TF_WO_CU_FAST_SET(_bad_sums, 4)}
};
namespace {
struct Call { Kernel kernel; const unsigned short* x; const unsigned char *w, *s, *b;
              unsigned short* out; TfWeightOnly p; int repetition; };
static Call call;
static void invoke() { call.kernel(call.x, call.w, call.s, call.b, call.out, call.p, call.repetition); }
static void run(Kernel kernel, unsigned short* out, unsigned block, unsigned row, unsigned threads, unsigned warp) {
    call.kernel = kernel; call.out = out;
    blockIdx = {block, row, 0}; blockDim = {threads, 1, 1};
    warp_host::run(invoke, warp * 32);
}
static uint32_t state = 0x41c67ea6;
static uint32_t random_word() { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; }
static unsigned short random_bf16() {
    const unsigned u = random_word();
    if ((u & 63) == 0) return static_cast<unsigned short>(u & 0x8000u);
    if ((u & 63) == 1) return static_cast<unsigned short>((u & 0x807fu) | 0x0080u);
    return static_cast<unsigned short>((u & 0x807fu) | ((120u + ((u >> 16) % 14u)) << 7));
}
static void put16(unsigned char* p, unsigned short v) { memcpy(p, &v, 2); }
static void meta(unsigned char* p, int kind, bool bias) {
    const float f = bias ? float(int(random_word() % 17) - 8) / 32.0f : 0.0625f;
    if (kind == 2) memcpy(p, &f, 4);
    else if (kind == 1) { const _Float16 h = _Float16(f); memcpy(p, &h, 2); }
    else put16(p, tf_wo_round(f));
}
}
extern "C" int tf_projection_cuda_case(TfWeightOnly p, int kind, int threads, int gx, int gy, int shift) {
    const size_t nk = size_t(p.n) * size_t(p.k), count = size_t(p.rows) * size_t(p.n);
    const size_t wb = p.format == 0 ? nk * 2 : (p.format == 1 || p.format == 4) ? nk / 2 : nk;
    const int mb = p.scale_kind == 2 ? 4 : 2;
    const size_t ms = p.format == 4 ? nk / 16 : (p.format == 1 || p.format == 2) ? nk / size_t(p.group) * mb : 0;
    const int w_shift = shift < 0 ? 0 : shift;
    auto* x_allocation = static_cast<unsigned char*>(malloc(size_t(p.rows) * p.k * 2 + 16));
    auto* x = reinterpret_cast<unsigned short*>(x_allocation + (shift < 0 ? 2 : 0));
    auto* allocation = static_cast<unsigned char*>(malloc(wb + size_t(w_shift) + 16));
    auto* w = allocation + w_shift;
    auto* s = static_cast<unsigned char*>(malloc((ms > 16 ? ms : 16)));
    auto* b = static_cast<unsigned char*>(malloc((ms > 16 ? ms : 16)));
    auto* got_all = static_cast<unsigned short*>(malloc((count + 32) * 2));
    auto* ref_all = static_cast<unsigned short*>(malloc((count + 32) * 2));
    if (!x || !allocation || !s || !b || !got_all || !ref_all) abort();
    auto* got = got_all + 16; auto* ref = ref_all + 16;
    const int cpw = kind == 0 || (kind >= 6 && kind <= 10) ? 2 : 1;
    const int warps = threads / 32, cpb = warps * cpw;
    int blocks[3] = {0, gx / 2, gx - 1}, cols[24], nb = 0, nc = 0;
    for (int value : blocks) if (nb == 0 || value != blocks[nb - 1]) blocks[nb++] = value;
    for (int bi = 0; bi < nb; ++bi) for (int col = blocks[bi] * cpb; col < (blocks[bi] + 1) * cpb && col < p.n; ++col) {
        cols[nc++] = col;
        const size_t start = size_t(col) * size_t(p.k);
        for (int i = 0; i < p.k; ++i) {
            const size_t at = start + size_t(i);
            if (p.format == 0) put16(w + at * 2, random_bf16());
            else if (p.format == 1 || p.format == 4) {
                const unsigned code = random_word() & 15;
                if ((at & 1) == 0) w[at / 2] = static_cast<unsigned char>(code);
                else w[at / 2] |= static_cast<unsigned char>(code << 4);
            } else {
                unsigned code = random_word() & 255;
                if (p.format == 3 && (code & 127) == 127) code = 0;
                w[at] = static_cast<unsigned char>(code);
            }
        }
        if (p.format == 4) memset(s + start / 16, 0x30, size_t(p.k) / 16);
        if (p.format == 1 || p.format == 2) for (int g = 0; g < p.k / p.group; ++g) {
            const size_t at = (size_t(col) * (p.k / p.group) + g) * mb;
            meta(s + at, p.scale_kind, false); meta(b + at, p.scale_kind, true);
        }
    }
    for (int i = 0; i < p.rows * p.k; ++i) x[i] = random_bf16();
    int result = 0;
    for (int trial = 0; trial < 8; ++trial) {
        const int control = trial < 5 ? trial : 0;
        const auto saved = x[0];
        if (control == 1 || trial == 7) x[0] = 0x7fc1;
        if (trial == 5) x[0] = 0x7f80;
        if (trial == 6) x[0] = 0xff80;
        for (size_t i = 0; i < count + 32; ++i) got_all[i] = ref_all[i] = 0xa55a;
        call = {nullptr, x, w, s, b, nullptr, p, control == 2 ? 5 : 0};
        for (int bi = 0; bi < nb; ++bi) for (int row = 0; row < gy; ++row) for (int warp = 0; warp < warps; ++warp)
            run(wide[control][kind].function, got, unsigned(blocks[bi]), unsigned(row), unsigned(threads), unsigned(warp));
        for (int ci = 0; ci < nc; ++ci) for (int row = 0; row < p.rows; ++row)
            run(scalar[control], ref, unsigned(cols[ci] / 4), unsigned(row), 128, unsigned(cols[ci] % 4));
        if (memcmp(got_all, ref_all, (count + 32) * 2)) {
            size_t at = 0; while (at < count + 32 && got_all[at] == ref_all[at]) ++at;
            fprintf(stderr, "CUDA body mismatch fmt=%d m=%d n=%d k=%d g=%d scale=%d kind=%d ctl=%d shift=%d at=%zu: %04x/%04x\n",
                    p.format, p.rows, p.n, p.k, p.group, p.scale_kind, kind, control, shift, at, got_all[at], ref_all[at]);
            result = 1; break;
        }
        x[0] = saved;
    }
    free(x_allocation); free(allocation); free(s); free(b); free(got_all); free(ref_all);
    return result;
}
extern "C" int tf_projection_cuda_mutations() {
    constexpr int n = 520, k = 512;
    alignas(16) unsigned short x[k], w[n * k], got[n], ref[n];
    unsigned char dummy[16] = {};
    TfWeightOnly p = {1, n, k, 0, 64, 0, 0, 0, 1.0f};
    for (int mutation = 1; mutation <= 2; ++mutation) {
        memset(x, 0, sizeof(x)); memset(w, 0, sizeof(w));
        memset(got, 0, sizeof(got)); memset(ref, 0, sizeof(ref));
        if (mutation == 1) {
            x[0] = w[0] = 0x1a00; x[32] = 0x1a80; w[32] = 0x1a00;
            x[1] = w[1] = 0x1e00; x[2] = 0x1a80; w[2] = 0x9a00;
        } else {
            x[0] = x[8] = x[16] = 0x3f80;
            w[0] = 0x4b80; w[8] = 0x3f80; w[16] = 0xcb80;
        }
        call = {nullptr, x, reinterpret_cast<unsigned char*>(w), dummy, dummy, nullptr, p, 0};
        warp_host::mutation = 0; run(scalar[0], ref, 0, 0, 128, 0);
        run(wide[0][0].function, got, 0, 0, 128, 0);
        if (got[0] != ref[0]) return 10 + mutation;
        warp_host::mutation = mutation; run(wide[0][0].function, got, 0, 0, 128, 0);
        warp_host::mutation = 0;
        if (got[0] == ref[0]) return 20 + mutation;
        fprintf(stderr, "detected %s: scalar=%04x mutant=%04x\n",
                mutation == 1 ? "reversed lane FMA pair" : "changed XOR order", ref[0], got[0]);
    }
    return 0;
}

extern "C" const char* tf_projection_cuda_name(int index) { return wide[index / 21][index % 21].name; }

extern "C" int tf_projection_cuda_counts(unsigned long long* counts) {
    constexpr int n = 521, k = 2048;
    alignas(16) unsigned short x[k], got[n], ref[n];
    auto* w = static_cast<unsigned short*>(malloc(size_t(n) * k * 2));
    if (!w) abort();
    for (int i = 0; i < k; ++i) x[i] = 0x3f80;
    for (int i = 0; i < 2 * k; ++i) w[i] = 0x3f80;
    unsigned char dummy[16] = {};
    TfWeightOnly p = {1, n, k, 0, 64, 0, 0, 0, 1.0f};
    call = {nullptr, x, reinterpret_cast<unsigned char*>(w), dummy, dummy, nullptr, p, 0};
    warp_host::shuffles = warp_host::fmas = 0;
    run(scalar[0], ref, 0, 0, 128, 0); run(scalar[0], ref, 0, 0, 128, 1);
    counts[0] = warp_host::fmas; counts[1] = warp_host::shuffles;
    warp_host::shuffles = warp_host::fmas = 0;
    run(wide[0][0].function, got, 0, 0, 128, 0);
    counts[2] = warp_host::fmas; counts[3] = warp_host::shuffles;
    free(w);
    return got[0] != ref[0] || got[1] != ref[1];
}
