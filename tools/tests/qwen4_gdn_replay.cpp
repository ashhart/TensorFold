// Bit comparison of the generated Qwen4 GDN chain with its one-row and final-state kernels at value heads 0, 1 and 31.
#include "cuda_fibers.h"

#include "qwen4_gdn.inc"

constexpr int NK = 16, NV = 32, Y = NV * DV, X = Y / 32, S = Y * DK, C = 2 * NK * DK + Y, PW = C + Y + 2 * NV;
constexpr int scratch_row = 6208;
constexpr float eps = 1e-6f;
static const int heads[] = {0, 1, 31};
static std::mt19937 rng(8394);

// float4 storage keeps the 16-byte alignment the launcher checks.
template <class T> struct Buffer {
    std::vector<float4> store;
    explicit Buffer(size_t n) : store((n * sizeof(T) + 15) / 16) { memset(store.data(), 0xff, store.size() * 16); }
    T* p() { return reinterpret_cast<T*>(store.data()); }
};
static float draw(float base, float amplitude) {
    return base + amplitude * (float(int(rng() >> 8)) * 0x1p-23f - 1.0f);
}
static void fill(Buffer<__nv_bfloat16>& b, size_t n, float base, float amp) {
    for (size_t i = 0; i < n; ++i) b.p()[i] = __float2bfloat16_rn(draw(base, amp));
}
static void fill(Buffer<float>& b, size_t n, float base, float amp) {
    for (size_t i = 0; i < n; ++i) b.p()[i] = draw(base, amp);
}

constexpr int max_rows = 24;
static Buffer<__nv_bfloat16> projection(max_rows * PW), history(3 * C), conv16(4 * C), norm16(DV);
static Buffer<float> conv32(4 * C), norm32(DV), prior(S), a_log(NV), bias(NV), scratch(max_rows * scratch_row);
struct Result {
    Buffer<__nv_bfloat16> out{max_rows * Y};
    Buffer<float> xs{max_rows * X}, state{S};
};
struct Call {
    int rows, flags, gate, first;
    const float* in;
    Result* r;
    const void* conv() const { return flags & 1 ? static_cast<const void*>(conv32.p()) : conv16.p(); }
    const void* norm() const { return flags & 2 ? static_cast<const void*>(norm32.p()) : norm16.p(); }
};
static Call c;

static void chain() {
    qwen4_gdn_chain(projection.p(), history.p(), c.conv(), prior.p(), a_log.p(), bias.p(), c.norm(), eps, c.rows,
                    c.r->out.p(), c.r->xs.p(), c.r->state.p(), NK, NV, c.gate, c.flags, 0);
}
static void step() {
    qwen4_gdn_m1_step(projection.p(), history.p(), c.conv(), prior.p(), a_log.p(), bias.p(), c.r->out.p(),
                      c.r->state.p(), NK, NV, c.flags);
}
static void norm() {
    qwen4_gdn_m1_norm(projection.p(), c.norm(), eps, c.r->out.p(), c.r->xs.p(), NK, NV, c.gate, c.flags);
}
static void prepare() {
    qwen4_gdn_prepare(projection.p(), history.p(), c.conv(), a_log.p(), bias.p(), scratch.p(), c.rows, c.flags,
                      c.first);
}
static void recur() { qwen4_gdn_recur(scratch.p(), c.in, c.r->state.p(), c.r->out.p() + c.first * Y, c.rows); }
static void recurFast() { qwen4_gdn_recur_fast(scratch.p(), c.in, c.r->state.p(), c.r->out.p() + c.first * Y, c.rows); }
static void finish() {
    qwen4_gdn_finish(projection.p(), c.norm(), c.r->out.p() + c.first * Y, c.r->xs.p() + c.first * X, eps, c.rows,
                     c.gate, c.flags, c.first);
}
static void block(void (*f)(), unsigned threads, unsigned x, unsigned y = 0) {
    blockDim = {threads, 1, 1};
    blockIdx = {x, y, 0};
    fiber::block(f);
}

static void wide(int rows, int strip, bool fast = false) {
    for (int first = 0; first < rows; first += strip) {
        c.first = first;
        c.rows = std::min(strip, rows - first);
        c.in = first ? c.r->state.p() : prior.p();
        memset(scratch.p(), 0xff, scratch.store.size() * 16);
        const int qkv_jobs = ((c.rows + 7) / 8) * 64;
        for (int b = 0; b < (qkv_jobs + c.rows + 3) / 4; ++b) block(prepare, 128, b);
        if (fast) {
            for (const int h : heads) for (int b = 0; b < 32; ++b) block(recurFast, 128, h * 32 + b);
        } else {
            for (const int h : heads) for (int b = 0; b < 16; ++b) block(recur, 64, h * 16 + b);
        }
        for (const int h : heads) for (int r = 0; r < c.rows; ++r) block(finish, 128, r * NV + h);
    }
    c.first = 0;
    c.rows = rows;
}

static float value(float v) { return v; }
static float value(__nv_bfloat16 v) { return __bfloat162float(v); }
template <class T> static int differ(const char* what, Buffer<T>& a, Buffer<T>& b, int rows, size_t width) {
    size_t moved = 0;
    for (int r = 0; r < rows; ++r) for (const int h : heads) {
        const size_t at = (size_t(r) * NV + h) * width;
        for (size_t i = at; i < at + width; ++i) {
            moved += memcmp(a.p() + i, b.p() + i, sizeof(T)) != 0 || !std::isfinite(value(a.p()[i]));
        }
    }
    if (moved) printf("%s: %zu values differ or are not finite\n", what, moved);
    return moved != 0;
}

int main() {
    fill(projection, size_t(max_rows) * PW, 0, 4), fill(history, 3 * C, 0, 1), fill(prior, S, 0, 0.125f);
    fill(conv32, 4 * C, 0, 0.5f), fill(norm32, DV, 1, 0.4f), fill(a_log, NV, -4, 3), fill(bias, NV, -1, 1);
    for (int i = 0; i < 4 * C; ++i) conv16.p()[i] = __float2bfloat16_rn(conv32.p()[i]);
    for (int i = 0; i < DV; ++i) norm16.p()[i] = __float2bfloat16_rn(norm32.p()[i]);
    int failed = 0;
    const auto compare = [&](const char* name, Result& a, Result& b, int rows) {
        const int bad = differ("outputs", a.out, b.out, rows, DV) | differ("sums", a.xs, b.xs, rows, X / NV) |
            differ("state", a.state, b.state, 1, size_t(DV) * DK);
        printf("%-10s rows=%-3d flags=%-2d gate=%d %s\n", name, rows, c.flags, c.gate, bad ? "DIFFERS" : "0 ULP");
        failed |= bad;
    };
    // Every storage flag pair the reader forms, with both gates.
    for (const int flags : {3, 7, 11, 15}) for (const int gate : {0, 1}) {
        c = {1, flags, gate, 0, nullptr, nullptr};
        Result one, single;
        c.r = &one;
        for (const int h : heads) block(chain, 1024, h);
        c.r = &single;
        for (const int h : heads) for (int v = 0; v < 8; ++v) block(step, 128, h, v);
        for (const int h : heads) block(norm, 128, h);
        compare("one-row", one, single, 1);
        c.rows = 8;
        Result eight, prompt, prompt_fast;
        c.r = &eight;
        for (const int h : heads) block(chain, 1024, h);
        c.r = &prompt;
        wide(8, 8, false);
        compare("prompt", eight, prompt, 8);
        c.r = &prompt_fast;
        wide(8, 8, true);
        compare("prompt-f", eight, prompt_fast, 8);
    }
    // A second strip takes the raw tap halo from the projection and its state from the first.
    c = {max_rows, 7, 1, 0, nullptr, nullptr};
    Result serial, strips, strips_fast;
    c.r = &serial;
    for (const int h : heads) block(chain, 1024, h);
    c.r = &strips;
    wide(max_rows, 16, false);
    compare("two strips", serial, strips, max_rows);
    c.r = &strips_fast;
    wide(max_rows, 16, true);
    compare("strips-f", serial, strips_fast, max_rows);
    // Odd tail (rem != 8) exercises qwen4_gdn_recur_fast's non-unrolled remainder loop.
    c = {12, 7, 1, 0, nullptr, nullptr};
    Result tail_ref, tail_fast;
    c.r = &tail_ref;
    for (const int h : heads) block(chain, 1024, h);
    c.r = &tail_fast;
    wide(12, 12, true);
    compare("tail-f", tail_ref, tail_fast, 12);
    puts(failed ? "FAILED" : "PASS");
    return failed;
}
