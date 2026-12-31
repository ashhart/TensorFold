// Bit-Exact ZeroLattice 4-Bit Cauchy-Schwarz LM-Head Shortlist (arXiv:2612.47041, Sec. 2.4, Eq. 1)
// Dual NVIDIA CUDA / AMD HIP standalone prototype & exactness verifier for greedy plain8 unembed.
//
// Accelerates single-token greedy decode unembed (V=200,058, K=2,304, FITQ plain8 int8 weights +
// int8 activations + per-row FP16 scales + BF16-rounded logits) with zero host synchronization:
//   1. Build once at model load: quantize each plain8 row to a 4-bit symmetric group-64 proxy
//      (q4 + FP16 group scales) and compute its conservative residual L2 error norm ||E_r||_2.
//   2. Stage 1 (zl_stage1): stream the 2x-smaller 4-bit proxy, compute proxy logits p_r and
//      Cauchy-Schwarz upper bounds U_r = p_r + |scale_r| * ||E_r||_2 * ||x_q||_2, and track argmax.
//   3. Stage 2 (zl_exact_best): compute the exact plain8 logit L_best of the proxy winner.
//   4. Stage 3 (zl_filter): keep rows with U_r >= L_best - eps (eps > worst-case BF16 half-ULP).
//   5. Stage 4 (zl_rescore_argmax): rescore survivors with exact plain8 (falling back to full vocab
//      if survivor count > cap) and emit bit-exact (argmax token ID, winning logit).
//
// Scope & exactness contract:
//   - Strictly gated to greedy single-token decode without logprobs or grammar masks: non-winning
//     pruned rows are not materialized in a full [V] logit buffer. Sampled, multi-token, logprob,
//     and grammar-masked requests use the full exact plain8 unembed.
//   - Preserves 0-ULP bit-exact greedy argmax token ID (lowest-index tie-breaking, including
//     signed-zero -0.0/+0.0 ties) and bit-exact winning logit against full-vocab plain8 + top1.
//   - Standalone prototype: stock end-to-end TensorFold main integration remains experimental;
//     Production #128 / 128K qualification receipts on Inkling 2 Mini FITQ 2.5/2.0 bpw (RTX 3060)
//     are reported separately in the PR description.
//
// Compile & run (NVIDIA CUDA, RTX 3060 sm_86):
//   nvcc -O3 -arch=sm_86 tools/zerolattice_lm_head_shortlist.cu -o /tmp/zl_shortlist && /tmp/zl_shortlist
//   Measured: 0/1024 CPU oracle, 0/200058 UB violations, 7/7 scenarios PASS,
//             1.361 ms -> 0.864 ms (1.58x), traffic 439.6 -> 234.3 MiB (1.88x).
// Compile & run (AMD HIP, RX 9070 XT gfx1201, ROCm 7.2.1):
//   hipcc -O3 --offload-arch=gfx1201 -x hip tools/zerolattice_lm_head_shortlist.cu -o /tmp/zl_shortlist && /tmp/zl_shortlist
//   Measured: 0/1024 CPU oracle, 0/200058 UB violations, 7/7 scenarios PASS,
//             0.736 ms -> 0.453 ms (1.62x), traffic 439.6 -> 234.3 MiB (1.88x).

#include "zerolattice_lm_head_shortlist.cuh"

#include <algorithm>
#include <random>
#include <vector>

struct ZlDeviceBufs {
    uint4* w = nullptr;
    uint16_t *srow = nullptr, *sg = nullptr;
    int8_t* xq = nullptr;
    uint32_t *q4 = nullptr, *surv_idx = nullptr, *best_row = nullptr, *surv_cnt = nullptr, *out_tok = nullptr;
    float *err = nullptr, *ub = nullptr, *logits = nullptr, *Lbest = nullptr, *out_logit = nullptr;
    unsigned long long *base_best = nullptr, *best = nullptr, *final_best = nullptr;

    void alloc(int V, int K, int cap) {
        CHECK_GPU(Malloc(&w, size_t(V) * K));
        CHECK_GPU(Malloc(&srow, size_t(V) * sizeof(uint16_t)));
        CHECK_GPU(Malloc(&xq, size_t(K)));
        CHECK_GPU(Malloc(&q4, size_t(V) * (K / 8) * sizeof(uint32_t)));
        CHECK_GPU(Malloc(&sg, size_t(V) * (K / 64) * sizeof(uint16_t)));
        CHECK_GPU(Malloc(&err, size_t(V) * sizeof(float)));
        CHECK_GPU(Malloc(&ub, size_t(V) * sizeof(float)));
        CHECK_GPU(Malloc(&surv_idx, size_t(cap) * sizeof(uint32_t)));
        CHECK_GPU(Malloc(&logits, size_t(V) * sizeof(float)));
        CHECK_GPU(Malloc(&base_best, sizeof(unsigned long long)));
        CHECK_GPU(Malloc(&best, sizeof(unsigned long long)));
        CHECK_GPU(Malloc(&final_best, sizeof(unsigned long long)));
        CHECK_GPU(Malloc(&Lbest, sizeof(float)));
        CHECK_GPU(Malloc(&best_row, sizeof(uint32_t)));
        CHECK_GPU(Malloc(&surv_cnt, sizeof(uint32_t)));
        CHECK_GPU(Malloc(&out_tok, sizeof(uint32_t)));
        CHECK_GPU(Malloc(&out_logit, sizeof(float)));
    }
    void free_all() {
        CHECK_GPU(Free(w)); CHECK_GPU(Free(srow)); CHECK_GPU(Free(xq)); CHECK_GPU(Free(q4));
        CHECK_GPU(Free(sg)); CHECK_GPU(Free(err)); CHECK_GPU(Free(ub)); CHECK_GPU(Free(surv_idx));
        CHECK_GPU(Free(logits)); CHECK_GPU(Free(base_best)); CHECK_GPU(Free(best));
        CHECK_GPU(Free(final_best)); CHECK_GPU(Free(Lbest)); CHECK_GPU(Free(best_row));
        CHECK_GPU(Free(surv_cnt)); CHECK_GPU(Free(out_tok)); CHECK_GPU(Free(out_logit));
    }
};

struct ScenarioResult {
    uint32_t base_tok = 0, zl_tok = 0, surv_cnt = 0;
    float base_logit = 0.0f, zl_logit = 0.0f;
    int ub_violations = 0;
};

int main(int argc, char** argv) {
    int V = 200058, K = 2304, cap = 8192;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (std::strcmp(argv[i], "--vocab") == 0) V = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--k") == 0) K = std::atoi(argv[i + 1]);
        else if (std::strcmp(argv[i], "--cap") == 0) cap = std::atoi(argv[i + 1]);
    }
    if (V < 64 || K < 256 || (K % 256) != 0 || K > 4096 || cap < 16) {
        std::fprintf(stderr, "Invalid geometry: V=%d K=%d cap=%d\n", V, K, cap);
        return 1;
    }
    if (cap >= V - 4) cap = std::max(16, V / 2);

    gpuDeviceProp_t prop{};
    CHECK_GPU(GetDeviceProperties(&prop, 0));
    const int sms = std::max(1, prop.multiProcessorCount), pgrid = std::max(sms * 8, 64);
    const int vgrid = (V + 7) / 8, fgrid = (V + 255) / 256;
    std::printf("GPU: %s (MPs=%d), V=%d, K=%d, cap=%d\n", prop.name, sms, V, K, cap);

    std::mt19937 rng(20261231u);
    std::normal_distribution<float> norm(0.0f, 34.0f);
    std::uniform_real_distribution<float> u_scale(0.008f, 0.025f);
    std::vector<uint8_t> h_w(size_t(V) * K);
    std::vector<uint16_t> h_srow(V);
    std::vector<int8_t> h_xq(K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = static_cast<uint8_t>(std::max(-127, std::min(127, int(std::lrintf(norm(rng))))) + 128);
    }
    for (int r = 0; r < V; ++r) h_srow[r] = f2h_bits(u_scale(rng));
    for (int k = 0; k < K; ++k) {
        h_xq[k] = static_cast<int8_t>(std::max(-127, std::min(127, int(std::lrintf(norm(rng) * 1.1f)))));
    }

    auto plant_aligned_row = [&](int row, float gain, uint16_t scale_h) {
        uint8_t* dst = h_w.data() + size_t(row) * K;
        for (int k = 0; k < K; ++k) {
            int val = int(std::lrintf(gain * float(h_xq[k]) + norm(rng) * 0.15f));
            dst[k] = static_cast<uint8_t>(std::max(-127, std::min(127, val)) + 128);
        }
        h_srow[row] = scale_h;
    };
    const uint16_t peak_scale = f2h_bits(0.020f);
    const int peak_row = (1337 < V - 1) ? 1337 : (V / 3);
    plant_aligned_row(peak_row, 0.62f, peak_scale);
    for (int c = 0; c < 16; ++c) {
        int rr = (40000 + c * 7919) % V;
        if (rr == peak_row || rr == V - 1) rr = (rr + 17) % (V - 1);
        if (rr != peak_row) plant_aligned_row(rr, 0.50f + 0.005f * c, peak_scale);
    }
    const float mg = 0.00018f;

    ZlDeviceBufs d;
    d.alloc(V, K, cap);

    auto upload_and_build = [&](const std::vector<uint8_t>& w_h, const std::vector<uint16_t>& s_h,
                                const std::vector<int8_t>& x_h) {
        CHECK_GPU(Memcpy(d.w, w_h.data(), w_h.size(), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d.srow, s_h.data(), s_h.size() * sizeof(uint16_t), GPU(MemcpyHostToDevice)));
        CHECK_GPU(Memcpy(d.xq, x_h.data(), x_h.size(), GPU(MemcpyHostToDevice)));
        zl_build_q4_kernel<<<std::min(vgrid, 4096), 256>>>(d.w, V, K, d.q4, d.sg, d.err);
        CHECK_LAUNCH();
        CHECK_GPU(DeviceSynchronize());
    };

    auto run_scenario = [&](float step_mg, bool check_ub_all, const std::vector<uint8_t>& w_h,
                            const std::vector<uint16_t>& s_h, const std::vector<int8_t>& x_h,
                            std::vector<float>* base_out = nullptr) {
        ScenarioResult res{};
        CHECK_GPU(Memset(d.base_best, 0, sizeof(unsigned long long)));
        CHECK_GPU(Memset(d.logits, 0xA5, size_t(V) * sizeof(float)));
        CHECK_GPU(Memset(d.out_tok, 0xDE, sizeof(uint32_t)));
        CHECK_GPU(Memset(d.out_logit, 0xDE, sizeof(float)));
        baseline_plain8_gemv_argmax_kernel<<<vgrid, 256>>>(d.w, d.srow, d.xq, step_mg, V, K, d.logits, d.base_best);
        CHECK_LAUNCH();
        extract_winner_kernel<<<1, 32>>>(d.base_best, d.logits, nullptr, V, d.out_tok, d.out_logit);
        CHECK_LAUNCH();
        CHECK_GPU(DeviceSynchronize());
        CHECK_GPU(Memcpy(&res.base_tok, d.out_tok, sizeof(uint32_t), GPU(MemcpyDeviceToHost)));
        CHECK_GPU(Memcpy(&res.base_logit, d.out_logit, sizeof(float), GPU(MemcpyDeviceToHost)));
        if (base_out) {
            base_out->resize(V);
            CHECK_GPU(Memcpy(base_out->data(), d.logits, size_t(V) * sizeof(float), GPU(MemcpyDeviceToHost)));
        }

        // Poison shared buffers so ZeroLattice cannot inherit baseline results.
        CHECK_GPU(Memset(d.logits, 0x5A, size_t(V) * sizeof(float)));
        CHECK_GPU(Memset(d.ub, 0x5A, size_t(V) * sizeof(float)));
        CHECK_GPU(Memset(d.best, 0, sizeof(unsigned long long)));
        CHECK_GPU(Memset(d.final_best, 0, sizeof(unsigned long long)));
        CHECK_GPU(Memset(d.out_tok, 0xAD, sizeof(uint32_t)));
        CHECK_GPU(Memset(d.out_logit, 0xAD, sizeof(float)));

        zl_stage1_kernel<<<vgrid, 256>>>(d.q4, d.sg, d.err, d.srow, d.xq, step_mg, V, K, d.ub, d.best);
        CHECK_LAUNCH();
        zl_exact_best_kernel<<<1, 32>>>(
            d.w, d.srow, d.xq, step_mg, V, K, d.best, d.final_best, d.Lbest, d.best_row, d.surv_cnt, d.logits);
        CHECK_LAUNCH();
        zl_filter_kernel<<<fgrid, 256>>>(d.ub, d.Lbest, d.best_row, V, cap, d.surv_idx, d.surv_cnt);
        CHECK_LAUNCH();
        zl_rescore_argmax_kernel<<<pgrid, 256>>>(
            d.w, d.srow, d.xq, step_mg, V, K, cap, d.surv_idx, d.surv_cnt, d.logits, d.final_best);
        CHECK_LAUNCH();
        extract_winner_kernel<<<1, 32>>>(d.final_best, d.logits, d.best_row, V, d.out_tok, d.out_logit);
        CHECK_LAUNCH();
        CHECK_GPU(DeviceSynchronize());

        CHECK_GPU(Memcpy(&res.zl_tok, d.out_tok, sizeof(uint32_t), GPU(MemcpyDeviceToHost)));
        CHECK_GPU(Memcpy(&res.zl_logit, d.out_logit, sizeof(float), GPU(MemcpyDeviceToHost)));
        CHECK_GPU(Memcpy(&res.surv_cnt, d.surv_cnt, sizeof(uint32_t), GPU(MemcpyDeviceToHost)));
        if (check_ub_all) {
            std::vector<float> h_ub(V);
            CHECK_GPU(Memcpy(h_ub.data(), d.ub, size_t(V) * sizeof(float), GPU(MemcpyDeviceToHost)));
            for (int r = 0; r < V; ++r) {
                float pre_z = 0.0f;
                cpu_exact_plain8_row(w_h.data(), x_h.data(), s_h.data(), step_mg, K, r, &pre_z);
                if (!std::isfinite(h_ub[r]) || pre_z > h_ub[r]) ++res.ub_violations;
            }
        }
        return res;
    };

    int total_failures = 0;
    // Host monotonicity check on f2h_bits across [65504, 65536] carry boundary and +-Inf
    {
        const bool mono_ok = (f2h_bits(65504.0f) == 0x7BFFu) && (f2h_bits(65520.0f) == 0x7BFFu) &&
                             (f2h_bits(65535.0f) == 0x7BFFu) && (f2h_bits(65536.0f) == 0x7BFFu) &&
                             (f2h_bits(-65520.0f) == 0xFBFFu) && (f2h_bits(INFINITY) == 0x7C00u) &&
                             (f2h_bits(-INFINITY) == 0xFC00u);
        std::printf("ZL_F2H_MONOTONIC: %s\n", mono_ok ? "PASS" : "FAIL");
        if (!mono_ok) ++total_failures;
    }

    upload_and_build(h_w, h_srow, h_xq);
    std::vector<float> base_logits;
    ScenarioResult s1 = run_scenario(mg, true, h_w, h_srow, h_xq, &base_logits);

    int cpu_mismatches = 0;
    const int oracle_rows = std::min(1024, V), half_o = oracle_rows / 2;
    for (int i = 0; i < oracle_rows; ++i) {
        const int r = (i < half_o) ? i : (i == half_o ? peak_row : (V - (oracle_rows - i)));
        const float ref = cpu_exact_plain8_row(h_w.data(), h_xq.data(), h_srow.data(), mg, K, r);
        if (!std::isfinite(base_logits[r]) || f32_to_u32(base_logits[r]) != f32_to_u32(ref)) ++cpu_mismatches;
    }
    std::printf("ZL_CPU_ORACLE: %d/%d logit bit mismatches vs exact int32/BF16 CPU reference\n",
                cpu_mismatches, oracle_rows);
    std::printf("ZL_UB_SOUNDNESS: %d/%d Cauchy-Schwarz upper-bound violations\n", s1.ub_violations, V);
    if (cpu_mismatches != 0 || s1.ub_violations != 0) ++total_failures;

    auto verify = [&](const char* name, const ScenarioResult& r, bool expect_ovf = false,
                      uint32_t exp_tok = UINT32_MAX) {
        const bool ok = (r.base_tok == r.zl_tok) && (exp_tok == UINT32_MAX || r.zl_tok == exp_tok) &&
                        std::isfinite(r.base_logit) && std::isfinite(r.zl_logit) &&
                        (f32_to_u32(r.base_logit) == f32_to_u32(r.zl_logit)) &&
                        (!expect_ovf || r.surv_cnt > static_cast<uint32_t>(cap));
        std::printf("ZL_SCENARIO[%s]: base=(tok=%u, logit=%.6f [0x%08x]) zl=(tok=%u, logit=%.6f [0x%08x]) "
                    "surv=%u (%.3f%%) %s\n",
                    name, r.base_tok, r.base_logit, f32_to_u32(r.base_logit),
                    r.zl_tok, r.zl_logit, f32_to_u32(r.zl_logit),
                    r.surv_cnt, 100.0 * double(r.surv_cnt) / double(V), ok ? "PASS" : "FAIL");
        if (!ok) ++total_failures;
    };
    verify("peaked_decode", s1);

    // Scenario 2: Near-tie at non-power-of-two tail row V - 1
    {
        auto w2 = h_w;
        auto s2 = h_srow;
        std::memcpy(w2.data() + size_t(V - 1) * K, w2.data() + size_t(peak_row) * K, K);
        s2[V - 1] = f2h_bits(h2f_bits(s2[peak_row]) * 1.003f);
        upload_and_build(w2, s2, h_xq);
        verify("near_tie_tail", run_scenario(mg, false, w2, s2, h_xq), false, static_cast<uint32_t>(V - 1));
    }
    // Scenario 3: Exact bit-identical tie -> lowest token ID must win
    {
        auto w3 = h_w;
        auto s3 = h_srow;
        const int tie_lo = (77 < peak_row) ? 77 : 3;
        std::memcpy(w3.data() + size_t(tie_lo) * K, w3.data() + size_t(peak_row) * K, K);
        std::memcpy(w3.data() + size_t(V - 1) * K, w3.data() + size_t(peak_row) * K, K);
        s3[tie_lo] = s3[V - 1] = s3[peak_row];
        upload_and_build(w3, s3, h_xq);
        verify("exact_tie_lowest_id", run_scenario(mg, false, w3, s3, h_xq), false, static_cast<uint32_t>(tie_lo));
    }
    // Scenario 4: Signed-zero tie (-0.0f at row 5 vs +0.0f at row 10, all others negative)
    {
        std::vector<uint8_t> w4(size_t(V) * K, 128u);
        std::vector<uint16_t> s4(V, f2h_bits(0.015f));
        for (int r = 0; r < V; ++r) {
            if (r == 5 || r == 10) continue;
            uint8_t* dst = w4.data() + size_t(r) * K;
            for (int k = 0; k < 64; ++k) dst[k] = static_cast<uint8_t>(128 + (h_xq[k] >= 0 ? -8 : 8));
        }
        s4[5] = f2h_bits(-0.015f);
        s4[10] = f2h_bits(+0.015f);
        upload_and_build(w4, s4, h_xq);
        verify("signed_zero_tie", run_scenario(mg, false, w4, s4, h_xq), false, 5u);
    }
    // Scenario 5: All-negative vocabulary (L_best < 0)
    {
        auto w5 = h_w;
        auto s5 = h_srow;
        const int neg_win = (12345 < V) ? 12345 : (V / 2);
        for (int r = 0; r < V; ++r) {
            uint8_t* dst = w5.data() + size_t(r) * K;
            const int st = (r == neg_win) ? 4 : 40;
            for (int k = 0; k < K; ++k) dst[k] = static_cast<uint8_t>(128 + (h_xq[k] >= 0 ? -st : st));
            s5[r] = f2h_bits(0.020f);
        }
        upload_and_build(w5, s5, h_xq);
        verify("all_negative_logits", run_scenario(mg, false, w5, s5, h_xq), false, static_cast<uint32_t>(neg_win));
    }
    // Scenario 6: Survivor-cap overflow (> cap) exercises full-vocab exact fallback
    {
        std::vector<uint8_t> w6(size_t(V) * K, 128u);
        std::vector<uint16_t> s6(V, f2h_bits(0.001f));
        uint8_t* dst = w6.data() + size_t(V - 3) * K;
        for (int k = 0; k < 64; ++k) dst[k] = static_cast<uint8_t>(128 + (h_xq[k] >= 0 ? 1 : -1));
        upload_and_build(w6, s6, h_xq);
        verify("overflow_fallback", run_scenario(mg, false, w6, s6, h_xq), true, static_cast<uint32_t>(V - 3));
    }
    // Scenario 7: Zero-residual opposing-sign FP32 cancellation crossing 2^24 (err2 == 0)
    {
        std::vector<uint8_t> w7(size_t(V) * K, 128u);
        std::vector<uint16_t> s7(V, f2h_bits(0.5f));
        std::vector<int8_t> x7(K, 127);
        x7[0] = 1;
        x7[8] = 1;
        x7[16] = 0;
        const int r_win = 42, r_comp = 50;
        // Winning row: exact 4-bit (err2 == 0) with opposing-sign groups cancelling above 2^24.
        uint8_t* rw = w7.data() + size_t(r_win) * K;
        rw[0] = 128 + 5;
        rw[8] = 128 - 3;
        rw[16] = 128 + 7;
        for (int k = 64; k < K; ++k) {
            const int sub = (k & 63) >> 3;
            rw[k] = static_cast<uint8_t>(128 + ((sub & 1) ? -126 : 126));
        }
        // Competitor row: clean non-cancelling proxy winner with L_best = bf16(0.015f) < 0.020f.
        w7[size_t(r_comp) * K + 0] = 128 + 1;
        s7[r_comp] = f2h_bits(0.75f);
        upload_and_build(w7, s7, x7);
        ScenarioResult r7 = run_scenario(0.02f, true, w7, s7, x7);
        if (r7.ub_violations != 0) {
            std::printf("ZL_UB_SOUNDNESS[zero_err_fp32_cancel]: %d/%d violations FAIL\n", r7.ub_violations, V);
            ++total_failures;
        }
        verify("zero_err_fp32_cancel", r7, false, static_cast<uint32_t>(r_win));
    }

    if (total_failures != 0) {
        std::fprintf(stderr, "FAILED: %d correctness/soundness check(s) failed\n", total_failures);
        return 1;
    }

    // Warmed 5-round alternating A/B/A micro-benchmark on Scenario 1 (peaked decode)
    upload_and_build(h_w, h_srow, h_xq);
    auto run_base = [&]() {
        CHECK_GPU(MemsetAsync(d.base_best, 0, sizeof(unsigned long long), 0));
        baseline_plain8_gemv_argmax_kernel<<<vgrid, 256>>>(d.w, d.srow, d.xq, mg, V, K, d.logits, d.base_best);
        extract_winner_kernel<<<1, 32>>>(d.base_best, d.logits, nullptr, V, d.out_tok, d.out_logit);
    };
    auto run_zl = [&]() {
        zl_stage1_kernel<<<vgrid, 256>>>(d.q4, d.sg, d.err, d.srow, d.xq, mg, V, K, d.ub, d.best);
        zl_exact_best_kernel<<<1, 32>>>(
            d.w, d.srow, d.xq, mg, V, K, d.best, d.final_best, d.Lbest, d.best_row, d.surv_cnt, d.logits);
        zl_filter_kernel<<<fgrid, 256>>>(d.ub, d.Lbest, d.best_row, V, cap, d.surv_idx, d.surv_cnt);
        zl_rescore_argmax_kernel<<<pgrid, 256>>>(
            d.w, d.srow, d.xq, mg, V, K, cap, d.surv_idx, d.surv_cnt, d.logits, d.final_best);
        extract_winner_kernel<<<1, 32>>>(d.final_best, d.logits, d.best_row, V, d.out_tok, d.out_logit);
    };
    CHECK_GPU(Memset(d.best, 0, sizeof(unsigned long long)));
    for (int i = 0; i < 30; ++i) {
        run_base();
        run_zl();
    }
    CHECK_GPU(DeviceSynchronize());

    auto time_fn = [&](auto fn, int iters) {
        GPU(Event_t) ev0, ev1;
        CHECK_GPU(EventCreate(&ev0));
        CHECK_GPU(EventCreate(&ev1));
        CHECK_GPU(EventRecord(ev0, 0));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_GPU(EventRecord(ev1, 0));
        CHECK_GPU(EventSynchronize(ev1));
        float ms = 0.0f;
        CHECK_GPU(EventElapsedTime(&ms, ev0, ev1));
        CHECK_GPU(EventDestroy(ev0));
        CHECK_GPU(EventDestroy(ev1));
        return double(ms) / double(iters);
    };

    std::vector<double> t_c1, t_zl, t_c2;
    for (int r = 0; r < 5; ++r) {
        t_c1.push_back(time_fn(run_base, 150));
        t_zl.push_back(time_fn(run_zl, 150));
        t_c2.push_back(time_fn(run_base, 150));
    }
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double m1 = med(t_c1), mz = med(t_zl), m2 = med(t_c2), cm = 0.5 * (m1 + m2);
    uint32_t bench_surv = 0;
    CHECK_GPU(Memcpy(&bench_surv, d.surv_cnt, sizeof(uint32_t), GPU(MemcpyDeviceToHost)));
    const double base_mb = double(size_t(V) * K) / (1024.0 * 1024.0);
    const double zl_mb =
        (double(size_t(V) * (K / 2 + (K / 64) * 2 + 4)) + double(size_t(bench_surv + 1) * K)) /
        (1024.0 * 1024.0);
    std::printf("ZL_ABA_LM_HEAD: ctrl1=%.4f ms | zl=%.4f ms | ctrl2=%.4f ms | speedup=%.2fx | "
                "surv=%u/%d (%.3f%%) | traffic=%.1f -> %.1f MiB (%.2fx)\n",
                m1, mz, m2, cm / mz, bench_surv, V, 100.0 * double(bench_surv) / double(V),
                base_mb, zl_mb, base_mb / zl_mb);

    d.free_all();
    return 0;
}
