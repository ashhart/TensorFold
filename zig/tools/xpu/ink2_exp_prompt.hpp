// Inkling 2's routed experts, prompt path: grouped GEMM with the stored NVFP4 weights decoded into DPAS B tiles.
#pragma once
#include <functional>
#include <vector>

#include "ngen_elf.hpp"

namespace ink {
using namespace ngen;

using Ops = std::vector<std::function<void()>>;

// Arithmetic: inkling_pack.zig's identity, W1 + m (W3 - W1) + 128 e as bf16 bits, the zero slot made +-0 as fp16.

// A sub-group is 64 (or 32) rows by 32 columns, two 16-column tiles, K in steps of 16 with the next step's B ready.

// Private: a work-group is 8 sub-groups side by side (rows x 256), each building its own B tiles in registers.

// Shared: 16 sub-groups, 4 in rows by 4 in columns (256 x 128); each builds 2 of a 64-k chunk's 32 B tiles into
// local memory, all read them back, one barrier a chunk.

// Grid (NOUT / columns, row tiles): row tile y is seg[3y .. 3y + 2] = {expert, first row, rows}, rows by expert.

// Epilogue: fp32 raw [row][NOUT] (epi 0), or bf16: SwiGLU [row][NOUT / 2] for gate_up, plain [row][NOUT] for down.
template <HW hw>
class InkPrompt : public ELFCodeGenerator<hw> {
    NGEN_FORWARD_ELF(hw)

    // 2D header: address, width - 1, height - 1, pitch - 1 (bytes), block shape.
    void header(const GRF &h, const Subregister &base, const Subregister &w_m1, const Subregister &h_m1, int bw, int bh,
                int count) {
        mov(1, h.uq(0), base);
        mov(1, h.ud(2), w_m1);
        mov(1, h.ud(3), h_m1);
        mov(1, h.ud(4), w_m1);
        mov(1, h.ud(7), (bw - 1) | ((bh - 1) << 8) | ((count - 1) << 16));
    }

    // tanh by series near zero and by exp elsewhere, saturated beyond 9, NaN kept: the OpenCL tanh_fast, lane for lane.
    void tanhFast(const GRF &r, const GRF &a, const GRF &t0, const GRF &t1, const GRF &t2, const GRF &k) {
        mul(16, t0.f(), a.f(), a.f());                           // a2
        mad(16, t1.f(), k.f(1), k.f(0), t0.f());                 // 2/15 + (-17/315) a2
        mad(16, t1.f(), k.f(2), t1.f(), t0.f());                 // -1/3 + . a2
        mad(16, t1.f(), k.f(3), t1.f(), t0.f());                 // 1 + . a2
        mul(16, t1.f(), a.f(), t1.f());                          // series
        mul(16, t0.f(), a.f(), 2.0f);
        mul(16, t0.f(), t0.f(), 1.44269502f);
        math(16, MathFunction::exp, t0.f(), t0.f());
        add(16, t2.f(), t0.f(), 1.0f);
        add(16, t0.f(), t0.f(), -1.0f);
        math(16, MathFunction::inv, t2.f(), t2.f());
        mul(16, t0.f(), t0.f(), t2.f());                         // (t - 1) / (t + 1)
        cmp(16 | lt | f2[0], null.f(), abs(a.f()), 0.25f);
        sel(16 | f2[0], r.f(), t1.f(), t0.f());
        and_(16, t2.ud(), a.ud(), 0x80000000u);
        or_(16, t2.ud(), t2.ud(), 0x3F800000u);                  // copysign(1, a)
        cmp(16 | ne | f2[0], null.f(), a.f(), a.f());
        sel(16 | f2[0], t2.f(), a.f(), t2.f());                  // NaN stays NaN
        cmp(16 | lt | f2[0], null.f(), abs(a.f()), 9.0f);
        sel(16 | f2[0], r.f(), r.f(), t2.f());
    }

    // The ops that build one B tile into dst from its codes (2 GRF at cg) and scale byte `byte` of sreg.
    // tmp: 7 + 2 nrot registers (the dwords rotate over nrot temporaries pairs, for independent chains);
    // fl: the SIMD32 flag of the zero slot, fz[0] that of a zero scale.
    Ops decodeOps(GRF dst, GRF cg, GRF sreg, int byte, int tmp, int nrot, FlagRegister fl, FlagRegister fz,
                  Subregister fa, Subregister fa128) {
        Ops ops;
        const GRF T0 = GRF(tmp), H = GRF(tmp + 1), V1 = GRF(tmp + 2), V3 = GRF(tmp + 3), WB = GRF(tmp + 4);
        const GRF Q = GRF(tmp + 5), TH = GRF(tmp + 6), B3 = T0;
        ops.push_back([=] { shl(16, T0.ud(), sreg.ub(byte)(4), 7); });
        ops.push_back([=] { and_(16, T0.ud(), T0.ud(), 0x3F80u); });
        ops.push_back([=] { mov(16, H.f(), T0.hf(0)(2)); });          // |s| / 256, exact
        ops.push_back([=] { mul(16, V1.f(), H.f(), fa128); });         // (0.5 |s|) |f|
        ops.push_back([=] { mul(16, V3.f(), H.f(), 384.0f); });        // 1.5 |s|, exact
        ops.push_back([=] { mul(16, V3.f(), V3.f(), fa); });           // (1.5 |s|) |f|
        ops.push_back([=] { mov(16, WB.bf(0)(2), V1.f()); });
        ops.push_back([=] { mov(16, WB.bf(1)(2), V1.f()); });
        ops.push_back([=] { mov(16, B3.bf(0)(2), V3.f()); });
        ops.push_back([=] { add3(16, Q.d(), B3.uw(0)(2), -WB.uw(0)(2), Immediate::w(-1)); });
        ops.push_back([=] { add(16, TH.uw(0)(2), B3.uw(0)(2), 384); });
        ops.push_back([=] { add(16, TH.uw(1)(2), B3.uw(0)(2), 384); });
        ops.push_back([=] { cmp(16 | eq | fz[0], null.f(), V1.f(), 0.0f); });
        ops.push_back([=] { mov(16 | fz[0], TH.ud(), 0); });
        for (int d = 0; d < 8; d++) {
            const GRF src = GRF(cg.getBase() + d / 4), out = GRF(dst.getBase() + d);
            const GRF Fd = GRF(tmp + 7 + d % nrot), Md = GRF(tmp + 7 + nrot + d % nrot);
            const int rot = 2 * (d % 4);
            if (rot) {
                ops.push_back([=] { ror(16, Fd.ud(), src.ud(), rot); });
                ops.push_back([=] { and_(16, Fd.ud(), Fd.ud(), 0x81818181u); });
            } else
                ops.push_back([=] { and_(16, Fd.ud(), src.ud(), 0x81818181u); });
            ops.push_back([=] { and_(16, Md.ud(), Fd.ud(), 0x10001u); });
            ops.push_back([=] { mul(16, Md.ud(), Md.ud(), Q.uw(0)(2)); });
            ops.push_back([=] { add3(16, out.ud(), WB.ud(), Md.ud(), Fd.ud()); });
            ops.push_back([=] { cmp(32 | ge | fl, null.hf(), abs(out.hf()), TH.hf()); });
            ops.push_back([=] { mul(32 | fl, out.hf(), out.hf(), Immediate::hf(0)); });
        }
        return ops;
    }

    // MXFP8: one B tile into dst from its codes (4 GRF at cg, pack8's byte order k0 k2 k1 k3 in each lane dword) times
    // the scale S (fp32 2^(e - 119), the fp16 halves carry 2^-8); tmp: 3 nrot registers. Exact: e4m3 x 2^k fits bf16.
    Ops decodeOps8(GRF dst, GRF cg, GRF S, int tmp, int nrot) {
        Ops ops;
        for (int d = 0; d < 8; d++) {
            const GRF src = GRF(cg.getBase() + d / 2), out = GRF(dst.getBase() + d);
            const GRF X = GRF(tmp + 3 * (d % nrot)), F0 = GRF(tmp + 3 * (d % nrot) + 1), F1 = GRF(tmp + 3 * (d % nrot) + 2);
            // bytes k, k + 1 into the halves; << 7: magnitude at 7-13, sign at 14, which the add moves to 15
            if (d % 2)
                ops.push_back([=] { shr(16, X.ud(), src.ud(), 8); });
            ops.push_back([=] { and_(16, X.ud(), (d % 2 ? X : src).ud(), 0x00FF00FFu); });
            ops.push_back([=] { shl(16, X.ud(), X.ud(), 7); });
            ops.push_back([=] { and_(16, F0.ud(), X.ud(), 0x40004000u); });
            ops.push_back([=] { add(16, X.ud(), X.ud(), F0.ud()); });
            // the fp16 halves (value * 2^-8); a mixed-precision mov reads hf at dword offsets only, hence the shift
            ops.push_back([=] { shr(16, F1.ud(), X.ud(), 16); });
            ops.push_back([=] { mov(16, F0.f(), X.hf(0)(2)); });
            ops.push_back([=] { mov(16, F1.f(), F1.hf(0)(2)); });
            ops.push_back([=] { mul(16, F0.f(), F0.f(), S.f()); });
            ops.push_back([=] { mul(16, F1.f(), F1.f(), S.f()); });
            ops.push_back([=] { mov(16, out.bf(0)(2), F0.f()); });
            ops.push_back([=] { mov(16, out.bf(1)(2), F1.f()); });
        }
        return ops;
    }

    // The scale of e8m0 byte `byte` of sreg as fp32 2^(e - 119) into S: e + 8 into the exponent, 255 NaN, 247-254 inf.
    void scale8(GRF S, GRF sreg, int byte) {
        mov(16, S.ud(), sreg.ub(byte)(4));
        cmp(16 | ge | f3[0], null.ud(), S.ud(), 247);
        add(16, S.ud(), S.ud(), 8);
        shl(16, S.ud(), S.ud(), 23);
        mov(16 | f3[0], S.ud(), 0x7F800000u);
        cmp(16 | eq | f3[0], null.ud(), sreg.ub(byte)(4), 255);
        mov(16 | f3[0], S.ud(), 0x7FC00000u);
    }

    // bf16 of src into the low halves of dst's dwords: to nearest even, or (planted 2) by dropping the low half.
    void toBf(const GRF &dst, const GRF &src) {
        if (ctl == 2)
            shr(16, dst.ud(), src.ud(), 16);
        else
            mov(16, dst.bf(0)(2), src.f());
    }

    // The epilogue of a sub-group's MB x 2 accumulator blocks at columns n0, rows row0 (clipped at row end - 1 = rl).
    void epilogueOut(std::function<GRF(int, int)> acc, int MB, int nout, bool swiglu, Subregister EPI, Subregister C,
                     Subregister n0, Subregister row0, Subregister rl0, GRF hC, GRF t, GRF OB, int X, GRF k) {
        Label lBf, lEnd;
        Subregister rl = rl0;
        if (ctl == 1) { // planted: the stores clip at the window's last row, not the segment's
            add(1, t.d(7), getArgument("R"), -1);
            rl = t.d(7);
        }
        cmp(1 | ne | f1[0], EPI, 0);
        jmpi(1 | f1[0], lBf);
        mov(1, t.d(1), 4 * nout - 1);
        header(hC, C, t.d(1), rl, 16, 8, 1);
        for (int i = 0; i < MB; i++)
            for (int j = 0; j < 2; j++) {
                add(1, hC.ud(5), n0, 16 * j);
                add(1, hC.ud(6), row0, 8 * i);
                store(1, block_2d(DataSizeLSC::D32, 16, 8), A64, hC, acc(i, j));
            }
        jmpi(1, lEnd);
        mark(lBf);
        const GRF G = GRF(X), U = GRF(X + 1), X0 = GRF(X + 2), X1 = GRF(X + 3), X2 = GRF(X + 4), X3 = GRF(X + 5);
        const GRF TG = GRF(X + 6), TU = GRF(X + 7), Q = GRF(X + 8);
        if (swiglu) {
            mov(1, t.d(1), nout - 1);                            // (nout / 2) x 2 B - 1
            header(hC, C, t.d(1), rl, 16, 8, 1);
            shr(1, hC.ud(5), n0, 1);
            for (int i = 0; i < MB; i++) {
                for (int r = 0; r < 8; r++) {
                    const GRF a0 = GRF(acc(i, 0).getBase() + r), a1 = GRF(acc(i, 1).getBase() + r);
                    mov(8, G.ud(0)(1), a0.ud(0)(2, 1, 0));       // gate: even columns of both tiles
                    mov(8, G.ud(8)(1), a1.ud(0)(2, 1, 0));
                    mov(8, U.ud(0)(1), a0.ud(1)(2, 1, 0));       // up: odd columns
                    mov(8, U.ud(8)(1), a1.ud(1)(2, 1, 0));
                    if (ctl != 3) {                              // planted (3): gate and up stay fp32
                        mov(16, Q.bf(0)(2), G.f());              // gate and up rounded to bf16
                        shl(16, G.ud(), Q.uw(0)(2, 1, 0), 16);   // bf16 back to fp32 by its bits
                        mov(16, Q.bf(0)(2), U.f());
                        shl(16, U.ud(), Q.uw(0)(2, 1, 0), 16);
                    }
                    mul(16, X0.f(), G.f(), 0.25f);
                    tanhFast(TG, X0, X1, X2, X3, k);
                    mul(16, X0.f(), U.f(), 0.04f);
                    tanhFast(TU, X0, X1, X2, X3, k);
                    mul(16, X0.f(), G.f(), -1.44269502f);        // sigmoid(g) = 1 / (1 + exp(-g))
                    math(16, MathFunction::exp, X0.f(), X0.f());
                    add(16, X0.f(), X0.f(), 1.0f);
                    math(16, MathFunction::inv, X0.f(), X0.f());
                    mul(16, TG.f(), TG.f(), 4.0f);
                    mul(16, TG.f(), TG.f(), X0.f());
                    mul(16, TU.f(), TU.f(), 25.0f);
                    mul(16, TG.f(), TG.f(), TU.f());
                    toBf(Q, TG);
                    mov(16, GRF(OB.getBase() + r / 2).uw((r % 2) * 16)(1), Q.uw(0)(2, 1, 0));
                }
                add(1, hC.ud(6), row0, 8 * i);
                store(1, block_2d(DataSizeLSC::D16, 16, 8), A64, hC, OB);
            }
        } else {
            mov(1, t.d(1), 2 * nout - 1);
            header(hC, C, t.d(1), rl, 16, 8, 1);
            for (int i = 0; i < MB; i++)
                for (int j = 0; j < 2; j++) {
                    for (int r = 0; r < 8; r++) {
                        toBf(Q, GRF(acc(i, j).getBase() + r));
                        mov(16, GRF(OB.getBase() + r / 2).uw((r % 2) * 16)(1), Q.uw(0)(2, 1, 0));
                    }
                    add(1, hC.ud(5), n0, 16 * j);
                    add(1, hC.ud(6), row0, 8 * i);
                    store(1, block_2d(DataSizeLSC::D16, 16, 8), A64, hC, OB);
                }
        }
        mark(lEnd);
    }

public:
    // Planted faults: 1 stores clipped at the window, 2 bf16 truncated, 3 gate and up unrounded; 0 is the baseline.
    int ctl;

    // nin, nout: K and the stored rows; mt: 64 or 32 rows a sub-group; swiglu: gate_up's epilogue; shared: 0 (private)
    // or the sub-groups that share each B tile (4 or 8, a work-group of 64 shared rows by 128 columns); mx: MXFP8
    // codes (inkling_pack.zig's pack8), shared only.
    InkPrompt(Product product, int nin, int nout, int mt, bool swiglu, int shared, const char *name, bool mx = false, int control = 0)
        : ELFCodeGenerator<hw>(product), ctl(control) {
        newArgument("A", ExternalArgumentType::GlobalPtr);
        newArgument("W", ExternalArgumentType::GlobalPtr);
        newArgument("S", ExternalArgumentType::GlobalPtr);
        newArgument("F", ExternalArgumentType::GlobalPtr);
        newArgument("SEG", ExternalArgumentType::GlobalPtr);
        newArgument("C", ExternalArgumentType::GlobalPtr);
        newArgument("R", DataType::d);
        newArgument("epi", DataType::d);
        externalName(name);
        requireSIMD(16);
        requireGRF(256);
        requireLocalID(1);
        requireDPAS();
        if (shared) {
            requireSLM(2 * 32 * 512);
            requireBarrier();
        }
        finalizeInterface();

        setDefaultNoMask();
        setDefaultAutoSWSB(true);
        prologue();
        or_(1, cr0, cr0, uint16_t(0x14C0));                     // IEEE rounding, f16/f32/f64 denormals kept
        if (shared)
            mainShared(nin, nout, swiglu, shared, mx);
        else
            mainPrivate(nin, nout, mt, swiglu);
        epilogue();
    }

private:
    // The row tile's {expert, first row, rows} and its expert's factor; the tanh constants.
    void tileSetup(GRF seg, GRF t, GRF fk, GRF hC, GRF k, int tmp) {
        mul(1, t.ud(1), r0.ud(6), 12);
        mov(1, seg.uq(0), getArgument("SEG"));
        add(1, seg.uq(0), seg.uq(0), t.ud(1));
        load.ugm(1, seg, block(DataSizeLSC::D32, 3), A64, seg);
        shl(1, t.ud(2), seg.ud(0), 2);
        mov(1, hC.uq(0), getArgument("F"));
        add(1, hC.uq(0), hC.uq(0), t.ud(2));
        load.ugm(1, GRF(tmp), block(DataSizeLSC::D32, 1), A64, hC);
        mov(1, fk.f(0), abs(GRF(tmp).f(0)));
        mul(1, fk.f(1), fk.f(0), 128.0f);
        mov(1, k.f(0), -17.0f / 315.0f);                         // tanh series constants
        mov(1, k.f(1), 2.0f / 15.0f);
        mov(1, k.f(2), -1.0f / 3.0f);
        mov(1, k.f(3), 1.0f);
    }

    // 16 x 32-row A headers at rows row0 and row0 + 32.
    void aHeaders(GRF hA0, GRF hA1, int AH, int nin, Subregister row0, GRF t) {
        mov(1, t.d(6), 2 * nin - 1);
        add(1, t.d(7), getArgument("R"), -1);
        header(hA0, getArgument("A"), t.d(6), t.d(7), 16, 32, 1);
        mov(1, hA0.ud(5), 0);
        mov(1, hA0.ud(6), row0);
        if (AH > 1) {
            header(hA1, getArgument("A"), t.d(6), t.d(7), 16, 32, 1);
            mov(1, hA1.ud(5), 0);
            add(1, hA1.ud(6), row0, 32);
        }
    }

    // Step DPAS on b0/b1 with ops spread between them and A of the next step read once each half's DPAS are out.
    void stepDpas(std::function<GRF(int, int)> acc, int MB, GRF b0, GRF b1, int A0, Ops &ops, std::function<void(int)> loadA) {
        const int nd = 2 * MB;
        size_t at = 0;
        for (int n = 0; n < nd; n++) {
            const int i = n / 2, j = n % 2;
            dpas(16, 8, 8, acc(i, j).f(), acc(i, j).f(), (j ? b1 : b0).bf(), GRF(A0 + 4 * i).bf());
            if (loadA && j == 1 && (i % 4) == 3) loadA(i / 4);
            const size_t upto = ops.size() * (n + 1) / nd;
            for (; at < upto; at++) ops[at]();
        }
        for (; at < ops.size(); at++) ops[at]();
    }

#include "ink2_exp_prompt_main.hpp"
};

}  // namespace ink
