// Inkling 2 Mini's fused projections, prompt path (ink2_proj_p): bf16 rows times the joined weights on DPAS.
#pragma once
#include "ngen_elf.hpp"

namespace ink {
using namespace ngen;

// ink2_proj's arguments and tiles (inkling_proj.zig): one launch for all tiles when each input's run is even.
// A sub-group: 64 rows x 2 tiles (32 columns); a work-group: 8 sub-groups side by side, 64 rows x 16 tiles.
// K in steps of 16: A (rows) by 2D block reads, B (weight rows) by transposed 32-bit 2D reads, the DPAS VNNI layout,
// each step's A and B read while the step before is multiplied. Grid (cdiv(rows, 64), cdiv(nt, 16)); K % 32 = 0.
template <HW hw>
class InkProjPrompt : public ELFCodeGenerator<hw> {
    NGEN_FORWARD_ELF(hw)

    // 2D header: address, width - 1, height - 1, pitch - 1 (bytes), block shape.
    void header(const GRF &h, const Subregister &base, const Subregister &w_m1, const Subregister &h_m1, int bw, int bh) {
        mov(1, h.uq(0), base);
        mov(1, h.ud(2), w_m1);
        mov(1, h.ud(3), h_m1);
        mov(1, h.ud(4), w_m1);
        mov(1, h.ud(7), (bw - 1) | ((bh - 1) << 8));
    }

public:
    // ctl 0 is the baseline; the contract plants 1 four K slices, 2 bf16 by truncation, 3 bf16 denormals flushed
    int ctl;

    InkProjPrompt(Product product, const char *name, int control = 0) : ELFCodeGenerator<hw>(product), ctl(control) {
        for (const char *p : {"W", "T", "X0", "X1", "X2", "O"}) newArgument(p, ExternalArgumentType::GlobalPtr);
        for (const char *p : {"t0", "nt", "K", "R"}) newArgument(p, DataType::d);
        externalName(name);
        requireSIMD(16);
        requireGRF(256);
        requireLocalID(1);
        requireDPAS();
        finalizeInterface();

        setDefaultNoMask();
        setDefaultAutoSWSB(true);
        prologue();
        // IEEE rounding, f16/f32/f64 and bf16 (bit 30) denormals kept
        or_(1, cr0, cr0, uint32_t(ctl == 3 ? 0x000014C0 : 0x400014C0));
        body();
        epilogue();
    }

private:
    void body() {
        // Registers: scalars r8-r14, lanes r15, addresses r16-r19, data r20, lane bytes r22, A 2 x 2 x 16 r24,
        // B 2 x 8 r88, slice sums r128, tile sums r192.
        const GRF s = r8, t = r9, hA0 = r10, hA1 = r11, hB0 = r12, tl = r14, L = r15, AV = r16, AW = r18;
        const GRF Q = r20, LB = r22;
        const int A0 = 24, BB = 88, WK = 128, ACC = 192;
        auto wk = [=](int i) { return GRF(WK + 8 * i); };
        auto acc = [=](int i) { return GRF(ACC + 8 * i); };
        auto bt = [=](int b) { return GRF(BB + 8 * b); };
        const Subregister tile = s.d(0), row0 = s.d(1), it = s.d(2), its = s.d(3), xs = s.uq(2);
        const Subregister sl = s.d(6), pass = s.d(7), kc = s.d(8), kst = s.d(9), tile16 = s.d(10);

        // first tile t0 + y * 16 + 2 (local id / 16), rows x * 64 (row blocks first: the groups in flight share B);
        // the input of that tile (its pair shares it)
        shr(1, t.ud(0), getLocalID(0).uw(0), 4);
        shl(1, t.ud(0), t.ud(0), 1);
        shl(1, tile, r0.ud(6), 4);
        add(1, tile, tile, t.ud(0));
        add(1, tile, tile, getArgument("t0"));
        shl(1, row0, r0.ud(1), 6);
        add(1, t.d(1), getArgument("t0"), getArgument("nt"));
        add(1, t.d(1), t.d(1), -1);
        min_(1, t.d(1), t.d(1), tile); // a sub-group past the last tile reads the last tile's entry
        shl(1, t.ud(1), t.ud(1), 4);
        mov(1, tl.uq(0), getArgument("T"));
        add(1, tl.uq(0), tl.uq(0), t.ud(1));
        load.ugm(1, tl, block(DataSizeLSC::D32, 1), A64, tl);
        mov(1, xs, getArgument("X0"));
        cmp(1 | eq | f0[0], null.ud(), tl.ud(0), 1);
        mov(1 | f0[0], xs, getArgument("X1"));
        cmp(1 | eq | f0[0], null.ud(), tl.ud(0), 2);
        mov(1 | f0[0], xs, getArgument("X2"));

        // A: rows row0 and row0 + 32 of [R][K]; B: weight rows 16 tile.. of [16 (t0 + nt)][K] as dwords, transposed
        shl(1, t.d(2), getArgument("K"), 1);
        add(1, t.d(2), t.d(2), -1);
        add(1, t.d(3), getArgument("R"), -1);
        header(hA0, xs, t.d(2), t.d(3), 16, 32);
        mov(1, hA0.ud(5), 0);
        mov(1, hA0.ud(6), row0);
        header(hA1, xs, t.d(2), t.d(3), 16, 32);
        mov(1, hA1.ud(5), 0);
        add(1, hA1.ud(6), row0, 32);
        add(1, t.d(4), getArgument("t0"), getArgument("nt"));
        shl(1, t.d(4), t.d(4), 4);
        add(1, t.d(4), t.d(4), -1);
        header(hB0, getArgument("W"), t.d(2), t.d(4), 8, 16);
        mov(1, hB0.ud(5), 0);
        shl(1, tile16, tile, 4);

        // a step's reads into buffer b; reads past K or the rows come back zero
        // buffer b's own headers (r16-r18 for buffer 1, the epilogue's later): a step later, so no send waits on one
        auto hd = [&](int b, int q) { return GRF((b ? 16 : 10) + q); };
        auto loads = [&](int b) {
            load(1, GRF(A0 + 32 * b), block_2d(DataSizeLSC::D16, 16, 32), A64, hd(b, 0));
            load(1, GRF(A0 + 32 * b + 16), block_2d(DataSizeLSC::D16, 16, 32), A64, hd(b, 1));
            load(1, bt(b), block_2d(D32T, 8, 16), A64, hd(b, 2));
            add(1, hd(b, 0).ud(5), hd(b, 0).ud(5), 32);
            add(1, hd(b, 1).ud(5), hd(b, 1).ud(5), 32);
            add(1, hd(b, 2).ud(5), hd(b, 2).ud(5), 16);
        };
        // K is cut in 8 slices (ink2_proj's PKS): a chain over a slice's K from zero, the slices added in order into
        // the sums; the two tiles of a sub-group run one after the other (64 rows of a tile and a slice's chain
        // fill the registers)
        auto step = [&](int b) {
            loads(1 - b);
            for (int i = 0; i < 8; i++) dpas(16, 8, 8, wk(i).f(), wk(i).f(), bt(b).bf(), GRF(A0 + 32 * b + 4 * i).bf());
        };

        shr(1, kc, getArgument("K"), ctl == 1 ? 2 : 3);
        shr(1, its, getArgument("K"), ctl == 1 ? 7 : 8);
        mov(1, pass, 0);
        Label lPass;
        mark(lPass);
        // this pass's tile; the sums start at -0 (-0 + x is x, whatever x is)
        shl(1, hB0.ud(6), pass, 4);
        add(1, hB0.ud(6), hB0.ud(6), tile16);
        for (int i = 0; i < 8; i++)
            for (int r = 0; r < 8; r++) mov(16, GRF(acc(i).getBase() + r).ud(), 0x80000000u);
        mov(1, sl, 0);
        mov(1, kst, 0);
        Label lSlice;
        mark(lSlice);
        mov(1, hd(0, 0).ud(5), kst);
        mov(1, hd(0, 1).ud(5), kst);
        shr(1, hd(0, 2).ud(5), kst, 1);
        for (int q = 0; q < 3; q++) mov(8, hd(1, q).ud(), hd(0, q).ud());
        add(1, hd(1, 0).ud(5), hd(1, 0).ud(5), 16);
        add(1, hd(1, 1).ud(5), hd(1, 1).ud(5), 16);
        add(1, hd(1, 2).ud(5), hd(1, 2).ud(5), 8);
        for (int i = 0; i < 8; i++)
            for (int r = 0; r < 8; r++) mov(16, GRF(wk(i).getBase() + r).f(), 0.0f);
        loads(0);
        Label lLoop;
        mov(1, it, 0);
        mark(lLoop);
        step(0);
        step(1);
        add(1, it, it, 1);
        cmp(1 | lt | f1[0], it, its);
        jmpi(1 | f1[0], lLoop);
        for (int i = 0; i < 8; i++)
            for (int r = 0; r < 8; r++) add(16, GRF(acc(i).getBase() + r).f(), GRF(acc(i).getBase() + r).f(), GRF(wk(i).getBase() + r).f());
        add(1, kst, kst, kc);
        add(1, sl, sl, 1);
        cmp(1 | lt | f1[0], sl, ctl == 1 ? 4 : 8);
        jmpi(1 | f1[0], lSlice);

        // epilogue, a tile at a time: out[R oc + row ld + jl + lane] = bf16(sum) for lane < ld - jl and row < R
        mov(8, L.uw(0)(1), Immediate::uv(0, 1, 2, 3, 4, 5, 6, 7));
        mov(8, L.uw(8)(1), Immediate::uv(8, 9, 10, 11, 12, 13, 14, 15));
        mov(16, LB.ud(0)(2), L.uw()); // a dword a qword apart: a 64-bit operation reads its 32-bit source at stride 2
        shl(16, LB.ud(0)(2), LB.ud(0)(2), 1);
        const Subregister ld = tl.ud(2), jl = tl.ud(3), nv = t.d(5), nvr = t.d(6), rw = t.d(7); // oc at tl.uw(2)
        {
            Label lSkip;
            add(1, t.d(0), tile, pass);
            add(1, t.d(1), getArgument("t0"), getArgument("nt"));
            cmp(1 | ge | f1[0], t.d(0), t.d(1));
            jmpi(1 | f1[0], lSkip);
            shl(1, t.ud(0), t.ud(0), 4);
            mov(1, tl.uq(0), getArgument("T"));
            add(1, tl.uq(0), tl.uq(0), t.ud(0));
            load.ugm(1, tl, block(DataSizeLSC::D32, 4), A64, tl);
            mul(1, t.ud(0), getArgument("R"), tl.uw(2)); // dword x word: a 32 x 32 mul is not one instruction
            add(1, t.ud(0), t.ud(0), jl);
            shl(1, t.uq(1), t.ud(0), 1);
            add(1, t.uq(1), t.uq(1), getArgument("O"));
            add(1, nv, ld, -jl);
            add(16, AV.uq(), LB.ud(0)(2), t.uq(1));
            for (int i = 0; i < 8; i++)
                for (int r = 0; r < 8; r++) {
                    add(1, rw, row0, 8 * i + r);
                    cmp(1 | lt | f0[0], null.d(), rw, getArgument("R"));
                    mov(1, nvr, 0);
                    mov(1 | f0[0], nvr, nv);
                    cmp(16 | lt | f1[0], null.d(), L.uw(), nvr);
                    if (ctl == 2) shr(16, Q.ud(), GRF(acc(i).getBase() + r).ud(), 16);
                    else mov(16, Q.bf(0)(2), GRF(acc(i).getBase() + r).f());
                    mul(1, t.ud(0), ld, t.uw(14)); // row (a word: rows < 2^16) x ld, whole in 32 bits
                    shl(1, t.uq(1), t.ud(0), 1);   // the row's byte offset in 64 bits: 2 ld bytes a row
                    add(16, AW.uq(), AV.uq(), t.uq(1));
                    store.ugm(16 | f1[0], D16U32, A64, AW, Q);
                }
            mark(lSkip);
        }
        add(1, pass, pass, 1);
        cmp(1 | lt | f1[0], pass, 2);
        jmpi(1 | f1[0], lPass);
    }
};

} // namespace ink
