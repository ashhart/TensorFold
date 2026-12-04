// The two main loops of ink_prompt.hpp's InkPrompt, included inside the class.

// Private B tiles: 8 steps (k 128) an iteration, codes in 32-k chunks (buffers 0, 1, 0, 1), scales in 64-k (0, 1).
void mainPrivate(int nin, int nout, int mt, bool swiglu) {
    const int MB = mt / 8, AH = mt / 32, NB = nout / 16, STEPS = nin / 16;
    // Registers: scalars r8-r19, A r20, B 2 x 2 x 8 r52, codes 2 x 2 x 4 r84, scales r100, temps 2 x 11 r104, acc r128.
    const GRF s = r8, t = r9, fk = r10, hA0 = r11, hA1 = r12, aC0 = r13, aC1 = r14, aS0 = r15, aS1 = r16, hC = r17;
    const GRF k = r18, seg = r19;
    const int A0 = 20, BB = 52, CB = 84, SB = 100, TMP = 104, ACC = 128;
    auto acc = [=](int i, int j) { return GRF(ACC + 8 * (2 * i + j)); };
    auto bt = [=](int b, int j) { return GRF(BB + 16 * b + 8 * j); };
    auto cb = [=](int b, int j) { return GRF(CB + 8 * b + 4 * j); };
    auto sb = [=](int b, int j) { return GRF(SB + 2 * b + j); };
    const Subregister n0 = s.d(0), it = s.d(4), its = s.d(5), rl = s.d(6);
    const Subregister e = seg.ud(0), row0 = seg.ud(1), rows = seg.ud(2);

    // columns n0 = x * 256 + (local id / 16) * 32
    shr(1, t.ud(0), getLocalID(0).uw(0), 4);
    shl(1, t.ud(0), t.ud(0), 5);
    shl(1, n0, r0.ud(1), 8);
    add(1, n0, n0, t.ud(0));
    tileSetup(seg, t, fk, hC, k, TMP);
    add(1, rl, row0, rows);
    add(1, rl, rl, -1);

    // code and scale addresses of the two column tiles: tile (e * NB + n0 / 16 + j), 128 B a group, 64 B of scales
    mul(1, t.ud(3), e, NB);
    shr(1, t.ud(4), n0, 4);
    add(1, t.ud(3), t.ud(3), t.ud(4));
    mul(1, t.ud(4), t.ud(3), nin * 8);
    mov(1, aC0.uq(0), getArgument("W"));
    add(1, aC0.uq(0), aC0.uq(0), t.ud(4));
    add(1, aC1.uq(0), aC0.uq(0), nin * 8);
    mul(1, t.ud(5), t.ud(3), nin);
    mov(1, aS0.uq(0), getArgument("S"));
    add(1, aS0.uq(0), aS0.uq(0), t.ud(5));
    add(1, aS1.uq(0), aS0.uq(0), nin);
    aHeaders(hA0, hA1, AH, nin, row0, t);
    for (int i = 0; i < MB; i++)
        for (int j = 0; j < 2; j++)
            for (int r = 0; r < 8; r++) mov(16, GRF(acc(i, j).getBase() + r).f(), 0.0f);

    auto loadCodes = [&](int b) {
        load.ugm(1, cb(b, 0), block(DataSizeLSC::D64, 32), A64, aC0);
        load.ugm(1, cb(b, 1), block(DataSizeLSC::D64, 32), A64, aC1);
        add(1, aC0.uq(0), aC0.uq(0), 256);
        add(1, aC1.uq(0), aC1.uq(0), 256);
    };
    auto loadScales = [&](int b) {
        load.ugm(1, sb(b, 0), block(DataSizeLSC::D32, 16), A64, aS0);
        load.ugm(1, sb(b, 1), block(DataSizeLSC::D32, 16), A64, aS1);
        add(1, aS0.uq(0), aS0.uq(0), 64);
        add(1, aS1.uq(0), aS1.uq(0), 64);
    };
    auto loadA = [&](int h) {
        load(1, GRF(A0 + 16 * h), block_2d(DataSizeLSC::D16, 16, 32, 1), A64, h ? hA1 : hA0);
        add(1, (h ? hA1 : hA0).ud(5), (h ? hA1 : hA0).ud(5), 16);
    };
    // both tiles of step `st` (of 8) into B buffer b, their ops interleaved (one flag each)
    auto tileOps = [&](int st, int b) {
        const GRF cg = GRF(cb((st / 2) % 2, 0).getBase() + 2 * (st % 2));
        Ops o0 = decodeOps(bt(b, 0), cg, sb((st / 4) % 2, 0), st % 4, TMP, 2, f0, f2, fk.f(0), fk.f(1));
        Ops o1 = decodeOps(bt(b, 1), GRF(cg.getBase() + 4), sb((st / 4) % 2, 1), st % 4, TMP + 11, 2, f1, f3, fk.f(0),
                           fk.f(1));
        Ops mix;
        for (size_t q = 0; q < std::max(o0.size(), o1.size()); q++) {
            if (q < o0.size()) mix.push_back(o0[q]);
            if (q < o1.size()) mix.push_back(o1[q]);
        }
        return mix;
    };

    loadCodes(0);
    loadScales(0);
    for (int h = 0; h < AH; h++) loadA(h);
    for (auto &o : tileOps(0, 0)) o();
    // the last iteration, written apart, reads nothing past the tile row's end
    auto body = [&](bool last) {
        for (int st = 0; st < 8; st++) {
            if (st % 2 == 0 && (!last || st < 6)) loadCodes((st / 2 + 1) % 2);   // next 32 k
            if (st % 4 == 0 && (!last || st == 0)) loadScales((st / 4 + 1) % 2); // next 64 k
            Ops ops;
            if (!last || st < 7) ops = tileOps((st + 1) % 8, 1 - st % 2);
            std::function<void(int)> la;
            if (!last || st < 7) la = loadA;
            stepDpas(acc, MB, bt(st % 2, 0), bt(st % 2, 1), A0, ops, la);
        }
    };
    Label lLoop, lLast;
    mov(1, it, 1);
    mov(1, its, STEPS / 8);
    cmp(1 | ge | f1[0], it, its);
    jmpi(1 | f1[0], lLast);
    mark(lLoop);
    body(false);
    add(1, it, it, 1);
    cmp(1 | lt | f1[0], it, its);
    jmpi(1 | f1[0], lLoop);
    mark(lLast);
    body(true);
    epilogueOut(acc, MB, nout, swiglu, getArgument("epi"), getArgument("C"), n0, row0, rl, hC, t, GRF(A0), BB, k);
}

// Shared B tiles: 4 msg sub-groups (mi = q % msg rows of 64, ni = q / msg columns of 32); per 64-k chunk each builds
// TPS = 8 / msg of the 32 tiles (8 column tiles x 4 steps), tile q TPS + t, into local memory buffer (chunk + 1) % 2.
// MXFP8 (mx): 256-byte code tiles, one e8m0 scale dword a lane per 128 k (MS for the chunk being built, MSN next).
void mainShared(int nin, int nout, bool swiglu, int msg, bool mx) {
    const int MB = 8, NB = nout / 16, NC = nin / 64, TPS = 8 / msg, LM = msg == 8 ? 3 : 2, TB = mx ? 256 : 128;
    // Registers: scalars r8-r21, A r22, B 2 x 2 x 8 r54, codes 2 x 4 r86, scales r94, built tiles r96, temps r112.
    const GRF s = r8, t = r9, fk = r10, hA0 = r11, hA1 = r12, aC = r13, aS = r14, hC = r15, k = r16, seg = r17;
    const GRF aW0 = r18, aR0 = r19, aR1 = r20, aW1 = r21, ft = hC;           // hC serves the epilogue only
    const int A0 = 22, BR = 54, MC = 86, CW = mx ? 8 : 4, MS = MC + 2 * CW, STG = MS + 2, TMP = STG + 16, ACC = 128;
    auto acc = [=](int i, int j) { return GRF(ACC + 8 * (2 * i + j)); };
    auto br = [=](int b, int j) { return GRF(BR + 16 * b + 8 * j); };
    const Subregister n0 = s.d(0), row0 = s.d(1), rl = s.d(2), it = s.d(3), its = s.d(4), q = s.d(5), shp = s.d(6);
    const Subregister ni4 = s.d(7);
    const Subregister e = seg.ud(0);

    shr(1, q, getLocalID(0).uw(0), 4);
    tileSetup(seg, t, fk, hC, k, TMP);
    shr(1, t.ud(0), q, LM);                                  // ni
    shl(1, ni4, t.ud(0), 12);                                // 4096 ni: the column tiles 2 ni, 2 ni + 1 in a buffer
    shl(1, t.ud(0), t.ud(0), 5);
    shl(1, n0, r0.ud(1), 7);
    add(1, n0, n0, t.ud(0));                                 // x * 128 + 32 ni
    and_(1, t.ud(1), q, msg - 1);
    shl(1, t.ud(1), t.ud(1), 6);
    add(1, row0, seg.ud(1), t.ud(1));                        // first + 64 mi
    add(1, rl, seg.ud(1), seg.ud(2));
    add(1, rl, rl, -1);
    // the tiles this sub-group builds: column tile x * 8 + q TPS / 4, steps fs = (q TPS) % 4 .. + TPS - 1 of a chunk
    mul(1, t.ud(2), q, TPS);
    and_(1, t.ud(2), t.ud(2), 3);                            // fs
    if (mx) {
        shr(1, shp, t.ud(2), 1);
        shl(1, shp, shp, 3);                                 // its 32-k scales sit 8 (fs / 2) bits up
    } else
        shl(1, shp, t.ud(2), 3);                             // its scale bytes sit 8 fs bits up
    mul(1, t.ud(3), e, NB);
    shl(1, t.ud(4), r0.ud(1), 3);
    add(1, t.ud(3), t.ud(3), t.ud(4));
    shr(1, t.ud(4), q, LM - 1);
    add(1, t.ud(3), t.ud(3), t.ud(4));                       // its tile row
    mul(1, t.ud(5), t.ud(3), nin / 16);
    shl(1, t.ud(5), t.ud(5), mx ? 8 : 7);                   // its tile row's first group, TB bytes each
    shl(1, t.ud(6), t.ud(2), mx ? 8 : 7);
    add(1, t.ud(5), t.ud(5), t.ud(6));                       // + fs tiles
    mov(1, aC.uq(0), getArgument("W"));
    add(1, aC.uq(0), aC.uq(0), t.ud(5));
    mul(1, t.ud(5), t.ud(3), mx ? nin / 2 : nin);           // (nin / 64 or nin / 128) x 64 B
    mov(1, aS.uq(0), getArgument("S"));
    add(1, aS.uq(0), aS.uq(0), t.ud(5));
    mul(1, aW0.ud(0), q, 512 * TPS);                         // slot (q TPS / 4) 4 + fs = q TPS, 512 B each
    add(1, aW1.ud(0), aW0.ud(0), 512);
    aHeaders(hA0, hA1, 2, nin, row0, t);
    for (int i = 0; i < MB; i++)
        for (int j = 0; j < 2; j++)
            for (int r = 0; r < 8; r++) mov(16, GRF(acc(i, j).getBase() + r).f(), 0.0f);

    auto loadCodes = [&](int b) {
        load.ugm(1, GRF(MC + CW * b), block(DataSizeLSC::D64, TB / 8 * TPS), A64, aC);
        add(1, aC.uq(0), aC.uq(0), 4 * TB);
    };
    auto loadScales = [&](int b) {
        load.ugm(1, GRF(MS + b), block(DataSizeLSC::D32, 16), A64, aS);
        add(1, aS.uq(0), aS.uq(0), 64);
    };
    auto loadA = [&](int h) {
        load(1, GRF(A0 + 16 * h), block_2d(DataSizeLSC::D16, 16, 32, 1), A64, h ? hA1 : hA0);
        add(1, (h ? hA1 : hA0).ud(5), (h ? hA1 : hA0).ud(5), 16);
    };
    // tile tt (0, 1) of codes buffer b into the build area; the first also brings its scale bytes down
    auto buildOps = [&](int b, int tt) {
        Ops o;
        if (mx) {
            const GRF S = GRF(TMP);
            if (tt == 0) o.push_back([=] { scale8(S, GRF(MS), 2 * b); });
            Ops d = decodeOps8(GRF(STG + 8 * tt), GRF(MC + CW * b + 4 * tt), S, TMP + 1, 2);
            o.insert(o.end(), d.begin(), d.end());
            return o;
        }
        if (tt == 0) o.push_back([=] { shr(16, GRF(MS + b).ud(), GRF(MS + b).ud(), shp); });
        Ops d = decodeOps(GRF(STG + 8 * tt), GRF(MC + 4 * b + 2 * tt), GRF(MS + b), tt, TMP, 4, f0, f2, fk.f(0), fk.f(1));
        o.insert(o.end(), d.begin(), d.end());
        return o;
    };
    auto storeBuilt = [&](int buf) {
        if (buf) {
            add(1, aW0.ud(0), aW0.ud(0), 16384);
            add(1, aW1.ud(0), aW1.ud(0), 16384);
        }
        store.slm(1, block(DataSizeLSC::D64, 64), SLM, aW0, GRF(STG));
        if (TPS > 1) store.slm(1, block(DataSizeLSC::D64, 64), SLM, aW1, GRF(STG + 8));
        if (buf) {
            add(1, aW0.ud(0), aW0.ud(0), -16384);
            add(1, aW1.ud(0), aW1.ud(0), -16384);
        }
    };
    auto sync = [&]() {
        slmfence(ft, r0);
        fencewait();
        barrier(ft, r0);
    };
    // B of chunk buffer buf, step 0, into B buffer 0
    auto firstB = [&](int buf) {
        add(1, aR0.ud(0), ni4, buf * 16384);
        add(1, aR1.ud(0), aR0.ud(0), 2048);
        load.slm(1, br(0, 0), block(DataSizeLSC::D64, 64), SLM, aR0);
        load.slm(1, br(0, 1), block(DataSizeLSC::D64, 64), SLM, aR1);
    };
    // MXFP8 scales: at an odd chunk the block of the chunk it builds comes into MS, the one after is asked for
    auto nextBlock = [&](bool load) {
        mov(16, GRF(MS).ud(), GRF(MS + 1).ud());
        shr(16, GRF(MS).ud(), GRF(MS).ud(), shp);
        if (load) loadScales(1);
    };
    auto chunk = [&](int cur, bool buildNext, bool loadNext2, bool last, bool nextScales = true) {
        if (mx && cur == 1 && buildNext) nextBlock(loadNext2 && nextScales);
        Ops built;
        if (buildNext)
            for (int tt = 0; tt < TPS; tt++) {
                Ops o = buildOps(1 - cur, tt);
                built.insert(built.end(), o.begin(), o.end());
            }
        for (int st = 0; st < 4; st++) {
            if (st < 3) {
                add(1, aR0.ud(0), aR0.ud(0), 512);
                add(1, aR1.ud(0), aR1.ud(0), 512);
                load.slm(1, br((st + 1) % 2, 0), block(DataSizeLSC::D64, 64), SLM, aR0);
                load.slm(1, br((st + 1) % 2, 1), block(DataSizeLSC::D64, 64), SLM, aR1);
            }
            Ops ops;
            if (buildNext) ops.assign(built.begin() + built.size() * st / 4, built.begin() + built.size() * (st + 1) / 4);
            std::function<void(int)> la;
            if (!last || st < 3) la = loadA;
            stepDpas(acc, MB, br(st % 2, 0), br(st % 2, 1), A0, ops, la);
        }
        if (buildNext) storeBuilt(1 - cur);
        if (loadNext2) {
            loadCodes(cur);
            if (!mx) loadScales(cur);
        }
        if (!last) {
            sync();
            firstB(1 - cur);
        }
    };

    // prologue: chunk 0 built into buffer 0, chunk 1's codes on their way, A of step 0
    loadCodes(0);
    loadScales(0);
    if (mx) {
        shr(16, GRF(MS).ud(), GRF(MS).ud(), shp);
        loadScales(1);                                       // the next 128 k
    }
    for (int tt = 0; tt < TPS; tt++)
        for (auto &o : buildOps(0, tt)) o();
    storeBuilt(0);
    loadCodes(1);
    if (!mx) loadScales(1);
    for (int h = 0; h < 2; h++) loadA(h);
    sync();
    firstB(0);
    Label lLoop, lLast;
    // pairs of chunks; the one before last asks for no scale block past the end (MXFP8), the last builds nothing
    mov(1, it, 2);
    mov(1, its, NC / 2);
    cmp(1 | ge | f1[0], it, its);
    jmpi(1 | f1[0], lLast);
    mark(lLoop);
    chunk(0, true, true, false);
    chunk(1, true, true, false);
    add(1, it, it, 1);
    cmp(1 | lt | f1[0], it, its);
    jmpi(1 | f1[0], lLoop);
    mark(lLast);
    chunk(0, true, true, false);
    chunk(1, true, true, false, false);
    chunk(0, true, false, false);
    chunk(1, false, false, true);
    epilogueOut(acc, MB, nout, swiglu, getArgument("epi"), getArgument("C"), n0, row0, rl, hC, t, GRF(A0), BR, k);
}
