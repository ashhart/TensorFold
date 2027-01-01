//! Recording-driver tests for NemoChonk DFlash2 CUDA graphs and 15-16 row LBF11 MMA dispatch (no GPU).
const std = @import("std");
const t = std.testing;
const kt = @import("kernel_types.zig");
const dk = @import("dflash2_kernels.zig");
const dg = @import("dflash2_graphs.zig");
const dfwd = @import("dflash2_forward.zig");
const st = @import("dflash2_state.zig");
const fx = @import("dflash2_graph_fake.zig");

const Fake = fx.Fake;
const Launch = fx.Launch;

const BlockPass = struct {
    f: *const dk.Funcs,
    step: *const dg.BlockStep,
    plant_pos: u32 = 0,

    pub fn run(p: BlockPass) !void {
        const s = fx.stream();
        try dk.embed(p.f, s, .{ .ptr = 0x1000 }, .{ .ptr = 0x1100 }, .{ .ptr = 0x1200 }, 131072, .{ .ptr = 0x1300 }, 16, 3072);
        for (0..p.step.layers) |i| {
            var ls = p.step.layer[i];
            if (i == 2) ls.prep.pos0 += p.plant_pos;
            try dk.prep(p.f, s, .{ .ptr = 0x2000 + i * 0x100 }, .{ .ptr = 0x2100 }, .{ .ptr = 0x2200 }, .{ .ptr = 0x2300 }, ls.k, ls.v, ls.prep);
            try dk.attend(p.f, s, .{ .ptr = 0x2300 }, ls.k, ls.v, .{ .ptr = 0x2400 }, .{ .ptr = 0x2500 }, .{ .ptr = 0x2600 }, ls.vec);
            try dk.attendMerge(p.f, s, .{ .ptr = 0x2400 }, .{ .ptr = 0x2500 }, .{ .ptr = 0x2600 }, .{ .ptr = 0x2700 }, ls.vec);
            try dk.silu(p.f, s, .{ .ptr = 0x2800 }, .{ .ptr = 0x2900 }, 16, 12288);
        }
        if (p.step.tree_mode) {
            try dk.treeWalk(p.f, s, .{ .ptr = 0x3000 }, .{ .ptr = 0x3100 }, .{ .ptr = 0x3200 }, .{ .ptr = 0x3300 }, .{ .ptr = 0x3400 }, .{ .ptr = 0x3500 }, .{ .ptr = 0x3600 }, .{ .ptr = 0x3700 }, p.step.tree_walk);
        } else {
            try dk.walk(p.f, s, .{ .ptr = 0x3000 }, .{ .ptr = 0x3100 }, .{ .ptr = 0x3200 }, .{ .ptr = 0x3300 }, .{ .ptr = 0x3400 }, .{ .ptr = 0x3500 }, .{ .ptr = 0x3600 }, p.step.walk);
        }
    }
};

const AbsorbPass = struct {
    f: *const dk.Funcs,
    k: *const fx.FakeDenseK,
    fc_w: kt.DenseWeight,
    kv_w: kt.DenseWeight,
    step: *const dg.AbsorbStep,

    pub fn run(p: AbsorbPass) !void {
        const s = fx.stream();
        const rows = p.step.fc_da.rows;
        try dfwd.draftDenseMat(p.k, s, p.step.taps, p.fc_w, p.step.fc_y, null, false, p.step.fc_da);
        try dk.norm16(p.f, s, p.step.fc_y, .{ .ptr = 0x4100 }, .{ .ptr = 0x4200 }, .{ .rows = rows, .width = 3072, .eps = 1e-6, .add = 0 });
        for (0..p.step.layers) |i| {
            const ls = p.step.layer[i];
            const kv_dst = kt.Ref{ .ptr = 0x4300 + i * 0x100 };
            try dfwd.draftDenseMat(p.k, s, .{ .ptr = 0x4200 }, p.kv_w, kv_dst, null, false, .{
                .K = 3072,
                .N = 2048,
                .rows = rows,
                .x_stride = 3072,
                .y_stride = 2048,
            });
            try dk.prep(p.f, s, kv_dst, .{ .ptr = 0x4400 }, .{ .ptr = 0x4500 }, .{ .ptr = 0x4600 }, ls.k, ls.v, ls.prep);
        }
    }
};

fn sameLaunches(a: []const Launch, b: []const Launch) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (!x.eql(y)) return false;
    return true;
}

fn expectNoLeaks(c: *dg.Cache) !void {
    c.deinit();
    try t.expectEqual(@as(usize, 0), c.block_len);
    try t.expectEqual(@as(usize, 0), c.absorb_len);
    try t.expectEqual(Fake.execs_made, Fake.execs_destroyed);
    try t.expectEqual(Fake.graphs_made, Fake.graphs_destroyed);
    try t.expectEqual(@as(usize, 0), Fake.stale_uses);
    try t.expectEqual(@as(usize, 0), Fake.double_destroys);
}

test "dflash2 graphs: block replay matches eager bit-for-bit across positions, lanes, tree/chain and foreign nodes" {
    const c = fx.testConfig();
    const l1 = fx.testLane(0x1000_0000, 0);
    const l2 = fx.testLane(0x2000_0000, 512);
    for ([_]bool{ false, true }) |foreign| {
        for ([_]bool{ true, false }) |tree_mode| {
            Fake.install();
            Fake.foreign = foreign;
            const f = fx.fakeFuncs();
            var cache = dg.Cache{ .gpa = t.allocator };
            const key = dg.BlockKey{ .tree_mode = tree_mode, .use_shortlist = true, .head_vocab = 65536 };
            const cases = [_]struct { lane: *const st.Lane, anchor: u64, inv_t: f32, rb: u32, db: u32 }{
                .{ .lane = &l1, .anchor = 0, .inv_t = 1.0, .rb = 8, .db = 4 },
                .{ .lane = &l1, .anchor = 15, .inv_t = 1.0, .rb = 8, .db = 4 },
                .{ .lane = &l1, .anchor = 127, .inv_t = 1.25, .rb = 8, .db = 4 },
                .{ .lane = &l1, .anchor = 128, .inv_t = 1.25, .rb = 1, .db = 1 },
                .{ .lane = &l2, .anchor = 4095, .inv_t = 0.8, .rb = 8, .db = 4 },
                .{ .lane = &l2, .anchor = 4096, .inv_t = 0.8, .rb = 8, .db = 4 },
                .{ .lane = &l1, .anchor = 16383, .inv_t = 1.0, .rb = 8, .db = 4 },
                .{ .lane = &l2, .anchor = 20000, .inv_t = 1.5, .rb = 1, .db = 1 },
            };
            var want_buf: [256]Launch = undefined;
            for (cases) |cs| {
                var step = fx.makeBlockStep(&c, cs.lane, cs.anchor, tree_mode, cs.inv_t, cs.rb, cs.db);
                const pass = BlockPass{ .f = &f, .step = &step };
                Fake.dev_len = 0;
                try pass.run();
                const want_len = Fake.dev_len;
                @memcpy(want_buf[0..want_len], Fake.dev[0..want_len]);

                const eager_before = Fake.eager_launches;
                const graph_before = Fake.graph_launches;
                Fake.dev_len = 0;
                try cache.runBlock(&f, fx.stream(), key, step, pass);
                try t.expect(sameLaunches(want_buf[0..want_len], Fake.dev[0..Fake.dev_len]));
                try t.expectEqual(graph_before + 1, Fake.graph_launches);
                try t.expectEqual(eager_before, Fake.eager_launches);
            }
            try t.expectEqual(@as(usize, 1), cache.block_len);
            try expectNoLeaks(&cache);
            try t.expectEqualStrings("eg", Fake.destroyed[0..Fake.destroyed_len]);
        }
    }
}

test "dflash2 graphs: absorb replay matches eager across taps ptr, start, lane, LBF11 MMA and BF16" {
    Fake.install();
    Fake.foreign = true;
    const c = fx.testConfig();
    const f = fx.fakeFuncs();
    var fb: usize = 0;
    const dk_fake = fx.FakeDenseK{
        .lbf11 = .{ .mma_bf16 = fx.fnAt(fx.h_lbf11_mma), .mma_f32 = fx.fnAt(fx.h_lbf11_mma) },
        .fallback_calls = &fb,
    };
    const w_lbf11 = kt.DenseWeight{
        .lbf11 = .{ .sm = .{ .ptr = 0x9000 }, .bp = .{ .ptr = 0x9100 }, .esc_off = .{ .ptr = 0x9200 }, .esc = .{ .ptr = 0x9300 }, .e_base = 112, .N = 3072, .K = 15360 },
    };
    const w_kv = kt.DenseWeight{
        .lbf11 = .{ .sm = .{ .ptr = 0x9500 }, .bp = .{ .ptr = 0x9600 }, .esc_off = .{ .ptr = 0x9700 }, .esc = .{ .ptr = 0x9800 }, .e_base = 112, .N = 2048, .K = 3072 },
    };
    const w_bf16 = kt.DenseWeight{ .bf16 = .{ .w = .{ .ptr = 0x9400 }, .N = 3072, .K = 15360 } };
    const l1 = fx.testLane(0x3000_0000, 0);
    const l2 = fx.testLane(0x4000_0000, 0);
    var cache = dg.Cache{ .gpa = t.allocator };
    var want_buf: [256]Launch = undefined;

    for ([_]struct { w: kt.DenseWeight, rows: u32, taps: u64, start: u64, lane: *const st.Lane, expect_mma: bool }{
        .{ .w = w_lbf11, .rows = 16, .taps = 0x5000_0000, .start = 0, .lane = &l1, .expect_mma = true },
        .{ .w = w_lbf11, .rows = 16, .taps = 0x5001_0000, .start = 16, .lane = &l2, .expect_mma = true },
        .{ .w = w_lbf11, .rows = 4, .taps = 0x5002_0000, .start = 32, .lane = &l1, .expect_mma = false },
        .{ .w = w_lbf11, .rows = 4, .taps = 0x5003_0000, .start = 36, .lane = &l2, .expect_mma = false },
        .{ .w = w_bf16, .rows = 15, .taps = 0x5004_0000, .start = 100, .lane = &l1, .expect_mma = false },
        .{ .w = w_bf16, .rows = 15, .taps = 0x5005_0000, .start = 115, .lane = &l2, .expect_mma = false },
    }) |cs| {
        const fc_da = kt.DenseArgs{ .K = 15360, .N = 3072, .rows = cs.rows, .x_stride = 15360, .y_stride = 3072 };
        const step = dfwd.buildAbsorbStep(&c, cs.lane, .{ .ptr = cs.taps }, .{ .ptr = 0x4000 }, fc_da, cs.w == .lbf11, cs.start, cs.rows);
        const pass = AbsorbPass{ .f = &f, .k = &dk_fake, .fc_w = cs.w, .kv_w = w_kv, .step = &step };
        Fake.dev_len = 0;
        try pass.run();
        const want_len = Fake.dev_len;
        @memcpy(want_buf[0..want_len], Fake.dev[0..want_len]);
        try t.expectEqual(cs.expect_mma, @intFromPtr(want_buf[0].func) == fx.h_lbf11_mma);

        const eager_before = Fake.eager_launches;
        Fake.dev_len = 0;
        try cache.runAbsorb(&f, fx.stream(), .{ .rows = cs.rows, .fc_mma = cs.expect_mma }, step, pass);
        try t.expect(sameLaunches(want_buf[0..want_len], Fake.dev[0..Fake.dev_len]));
        try t.expectEqual(eager_before, Fake.eager_launches);
    }
    try t.expectEqual(@as(usize, 3), cache.absorb_len);
    try expectNoLeaks(&cache);
}

test "dflash2: 9..16 row LBF11 MMA routing guards alignment, K multiple and weight kind" {
    Fake.install();
    const w_lbf11 = kt.DenseWeight{
        .lbf11 = .{ .sm = .{ .ptr = 1 }, .bp = .{ .ptr = 2 }, .esc_off = .{ .ptr = 3 }, .esc = .{ .ptr = 4 }, .e_base = 112, .N = 3072, .K = 3072 },
    };
    const w_bf16 = kt.DenseWeight{ .bf16 = .{ .w = .{ .ptr = 1 }, .N = 3072, .K = 3072 } };
    const good16 = kt.DenseArgs{ .K = 3072, .N = 3072, .rows = 16, .x_stride = 3072, .y_stride = 3072 };
    const good15 = kt.DenseArgs{ .K = 3072, .N = 65536, .rows = 15, .x_stride = 3072, .y_stride = 65536 };
    const small8 = kt.DenseArgs{ .K = 3072, .N = 3072, .rows = 8, .x_stride = 3072, .y_stride = 3072 };
    const bad_k = kt.DenseArgs{ .K = 192, .N = 3072, .rows = 16, .x_stride = 192, .y_stride = 3072 };
    try t.expect(dfwd.canUseDraftLbf11Mma(w_lbf11, 0x1000, good16));
    try t.expect(dfwd.canUseDraftLbf11Mma(w_lbf11, 0x1000, good15));
    try t.expect(!dfwd.canUseDraftLbf11Mma(w_lbf11, 0x1008, good16));
    try t.expect(!dfwd.canUseDraftLbf11Mma(w_lbf11, 0x1000, small8));
    try t.expect(!dfwd.canUseDraftLbf11Mma(w_lbf11, 0x1000, bad_k));
    try t.expect(!dfwd.canUseDraftLbf11Mma(w_bf16, 0x1000, good16));

    var fb: usize = 0;
    const dk_fake = fx.FakeDenseK{
        .lbf11 = .{ .mma_bf16 = fx.fnAt(fx.h_lbf11_mma), .mma_f32 = fx.fnAt(fx.h_lbf11_mma) },
        .fallback_calls = &fb,
    };
    Fake.dev_len = 0;
    try dfwd.draftDenseMat(&dk_fake, fx.stream(), .{ .ptr = 0x1000 }, w_lbf11, .{ .ptr = 0x2000 }, null, false, good15);
    try t.expectEqual(@as(usize, 0), fb);
    try t.expectEqual(fx.h_lbf11_mma, @intFromPtr(Fake.dev[0].func));
    try dfwd.draftDenseMat(&dk_fake, fx.stream(), .{ .ptr = 0x1000 }, w_lbf11, .{ .ptr = 0x2000 }, null, false, small8);
    try t.expectEqual(@as(usize, 1), fb);
    try t.expectEqual(fx.h_lbf11_gemv, @intFromPtr(Fake.dev[1].func));
}

test "dflash2 graphs: planted mismatch, GraphNotPermitted, retarget error and OOM unwind with zero leaks" {
    const c = fx.testConfig();
    const l1 = fx.testLane(0x1000_0000, 0);
    const key = dg.BlockKey{ .tree_mode = true, .use_shortlist = true, .head_vocab = 65536 };

    // 1. Planted arg mismatch latches off and falls back eagerly without leaking the capture.
    Fake.install();
    const f = fx.fakeFuncs();
    var step = fx.makeBlockStep(&c, &l1, 0, true, 1.0, 8, 4);
    var cache = dg.Cache{ .gpa = t.allocator };
    try cache.runBlock(&f, fx.stream(), key, step, BlockPass{ .f = &f, .step = &step, .plant_pos = 7 });
    try t.expect(cache.off);
    try t.expectEqual(@as(usize, 0), cache.block_len);
    try t.expect(Fake.eager_launches > 0);
    try expectNoLeaks(&cache);

    // 2. GraphNotPermitted (800) during instantiate latches off and runs eagerly.
    Fake.install();
    Fake.instantiate_result = 800;
    cache = .{ .gpa = t.allocator };
    try cache.runBlock(&f, fx.stream(), key, step, BlockPass{ .f = &f, .step = &step });
    try t.expect(cache.off);
    try t.expectEqual(@as(usize, 0), cache.block_len);
    try t.expect(Fake.eager_launches > 0);
    try expectNoLeaks(&cache);

    // 3. Retarget failure on step 2 latches off, falls back eagerly, and tears down exec-before-graph.
    Fake.install();
    cache = .{ .gpa = t.allocator };
    try cache.runBlock(&f, fx.stream(), key, step, BlockPass{ .f = &f, .step = &step });
    try t.expectEqual(@as(usize, 1), cache.block_len);
    Fake.set_result = 600;
    var step2 = fx.makeBlockStep(&c, &l1, 16, true, 1.0, 8, 4);
    const eager_before = Fake.eager_launches;
    try cache.runBlock(&f, fx.stream(), key, step2, BlockPass{ .f = &f, .step = &step2 });
    try t.expect(cache.off);
    try t.expect(Fake.eager_launches > eager_before);
    try expectNoLeaks(&cache);
    try t.expectEqualStrings("eg", Fake.destroyed[0..Fake.destroyed_len]);

    // 4. OOM at every allocation point during capture unwinds cleanly with zero leaks.
    for (0..3) |fail_idx| {
        Fake.install();
        var fa = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_idx });
        var oom_cache = dg.Cache{ .gpa = fa.allocator() };
        const res = oom_cache.runBlock(&f, fx.stream(), key, step, BlockPass{ .f = &f, .step = &step });
        if (fail_idx < 2) {
            try t.expectError(error.OutOfMemory, res);
        } else {
            try res;
        }
        try t.expect(!Fake.capturing);
        try expectNoLeaks(&oom_cache);
    }
}

test "dflash2 graphs: block replay retargets prep and attend K/V on lane switch at same anchor" {
    const c = fx.testConfig();
    const la = fx.testLane(0x1000_0000, 0);
    const lb = fx.testLane(0x3000_0000, 0);
    for ([_]bool{ true, false }) |tree_mode| {
        for ([_]u32{ 0, 4096 }) |anchor| {
            Fake.install();
            const f = fx.fakeFuncs();
            var cache = dg.Cache{ .gpa = t.allocator };
            const key = dg.BlockKey{ .tree_mode = tree_mode, .use_shortlist = true, .head_vocab = 65536 };
            var want_buf: [256]Launch = undefined;
            for ([_]*const st.Lane{ &la, &lb, &la }) |lane| {
                var step = fx.makeBlockStep(&c, lane, anchor, tree_mode, 1.0, 8, 4);
                const pass = BlockPass{ .f = &f, .step = &step };
                Fake.dev_len = 0;
                try pass.run();
                const want_len = Fake.dev_len;
                @memcpy(want_buf[0..want_len], Fake.dev[0..want_len]);

                const eager_before = Fake.eager_launches;
                Fake.dev_len = 0;
                try cache.runBlock(&f, fx.stream(), key, step, pass);
                try t.expect(sameLaunches(want_buf[0..want_len], Fake.dev[0..Fake.dev_len]));
                try t.expectEqual(eager_before, Fake.eager_launches);
            }
            try t.expectEqual(@as(usize, 1), cache.block_len);
            try expectNoLeaks(&cache);
        }
    }
}

test "dflash2 graphs: absorb replay retargets prep K/V on lane switch at same anchor and taps" {
    const c = fx.testConfig();
    const la = fx.testLane(0x1000_0000, 0);
    const lb = fx.testLane(0x3000_0000, 0);
    const w_lbf11 = kt.DenseWeight{
        .lbf11 = .{ .sm = .{ .ptr = 100 }, .bp = .{ .ptr = 200 }, .esc_off = .{ .ptr = 300 }, .esc = .{ .ptr = 400 }, .e_base = 112, .N = 3072, .K = 15360 },
    };
    const w_bf16 = kt.DenseWeight{ .bf16 = .{ .w = .{ .ptr = 500 }, .N = 3072, .K = 15360 } };
    const w_kv = kt.DenseWeight{ .bf16 = .{ .w = .{ .ptr = 600 }, .N = 1024, .K = 3072 } };
    for ([_]struct { w: kt.DenseWeight, rows: u32, start: u32, mma: bool }{
        .{ .w = w_lbf11, .rows = 16, .start = 0, .mma = true },
        .{ .w = w_bf16, .rows = 4, .start = 64, .mma = false },
    }) |cfg| {
        Fake.install();
        const f = fx.fakeFuncs();
        var fb: usize = 0;
        const dk_fake = fx.FakeDenseK{
            .lbf11 = .{ .mma_bf16 = fx.fnAt(fx.h_lbf11_mma), .mma_f32 = fx.fnAt(fx.h_lbf11_mma) },
            .fallback_calls = &fb,
        };
        var cache = dg.Cache{ .gpa = t.allocator };
        const fc_da = kt.DenseArgs{ .K = 15360, .N = 3072, .rows = cfg.rows, .x_stride = 15360, .y_stride = 3072 };
        var want_buf: [256]Launch = undefined;
        for ([_]*const st.Lane{ &la, &lb, &la }) |lane| {
            const step = dfwd.buildAbsorbStep(&c, lane, .{ .ptr = 0x5000_0000 }, .{ .ptr = 0x4000 }, fc_da, cfg.w == .lbf11, cfg.start, cfg.rows);
            const pass = AbsorbPass{ .f = &f, .k = &dk_fake, .fc_w = cfg.w, .kv_w = w_kv, .step = &step };
            Fake.dev_len = 0;
            try pass.run();
            const want_len = Fake.dev_len;
            @memcpy(want_buf[0..want_len], Fake.dev[0..want_len]);

            const eager_before = Fake.eager_launches;
            Fake.dev_len = 0;
            try cache.runAbsorb(&f, fx.stream(), .{ .rows = cfg.rows, .fc_mma = cfg.mma }, step, pass);
            try t.expect(sameLaunches(want_buf[0..want_len], Fake.dev[0..Fake.dev_len]));
            try t.expectEqual(eager_before, Fake.eager_launches);
        }
        try t.expectEqual(@as(usize, 1), cache.absorb_len);
        try expectNoLeaks(&cache);
    }
}
