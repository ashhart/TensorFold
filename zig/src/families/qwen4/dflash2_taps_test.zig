//! DFlash2 tap ids name layer outputs (`target_layer_ids`, as qwen27's post-block taps read them), on a real forward.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const lt = @import("dflash2_lanes_test.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const Kind = @import("node_trace.zig").Kind;

/// Every whole-pass hyper-connection mix by name, copied when it is made (the scratch is reused after each layer).
const Mixes = struct {
    rows: usize,
    got: std.StringHashMapUnmanaged([]u8) = .empty,
    fn emit(p: *anyopaque, name: []const u8, buffer: n.B.Buffer, offset: usize, rows: usize, width: usize, kind: Kind, first: usize) !void {
        const x: *Mixes = @ptrCast(@alignCast(p));
        if (rows != x.rows or first != 0 or kind != .bf16 or !(std.mem.endsWith(u8, name, ".mix") or std.mem.eql(u8, name, "model.hyper_connection_mixer.norm"))) return;
        const bytes = try a.dupe(u8, buffer[offset..][0 .. rows * width * 2]);
        errdefer a.free(bytes);
        const key = try a.dupe(u8, name);
        errdefer a.free(key);
        if (x.got.contains(key)) return error.TestUnexpectedResult;
        try x.got.put(a, key, bytes);
    }
    fn deinit(x: *Mixes) void {
        var it = x.got.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            a.free(e.value_ptr.*);
        }
        x.got.deinit(a);
    }
};

test "Qwen4 DFlash2 taps: id L keeps layer L's output, the mix entering layer L + 1 (past the last layer, the readout's)" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    try t.expect(f.e.c.layers == 2);
    try f.e.keepFeatures(&.{ 0, 1 });
    const tokens = [_]u32{ 5, 6, 7, 8, 9 };
    var mixes: Mixes = .{ .rows = tokens.len };
    defer mixes.deinit();
    const slot = try f.e.lease();
    var p: @import("config.zig").Problem = .{};
    f.e.trace = .{ .ctx = &mixes, .emit = Mixes.emit };
    try f.e.forward(&.{.{ .state = &slot.state, .tokens = &tokens }}, E.NoDraw{}, &p);
    f.e.trace = null;
    const row = f.e.c.hidden * 2;
    const kept = try f.b.allocate(tokens.len * f.e.featureRowBytes());
    defer f.b.release(kept);
    try f.e.copyTaps(slot, 0, tokens.len, kept, 0);
    const own = mixes.got.get("model.layers.0.attn_hyper_connection.mix") orelse return error.TestUnexpectedResult;
    const names = [_][]const u8{ "model.layers.1.attn_hyper_connection.mix", "model.hyper_connection_mixer.mix" };
    for (names, 0..) |name, k| {
        const want = mixes.got.get(name) orelse return error.TestUnexpectedResult;
        // the layers differ, so a tap one layer early (its own attention input) cannot pass
        try t.expect(!std.mem.eql(u8, own, want));
        for (0..tokens.len) |i| try t.expectEqualSlices(u8, want[i * row ..][0..row], kept[(i * 2 + k) * row ..][0..row]);
    }
    try f.e.release(slot);
}

test "Qwen4 DFlash2 taps: long stepped prefill skips out-of-window taps and absorbs with bit-exact lattices" {
    const L = @import("core").lanes;
    const D = @import("numeric_lanes_test.zig").D;
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    const Drafter = @import("dflash2_drafter.zig").Drafter(L);
    const fixtures = @import("qwen27_dflash").fixtures;
    const op = @import("qwen27_dflash").operators;
    const Reads = struct {
        fn taps(_: *anyopaque, _: *L.Stream, start: u64, count: u32) !op.View {
            const w = lt.draftConfig().tapWidth();
            return .{ .handle = 1 + start, .rows = count, .width = w, .stride = w, .dtype = .bf16 };
        }
        fn cache(_: *anyopaque, _: *L.Stream) !u64 {
            return 1;
        }
    };
    const Full = struct {
        inner: L.drafter.Drafter,
        fn self(p: *anyopaque) *@This() {
            return @ptrCast(@alignCast(p));
        }
        fn tapsFn(p: *anyopaque) []const u32 {
            return self(p).inner.taps();
        }
        fn factsFn(p: *anyopaque) L.drafter.Facts {
            var ft = self(p).inner.facts();
            ft.prompt_reach = 0;
            return ft;
        }
        fn openFn(p: *anyopaque, s: *L.Stream) !void {
            return self(p).inner.open(s);
        }
        fn absorbFn(p: *anyopaque, it: []const L.drafter.Absorb) !void {
            return self(p).inner.absorb(it);
        }
        fn holdFn(p: *anyopaque, it: []const L.drafter.Hold) !void {
            return self(p).inner.hold(it);
        }
        fn roundFn(p: *anyopaque, ab: []const L.drafter.Absorb, hd: []const L.drafter.Hold) !void {
            return self(p).inner.vtable.draft_round.?(self(p).inner.ptr, ab, hd);
        }
        fn heldFn(p: *anyopaque, ss: []const *L.Stream, o: []const []u32) !void {
            return self(p).inner.held(ss, o);
        }
        fn relFn(p: *anyopaque, s: *L.Stream) void {
            self(p).inner.release(s);
        }
        const vt: L.drafter.Drafter.VTable = .{ .taps = tapsFn, .facts = factsFn, .open = openFn, .absorb = absorbFn, .hold = holdFn, .draft_round = roundFn, .held = heldFn, .release = relFn };
    };
    var c = lt.draftConfig();
    c.window = 8; // span - 1 = 7; with prefill window 8, prompts of 24 and 20 test aligned and straddling cuts
    const long_prompt = [_]u32{ 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28 };
    for ([_]struct { len: usize, first: u64, skipped_chunks: usize }{
        .{ .len = 24, .first = 16, .skipped_chunks = 2 },
        .{ .len = 20, .first = 12, .skipped_chunks = 1 },
    }) |case| {
        var store = try fixtures.Store.initConfig(a, c);
        defer store.deinit();
        lt.seed(&store);
        var graph = try store.graph(a);
        defer graph.deinit();
        var f = try lt.Fx.openWindow(1, 8);
        defer f.deinit();
        var drawer: D = .{};
        var adapter = try A.init(a, f.e, &drawer);
        defer adapter.deinitDrained();
        var ops: lt.Ops = .{};
        var fake = try Drafter.init(a, ops.ops(), &graph, .{ .ptr = &ops, .taps = Reads.taps, .cache = Reads.cache }, 7, 0.01, 1);
        defer fake.deinit();
        try t.expectEqual(@as(u32, 7), fake.drafter().facts().prompt_reach);
        var wrap = try L.drafted.Drafted.init(a, adapter.backend(), fake.drafter());
        defer wrap.deinit();
        var st = try L.Stream.init(a, .{ .id = "p", .prompt = long_prompt[0..case.len], .max_new = 8, .drafts = true });
        defer st.deinit(a);
        const wb = wrap.backend();
        while (!try wb.vtable.prefill_step.?(wb.ptr, &st, 0)) {}
        try t.expectEqual(@as(?u64, case.first), ops.first);
        try t.expectEqual(@as(usize, 7), ops.rows);
        wb.release(&st);
        var f_real = try lt.Fx.openWindow(1, 8);
        defer f_real.deinit();
        var d_real: D = .{};
        var ad_real = try A.init(a, f_real.e, &d_real);
        defer ad_real.deinitDrained();
        var plat: lt.Platform = .{ .b = f_real.b };
        const served = try lt.Serve.open(a, &plat, f_real.e, &ad_real, &graph, 7, 0.01);
        defer served.deinit();
        var w_real = try L.drafted.Drafted.init(a, ad_real.backend(), served.drafter.drafter());
        defer w_real.deinit();
        var s_real = try L.Stream.init(a, .{ .id = "r", .prompt = long_prompt[0..case.len], .max_new = 8, .drafts = true });
        defer s_real.deinit(a);
        const rb = w_real.backend();
        var chunks: usize = 0;
        while (!try rb.vtable.prefill_step.?(rb.ptr, &s_real, 0)) {
            chunks += 1;
            const slot = (try ad_real.find(&s_real)).slot.?;
            if (chunks <= case.skipped_chunks) {
                try t.expectEqual(@as(usize, 0), slot.rows_end);
                try t.expectError(error.Qwen4FeatureRows, f_real.e.featureRow(slot, 0));
            } else try t.expect(slot.rows_end > 0);
        }
        rb.release(&s_real);
        var digests: [2]u64 = .{ 0, 0 };
        var outs: [2][]u32 = .{ &.{}, &.{} };
        defer for (outs) |o| a.free(o);
        for (0..2) |mode| {
            var fm = try lt.Fx.openWindow(1, 8);
            defer fm.deinit();
            var dm: D = .{};
            var adm = try A.init(a, fm.e, &dm);
            defer adm.deinitDrained();
            var pm: lt.Platform = .{ .b = fm.b };
            const sm = try lt.Serve.open(a, &pm, fm.e, &adm, &graph, 7, 0.01);
            defer sm.deinit();
            var full: Full = .{ .inner = sm.drafter.drafter() };
            if (mode == 1 and @hasField(A, "tap_reach")) adm.tap_reach = 0;
            const dr_use: L.drafter.Drafter = if (mode == 1) .{ .kind = "DFlash2", .ptr = &full, .vtable = &Full.vt } else sm.drafter.drafter();
            var wm = try L.drafted.Drafted.init(a, adm.backend(), dr_use);
            defer wm.deinit();
            const Stepped = struct {
                fn prefill(p: *anyopaque, s: *L.Stream) !void {
                    const b = @as(*L.drafted.Drafted, @ptrCast(@alignCast(p))).backend();
                    while (!try b.vtable.prefill_step.?(b.ptr, s, 0)) {}
                }
            };
            var wb_m = wm.backend();
            var vt_m = wb_m.vtable.*;
            vt_m.prefill = Stepped.prefill;
            wb_m.vtable = &vt_m;
            var cfg_m = try L.Config.init(a, wm.facts(adm.facts()), 8, 7);
            defer cfg_m.deinit(a);
            cfg_m.timed = false;
            var clk: L.backend.WallClock = .{ .io = t.io };
            var core = L.Engine.init(a, &cfg_m, wb_m, clk.clock());
            defer core.deinit();
            var sm_st = try L.Stream.init(a, .{ .id = "m", .prompt = long_prompt[0..case.len], .max_new = 8, .drafts = true });
            defer sm_st.deinit(a);
            try core.addStream(&sm_st);
            while (core.activeCount() > 0) try core.step();
            digests[mode] = sm.o.digest;
            outs[mode] = try a.dupe(u32, sm_st.emitted());
        }
        try t.expect(digests[0] != 0);
        try t.expectEqual(digests[0], digests[1]);
        try t.expectEqualSlices(u32, outs[0], outs[1]);
    }
}

test "Qwen4 DFlash2 taps: optional normalized readout follows the mix planes around the slot ring" {
    var f = try lt.Fx.openWindow(2, 4);
    defer f.deinit();
    var p: @import("config.zig").Problem = .{};
    try t.expectError(error.Qwen4FeatureTaps, f.e.keepFeatureSet(&.{}, true));
    try f.e.keepFeatureSet(&.{ 0, 1 }, true);
    try t.expectError(error.Qwen4FeatureTaps, f.e.keepFeatures(&.{ 0, 1 }));
    const row = 2 * f.e.c.wide();
    try t.expectEqual(row + 4 * f.e.c.hidden, f.e.featureRowBytes());
    const dst = try f.b.allocate(4 * row);
    defer f.b.release(dst);
    const slot = try f.e.lease();
    defer f.e.release(slot) catch unreachable;
    const ring = f.e.featureRows();
    var start: usize = 0;
    const tokens = [_]u32{ 7, 8, 9, 10 };
    while (start < ring + 2) {
        const count = @min(4, if (start < ring - 2) ring - 2 - start else 4);
        var mixes: Mixes = .{ .rows = count };
        defer mixes.deinit();
        f.e.trace = .{ .ctx = &mixes, .emit = Mixes.emit };
        try f.e.forward(&.{.{ .state = &slot.state, .tokens = tokens[0..count] }}, E.NoDraw{}, &p);
        f.e.trace = null;
        const want = mixes.got.get("model.hyper_connection_mixer.norm") orelse return error.TestUnexpectedResult;
        try f.e.copyReadout(slot, start, count, dst, 0);
        try t.expectEqualSlices(u8, want, dst[0 .. count * row]);
        try f.e.copyTaps(slot, start, count, dst, 0);
        const tap = mixes.got.get("model.hyper_connection_mixer.mix").?;
        const step = 2 * f.e.c.hidden;
        for (0..count) |i| try t.expectEqualSlices(u8, tap[i * step ..][0..step], dst[(i * 2 + 1) * step ..][0..step]);
        try f.e.keep(slot, count);
        start += count;
    }
    try t.expectError(error.Qwen4FeatureRows, f.e.copyReadout(slot, 0, 1, dst, 0));
    try t.expectError(error.Qwen4FeatureRows, f.e.copyReadout(slot, start, 1, dst, 0));
    try t.expectError(error.Qwen4FeatureRows, f.e.copyReadout(slot, start - 1, 2, dst, 0));
}

test "Qwen4 DFlash2 taps: a partial allocation cannot be reused for a larger readout layout" {
    var f = try lt.Fx.openWindow(2, 16);
    defer f.deinit();
    f.b.fail_alloc = f.b.allocs + 2;
    try t.expectError(error.PlantedAllocation, f.e.keepFeatures(&.{0}));
    f.b.fail_alloc = 0;
    try t.expectError(error.Qwen4FeatureTaps, f.e.keepFeatureSet(&.{0}, true));
    try f.e.keepFeatures(&.{0});
}
