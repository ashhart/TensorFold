const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const admission = @import("native_admission.zig");
const prompt = @import("prompt_rows.zig");

fn scratch(c: *const cfg.Config, o: admission.Options, logits: usize) !usize {
    var problem: cfg.Problem = .{};
    return admission.scratchBytes(c, try admission.check(c, .cuda, &problem), .cuda, .{
        .rows = try admission.maxBatchRows(o),
        .call_rows = @min(@max(o.window, admission.prefillWindow(o)), o.capacity),
        .logit_rows = logits,
        .streams = o.streams,
        .capacity = o.capacity,
    });
}

fn pick(c: *const cfg.Config, budget: u64, legacy: bool) !usize {
    var problem: cfg.Problem = .{};
    for (prompt.cuda_wide_windows) |window| {
        const o: admission.Options = .{ .capacity = 32768, .prefill_window = window, .budget = std.math.maxInt(u64) };
        const plan = try admission.Plan.make(c, .cuda, 0, o, &problem);
        const bytes = try scratch(c, o, if (legacy) plan.rows else try admission.verifyRows(o));
        if (plan.device - plan.scratch + bytes <= budget) return admission.prefillWindow(o);
    }
    return error.Qwen4PathDoesNotFit;
}

test "Qwen4 CUDA prefill plan: only verification rows need logits, including context-clipped prompts" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    for ([_]usize{ 1, 4, 8 }) |streams| for ([_]usize{ 1, 8, 16 }) |window| {
        for ([_]usize{ 0, 32, 128, 256, 2048 }) |prefill| for ([_]usize{ 100, 32768 }) |capacity| {
            const o: admission.Options = .{ .capacity = capacity, .window = window, .prefill_window = prefill, .streams = streams, .budget = std.math.maxInt(u64) };
            const plan = try admission.Plan.make(&c, .cuda, 0, o, &problem);
            try t.expectEqual(try admission.maxBatchRows(o), plan.rows);
            try t.expectEqual(try scratch(&c, o, try admission.verifyRows(o)), plan.scratch);
            const narrow = try admission.Plan.make(&c, .cuda, 0, .{ .capacity = capacity, .window = window, .streams = streams, .budget = o.budget }, &problem);
            try t.expectEqual(narrow.state, plan.state);
            try t.expectEqual(narrow.last_logits, plan.last_logits);
        };
    };
}

test "Qwen4 CUDA prefill plan: an exact budget lifts the legacy 16-row fallback and keeps one-byte refusal" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    c.mtp_layers = 0;
    for ([_]usize{ 32, 128, 256, 512, 1024, 2048 }) |window| {
        const o: admission.Options = .{ .capacity = 32768, .prefill_window = window, .budget = std.math.maxInt(u64) };
        const plan = try admission.Plan.make(&c, .cuda, 0, o, &problem);
        const wanted = try scratch(&c, o, 16);
        const budget = plan.device - plan.scratch + wanted;
        var limited = o;
        limited.budget = budget;
        const admitted = try admission.Plan.make(&c, .cuda, 0, limited, &problem);
        try t.expectEqual(wanted, admitted.scratch);
        try t.expectEqual(window, try pick(&c, budget, false));
        const before = try pick(&c, budget, true);
        try t.expect(before < window);
        if (window == 32) try t.expectEqual(@as(usize, 16), before);
        limited.budget -= 1;
        try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .cuda, 0, limited, &problem));
    }
}

test "Qwen4 CUDA prefill plan: real engine bounds all-row heads and admits wide selected heads" {
    const support = @import("engine_test.zig");
    const E = @import("engine.zig").Engine(support.G);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: cfg.Problem = .{};
    const text = @embedFile("fixtures/native-dense.json");
    var c = try cfg.parse(t.allocator, text, &problem);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    var b: support.B = .{};
    const e = try E.open(t.allocator, t.io, path, &b, .{ .capacity = 64, .prefill_window = 64, .streams = 8, .budget = std.math.maxInt(u64) }, &problem, support.Loader{});
    defer e.close() catch unreachable;
    b.last_only_supported = true;
    var slots: [8]*E.Slot = undefined;
    for (&slots) |*slot| slot.* = try e.lease();
    const tokens: [64]u32 = @splat(3);
    const one = [_]E.Segment{.{ .state = &slots[0].state, .tokens = &tokens }};
    for ([_]@import("arena.zig").HeadRows{ .all, .{ .window = .{ .start = 0, .count = 2 } } }) |selection| {
        try t.expectError(error.Qwen4BatchWindow, e.forwardRowsPrefill(&one, selection, true, false, E.NoDraw{}, &problem));
        try t.expectEqual(@as(usize, 0), e.gpu.begins);
        try t.expectEqual(@as(usize, 0), e.scratch.used);
    }
    b.last_only_supported = false;
    try t.expectError(error.Qwen4BatchWindow, e.forwardRowsPrefill(&one, .last, true, false, E.NoDraw{}, &problem));
    b.last_only_supported = true;
    const Trace = struct {
        fn emit(_: *anyopaque, _: []const u8, _: support.B.Buffer, _: usize, _: usize, _: usize, _: @import("node_trace.zig").Kind, _: usize) !void {
            return error.UnexpectedTrace;
        }
    };
    e.trace = .{ .ctx = &b, .emit = Trace.emit };
    try t.expectError(error.Qwen4BatchWindow, e.forwardRowsPrefill(&one, .last, true, false, E.NoDraw{}, &problem));
    e.trace = null;
    try t.expectEqual(@as(usize, 0), e.gpu.begins);
    for ([_]@import("arena.zig").HeadRows{ .last, .none }) |selection| {
        try slots[0].state.reset();
        try e.forwardRowsPrefill(&one, selection, true, false, E.NoDraw{}, &problem);
        try t.expect(slots[0].state.last_only_run);
        try t.expectEqual(selection == .last, slots[0].has_logits);
        try t.expect(e.scratch.peak <= e.plan.scratch);
        try e.keep(slots[0], tokens.len);
    }
    for (slots) |slot| try slot.state.reset();
    var items: [8]E.Segment = undefined;
    for (&items, slots) |*item, slot| item.* = .{ .state = &slot.state, .tokens = tokens[0..16] };
    try e.forward(&items, E.NoDraw{}, &problem);
    for (slots) |slot| {
        try t.expect(!slot.state.last_only_run);
        try t.expect(slot.has_logits);
    }
    try t.expect(e.scratch.peak <= e.plan.scratch);
}

test "Qwen4 CUDA prefill plan: decode reservations and borrowed MTP floor are unchanged" {
    var problem: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/ultra-pinned.json"), &problem);
    defer c.deinit();
    for ([_]usize{ 0, 1 }) |mtp| for ([_]usize{ 1, 4, 8 }) |streams| {
        c.mtp_layers = mtp;
        const o: admission.Options = .{ .capacity = 32768, .streams = streams, .budget = std.math.maxInt(u64) };
        const plan = try admission.Plan.make(&c, .cuda, 0, o, &problem);
        try t.expectEqual(try scratch(&c, o, plan.rows), plan.scratch);
        var wide = o;
        wide.prefill_window = 2048;
        const admitted = try admission.Plan.make(&c, .cuda, 0, wide, &problem);
        try t.expectEqual(try scratch(&c, wide, try admission.verifyRows(wide)), admitted.scratch);
    };
}

test "Qwen4 CUDA prefill plan: non-final prefill skips final-layer MLP while honoring taps, residual, and last-row logits" {
    const support = @import("engine_test.zig");
    const E = @import("engine.zig").Engine(support.G);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const mem = arena.allocator();
    var problem: cfg.Problem = .{};
    const text = @embedFile("fixtures/native-dense.json");
    var c = try cfg.parse(t.allocator, text, &problem);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").write(tmp, mem, &c, false);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", mem);
    const tokens: [16]u32 = @splat(3);
    const opts: @import("native_admission.zig").Options = .{
        .capacity = 64,
        .prefill_window = 64,
        .streams = 2,
        .budget = std.math.maxInt(u64),
    };

    const runCase = struct {
        fn run(dir: []const u8, o: @import("native_admission.zig").Options, toks: []const u32, selection: @import("arena.zig").HeadRows, taps: ?[]const u32, readout: bool, skip_taps: bool, capture_decision: bool) !struct { projects: usize, flushes: usize, rows: usize, decision_width: usize } {
            var prob: cfg.Problem = .{};
            var b: support.B = .{};
            const e = try E.open(t.allocator, t.io, dir, &b, o, &prob, support.Loader{});
            defer e.close() catch unreachable;
            b.last_only_supported = true;
            if (taps) |ts| try e.keepFeatureSet(ts, readout);
            const slot = try e.lease();
            const one = [_]E.Segment{.{ .state = &slot.state, .tokens = toks }};
            const p0 = e.gpu.projects;
            const f0 = e.gpu.flushes;
            var captured: ?E.Tensor = null;
            const after: E.NoDraw = .{ .decision_rows = if (capture_decision) &captured else null };
            try e.forwardRowsPrefill(&one, selection, true, skip_taps, after, &prob);
            return .{ .projects = e.gpu.projects - p0, .flushes = e.gpu.flushes - f0, .rows = slot.state.rows, .decision_width = if (captured) |r| r.width else 0 };
        }
    }.run;

    // Baseline final chunk (.last): full final-layer MLP + readout + head runs.
    const r_last = try runCase(path, opts, &tokens, .last, null, false, false, false);
    try t.expectEqual(c.layers, r_last.flushes);
    try t.expectEqual(tokens.len, r_last.rows);

    // Non-final chunk (.none) with no features: skips final-layer MLP + readout + head (9 projections).
    const r_none = try runCase(path, opts, &tokens, .none, null, false, false, false);
    try t.expectEqual(c.layers, r_none.flushes);
    try t.expectEqual(tokens.len, r_none.rows);
    try t.expectEqual(r_last.projects - 9, r_none.projects);

    // Non-final chunk with MTP residual retention keeps final-layer MLP so ops.hidden stays complete.
    const r_mtp = try runCase(path, opts, &tokens, .none, &.{}, false, false, false);
    try t.expectEqual(r_last.projects - 1, r_mtp.projects);

    // Non-final chunk with MTP enabled but skip_taps=true skips final-layer MLP.
    const r_mtp_skip = try runCase(path, opts, &tokens, .none, &.{}, false, true, false);
    try t.expectEqual(r_none.projects, r_mtp_skip.projects);

    // DFlash2 taps on an earlier layer only (no readout): skips final-layer MLP.
    const r_early_tap = try runCase(path, opts, &tokens, .none, &.{0}, false, false, false);
    try t.expectEqual(r_none.projects, r_early_tap.projects);

    // DFlash2 taps with readout enabled: must keep final-layer MLP and readout norm.
    const r_readout_tap = try runCase(path, opts, &tokens, .none, &.{0}, true, false, false);
    try t.expectEqual(r_last.projects - 1, r_readout_tap.projects);

    // DFlash2 taps including the final layer: must keep final-layer MLP and readout mix.
    const last_layer: u32 = @intCast(c.layers - 1);
    const r_last_tap = try runCase(path, opts, &tokens, .none, &.{last_layer}, false, false, false);
    try t.expectEqual(r_last.projects - 1, r_last_tap.projects);

    // Decision-readout consumer with head_rows=.none must keep final-layer MLP and hidden-width readout.
    const r_decision = try runCase(path, opts, &tokens, .none, null, false, false, true);
    try t.expectEqual(r_last.projects - 1, r_decision.projects);
    try t.expectEqual(c.hidden, r_decision.decision_width);
}
