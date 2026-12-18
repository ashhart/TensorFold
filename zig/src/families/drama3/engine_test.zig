//! engine.zig orchestration over recording CUDA and Metal bindings, pinned to call-list fixtures.
const std = @import("std");
const engine = @import("engine.zig");
const cfg = @import("config.zig");

const W = cfg.frame_width;
const cuda_calls = @embedFile("fixtures/engine_cuda_calls.txt");
const metal_calls = @embedFile("fixtures/engine_metal_calls.txt");

const test_ids: cfg.Ids = .{
    .eos = 1,
    .pad = 2,
    .sem_begin = 1000,
    .sem_end = 5095,
    .audio_pad = 3,
};

const Rec = struct {
    gpa: std.mem.Allocator,
    opts: engine.Options,
    ids_val: cfg.Ids = test_ids,
    out: std.ArrayList(u8) = .empty,
    reset_calls: usize = 0,
    prompt_rows: usize = 0,
    rows_done: usize = 0,
    next_frame: usize = 0,
    eos_at: ?usize = null,

    const x_addr: u64 = 0x1000;
    const hfin_addr: u64 = 0x2000;
    const th0_addr: u64 = 0x3000;
    const th1_addr: u64 = 0x3001;

    fn deinit(r: *Rec) void {
        r.out.deinit(r.gpa);
    }

    fn bufName(addr: u64) []const u8 {
        return switch (addr) {
            x_addr => "x",
            hfin_addr => "hfin",
            th0_addr => "th0",
            th1_addr => "th1",
            else => "unknown",
        };
    }

    fn log(r: *Rec, comptime fmt: []const u8, args: anytype) !void {
        try r.out.print(r.gpa, fmt ++ "\n", args);
    }

    fn probeCb(ctx: *anyopaque, name: []const u8, ptr: u64, rows: usize, width: usize, f32_: bool) !void {
        const r: *Rec = @ptrCast(@alignCast(ctx));
        try r.log("probe {s} ptr={s} rows={d} width={d} f32={}", .{ name, bufName(ptr), rows, width, f32_ });
    }

    fn probe(r: *Rec) engine.Probe {
        return .{ .ctx = r, .f = probeCb };
    }

    pub fn options(r: *const Rec) engine.Options {
        return r.opts;
    }

    pub fn ids(r: *const Rec) cfg.Ids {
        return r.ids_val;
    }

    pub fn allocator(r: *const Rec) std.mem.Allocator {
        return r.gpa;
    }

    pub fn bufX(_: *const Rec) u64 {
        return x_addr;
    }

    pub fn bufHfin(_: *const Rec) u64 {
        return hfin_addr;
    }

    pub fn bufTower(_: *const Rec, slot: usize) u64 {
        return if (slot == 0) th0_addr else th1_addr;
    }

    pub fn reset(r: *Rec) !void {
        r.reset_calls += 1;
        r.prompt_rows = 0;
        r.rows_done = 0;
        r.next_frame = 0;
        try r.log("reset", .{});
    }

    pub fn setPos(r: *Rec, p: usize) !void {
        try r.log("setPos {d}", .{p});
    }

    pub fn uploadPromptFrames(r: *Rec, rows: []const [W]i32) !void {
        try r.log("uploadPromptFrames n={d}", .{rows.len});
    }

    pub fn uploadHfin(r: *Rec, hfin: []const u8) !void {
        try r.log("uploadHfin bytes={d}", .{hfin.len});
    }

    pub fn uploadCurInput(r: *Rec, row: *const [W]i32) !void {
        try r.log("uploadCurInput main={d}", .{row[0]});
    }

    pub fn uploadWindow(r: *Rec, win: *const [16]i32) !void {
        try r.out.appendSlice(r.gpa, "uploadWindow");
        for (win) |tok| try r.out.print(r.gpa, " {d}", .{tok});
        try r.out.append(r.gpa, '\n');
    }

    pub fn uploadStep(r: *Rec, step_val: u64) !void {
        try r.log("uploadStep {d}", .{step_val});
    }

    pub fn setPromptCounts(r: *Rec, n: usize) void {
        r.prompt_rows = n;
        r.rows_done = n;
        r.log("setPromptCounts n={d}", .{n}) catch unreachable;
    }

    pub fn embedBackbone(r: *Rec, c0: usize, t: usize) !void {
        try r.log("embedBackbone c0={d} t={d}", .{ c0, t });
    }

    pub fn backboneLayer(r: *Rec, li: usize, t: usize, c0: usize) !void {
        try r.log("backboneLayer li={d} t={d} c0={d}", .{ li, t, c0 });
    }

    pub fn finalNorm(r: *Rec, t: usize) !void {
        try r.log("finalNorm t={d}", .{t});
    }

    pub fn copyLastHidden(r: *Rec, last_row: usize) !void {
        try r.log("copyLastHidden row={d}", .{last_row});
    }

    pub fn towerLayer(r: *Rec, ti: usize, tt: usize, c0: usize, hin: u64, hout: u64) !void {
        try r.log("towerLayer ti={d} tt={d} c0={d} hin={s} hout={s}", .{ ti, tt, c0, bufName(hin), bufName(hout) });
    }

    pub fn enqueueFrame(r: *Rec, smp: engine.Sampling, p: ?engine.Probe, force: ?engine.Force) !void {
        try r.log("enqueueFrame top_k={d} probe={} forced={}", .{ smp.top_k, p != null, force != null });
    }

    pub fn frameStep(r: *Rec, smp: engine.Sampling, graphs: bool, p: ?engine.Probe) !void {
        try r.log("frameStep top_k={d} graphs={} probe={}", .{ smp.top_k, graphs, p != null });
    }

    pub fn sync(r: *Rec) !void {
        try r.log("sync", .{});
    }

    pub fn downloadFrames(r: *Rec, start_frame: usize, out: [][W]i32) !void {
        for (out, start_frame..) |*dst, idx| {
            dst.* = @splat(0);
            dst[0] = if (r.eos_at != null and idx == r.eos_at.?) r.ids_val.eos else @intCast(200 + idx);
        }
        try r.log("downloadFrames start={d} count={d}", .{ start_frame, out.len });
    }
};

fn makeRows(comptime n: usize) [n][W]i32 {
    var rows: [n][W]i32 = @splat(@splat(0));
    for (&rows, 0..) |*row, i| row[0] = @intCast(10 + i);
    return rows;
}

fn runCudaTrace(gpa: std.mem.Allocator, io: std.Io) ![]u8 {
    var rec: Rec = .{
        .gpa = gpa,
        .opts = .{ .max_ctx = 16, .max_rows = 3, .attn_chunk = 2, .max_frames = 8 },
        .eos_at = 3,
    };
    errdefer rec.deinit();
    const rows5 = makeRows(5);
    try engine.prefill(&rec, engine.cuda_policy, &rows5, null);
    var hfin_bytes: [16]u8 = @splat(0);
    try engine.towerOnly(&rec, 3, &hfin_bytes, rec.probe());
    try engine.frameForced(&rec, .{ .frame = 0x5000, .picks = 0x5040 }, rec.probe());
    try engine.warmup(&rec, engine.cuda_policy);
    const rows4 = makeRows(4);
    const res = try engine.generate(&rec, engine.cuda_policy, io, &rows4, .{}, 6, true, 2);
    gpa.free(res.frames);
    try std.testing.expect(res.eos);
    try std.testing.expectEqual(@as(usize, 3), res.frames.len);
    const owned = try rec.out.toOwnedSlice(gpa);
    rec.deinit();
    return owned;
}

fn runMetalTrace(gpa: std.mem.Allocator, io: std.Io) ![]u8 {
    var rec: Rec = .{
        .gpa = gpa,
        .opts = .{ .max_ctx = 16, .max_rows = 3, .attn_chunk = 2, .max_frames = 8 },
    };
    errdefer rec.deinit();
    const rows5 = makeRows(5);
    try engine.prefill(&rec, engine.metal_policy, &rows5, null);
    const rows3 = makeRows(3);
    try engine.prefill(&rec, engine.metal_policy, &rows3, rec.probe());
    const rows4 = makeRows(4);
    const res = try engine.generate(&rec, engine.metal_policy, io, &rows4, .{}, 5, false, 2);
    gpa.free(res.frames);
    try std.testing.expect(!res.eos);
    try std.testing.expectEqual(@as(usize, 5), res.frames.len);
    const owned = try rec.out.toOwnedSlice(gpa);
    rec.deinit();
    return owned;
}

test "engine orchestration: CUDA call list matches pinned fixture" {
    const t = std.testing;
    const got = try runCudaTrace(t.allocator, std.testing.io);
    defer t.allocator.free(got);
    try t.expectEqualStrings(cuda_calls, got);
}

test "engine orchestration: Metal call list matches pinned fixture" {
    const t = std.testing;
    const got = try runMetalTrace(t.allocator, std.testing.io);
    defer t.allocator.free(got);
    try t.expectEqualStrings(metal_calls, got);
}

test "engine orchestration: prompt and chunk refusals fire before mutating state" {
    const t = std.testing;
    var rec: Rec = .{ .gpa = t.allocator, .opts = .{ .max_ctx = 8, .max_rows = 3, .attn_chunk = 2, .max_frames = 4 } };
    defer rec.deinit();

    const short = makeRows(1);
    try t.expectError(error.BadPromptSize, engine.startPrompt(&rec, &short));
    try t.expectError(error.BadPromptSize, engine.startPrompt(&rec, &makeRows(7)));

    var bad_tok = makeRows(2);
    bad_tok[0][0] = -1;
    try t.expectError(error.BadPromptToken, engine.startPrompt(&rec, &bad_tok));

    var bad_code = makeRows(2);
    bad_code[1][0] = test_ids.sem_begin + 5;
    bad_code[1][1] = 4;
    try t.expectError(error.BadCode, engine.startPrompt(&rec, &bad_code));
    try t.expectEqual(@as(usize, 0), rec.reset_calls);

    try t.expectError(error.ProbeNeedsOneChunk, engine.prefill(&rec, engine.cuda_policy, &makeRows(4), rec.probe()));
    try t.expectError(error.ProbeNeedsOneChunk, engine.prefill(&rec, engine.metal_policy, &makeRows(4), rec.probe()));
    var hfin_bytes: [8]u8 = @splat(0);
    try t.expectError(error.ProbeNeedsOneChunk, engine.towerOnly(&rec, 4, &hfin_bytes, null));
    try t.expectEqual(@as(usize, 2), rec.reset_calls);

    try t.expectError(error.BadPromptChunk, engine.backboneChunk(&rec, 4, 0, 0, null));
    try t.expectError(error.BadPromptChunk, engine.backboneChunk(&rec, 4, 0, 4, null));
    try t.expectError(error.BadPromptChunk, engine.backboneChunk(&rec, 4, 4, 1, null));
    try t.expectError(error.BadPromptChunk, engine.backboneChunk(&rec, 4, 3, 2, null));
}

test "engine orchestration: RAS window alignment, sync_every zero, and generate clamping" {
    const t = std.testing;
    var rec: Rec = .{
        .gpa = t.allocator,
        .opts = .{ .max_ctx = 32, .max_rows = 32, .attn_chunk = 8, .max_frames = 10 },
        .eos_at = 0,
    };
    defer rec.deinit();

    const rows20 = makeRows(20);
    const res0 = try engine.generate(&rec, engine.cuda_policy, std.testing.io, &rows20, .{}, 10, false, 0);
    defer t.allocator.free(res0.frames);
    try t.expect(res0.eos);
    try t.expectEqual(@as(usize, 0), res0.frames.len);
    try t.expect(std.mem.indexOf(u8, rec.out.items, "uploadWindow 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29\n") != null);

    rec.out.clearRetainingCapacity();
    rec.eos_at = null;
    rec.opts.max_ctx = 24;
    const res1 = try engine.generate(&rec, engine.cuda_policy, std.testing.io, &rows20, .{}, 10, false, 0);
    defer t.allocator.free(res1.frames);
    try t.expect(!res1.eos);
    try t.expectEqual(@as(usize, 3), res1.frames.len);
    try t.expectEqual(@as(usize, 20), rec.prompt_rows);
    try t.expectEqual(@as(usize, 20), rec.rows_done);
}
