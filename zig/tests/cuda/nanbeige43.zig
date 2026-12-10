//! GB10 fidelity dump using the native loader, prompt arithmetic and the author's token-ID cases.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const lanes = @import("lanes");
const family = @import("nanbeige43_cuda");
const check = @import("check.zig");
const writeNpy = @import("dots_tests.zig").writeNpy;

const Case = struct { ids: []const u32, tap_rows: []const usize };

const Taps = struct {
    gpu: check.Gpu,
    s: cuda.Stream,
    dir: []const u8,
    selected: []const usize,

    fn write(t: *const Taps, stage: []const u8, rows: u64, n: usize, width: usize) !void {
        const a = t.gpu.gpa;
        try t.s.synchronize();
        const host = try a.alloc(u8, t.selected.len * width * 2);
        defer a.free(host);
        for (t.selected, 0..) |r, i| {
            if (r >= n) return error.BadTapRow;
            const size = width * 2;
            try cuda.memory.download(t.gpu.d, rows + r * size, host[i * size ..][0..size]);
        }
        const path = try std.fmt.allocPrint(a, "{s}/{s}.npy", .{ t.dir, stage });
        defer a.free(path);
        try writeNpy(t.gpu.io, path, "<u2", host, t.selected.len, width);
    }

    fn at(ptr: *anyopaque, stage: []const u8, rows: u64, n: usize, width: usize) anyerror!void {
        const t: *Taps = @ptrCast(@alignCast(ptr));
        try t.write(stage, rows, n, width);
    }
};

pub fn run(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 3) {
        std.debug.print("usage: tf-cuda-test nanbeige43-oracle MODEL_DIR CASE.json OUT_DIR\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, args[1], a, .limited(1 << 20));
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(Case, a, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const ids = parsed.value.ids;
    if (ids.len == 0 or ids.len > dense.model.round_rows) return error.BadOracleInput;
    if (parsed.value.tap_rows.len == 0) return error.BadOracleInput;
    try std.Io.Dir.cwd().createDirPath(gpu.io, args[2]);
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, .{
        .context = 8192,
        .drafts = false,
    });
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 0, d.m.perSlot());
    try d.m.mapPages(d.e.s, 0, &.{0}, 0);
    var taps: Taps = .{ .gpu = gpu, .s = d.e.s, .dir = args[2], .selected = parsed.value.tap_rows };
    var engine = d.e;
    engine.taps = .{ .ctx = &taps, .at = Taps.at };
    try dense.pass.forward(family, engine, &.{.{ .slot = 0, .p0 = 0, .tokens = ids }}, true, 0, ids.len);
    try d.e.s.synchronize();
    const logits = try a.alloc(u8, ids.len * d.m.g.vocab * 2);
    defer a.free(logits);
    try cuda.memory.download(gpu.d, d.m.s.logits, logits);
    const path = try std.fmt.allocPrint(a, "{s}/logits.npy", .{args[2]});
    defer a.free(path);
    try writeNpy(gpu.io, path, "<u2", logits, ids.len, d.m.g.vocab);
}

const Saved = struct {
    opened: family.native.Loaded,
    at: u32,
    ptr: ?*anyopaque = null,
    err: ?anyerror = null,

    fn keep(p: *anyopaque, stream: *lanes.Stream, mark: u32) void {
        const k: *Saved = @ptrCast(@alignCast(p));
        if (mark != k.at or k.ptr != null or k.err != null) return;
        k.ptr = family.native.snap_save(k.opened.target, stream, mark) catch |err| {
            k.err = err;
            return;
        };
    }

    fn deinit(k: *Saved) void {
        if (k.ptr) |saved| family.native.snap_drop(k.opened.target, saved);
    }
};

fn last(gpu: check.Gpu, opened: family.native.Loaded, ids: []const u32, reuse: lanes.stream.Reuse) ![32]u8 {
    var s = try lanes.Stream.init(gpu.gpa, .{
        .id = "nanbeige43-cache",
        .prompt = ids,
        .max_new = 1,
        .eos = &.{166101},
        .drafts = false,
        .reuse = reuse,
    });
    defer s.deinit(gpu.gpa);
    const backend = opened.backend;
    defer backend.release(&s);
    try backend.prefill(&s);
    if (s.reuse_failed or s.cached != reuse.at) return error.CacheReuseFailed;
    const d = opened.target;
    try d.e.s.synchronize();
    const l = d.lanes.get(&s) orelse return error.UnknownStream;
    const bytes = try gpu.gpa.alloc(u8, d.m.g.vocab * 2);
    defer gpu.gpa.free(bytes);
    try cuda.memory.download(gpu.d, l.last, bytes);
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});
    return hash;
}

pub fn cache(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 3) {
        std.debug.print("usage: tf-cuda-test nanbeige43-cache MODEL_DIR CASE.json 2048|8192\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const context = try std.fmt.parseInt(usize, args[2], 10);
    if (context != 2048 and context != 8192) return error.BadOracleInput;
    const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, args[1], a, .limited(1 << 20));
    defer a.free(json);
    const parsed = try std.json.parseFromSlice(Case, a, json, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const case_ids = parsed.value.ids;
    if (case_ids.len < 2) return error.BadOracleInput;
    const ids = try a.alloc(u32, context - 1);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = case_ids[i % case_ids.len];
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, .{
        .context = context,
        .drafts = false,
        .lanes = 1,
    });
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 0, d.m.perSlot());
    d.shufflePages(0x4e423433);
    // Keep inside the last page, leave a suffix of more than one token and compare with the no-cut prompt.
    var saved: Saved = .{ .opened = opened, .at = @intCast(context - 67) };
    defer saved.deinit();
    const uncut = try last(gpu, opened, ids, .{});
    const cut = try last(gpu, opened, ids, .{
        .marks = &.{saved.at},
        .hook = .{ .ptr = &saved, .at = Saved.keep },
    });
    if (saved.err) |err| return err;
    const frozen = saved.ptr orelse return error.ExpectedSavedPrefix;
    const reuse: lanes.stream.Reuse = .{ .saved = frozen, .at = saved.at };
    const warm = try last(gpu, opened, ids, reuse);
    const different = for (case_ids) |id| {
        if (id != ids[ids.len - 1]) break id;
    } else return error.BadOracleInput;
    ids[ids.len - 1] = different;
    const cross_cold = try last(gpu, opened, ids, .{});
    const cross_warm = try last(gpu, opened, ids, reuse);
    const eq = std.mem.eql;
    std.log.info("Nanbeige context {d}, cached {d}: cut {any}, repeat {any}, cross-prompt {any}", .{
        context, saved.at, eq(u8, &uncut, &cut), eq(u8, &uncut, &warm), eq(u8, &cross_cold, &cross_warm),
    });
    if (!eq(u8, &uncut, &cut) or !eq(u8, &uncut, &warm) or !eq(u8, &cross_cold, &cross_warm))
        return error.LogitsDifferAfterReuse;
}
