//! GB10 fidelity dump using the native loader, prompt arithmetic and the author's token-ID cases.
const std = @import("std");
const cuda = @import("cuda");
const dense = @import("cuda_dense");
const lanes = @import("lanes");
const family = @import("nanbeige43_cuda");
const check = @import("check.zig");
const writeNpy = @import("dots_tests.zig").writeNpy;

const Case = struct { ids: []const u32, tap_rows: []const usize, prompt_tokens: ?usize = null };

fn readCase(gpu: check.Gpu, path: []const u8) !std.json.Parsed(Case) {
    const json = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(1 << 20));
    defer gpu.gpa.free(json);
    return std.json.parseFromSlice(Case, gpu.gpa, json, .{ .ignore_unknown_fields = true, .allocate = .alloc_always });
}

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
    const parsed = try readCase(gpu, args[1]);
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

/// Generate from the fixture prefix through the serving backend and compare the emitted IDs.
pub fn greedy(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 2) {
        std.debug.print("usage: tf-cuda-test nanbeige43-greedy MODEL_DIR CASE.json\n", .{});
        return error.MissingArgument;
    }
    const parsed = try readCase(gpu, args[1]);
    defer parsed.deinit();
    const ids = parsed.value.ids;
    const prefix = parsed.value.prompt_tokens orelse return error.BadOracleInput;
    if (prefix == 0 or prefix >= ids.len or ids.len > 8192) return error.BadOracleInput;
    const expected = ids[prefix..];
    const opened = try family.native.open(gpu.gpa, gpu.io, gpu.ctx, args[0], null, .{
        .context = 8192,
        .drafts = false,
        .lanes = 1,
    });
    defer opened.deinit(opened.ctx);
    try family.native.attach(opened.ctx, 0, opened.target.m.perSlot());
    var s = try lanes.Stream.init(gpu.gpa, .{
        .id = "nanbeige43-greedy",
        .prompt = ids[0..prefix],
        .max_new = @intCast(expected.len),
        .eos = &.{166101},
        .drafts = false,
    });
    defer s.deinit(gpu.gpa);
    const b = opened.backend;
    defer b.release(&s);
    try b.prefill(&s);
    var handle = try b.first(&s, prefix);
    for (expected, 0..) |want, i| {
        const got = try b.read(handle);
        if (got != want) {
            std.log.err("Nanbeige greedy token {d}: GPU id {d}, CPU id {d}", .{ i, got, want });
            return error.GreedyTokenMismatch;
        }
        if (i + 1 == expected.len) break;
        if (got == 166101) return error.EarlyOracleEos;
        handle = try b.queue(&s, .{ .value = got }, prefix + i + 1);
    }
    std.log.info("Nanbeige served greedy matched all {d} CPU oracle tokens", .{expected.len});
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
    const parsed = try readCase(gpu, args[1]);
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

/// Compare native BF16 logit bytes across a real prompt batch and one-row decode.
pub fn parity(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len < 2 or args.len > 3) {
        std.debug.print("usage: tf-cuda-test nanbeige43-window-parity MODEL_DIR CASE.json [ROWS]\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const parsed = try readCase(gpu, args[1]);
    defer parsed.deinit();
    const case_ids = parsed.value.ids;
    const count = if (args.len == 3) try std.fmt.parseInt(usize, args[2], 10) else case_ids.len;
    if (count < 2 or count > 129 or case_ids.len == 0) return error.BadOracleInput;
    const ids = try a.alloc(u32, count);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = case_ids[i % case_ids.len];

    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, .{
        .context = 8192,
        .drafts = false,
        .lanes = 1,
    });
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 1, 2);
    try d.m.mapPages(d.e.s, 0, &.{0}, 0);
    try d.m.mapPages(d.e.s, 1, &.{1}, 0);
    const n = @min(ids.len, dense.model.round_rows);
    const first = ids.len - n;
    const row_bytes = d.m.g.vocab * 2;
    const batched = try a.alloc(u8, n * row_bytes);
    defer a.free(batched);
    const serial = try a.alloc(u8, row_bytes);
    defer a.free(serial);
    try dense.pass.forward(family, d.e, &.{.{ .slot = 0, .p0 = 0, .tokens = ids }}, true, first, n);
    try d.e.s.synchronize();
    try cuda.memory.download(gpu.d, d.m.s.logits, batched);

    var mismatch: ?usize = null;
    var different: usize = 0;
    for (ids, 0..) |_, p| {
        try dense.pass.forward(family, d.e, &.{.{ .slot = 1, .p0 = p, .tokens = ids[p..][0..1] }}, false, 0, @intFromBool(p >= first));
        if (p < first) continue;
        try d.e.s.synchronize();
        try cuda.memory.download(gpu.d, d.m.s.logits, serial);
        const row = batched[(p - first) * row_bytes ..][0..row_bytes];
        if (!std.mem.eql(u8, row, serial)) {
            if (mismatch == null) mismatch = p;
            different += 1;
        }
    }
    std.log.info("Nanbeige prompt rows {d}, compared {d}: {d} differ in BF16 logits, first {any}", .{ ids.len, n, different, mismatch });
    if (different != 0) return error.WindowLogitsDiffer;
}

const First = struct { ms: f64, id: u32 };

fn firstToken(gpu: check.Gpu, opened: family.native.Loaded, ids: []const u32) !First {
    var s = try lanes.Stream.init(gpu.gpa, .{
        .id = "nanbeige43-ttft",
        .prompt = ids,
        .max_new = 1,
        .eos = &.{166101},
        .drafts = false,
    });
    defer s.deinit(gpu.gpa);
    const b = opened.backend;
    defer b.release(&s);
    const start = std.Io.Clock.awake.now(gpu.io);
    try b.prefill(&s);
    const id = try b.read(try b.first(&s, ids.len));
    const elapsed = start.durationTo(std.Io.Clock.awake.now(gpu.io));
    return .{ .ms = @as(f64, @floatFromInt(elapsed.toNanoseconds())) / 1e6, .id = id };
}

/// Same loaded checkpoint, no prefix reuse, native prefill through first greedy token.
pub fn ttft(gpu: check.Gpu, args: []const [:0]const u8) !void {
    if (args.len != 3) {
        std.debug.print("usage: tf-cuda-test nanbeige43-ttft MODEL_DIR CASE.json 2048|8192\n", .{});
        return error.MissingArgument;
    }
    const a = gpu.gpa;
    const context = try std.fmt.parseInt(usize, args[2], 10);
    if (context != 2048 and context != 8192) return error.BadOracleInput;
    const parsed = try readCase(gpu, args[1]);
    defer parsed.deinit();
    if (parsed.value.ids.len == 0) return error.BadOracleInput;
    const ids = try a.alloc(u32, context - 1);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = parsed.value.ids[i % parsed.value.ids.len];
    const opened = try family.native.open(a, gpu.io, gpu.ctx, args[0], null, .{
        .context = context,
        .drafts = false,
        .lanes = 1,
    });
    defer opened.deinit(opened.ctx);
    const d = opened.target;
    try family.native.attach(opened.ctx, 0, d.m.perSlot());

    const Mode = @TypeOf(d.m.g.prompt_attention);
    for ([_]Mode{ .segmented_pair, .segmented_pair_reuse }) |mode| {
        d.m.g.prompt_attention = mode;
        _ = try firstToken(gpu, opened, ids);
    }
    var runs: [4]First = undefined;
    for ([_]Mode{ .segmented_pair, .segmented_pair_reuse, .segmented_pair_reuse, .segmented_pair }, &runs) |mode, *row| {
        d.m.g.prompt_attention = mode;
        row.* = try firstToken(gpu, opened, ids);
    }
    for (runs[1..]) |row| if (row.id != runs[0].id) return error.GreedyTokenMismatch;
    const pair_ms = (runs[0].ms + runs[3].ms) / 2;
    const reuse_ms = (runs[1].ms + runs[2].ms) / 2;
    std.log.info("TTFT context {d}, prompt {d}: paired {d:.3} ms, reuse {d:.3} ms, ratio {d:.3}; ABBA {any}", .{
        context, ids.len, pair_ms, reuse_ms, reuse_ms / pair_ms, runs,
    });
}
