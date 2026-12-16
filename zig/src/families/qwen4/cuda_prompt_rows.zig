//! One CUDA prompt, one PLE table. Only the submitting thread touches device state,
//! reader caches and allocators. The worker borrows immutable views until join.
const std = @import("std");
const cfg = @import("config.zig");
const lookup = @import("batch_lookup.zig");
const rows = @import("ple_rows.zig");
const mapped = @import("core").safetensors.mapped_rows;
const Allocator = std.mem.Allocator;
const max_rows = @import("cuda_prefill.zig").window;
const heads = 16;
pub const width = 128;
const dim = heads * width;

pub fn eligible(prompt: bool, ahead: bool, vision: bool, count: usize) bool {
    return prompt and ahead and !vision and count >= 256 and count <= max_rows;
}

pub fn tableIndex(model: anytype) ?usize {
    const c = model.c;
    if (c.ngram < 2 or c.hidden != 2048 or c.streams != 4 or
        c.ple_dim != dim or (c.ngram - 1) * c.ngram_heads != heads) return null;
    var index: ?usize = null;
    for (model.layers, 0..) |*layer, i| {
        if (layer.ple == null) continue;
        if (index != null) return null;
        index = i;
    }
    return index;
}

pub fn start(a: Allocator, slot: *?*Work, model: anytype, history: []const u32, tokens: []const u32, problem: *cfg.Problem) !?*Work {
    if (slot.*) |w| if (w.active) return null;
    const c = model.c;
    const ple = model.layers[tableIndex(model) orelse return null].ple.?;
    const input = (try model.weights.promptEmbedding(model.embedding, c.hidden, problem)) orelse return null;
    const table = (try model.weights.promptPle(ple.table, width)) orelse return null;
    if (slot.* == null) slot.* = Work.create(a) catch return null;
    const work = slot.*.?;
    return work.prepare(ple, table, input, @intCast(c.ple_eos), history, tokens, .{}, true) catch |err| switch (err) {
        error.OutOfMemory => null,
        else => return err,
    };
}

pub const Work = struct {
    a: Allocator,
    window: rows.Window = .{},
    output: []u16,
    ranges: []mapped.Range,
    thread: ?std.Thread = null,
    cancel: std.atomic.Value(bool) = .init(false),
    active: bool = false,
    consumed: bool = false,
    table: lookup.CachedPle = undefined,
    name: []const u8 = undefined,
    tokens: []const u32 = undefined,
    ids: []const usize = undefined,
    advise: mapped.Advise = .{},

    fn create(a: Allocator) !*Work {
        const w = try a.create(Work);
        errdefer a.destroy(w);
        const output = try a.alloc(u16, max_rows * dim);
        errdefer a.free(output);
        const ranges = try a.alloc(mapped.Range, max_rows * (heads + 1));
        w.* = .{ .a = a, .output = output, .ranges = ranges };
        return w;
    }

    pub fn destroy(w: *Work) void {
        w.release();
        const a = w.a;
        w.window.deinit(a);
        a.free(w.ranges);
        a.free(w.output);
        a.destroy(w);
    }

    fn prepare(w: *Work, ple: anytype, table: lookup.CachedPle, input: lookup.CachedEmbed, eos: u32, history: []const u32, tokens: []const u32, advise: mapped.Advise, threaded: bool) !*Work {
        if (w.active or tokens.len > max_rows or table.cols != width or table.is_bf16 or table.rows_per_shard == 0)
            return error.Qwen4MoeTableShardShape;
        const bytes = try std.math.mul(usize, table.rows_per_shard, width);
        for (table.shards) |shard| if (shard.len < bytes) return error.Qwen4MoeTableShardShape;
        if (input.cols != dim or input.rows > input.bytes.len / (dim * 2)) return error.Qwen4LookupShape;
        for (tokens) |id| if (id >= input.rows) return error.TokenOutOfRange;
        // Finalize IDs before batch.begin. No live history, policy or mutable reader crosses threads.
        const ids = try w.window.select(w.a, ple.policy, eos, history, tokens);
        if (ids.len != tokens.len * heads) return error.Qwen4LookupShape;
        for (ids) |id| if (id / table.rows_per_shard >= table.shards.len) return error.Qwen4LookupShape;
        w.table = table;
        w.name = ple.table;
        w.tokens = tokens;
        w.ids = ids;
        w.advise = advise;
        w.active = true;
        w.consumed = false;
        w.cancel.store(false, .release);
        w.thread = if (threaded) std.Thread.spawn(.{}, run, .{w}) catch null else null;
        // Disjoint fixed page lists. Advise the actual BF16 spans before even the first lookup.
        var pages: mapped.Ahead = .{ .ranges = .initBuffer(w.ranges[max_rows * heads ..]) };
        for (tokens) |id| {
            const at = @as(usize, id) * (dim * 2);
            pages.add(w.a, input.bytes[at..][0 .. dim * 2]) catch unreachable;
        }
        pages.send(advise);
        if (w.thread == null) w.run();
        return w;
    }

    fn run(w: *Work) void {
        // At most one range per validated ID. No growth or allocator calls on the worker.
        var pages: mapped.Ahead = .{ .ranges = .initBuffer(w.ranges[0 .. max_rows * heads]) };
        const table = &w.table;
        for (w.ids) |id| {
            const shard = table.shards[id / table.rows_per_shard];
            const at = (id % table.rows_per_shard) * width;
            pages.add(w.a, shard[at..][0..width]) catch unreachable;
        }
        for (pages.merged()) |r| {
            if (w.cancel.load(.acquire)) return;
            w.advise.call(w.advise.ctx, r.lo, r.hi - r.lo);
        }
        // Keep the original token/head order. Only page ranges were reordered.
        var first: usize = 0;
        const count = w.ids.len / heads;
        while (first < count) : (first += 128) {
            if (w.cancel.load(.acquire)) return;
            const n: usize = @min(count - first, 128);
            lookup.gatherPle(table.*, w.ids[first * heads ..][0 .. n * heads], n, heads, width, w.output[first * dim ..][0 .. n * dim], false) catch unreachable;
        }
    }

    fn join(w: *Work) void {
        if (w.thread) |thread| thread.join();
        w.thread = null;
    }

    pub fn consume(w: *Work, name: []const u8, tokens: []const u32, offset: usize) ![]const u16 {
        if (!w.active or w.consumed or offset != 0 or tokens.ptr != w.tokens.ptr or tokens.len != w.tokens.len or
            !std.mem.eql(u8, w.name, name)) return error.Qwen4LookupShape;
        w.join();
        w.consumed = true;
        return w.output[0 .. tokens.len * dim];
    }

    pub fn release(w: *Work) void {
        if (!w.active) return;
        w.cancel.store(true, .release);
        w.join();
        w.table = undefined;
        w.name = &.{};
        w.tokens = &.{};
        w.ids = &.{};
        w.advise = .{};
        w.active = false;
    }
};

test "Qwen4 PLE read-ahead: early job only for wide RA1 text prompts" {
    const expect = std.testing.expect;
    try expect(!eligible(false, true, false, 2048));
    try expect(!eligible(true, false, false, 2048));
    try expect(!eligible(true, true, true, 2048));
    try expect(!eligible(true, true, false, 255));
    try expect(eligible(true, true, false, 256));
    try expect(eligible(true, true, false, 2048));
    try expect(!eligible(true, true, false, 2049));
}

test "Qwen4 PLE read-ahead: CUDA prompt job preserves every selected BF16 value, page and history cut" {
    const t = std.testing;
    const ng = @import("hybrid_ngram");
    const a = t.allocator;
    var policy = try ng.Policy.init(a, 3, 8, 64, 0, 257, 17, 1);
    defer policy.deinit();
    const ple = .{ .policy = policy.view(), .table = @as([]const u8, "layer.ple") };
    const rps = (try ng.tableRows(257, heads, 1, 2)) / 2;
    const src = try a.alloc(u8, rps * width * 2 + 3);
    defer a.free(src);
    for (src, 0..) |*x, i| x.* = @truncate(i * 19 + i / 137);
    const shards = [_][]const u8{ src[1..][0 .. rps * width], src[3 + rps * width ..] };
    var table = lookup.CachedPle{ .shards = &shards, .cols = width, .rows_per_shard = rps, .is_bf16 = false, .fp8_lut = undefined };
    for (&table.fp8_lut, 0..) |*v, i| v.* = @intCast(i * 251);
    const embeds = try a.alloc(u8, 64 * dim * 2 + 1);
    defer a.free(embeds);
    const input = lookup.CachedEmbed{ .bytes = embeds[1..], .rows = 64, .cols = dim };
    const w = try Work.create(a);
    defer w.destroy();
    var tokens: [max_rows]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast((i * 13 + i / 3) % 64);
    tokens[127] = 0;
    tokens[128] = 0;
    const Record = struct {
        pages: std.AutoArrayHashMapUnmanaged(usize, void) = .empty,
        count: usize = 0,
        fn record(ptr: ?*anyopaque, lo: usize, len: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            const page = std.heap.pageSize();
            std.debug.assert(lo % page == 0 and len % page == 0);
            for (lo / page..(lo + len) / page) |p| self.pages.put(t.allocator, p, {}) catch unreachable;
            self.count += len / page;
        }
        fn ignore(_: ?*anyopaque, _: usize, _: usize) void {}
    };
    var record: Record = .{};
    defer record.pages.deinit(a);
    var want: std.AutoArrayHashMapUnmanaged(usize, void) = .empty;
    defer want.deinit(a);
    const page = std.heap.pageSize();
    const original = [_]u32{ 45, 17, 14 };
    for ([_]usize{ 256, 257, 2047, 2048 }) |n| {
        const inline_run = n == 256;
        const hints: mapped.Advise = if (inline_run) .{ .ctx = &record, .call = Record.record } else .{ .call = Record.ignore };
        var history = original;
        _ = try w.prepare(ple, table, input, 0, &history, tokens[0..n], hints, !inline_run);
        @memset(&history, 0);
        try t.expectError(error.Qwen4LookupShape, w.consume("other", tokens[0..n], 0));
        try t.expectError(error.Qwen4LookupShape, w.consume(ple.table, tokens[0..n], 1));
        const actual = try w.consume(ple.table, tokens[0..n], 0);
        try t.expectEqual(n * dim, actual.len);
        try t.expectError(error.Qwen4LookupShape, w.consume(ple.table, tokens[0..n], 0));
        var tail = [_]u32{ original[1], original[2] };
        for (tokens[0..n], 0..) |token, r| {
            var ids: [heads]usize = undefined;
            try ple.policy.step(&tail, token, &ids);
            if (inline_run) {
                const addr = @intFromPtr(input.bytes.ptr) + @as(usize, token) * dim * 2;
                for (addr / page..(addr + dim * 2 - 1) / page + 1) |p| try want.put(a, p, {});
            }
            for (ids, 0..) |id, j| {
                const raw = shards[id / rps][(id % rps) * width ..][0..width];
                if (inline_run) {
                    const addr = @intFromPtr(raw.ptr);
                    for (addr / page..(addr + width - 1) / page + 1) |p| try want.put(a, p, {});
                }
                for (raw, 0..) |code, i| try t.expectEqual(table.fp8_lut[code], actual[r * dim + j * width + i]);
            }
        }
        w.release();
    }
    try t.expectEqual(want.count(), record.pages.count());
    for (want.keys()) |p| try t.expect(record.pages.contains(p));
    // Early exit before lexicalRows joins the worker and leaves a reusable, unconsumable slot.
    _ = try w.prepare(ple, table, input, 0, &.{}, &tokens, .{ .call = Record.ignore }, true);
    w.release();
    try t.expect(w.thread == null and !w.active);
    try t.expectError(error.Qwen4LookupShape, w.consume(ple.table, &tokens, 0));
    tokens[0] = 64;
    try t.expectError(error.TokenOutOfRange, w.prepare(ple, table, input, 0, &.{}, &tokens, .{}, true));
    tokens[0] = 0;
    table.shards = shards[0..1];
    try t.expectError(error.Qwen4LookupShape, w.prepare(ple, table, input, 0, &.{}, &tokens, .{}, true));
    table.rows_per_shard += 1;
    try t.expectError(error.Qwen4MoeTableShardShape, w.prepare(ple, table, input, 0, &.{}, &tokens, .{}, true));
}
