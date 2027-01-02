//! One wide CUDA prompt's PLE rows, gathered on a worker from immutable mapped views while the owner embeds.
const std = @import("std");
const cfg = @import("config.zig");
const lookup = @import("batch_lookup.zig");
const mapped = @import("core").safetensors.mapped_rows;
const Allocator = std.mem.Allocator;
const max_rows = @import("cuda_prefill.zig").window;
const heads = 16;
const width = 128;
const dim = heads * width;

pub fn eligible(prompt: bool, ahead: bool, capped: bool, vision: bool, count: usize) bool {
    return prompt and ahead and !capped and !vision and count >= 256 and count <= max_rows;
}

/// Before batch.begin, from the forward's committed PLE history. Null keeps the stock staging; it reports errors.
pub fn begin(e: anytype, items: anytype, tokens: []const u32, prompt: bool, p: *cfg.Problem) ?*Work {
    if (comptime !@hasField(@TypeOf(e.gpu), "prompt_rows")) return null;
    const g = &e.gpu;
    if (items.len != 1 or !eligible(prompt, g.ple_readahead, g.ple_bound != null, items[0].state.visionValue() != null, tokens.len)) return null;
    return start(e.a, &g.prompt_rows, &e.model, &g.ple_history, tokens, p) catch null;
}

pub fn end(work: ?*Work) void {
    if (work) |w| w.release();
}

fn start(a: Allocator, slot: *?*Work, model: anytype, history: anytype, tokens: []const u32, problem: *cfg.Problem) !?*Work {
    if (slot.*) |w| if (w.active) return null;
    const c = model.c;
    if (c.ngram < 2 or c.hidden != 2048 or c.ple_dim != dim or (c.ngram - 1) * c.ngram_heads != heads) return null;
    var index: ?usize = null;
    for (model.layers, 0..) |*layer, i| if (layer.ple != null) {
        if (index != null) return null;
        index = i;
    };
    const ple = model.layers[index orelse return null].ple.?;
    const table = (try model.weights.mappedPle(ple.table, width)) orelse return null;
    // BF16 tables keep the stock gather: no workspace, no token IDs.
    if (table.is_bf16) return null;
    const input = (try promptEmbedding(model.weights, model.embedding, c.hidden, problem)) orelse return null;
    if (slot.* == null) slot.* = try Work.create(a);
    const work = slot.*.?;
    const ids = work.ids[0 .. tokens.len * heads];
    try history.ids(ple.policy, 0, tokens, ids);
    return try work.prepare(ple.table, table, input, tokens, ids, .{}, true);
}

/// A BF16 input-embedding view for advice only; lookupEmbedBatch still owns every lookup.
fn promptEmbedding(weights: anytype, name: []const u8, hidden: usize, p: *cfg.Problem) !?lookup.CachedEmbed {
    if (weights.reader.lazy or weights.reader.utq_embedding != null or weights.input.buffer != null or weights.input.mapped != null) return null;
    if (weights.embed_cache.get(name)) |cached| return cached;
    if ((try weights.c.quant.of(name, p)).format != .bf16) return null;
    var buf: [320]u8 = undefined;
    const w = try weights.reader.outline(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
    if (w.rank != 2 or w.shape[1] != hidden or w.dtype != .bf16) return null;
    return .{ .bytes = w.bytes, .rows = w.shape[0], .cols = hidden };
}

pub const Work = struct {
    a: Allocator,
    output: []u16,
    ids: []usize,
    ranges: []mapped.Range,
    thread: ?std.Thread = null,
    cancel: std.atomic.Value(bool) = .init(false),
    failed: bool = false,
    active: bool = false,
    consumed: bool = false,
    table: lookup.CachedPle = undefined,
    name: []const u8 = &.{},
    tokens: []const u32 = &.{},
    advise: mapped.Advise = .{},

    fn create(a: Allocator) !*Work {
        const w = try a.create(Work);
        errdefer a.destroy(w);
        const output = try a.alloc(u16, max_rows * dim);
        errdefer a.free(output);
        const ids = try a.alloc(usize, max_rows * heads);
        errdefer a.free(ids);
        const ranges = try a.alloc(mapped.Range, max_rows * (heads + 1));
        w.* = .{ .a = a, .output = output, .ids = ids, .ranges = ranges };
        return w;
    }

    pub fn destroy(w: *Work) void {
        w.release();
        const a = w.a;
        a.free(w.ranges);
        a.free(w.ids);
        a.free(w.output);
        a.destroy(w);
    }

    /// `ids` are final before the worker starts; no history, policy or reader cache crosses threads.
    fn prepare(w: *Work, name: []const u8, table: lookup.CachedPle, input: lookup.CachedEmbed, tokens: []const u32, ids: []const usize, advise: mapped.Advise, threaded: bool) !*Work {
        if (w.active or tokens.len > max_rows or table.cols != width or table.is_bf16 or table.rows_per_shard == 0)
            return error.Qwen4MoeTableShardShape;
        const bytes = try std.math.mul(usize, table.rows_per_shard, width);
        for (table.shards) |shard| if (shard.len < bytes) return error.Qwen4MoeTableShardShape;
        if (input.cols != dim or input.rows > input.bytes.len / (dim * 2)) return error.Qwen4LookupShape;
        for (tokens) |id| if (id >= input.rows) return error.TokenOutOfRange;
        if (ids.len != tokens.len * heads) return error.Qwen4LookupShape;
        for (ids) |id| if (id / table.rows_per_shard >= table.shards.len) return error.Qwen4LookupShape;
        w.* = .{ .a = w.a, .output = w.output, .ids = w.ids, .ranges = w.ranges, .table = table, .name = name, .tokens = tokens, .advise = advise, .active = true };
        if (ids.ptr != w.ids.ptr) @memcpy(w.ids[0..ids.len], ids);
        w.thread = if (threaded) std.Thread.spawn(.{}, run, .{w}) catch null else null;
        // Disjoint fixed page lists. Advise the BF16 input rows before the owner's first lookup.
        var pages: mapped.Ahead = .{ .ranges = .initBuffer(w.ranges[max_rows * heads ..]) };
        for (tokens) |id| pages.add(w.a, input.bytes[@as(usize, id) * dim * 2 ..][0 .. dim * 2]) catch unreachable;
        pages.send(advise);
        if (w.thread == null) w.run();
        return w;
    }

    fn run(w: *Work) void {
        // At most one range per validated ID: no growth or allocator call on the worker.
        var pages: mapped.Ahead = .{ .ranges = .initBuffer(w.ranges[0 .. max_rows * heads]) };
        const table = &w.table;
        const ids = w.ids[0 .. w.tokens.len * heads];
        for (ids) |id| pages.add(w.a, table.shards[id / table.rows_per_shard][(id % table.rows_per_shard) * width ..][0..width]) catch unreachable;
        for (pages.merged()) |r| {
            if (w.cancel.load(.acquire)) return;
            w.advise.call(w.advise.ctx, r.lo, r.hi - r.lo);
        }
        // Keep the token/head order. Only page ranges were reordered.
        var first: usize = 0;
        while (first < w.tokens.len) : (first += 128) {
            if (w.cancel.load(.acquire)) return;
            const n: usize = @min(w.tokens.len - first, 128);
            lookup.gatherPle(table.*, ids[first * heads ..][0 .. n * heads], n, heads, width, w.output[first * dim ..][0 .. n * dim], false) catch {
                w.failed = true;
                return;
            };
        }
    }

    /// The staged rows for exactly this prompt's lexicalRows call; null keeps the stock staging.
    pub fn take(w: *Work, name: []const u8, tokens: []const u32, offset: usize) ?[]const u16 {
        if (!w.active or w.consumed or offset != 0 or tokens.ptr != w.tokens.ptr or tokens.len != w.tokens.len or
            !std.mem.eql(u8, w.name, name)) return null;
        if (w.thread) |thread| thread.join();
        w.thread = null;
        w.consumed = true;
        return if (w.failed) null else w.output[0 .. tokens.len * dim];
    }

    pub fn release(w: *Work) void {
        if (!w.active) return;
        w.cancel.store(true, .release);
        if (w.thread) |thread| thread.join();
        w.* = .{ .a = w.a, .output = w.output, .ids = w.ids, .ranges = w.ranges };
    }
};

test "Qwen4 PLE read-ahead: early job only for uncapped wide RA1 text prompts" {
    const expect = std.testing.expect;
    try expect(!eligible(false, true, false, false, 2048));
    try expect(!eligible(true, false, false, false, 2048));
    try expect(!eligible(true, true, true, false, 2048));
    try expect(!eligible(true, true, false, true, 2048));
    try expect(!eligible(true, true, false, false, 255));
    try expect(eligible(true, true, false, false, 256));
    try expect(eligible(true, true, false, false, 2048));
    try expect(!eligible(true, true, false, false, 2049));
}

test "Qwen4 PLE read-ahead: CUDA prompt job preserves every selected BF16 value and page" {
    const t = std.testing;
    const ng = @import("hybrid_ngram");
    const a = t.allocator;
    var policy = try ng.Policy.init(a, 3, 8, 64, 0, 257, 17, 1);
    defer policy.deinit();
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
    const ids = try a.alloc(usize, max_rows * heads);
    defer a.free(ids);
    var tail = [_]u32{ 17, 14 };
    for (tokens, 0..) |token, r| try policy.view().step(&tail, token, ids[r * heads ..][0..heads]);
    const Record = struct {
        pages: std.AutoArrayHashMapUnmanaged(usize, void) = .empty,
        fn record(ptr: ?*anyopaque, lo: usize, len: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ptr.?));
            const page = std.heap.pageSize();
            std.debug.assert(lo % page == 0 and len % page == 0);
            for (lo / page..(lo + len) / page) |p| self.pages.put(t.allocator, p, {}) catch unreachable;
        }
        fn ignore(_: ?*anyopaque, _: usize, _: usize) void {}
    };
    var record: Record = .{};
    defer record.pages.deinit(a);
    var want: std.AutoArrayHashMapUnmanaged(usize, void) = .empty;
    defer want.deinit(a);
    const page = std.heap.pageSize();
    for ([_]usize{ 256, 257, 2047, 2048 }) |n| {
        const inline_run = n == 256;
        const hints: mapped.Advise = if (inline_run) .{ .ctx = &record, .call = Record.record } else .{ .call = Record.ignore };
        _ = try w.prepare("layer.ple", table, input, tokens[0..n], ids[0 .. n * heads], hints, !inline_run);
        try t.expectEqual(null, w.take("other", tokens[0..n], 0));
        try t.expectEqual(null, w.take("layer.ple", tokens[0..n], 1));
        try t.expectEqual(null, w.take("layer.ple", tokens[1..n], 0));
        const actual = w.take("layer.ple", tokens[0..n], 0).?;
        try t.expectEqual(n * dim, actual.len);
        try t.expectEqual(null, w.take("layer.ple", tokens[0..n], 0));
        for (tokens[0..n], 0..) |token, r| {
            if (inline_run) {
                const addr = @intFromPtr(input.bytes.ptr) + @as(usize, token) * dim * 2;
                for (addr / page..(addr + dim * 2 - 1) / page + 1) |p| try want.put(a, p, {});
            }
            for (ids[r * heads ..][0..heads], 0..) |id, j| {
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
    // An exit before lexicalRows joins the worker and leaves a reusable slot that stages nothing.
    _ = try w.prepare("layer.ple", table, input, &tokens, ids, .{ .call = Record.ignore }, true);
    w.release();
    try t.expect(w.thread == null and !w.active);
    try t.expectEqual(null, w.take("layer.ple", &tokens, 0));
    tokens[0] = 64;
    try t.expectError(error.TokenOutOfRange, w.prepare("layer.ple", table, input, &tokens, ids, .{}, true));
    tokens[0] = 0;
    table.shards = shards[0..1];
    try t.expectError(error.Qwen4LookupShape, w.prepare("layer.ple", table, input, &tokens, ids, .{}, true));
    table.rows_per_shard += 1;
    try t.expectError(error.Qwen4MoeTableShardShape, w.prepare("layer.ple", table, input, &tokens, ids, .{}, true));
}

test "Qwen4 PLE read-ahead: a BF16 PLE table allocates no staging worker" {
    const t = std.testing;
    const a = t.allocator;
    const embeds = try a.alloc(u8, 64 * dim * 2);
    defer a.free(embeds);
    const shard = try a.alloc(u8, 64 * width * 2);
    defer a.free(shard);
    const Fake = struct {
        const Weights = struct {
            shards: []const []const u8,
            embed: lookup.CachedEmbed,
            is_bf16: bool,
            reader: struct {
                lazy: bool = false,
                utq_embedding: ?u8 = null,
                pub fn outline(_: @This(), _: []const u8) !struct { rank: usize, shape: [2]usize, dtype: enum { bf16 }, bytes: []const u8 } {
                    return error.Unexpected;
                }
            } = .{},
            input: struct { buffer: ?*u8 = null, mapped: ?*u8 = null } = .{},
            embed_cache: struct {
                e: lookup.CachedEmbed,
                pub fn get(c: @This(), _: []const u8) ?lookup.CachedEmbed {
                    return c.e;
                }
            },
            c: struct {
                quant: struct {
                    pub fn of(_: @This(), _: []const u8, _: *cfg.Problem) !struct { format: enum { bf16 } } {
                        return error.Unexpected;
                    }
                } = .{},
            } = .{},
            pub fn mappedPle(w: *const @This(), _: []const u8, cols: usize) !?lookup.CachedPle {
                return .{ .shards = w.shards, .rows_per_shard = 64, .cols = cols, .is_bf16 = w.is_bf16, .fp8_lut = @splat(0) };
            }
        };
        const Layer = struct { ple: ?struct { table: []const u8, policy: u8 } };
        const History = struct {
            pub fn ids(_: *const @This(), _: u8, _: usize, _: []const u32, out: []usize) !void {
                @memset(out, 0);
            }
        };
    };
    const shards = [_][]const u8{shard};
    const embed: lookup.CachedEmbed = .{ .bytes = embeds, .rows = 64, .cols = dim };
    var model = .{
        .c = .{ .ngram = 3, .hidden = @as(usize, dim), .ple_dim = @as(usize, dim), .ngram_heads = @as(usize, heads / 2) },
        .layers = @as([]const Fake.Layer, &.{.{ .ple = .{ .table = "layer.ple", .policy = 0 } }}),
        .weights = Fake.Weights{ .shards = &shards, .embed = embed, .is_bf16 = true, .embed_cache = .{ .e = embed } },
        .embedding = "embed",
    };
    const history: Fake.History = .{};
    const tokens: [256]u32 = @splat(0);
    var problem: cfg.Problem = .{};
    var slot: ?*Work = null;
    defer if (slot) |w| w.destroy();
    // expect, not expectEqual: a failure would print the whole 16 MiB workspace.
    try t.expect((start(a, &slot, &model, &history, &tokens, &problem) catch null) == null);
    try t.expect(slot == null);
    // The FP8 control on the same fake does allocate and stage.
    model.weights.is_bf16 = false;
    const work = (try start(a, &slot, &model, &history, &tokens, &problem)).?;
    work.release();
    try t.expect(slot != null);
}

test "promptEmbedding skips trellis embeddings without touching reader.outline" {
    const t = std.testing;
    const Stub = struct {
        reader: struct {
            lazy: bool = false,
            utq_embedding: ?u8 = 1,
            pub fn outline(_: @This(), _: []const u8) !struct { rank: usize, shape: [2]usize, dtype: enum { bf16 }, bytes: []const u8 } {
                return error.Unexpected;
            }
        } = .{},
        input: struct { buffer: ?*u8 = null, mapped: ?*u8 = null } = .{},
        embed_cache: struct {
            pub fn get(_: @This(), _: []const u8) ?lookup.CachedEmbed {
                return null;
            }
        } = .{},
        c: struct {
            quant: struct {
                pub fn of(_: @This(), _: []const u8, _: *cfg.Problem) !struct { format: enum { bf16 } } {
                    return error.Unexpected;
                }
            } = .{},
        } = .{},
    };
    const stub: Stub = .{};
    var problem: cfg.Problem = .{};
    try t.expect((try promptEmbedding(&stub, "model.embed_tokens", dim, &problem)) == null);
}
