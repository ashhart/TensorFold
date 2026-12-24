//! The prompt runner's input sets come round 0, 1, 0: the third chunk must find neither the first's words nor gate.
const std = @import("std");
const host = @import("dsv41");
const mtl = @import("metal");
const prompt = @import("prompt.zig");
const sets = @import("prompt_sets.zig");
const forward = @import("forward.zig");
const pipelines = @import("pipelines.zig");
const vision_rows = @import("vision_rows.zig");

const Config = @import("dsv41").config.Config;
const Bufs = prompt.Bufs;
const Prompt = prompt.Prompt;
const Env = prompt.Env;

const Mock = struct {
    fn buffer(bytes: []u8) mtl.Buffer {
        _ = bytes;
        return .{ .id = undefined };
    }
};

/// Places `chunk`-row sets in `b` (in place: the refs carry that buffer), writing into `bytes` (holding the layout).
fn placeSets(b: *Bufs, cfg: *const Config, chunk: u32, bytes: []u8) void {
    b.* = .{ .buf = Mock.buffer(bytes), .host = bytes.ptr };
    const size = b.layout(cfg, chunk, 1, pipelines.attn.window);
    std.debug.assert(size <= bytes.len);
    b.use(0);
}

/// A prompt whose indices live in `ix` (two sets of `chunk` rows times every Engram layer's columns).
fn build(chunk: u32, ix: []i64) Prompt {
    return .{ .o = .{ .chunk = chunk }, .max_chunk = chunk, .active_chunk = chunk, .d = 0, .s = undefined, .b = undefined, .ix = ix };
}

/// A row source that records every call and fills each row with the first id it was asked for, plus a tag.
const Rows = struct {
    calls: usize = 0,
    seen: [8]i64 = @splat(0),
    tag: u16 = 1,

    fn source(self: *Rows) host.engram_host.Source {
        return .{ .ptr = self, .vtable = &.{ .issue = issue, .rows = read } };
    }
    fn issue(_: *anyopaque, _: usize, _: []const i64) anyerror!void {}
    fn read(ctx: *anyopaque, _: usize, idx: []const i64, dim: usize, out: []u16) anyerror!void {
        const r: *Rows = @ptrCast(@alignCast(ctx));
        r.calls += 1;
        for (idx, 0..) |v, t| {
            if (t < r.seen.len) r.seen[t] = v;
            @memset(out[t * dim ..][0..dim], r.tag);
        }
    }
};

test "dsv41 metal prompt: a set rewritten with the rows it holds writes nothing" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    const bytes = std.testing.allocator.alignedAlloc(u8, .of(u16), 64 << 20) catch @panic("no room");
    defer std.testing.allocator.free(bytes);
    var pr = build(64, &.{});
    placeSets(&pr.b, &cfg, 64, bytes);
    const env: Env = .{ .c = &cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = null, .queue = undefined };
    var hist: [64]u32 = undefined;
    for (&hist, 0..) |*id, i| id.* = @intCast(i + 1);
    const key: sets.Key = .{ .a = 0, .n = 64 };
    try sets.writeIds(&pr, env, &pr.held, &hist, 0, 64, key, 1);
    const emb: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pr.b.bytes(pr.b.sets[1].ids, 4 * 64)));
    try std.testing.expectEqualSlices(u32, hist[0..64], emb);
    // one row another write changed is the only one written again
    emb[9] = 999;
    try sets.writeIds(&pr, env, &pr.held, &hist, 0, 64, key, 1);
    try std.testing.expectEqualSlices(u32, hist[0..64], emb);
    try std.testing.expectEqual(@as(u32, 64), pr.held[1].ids);
    // the gate mask went with them: a text row reads its stream
    const mask = pr.b.bytes(pr.b.sets[1].mask, 64);
    const open_gate: [64]u8 = @splat(1);
    try std.testing.expectEqualSlices(u8, &open_gate, mask);
}

test "dsv41 metal prompt: a set another chunk filled is written whole, its chunk's rows or not" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    const bytes = std.testing.allocator.alignedAlloc(u8, .of(u16), 32 << 20) catch @panic("no room");
    defer std.testing.allocator.free(bytes);
    var pr = build(32, &.{});
    placeSets(&pr.b, &cfg, 32, bytes);
    const env: Env = .{ .c = &cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = null, .queue = undefined };
    var hist: [128]u32 = undefined;
    for (&hist, 0..) |*id, i| id.* = @intCast(i + 1);
    try sets.writeIds(&pr, env, &pr.held, &hist, 0, 32, .{ .a = 0, .n = 32 }, 0);
    const emb: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pr.b.bytes(pr.b.sets[0].ids, 4 * 32)));
    try std.testing.expectEqualSlices(u32, hist[0..32], emb);
    // the next chunk into the set is another range: every row of it is written (a shorter chunk too)
    try sets.writeIds(&pr, env, &pr.held, &hist, 32, 64, .{ .a = 32, .n = 32 }, 0);
    try std.testing.expectEqualSlices(u32, hist[32..64], emb);
    try sets.writeIds(&pr, env, &pr.held, &hist, 96, 100, .{ .a = 96, .n = 4 }, 0);
    try std.testing.expectEqualSlices(u32, hist[96..100], emb[0..4]);
    // a clear or another prompt drops the hold: the set is written whole again
    pr.rewind();
    try std.testing.expectEqual(@as(u32, 0), pr.held[0].ids);
    emb[3] = 999;
    try sets.writeIds(&pr, env, &pr.held, &hist, 32, 64, .{ .a = 32, .n = 32 }, 0);
    try std.testing.expectEqualSlices(u32, hist[32..64], emb);
}

test "dsv41 metal prompt: an image row and a text row over one embedding id never share a gate" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    const bytes = std.testing.allocator.alignedAlloc(u8, .of(u16), 32 << 20) catch @panic("no room");
    defer std.testing.allocator.free(bytes);
    var pr = build(8, &.{});
    placeSets(&pr.b, &cfg, 8, bytes);
    // a request with an image: image positions carry the tower's virtual ids, the embedding row is `embed_id`
    var rows: vision_rows.Rows = undefined;
    rows.embed_id = 7;
    pr.images = &rows;
    const env: Env = .{ .c = &cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = null, .queue = undefined };
    const vid = @import("vision_prep.zig").vid(0x1127, 1);
    const emb: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pr.b.bytes(pr.b.sets[0].ids, 4 * 8)));
    const mask = pr.b.bytes(pr.b.sets[0].mask, 8);
    const key: sets.Key = .{ .a = 0, .n = 8 };

    // a text chunk fills the set first: the rows below rewrite a set that holds them (where a value hides a gate)
    var text_row = [_]u32{ 1, 2, 7, 7, 5, 6, 7, 8 };
    pr.images = null;
    try sets.writeIds(&pr, env, &pr.held, &text_row, 0, 8, key, 0);
    try std.testing.expectEqual(@as(u8, 1), mask[2]);
    pr.images = &rows;

    // a virtual image row: embedding row 7 with the gate shut...
    var image_row = [_]u32{ 1, 2, vid, vid, 5, 6, 7, 8 };
    try sets.writeIds(&pr, env, &pr.held, &image_row, 0, 8, key, 0);
    try std.testing.expectEqual(@as(u32, 7), emb[2]);
    try std.testing.expectEqual(@as(u8, 0), mask[2]);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 7, 7, 5, 6, 7, 8 }, emb);

    // ... then the text token 7 in the same position: the value is the same, the gate is not, and both are written
    try sets.writeIds(&pr, env, &pr.held, &text_row, 0, 8, key, 0);
    try std.testing.expectEqual(@as(u32, 7), emb[2]);
    try std.testing.expectEqual(@as(u8, 1), mask[2]);
    const open_gate: [8]u8 = @splat(1);
    try std.testing.expectEqualSlices(u8, &open_gate, mask);

    // and the reverse: the text row back to a virtual image row shuts the gate again
    try sets.writeIds(&pr, env, &pr.held, &image_row, 0, 8, key, 0);
    try std.testing.expectEqual(@as(u8, 0), mask[2]);
    try std.testing.expectEqual(@as(u8, 0), mask[3]);
    try std.testing.expectEqual(@as(u8, 1), mask[4]);
}

test "dsv41 metal prompt: a set's held Engram rows are read and prefetched nowhere" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    var pr = build(16, &.{});
    // a hold names the digest of the ids its rows were read for, which are `ix`'s: an empty `ix` is that digest
    pr.held[0].rows[0] = .{ .n = 16, .digest = 0 };
    // the first layer's rows are held (no lookup is needed to skip them); the second's are not, and fail by name
    const env: Env = .{ .c = &cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = null, .queue = undefined };
    try sets.rowsTimed(&pr, env, &pr.held, 0, 0, 0, 16);
    try std.testing.expectError(error.EngramLookupMissing, sets.rowsTimed(&pr, env, &pr.held, 0, 1, 0, 16));

    // a prompt that restarts (a clear, a restore, another prompt) holds nothing
    pr.rewind();
    try std.testing.expectEqual(@as(u32, 0), pr.held[0].rows[0].n);
    try std.testing.expectError(error.EngramLookupMissing, sets.rowsTimed(&pr, env, &pr.held, 0, 0, 0, 16));
}

/// A host on the release's hash layout, its token map the identity for the ids a test uses (every one alive).
const Hash = struct {
    host: host.engram_host.Host = undefined,
    map: [4096]u32 = undefined,
    layer_ids: host.config.Ids = host.config.Ids.of(&.{ 0, 3 }),

    fn init(self: *Hash) void {
        for (&self.map, 0..) |*v, i| v.* = @intCast(i);
        self.host = .{
            .layer_ids = self.layer_ids.items(),
            .max_ngram = 4,
            .heads = 8,
            .token_map = &.{},
            .pad_id = 2,
        };
        for (&self.host.mult, 0..) |*m, li| {
            for (m, 0..) |*v, s| v.* = 131 + @as(i64, @intCast(li * 7 + s));
        }
        self.host.map_bytes = std.mem.sliceAsBytes(&self.map);
        self.host.layout(4096);
    }
};

test "dsv41 metal prompt: a third chunk into the same set reads its own Engram words, never the first chunk's" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    const chunk: u32 = 32;
    const cols = cfg.hashCols();
    const bytes = std.testing.allocator.alignedAlloc(u8, .of(u16), 32 << 20) catch @panic("no room");
    defer std.testing.allocator.free(bytes);
    // the prompt's indices: `ixOf` places set 0 first, then set 1, then the hash scratch past both
    const ix = try std.testing.allocator.alloc(i64, 3 * @as(usize, chunk) * cfg.engram_layers.len * cols);
    defer std.testing.allocator.free(ix);
    var pr = build(chunk, ix);
    placeSets(&pr.b, &cfg, chunk, bytes);

    var hash: Hash = undefined;
    hash.layer_ids = host.config.Ids.of(&.{ 0, 3 });
    hash.init();
    var rows: Rows = .{};
    const env: Env = .{
        .c = &cfg,
        .p = undefined,
        .tables = undefined,
        .model = undefined,
        .lookup = .{ .a = std.testing.allocator, .host = &hash.host, .source = rows.source() },
        .queue = undefined,
    };

    // three chunks in a row of one prompt: the sets alternate 0, 1, 0, as `encode` fills them
    var hist: [3 * chunk + 8]u32 = undefined;
    for (&hist, 0..) |*id, i| id.* = @intCast(1 + i * 37 % 3000);
    var set: usize = 0;
    var chunk_i: u32 = 0;
    while (chunk_i < 3) : (chunk_i += 1) {
        const a = chunk_i * chunk;
        // what `prepIds` does: the ids at this range, their hashes, then the rows those hashes name
        try sets.writeIds(&pr, env, &pr.held, &hist, a, a + chunk, .{ .a = a, .n = chunk }, set);
        pr.b.use(set);
        try hashRows(&pr, &env, &hash, &hist, a, chunk, set);
        rows.tag = @intCast(chunk_i + 1); // chunk 1's words read 1, chunk 2's 2, chunk 3's 3
        try sets.rowsTimed(&pr, env, &pr.held, set, 0, 0, chunk);
        try std.testing.expectEqual(chunk_i + 1, rows.calls); // every chunk fetches: none is skipped as held
        // the set now holds this chunk's words, not the chunk that last used it
        const K = cols * cfg.engram_head_dim;
        const words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, pr.b.bytes(pr.b.sets[set].rows[0], 2 * @as(usize, chunk) * K)));
        try std.testing.expectEqual(@as(u16, @intCast(chunk_i + 1)), words[0]);
        try std.testing.expectEqual(@as(u16, @intCast(chunk_i + 1)), words[K - 1]);
        // and its ids are this chunk's
        const emb: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pr.b.bytes(pr.b.sets[set].ids, 4 * chunk)));
        try std.testing.expectEqualSlices(u32, hist[a .. a + chunk], emb);
        set = 1 - set;
    }
    try std.testing.expectEqual(@as(usize, 3), rows.calls);

    // the same ids hashed again for the set that holds them (a piece re-entering its chunk) read nothing
    const a = chunk;
    try sets.writeIds(&pr, env, &pr.held, &hist, a, a + chunk, .{ .a = a, .n = chunk }, 1);
    pr.b.use(1);
    try hashRows(&pr, &env, &hash, &hist, a, chunk, 1);
    const before = rows.calls;
    try sets.rowsTimed(&pr, env, &pr.held, 1, 0, 0, chunk);
    try std.testing.expectEqual(before, rows.calls);
    try std.testing.expectEqual(@as(usize, 3), rows.calls);
}

/// `prompt.hashRows`, which is private: the same call into the host the prompt makes for a chunk's range.
fn hashRows(pr: *Prompt, env: *const Env, hash: *Hash, hist: []const u32, a: u32, n: u32, set: usize) !void {
    const c = env.c;
    var outs: [host.engram_host.max_layers][]i64 = undefined;
    for (outs[0..c.engram_layers.len], 0..) |*o, hl| o.* = pr.ixOf(c, set, hl, n);
    const hs = pr.ix[2 * @as(usize, pr.o.chunk) * c.engram_layers.len * c.hashCols() ..][0 .. @as(usize, n) * c.engram_layers.len * c.hashCols()];
    try hash.host.shardIndexAll(hist[a..][0..n], hist[a -| (c.engram_max_ngram - 1)..a], 0, 1, hs, outs[0..c.engram_layers.len]);
}

test "dsv41 metal prompt: a short chunk after a long one into the same set reads its own rows" {
    const cfg: Config = .{ .engram_layers = host.config.Ids.of(&.{ 0, 3 }) };
    const chunk: u32 = 32;
    _ = chunk;
    // a set that held 32 rows does not satisfy a 8-row chunk at a new position: its count is not the rows' identity
    var pr = build(32, &.{});
    pr.held[0].rows[0] = .{ .n = 32, .digest = 1 };
    const env: Env = .{ .c = &cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = null, .queue = undefined };
    try std.testing.expect(!pr.held[0].holds(0, 8, 2)); // another digest: not these rows
    try std.testing.expect(!pr.held[0].holds(0, 40, 1)); // more rows than it holds: not these rows either
    try std.testing.expect(pr.held[0].holds(0, 8, 1)); // the same digest over fewer rows is its prefix
    _ = env;
}

const Overwrite = struct {
    cfg: Config = .{ .hidden = 8, .vocab = 64, .engram_max_ngram = 2, .engram_heads = 1, .engram_layers = host.config.Ids.of(&.{0}) },
    h: host.engram_host.Host = .{ .layer_ids = &.{0}, .max_ngram = 2, .heads = 1, .token_map = &.{}, .pad_id = 0 },
    bytes: []align(@alignOf(u32)) u8 = undefined,
    ix: [12]i64 = @splat(0),
    pr: Prompt = undefined,
    calls: usize = 0,
    fail_after: ?usize = null,

    fn init(f: *@This()) !void {
        f.bytes = try std.testing.allocator.alignedAlloc(u8, .of(u32), Bufs.layoutOf(&f.cfg, 4, 1, 0));
        f.pr = build(4, &f.ix);
        f.pr.b = .{ .buf = Mock.buffer(f.bytes), .host = f.bytes.ptr };
        _ = f.pr.b.layout(&f.cfg, 4, 1, 0);
    }
    fn deinit(f: *@This()) void {
        std.testing.allocator.free(f.bytes);
    }
    fn issue(_: *anyopaque, _: usize, _: []const i64) !void {}
    fn read(ctx: *anyopaque, _: usize, idx: []const i64, dim: usize, out: []u16) !void {
        const f: *@This() = @ptrCast(@alignCast(ctx));
        f.calls += 1;
        for (idx, 0..) |id, i| {
            if (f.fail_after == i) return error.PartialRead;
            @memset(out[i * dim ..][0..dim], @intCast(id));
        }
    }
    fn env(f: *@This()) Env {
        return .{ .c = &f.cfg, .p = undefined, .tables = undefined, .model = undefined, .lookup = .{ .a = std.testing.allocator, .host = &f.h, .source = .{ .ptr = f, .vtable = &.{ .issue = issue, .rows = read } } }, .queue = undefined };
    }
    fn indices(f: *@This(), first: i64) void {
        for (f.pr.ixOf(&f.cfg, 0, 0, 4), 0..) |*id, i| id.* = first + @as(i64, @intCast(i));
    }
    fn chunk(f: *@This(), a: u32, n: u32, first: i64) !void {
        try sets.writeIds(&f.pr, f.env(), &f.pr.held, &.{ 1, 2, 3, 4, 5, 6, 7, 8 }, a, a + n, .{ .a = a, .n = n }, 0);
        f.indices(first);
    }
    fn rows(f: *@This(), r0: u32, r1: u32) !void {
        try sets.rowsTimed(&f.pr, f.env(), &f.pr.held, 0, 0, r0, r1);
    }
    fn expectRows(f: *@This(), first: u16) !void {
        const dim = f.cfg.engram_head_dim;
        const words: []u16 = @alignCast(std.mem.bytesAsSlice(u16, f.pr.b.bytes(f.pr.b.sets[0].rows[0], 2 * 4 * dim)));
        for (0..4) |row| for (words[row * dim ..][0..dim]) |word| {
            try std.testing.expectEqual(first + @as(u16, @intCast(row)), word);
        };
    }
};

test "dsv41 metal prompt: long short long reloads all four original rows" {
    var f: Overwrite = .{};
    try f.init();
    defer f.deinit();
    try f.chunk(0, 4, 1);
    try f.rows(0, 4);
    try f.chunk(4, 2, 9);
    try f.rows(0, 2);
    try f.chunk(0, 4, 1);
    try f.rows(0, 4);
    try std.testing.expectEqual(@as(usize, 3), f.calls);
    try f.expectRows(1);
    try f.rows(0, 4);
    try std.testing.expectEqual(@as(usize, 3), f.calls);
}

test "dsv41 metal prompt: two segmented overwrites cannot preserve the old whole digest" {
    var f: Overwrite = .{};
    try f.init();
    defer f.deinit();
    try f.chunk(0, 4, 1);
    try f.rows(0, 4);
    try f.chunk(4, 4, 9);
    try f.rows(0, 2);
    try f.rows(2, 4);
    try f.chunk(0, 4, 1);
    try f.rows(0, 4);
    try std.testing.expectEqual(@as(usize, 4), f.calls);
    try f.expectRows(1);
}

test "dsv41 metal prompt: same-key prefix and suffix writes invalidate covered row holds" {
    for ([_]u32{ 0, 2 }) |start| {
        var f: Overwrite = .{};
        try f.init();
        defer f.deinit();
        try f.chunk(0, 4, 1);
        try f.rows(0, 4);
        f.indices(9);
        try f.rows(start, start + 2);
        f.indices(1);
        try f.rows(0, 4);
        try std.testing.expectEqual(@as(usize, 3), f.calls);
        try f.expectRows(1);
    }
}

test "dsv41 metal prompt: a failed partial full prefix or suffix read invalidates the hold before retry" {
    for ([_][2]u32{ .{ 0, 4 }, .{ 0, 2 }, .{ 2, 4 } }) |range| {
        var f: Overwrite = .{};
        try f.init();
        defer f.deinit();
        try f.chunk(0, 4, 1);
        try f.rows(0, 4);
        f.indices(9);
        f.fail_after = 1;
        try std.testing.expectError(error.PartialRead, f.rows(range[0], range[1]));
        try std.testing.expectEqual(@as(u32, 0), f.pr.held[0].rows[0].n);
        f.fail_after = null;
        f.indices(1);
        try f.rows(0, 4);
        try std.testing.expectEqual(@as(usize, 3), f.calls);
        try f.expectRows(1);
    }
}
