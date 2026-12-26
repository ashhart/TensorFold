//! Exact hybrid windows on the GGUF CPU forward: each layer reads the keys its pattern entry names, bit for bit.
const std = @import("std");
const fwd = @import("gguf_cpu_forward.zig");
const fixture = @import("gguf_cpu_test.zig");
const t = std.testing;

const tokens = [_]u32{ 4, 7, 2, 9, 5, 3, 8, 1, 6 };
const window = 3;

/// One model's rows: each row's logits, the final K and V caches and what admission kept.
const Run = struct {
    keys: ?u32,
    full: [2]bool,
    logits: [tokens.len][12]f32,
    k: []f32,
    v: []f32,
    kv_dim: usize,

    fn deinit(r: *Run) void {
        t.allocator.free(r.k);
        t.allocator.free(r.v);
    }

    /// Layer `l`'s K (or V) row at `pos`.
    fn row(r: *const Run, cache: []const f32, l: usize, pos: usize) []const u8 {
        return std.mem.sliceAsBytes(cache[(l * tokens.len + pos) * r.kv_dim ..][0..r.kv_dim]);
    }
};

fn run(keys: ?u32, pattern: ?[2]bool) !Run {
    const a = t.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try fixture.writeHybridModel(a, t.io, tmp.dir, "hybrid.gguf", "llama", 32, .q8_0, false, false, keys, pattern);
    const path = try tmp.dir.realPathFileAlloc(t.io, "hybrid.gguf", arena.allocator());
    var problem: []const u8 = "";
    const model = try fwd.Model.open(a, t.io, path, arena.allocator(), &problem);
    defer model.deinit();
    var cache = try fwd.KvCache.init(a, model.info(), tokens.len);
    defer cache.deinit();
    var scratch = try fwd.Scratch.init(a, model.info(), tokens.len);
    defer scratch.deinit();
    const info = model.info();
    var r: Run = .{
        .keys = info.sliding_window,
        .full = .{ info.full_layers.isSet(0), info.full_layers.isSet(1) },
        .logits = undefined,
        .k = undefined,
        .v = undefined,
        .kv_dim = cache.kv_dim,
    };
    for (tokens, &r.logits) |token, *logits| {
        try fwd.stepToken(model, &cache, &scratch, token, true);
        @memcpy(logits, cache.logits);
    }
    r.k = try a.dupe(f32, cache.k);
    errdefer a.free(r.k);
    r.v = try a.dupe(f32, cache.v);
    return r;
}

fn same(x: anytype, y: @TypeOf(x)) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(x), std.mem.sliceAsBytes(y));
}

test "GGUF CPU hybrid window: an all-true pattern is the uniform window and an all-false one no window, bit for bit" {
    var none = try run(null, null);
    defer none.deinit();
    var uniform = try run(window, null);
    defer uniform.deinit();
    var all = try run(window, .{ true, true });
    defer all.deinit();
    var off = try run(window, .{ false, false });
    defer off.deinit();
    try t.expectEqual(@as(?u32, window), all.keys);
    try t.expectEqual([2]bool{ false, false }, all.full);
    try t.expectEqual(@as(?u32, null), off.keys);
    try t.expect(same(&all.logits, &uniform.logits) and same(all.k, uniform.k) and same(all.v, uniform.v));
    try t.expect(same(&off.logits, &none.logits) and same(off.k, none.k) and same(off.v, none.v));
    try t.expect(!same(&uniform.logits, &none.logits));
}

test "GGUF CPU hybrid window: each layer reads the keys its entry names, and the caches pin which layer slides" {
    var none = try run(null, null);
    defer none.deinit();
    var uniform = try run(window, null);
    defer uniform.deinit();
    var early = try run(window, .{ true, false });
    defer early.deinit();
    var late = try run(window, .{ false, true });
    defer late.deinit();
    try t.expectEqual([2]bool{ false, true }, early.full);
    try t.expectEqual([2]bool{ true, false }, late.full);
    for (0..tokens.len) |pos| {
        const outgrown = pos >= window;
        // layer 0 reads only the embedding, so its keys and values never depend on a window
        for ([_]*const Run{ &uniform, &early, &late }) |r| for ([_][]const f32{ r.k, r.v }, [_][]const f32{ none.k, none.v }) |got, want| {
            try t.expectEqualSlices(u8, none.row(want, 0, pos), r.row(got, 0, pos));
        };
        // layer 1's rows come from layer 0's output: windowed in `early` and `uniform`, full in `late` and `none`
        try t.expectEqualSlices(u8, uniform.row(uniform.k, 1, pos), early.row(early.k, 1, pos));
        try t.expectEqualSlices(u8, uniform.row(uniform.v, 1, pos), early.row(early.v, 1, pos));
        try t.expectEqualSlices(u8, none.row(none.k, 1, pos), late.row(late.k, 1, pos));
        try t.expectEqualSlices(u8, none.row(none.v, 1, pos), late.row(late.v, 1, pos));
        try t.expectEqual(!outgrown, std.mem.eql(u8, none.row(none.k, 1, pos), early.row(early.k, 1, pos)));
        // no logit bit moves until a row outgrows the window; then each pattern gives its own row
        const rows = [_]*const [12]f32{ &none.logits[pos], &uniform.logits[pos], &early.logits[pos], &late.logits[pos] };
        for (rows, 0..) |x, i| for (rows[i + 1 ..]) |y| try t.expectEqual(!outgrown, same(x, y));
    }
}
