//! Refusal regressions: invalid arithmetic and shapes preserve stored prefixes and return explicit errors.
const std = @import("std");
const testing = std.testing;
const kv = @import("kv_canonical.zig");
const attn = @import("chunk_attention.zig");
const sparse = @import("sparse_index.zig");

fn expectSparseOverflow(key: [2]f32, query: [2]f32, weight: f32, scale: f32) !void {
    const gpa = testing.allocator;
    for ([_]usize{ 1, 2 }) |chunk| for ([_]kv.ReadMode{ .canonical, .raw_same_chunk }) |read| {
        const c: sparse.Config = .{ .dtype = .bf16, .heads = 1, .dim = 2, .scale = scale, .topk = 1, .read = read };
        var q = [_]f32{ 0, 0, query[0], query[1], 0, 0 };
        const k = [_]f32{ 1, -1, key[0], key[1], 0, 0 };
        const w = [_]f32{ 1, weight, 1 };
        const in: sparse.Inputs = .{ .tokens = 3, .q = &q, .w = &w, .k = &k };
        var o = try sparse.Outputs.init(gpa, c, 3);
        defer o.deinit(gpa);
        var cache = try kv.RowStore.init(gpa, c.dtype, c.dim, 3);
        defer cache.deinit(gpa);
        try sparse.run(gpa, c, &cache, in, 1, 1, o);
        const before = try gpa.dupe(u16, cache.prefix(1));
        defer gpa.free(before);
        try testing.expectError(error.NonFiniteScore, sparse.run(gpa, c, &cache, in, 3, chunk, o));
        try testing.expectEqual(@as(usize, 1), cache.rows);
        try testing.expectEqualSlices(u16, before, cache.prefix(1));
        @memset(&q, 0);
        try sparse.run(gpa, c, &cache, in, 3, chunk, o);
        try testing.expectEqual(@as(usize, 3), cache.rows);
        try testing.expectEqualSlices(u16, before, cache.prefix(1));
    };
}

test "regression: sparse mixed-sign dot overflow is refused before ReLU with a preserved prefix" {
    try expectSparseOverflow(.{ 1e38, -1e38 }, .{ 1e38, 1e38 }, 1, 1);
}

test "regression: sparse negative dot overflow is refused before ReLU with a preserved prefix" {
    try expectSparseOverflow(.{ -1e38, -1e38 }, .{ 1e38, 1e38 }, 1, 1);
}

test "regression: sparse weighted and scaled score overflow still refuses and rolls back" {
    try expectSparseOverflow(.{ 2, 2 }, .{ 1e19, 1e19 }, 1e20, 1);
    try expectSparseOverflow(.{ 2, 2 }, .{ 1, 1 }, 1, std.math.floatMax(f32));
}

const max_size = std.math.maxInt(usize);
const shape_ac: attn.Config = .{ .dtype = .bf16, .aux_dtype = .f16, .dim = 2, .aux_dim = 1, .scale = 1 };
const shape_sc: sparse.Config = .{ .dtype = .bf16, .heads = 1, .dim = 2, .scale = 1, .topk = 1 };
const empty_attn: attn.Inputs = .{ .tokens = 0, .q = &.{}, .first = &.{}, .aux = &.{} };
const empty_sparse: sparse.Inputs = .{ .tokens = 0, .q = &.{}, .w = &.{}, .k = &.{} };
const empty_ao: attn.Outputs = .{ .scores = &.{}, .out = &.{} };
const empty_so: sparse.Outputs = .{ .scores = &.{}, .picks = &.{} };

test "regression: oversized prefix metadata returns InvalidShape" {
    const p: attn.Prefix = .{ .rows = max_size, .first = &.{}, .aux = &.{} };
    try testing.expectError(error.InvalidShape, attn.Cache.initResumed(testing.allocator, shape_ac, 1, p));
}

test "regression: sparse head width overflow returns InvalidShape for an empty sequence" {
    var cache = try kv.RowStore.init(testing.allocator, shape_sc.dtype, shape_sc.dim, 0);
    defer cache.deinit(testing.allocator);
    var c = shape_sc;
    c.heads = max_size;
    try testing.expectError(error.InvalidShape, sparse.run(testing.allocator, c, &cache, empty_sparse, 0, 1, empty_so));
}

test "regression: MLA query width overflow is refused before cache allocation" {
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var c = shape_ac;
    c.kind = .mla;
    c.dim = max_size;
    try testing.expectError(error.InvalidShape, attn.Cache.init(fail.allocator(), c, 0));
}

test "regression: triangular score size overflow returns InvalidShape" {
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    try testing.expectError(error.InvalidShape, attn.Outputs.init(fail.allocator(), shape_ac, max_size));
    try testing.expectError(error.InvalidShape, sparse.Outputs.init(fail.allocator(), shape_sc, max_size));
}

test "regression: output and pick size overflow is refused before any allocation" {
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var a = shape_ac;
    a.aux_dim = max_size;
    try testing.expectError(error.InvalidShape, attn.Outputs.init(fail.allocator(), a, 2));
    var s = shape_sc;
    s.topk = max_size;
    try testing.expectError(error.InvalidShape, sparse.Outputs.init(fail.allocator(), s, 2));
    a = shape_ac;
    a.aux_dim = max_size;
    try testing.expectError(error.InvalidShape, attn.Cache.init(fail.allocator(), a, 1));
    try testing.expect(!fail.has_induced_failure);
}

test "regression: input length overflow returns InvalidShape without cache mutation" {
    const gpa = testing.allocator;
    var a = try attn.Cache.init(gpa, shape_ac, 1);
    defer a.deinit(gpa);
    a.first.appendChecked(&.{ 1, 2 });
    a.aux.appendChecked(&.{3});
    var ai = empty_attn;
    ai.tokens = max_size;
    try testing.expectError(error.InvalidShape, attn.run(gpa, shape_ac, &a, ai, 1, 1, empty_ao));
    try testing.expectEqual(@as(usize, 1), a.rows());
    try testing.expectEqual(@as(usize, 1), a.aux.rows);
    try testing.expectEqualSlices(u16, &.{ try kv.store(.bf16, 1), try kv.store(.bf16, 2) }, a.first.prefix(1));
    try testing.expectEqualSlices(u16, &.{try kv.store(.f16, 3)}, a.aux.prefix(1));
    var s = try kv.RowStore.init(gpa, shape_sc.dtype, shape_sc.dim, 1);
    defer s.deinit(gpa);
    s.appendChecked(&.{ 1, 2 });
    var si = empty_sparse;
    si.tokens = max_size;
    try testing.expectError(error.InvalidShape, sparse.run(gpa, shape_sc, &s, si, 1, 1, empty_so));
    try testing.expectEqual(@as(usize, 1), s.rows);
    try testing.expectEqualSlices(u16, a.first.prefix(1), s.prefix(1));
}

test "regression: attention scratch size overflow returns InvalidShape" {
    const gpa = testing.allocator;
    for ([_][2]usize{ .{ max_size / 2 + 1, max_size / 2 + 1 }, .{ max_size / 4, 1 } }) |widths| {
        var c = shape_ac;
        c.dim = widths[0];
        c.aux_dim = widths[1];
        var cache = try attn.Cache.init(gpa, c, 0);
        defer cache.deinit(gpa);
        try testing.expectError(error.InvalidShape, attn.run(gpa, c, &cache, empty_attn, 0, 1, empty_ao));
    }
}

test "regression: sparse scratch byte extent returns InvalidShape" {
    const gpa = testing.allocator;
    var c = shape_sc;
    c.dim = max_size / 4 + 1;
    var cache = try kv.RowStore.init(gpa, c.dtype, c.dim, 0);
    defer cache.deinit(gpa);
    try testing.expectError(error.InvalidShape, sparse.run(gpa, c, &cache, empty_sparse, 0, 1, empty_so));
}

test "regression: unrepresentable allocation byte extents return InvalidShape" {
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const rows = @as(usize, 1) << (@bitSizeOf(usize) / 2);
    try testing.expectError(error.InvalidShape, attn.Outputs.init(fail.allocator(), shape_ac, rows));
    try testing.expectError(error.InvalidShape, sparse.Outputs.init(fail.allocator(), shape_sc, rows));
    try testing.expectError(error.InvalidShape, kv.RowStore.init(fail.allocator(), .bf16, max_size / 2 + 1, 1));
}

test "checked triangular counts admit representable sizes beyond the naive product boundary" {
    const boundary = @as(usize, 1) << (@bitSizeOf(usize) / 2);
    for ([_]usize{ 0, 1, 2, boundary, boundary + 1, max_size - 1, max_size }) |n| {
        const wide: u128 = n;
        const want = wide * (wide + 1) / 2;
        if (want > max_size) {
            try testing.expectError(error.InvalidShape, attn.tri(n));
        } else {
            try testing.expectEqual(@as(usize, @intCast(want)), try attn.tri(n));
        }
    }
}

test "shape refusals precede allocations in prefill and resumed entry points" {
    var fail = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    const gpa = fail.allocator();
    const n = @as(usize, 1) << (@bitSizeOf(usize) / 2 + 1);
    var ai = empty_attn;
    ai.tokens = n;
    try testing.expectError(error.InvalidShape, attn.prefill(gpa, shape_ac, ai, 1, empty_ao));
    try testing.expectError(error.InvalidShape, attn.prefillResumed(gpa, shape_ac, ai, 1, .{ 1, 1 }, empty_ao));
    var si = empty_sparse;
    si.tokens = n;
    try testing.expectError(error.InvalidShape, sparse.prefill(gpa, shape_sc, si, 1, empty_so));
    try testing.expectError(error.InvalidShape, sparse.prefillResumed(gpa, shape_sc, si, 1, .{ 1, 1 }, empty_so));
    const p: attn.Prefix = .{ .rows = max_size, .first = &.{}, .aux = &.{} };
    try testing.expectError(error.InvalidShape, attn.Cache.initResumed(gpa, shape_ac, 1, p));
    try testing.expect(!fail.has_induced_failure);
}

fn expectAttnRefusal(gpa: std.mem.Allocator, c: attn.Config, in: attn.Inputs, chunk: usize, want: kv.Error) !void {
    var cache = try attn.Cache.init(gpa, c, in.tokens);
    defer cache.deinit(gpa);
    var o = try attn.Outputs.init(gpa, c, in.tokens);
    defer o.deinit(gpa);
    var warm = c;
    warm.scale = 1;
    try attn.run(gpa, warm, &cache, in, 2, 1, o);
    const before = try gpa.dupe(u16, cache.first.prefix(2));
    defer gpa.free(before);
    const aux_before = try gpa.dupe(u16, cache.aux.prefix(2));
    defer gpa.free(aux_before);
    try testing.expectError(want, attn.run(gpa, c, &cache, in, in.tokens, chunk, o));
    try testing.expectEqual(@as(usize, 2), cache.rows());
    try testing.expectEqualSlices(u16, before, cache.first.prefix(2));
    try testing.expectEqual(@as(usize, 2), cache.aux.rows);
    try testing.expectEqualSlices(u16, aux_before, cache.aux.prefix(2));
}

test "fail closed: NaN/Inf queries, keys, values, scale, store overflow and zero chunks leave the cache intact" {
    const gpa = testing.allocator;
    const n = 9;
    const nan = std.math.nan(f32);
    const inf = std.math.inf(f32);
    for ([_]attn.Kind{ .standard, .mla }) |kind| {
        const c: attn.Config = .{
            .kind = kind,
            .dtype = .f16,
            .aux_dtype = .f16,
            .dim = 2,
            .aux_dim = 2,
            .scale = 1,
        };
        var q: [n * 4]f32 = @splat(0.5);
        var first: [n * 2]f32 = @splat(0.25);
        var aux: [n * 2]f32 = @splat(0.75);
        const in: attn.Inputs = .{ .tokens = n, .q = q[0 .. n * (try c.queryDim())], .first = &first, .aux = &aux };
        try expectAttnRefusal(gpa, c, in, 0, error.InvalidChunkSize);
        q[5 * (try c.queryDim())] = nan;
        try expectAttnRefusal(gpa, c, in, 4, error.NonFiniteQuery);
        q[5 * (try c.queryDim())] = 0.5;
        first[7 * 2 + 1] = inf;
        try expectAttnRefusal(gpa, c, in, 4, error.NonFiniteKey);
        first[7 * 2 + 1] = 70000;
        try expectAttnRefusal(gpa, c, in, 4, error.StoreOverflow);
        first[7 * 2 + 1] = 0.25;
        aux[8 * 2] = -inf;
        try expectAttnRefusal(gpa, c, in, 4, if (kind == .standard) error.NonFiniteValue else error.NonFiniteKey);
        aux[8 * 2] = nan;
        try expectAttnRefusal(gpa, c, in, 4, if (kind == .standard) error.NonFiniteValue else error.NonFiniteKey);
        aux[8 * 2] = 0.75;
        var bad = c;
        bad.scale = nan;
        try expectAttnRefusal(gpa, bad, in, 4, error.NonFiniteScale);
        bad.scale = inf;
        try expectAttnRefusal(gpa, bad, in, 4, error.NonFiniteScale);
    }
    const big: attn.Config = .{ .dtype = .bf16, .aux_dtype = .bf16, .dim = 2, .aux_dim = 2, .scale = 1 };
    const q: [n * 2]f32 = @splat(1e38);
    var first: [n * 2]f32 = @splat(1e-3);
    first[6 * 2] = 1e38;
    const aux: [n * 2]f32 = @splat(1);
    const in: attn.Inputs = .{ .tokens = n, .q = &q, .first = &first, .aux = &aux };
    try expectAttnRefusal(gpa, big, in, 3, error.NonFiniteScore);
}

test "fail closed: the indexer refuses non-finite inputs and scores, zero top-k or chunk, non-canonical prefixes" {
    const gpa = testing.allocator;
    const n = 9;
    var q: [n * 2]f32 = @splat(0.5);
    var w: [n]f32 = @splat(1);
    var k: [n * 2]f32 = @splat(0.25);
    const in: sparse.Inputs = .{ .tokens = n, .q = &q, .w = &w, .k = &k };
    const c: sparse.Config = .{ .dtype = .bf16, .heads = 1, .dim = 2, .scale = 1, .topk = 2 };
    var o = try sparse.Outputs.init(gpa, c, n);
    defer o.deinit(gpa);
    var cache = try kv.RowStore.init(gpa, c.dtype, c.dim, n);
    defer cache.deinit(gpa);
    try sparse.run(gpa, c, &cache, in, 3, 2, o);
    const cases = .{
        .{ &w[4], std.math.nan(f32), error.NonFiniteQuery },
        .{ &q[9], std.math.inf(f32), error.NonFiniteQuery },
        .{ &k[11], std.math.nan(f32), error.NonFiniteKey },
        .{ &k[11], std.math.floatMax(f32), error.StoreOverflow },
    };
    inline for (cases) |case| {
        const keep = case[0].*;
        case[0].* = case[1];
        try testing.expectError(case[2], sparse.run(gpa, c, &cache, in, n, 4, o));
        try testing.expectEqual(@as(usize, 3), cache.rows);
        case[0].* = keep;
    }
    try testing.expectError(error.InvalidChunkSize, sparse.run(gpa, c, &cache, in, n, 0, o));
    var zero = c;
    zero.topk = 0;
    try testing.expectError(error.InvalidTopK, sparse.run(gpa, zero, &cache, in, n, 1, o));
    zero = c;
    zero.scale = -std.math.inf(f32);
    try testing.expectError(error.NonFiniteScale, sparse.run(gpa, zero, &cache, in, n, 1, o));
    k[12] = 3e38;
    q[12] = 3e38;
    w[6] = 3e38;
    try testing.expectError(error.NonFiniteScore, sparse.run(gpa, c, &cache, in, n, 4, o));
    try testing.expectEqual(@as(usize, 3), cache.rows);
    var out: [2]u32 = undefined;
    try testing.expectError(error.NonFiniteScore, sparse.selectTopK(&.{ 1, std.math.nan(f32) }, 2, &out));
    try testing.expectError(error.NonFiniteKey, cache.appendStored(&.{ 0x3f80, 0x7fc0 }, error.NonFiniteKey));
    try testing.expectError(error.NonFiniteKey, cache.appendStored(&.{ 0x8000, 0x3f80 }, error.NonFiniteKey));
    try testing.expectEqual(@as(usize, 3), cache.rows);
    const ac: attn.Config = .{ .dtype = .f16, .aux_dtype = .f16, .dim = 1, .aux_dim = 1, .scale = 1 };
    var first_bits = [_]u16{ 0x3c00, 0x3c00 };
    var aux_bits = [_]u16{ 0x3c00, 0x7c00 };
    const p: attn.Prefix = .{ .rows = 2, .first = &first_bits, .aux = &aux_bits };
    try testing.expectError(error.NonFiniteValue, attn.Cache.initResumed(gpa, ac, 4, p));
}
