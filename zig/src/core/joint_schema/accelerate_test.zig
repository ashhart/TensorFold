//! Standalone macOS check linking Accelerate. The ordinary reference tests remain framework-free.
//! zig test -framework Accelerate -lc --dep core -Mroot=zig/src/core/joint_schema/accelerate_test.zig --dep sys --dep bf16_round -Mcore=zig/src/core/root.zig -Mbf16_round=zig/src/core/bf16_round.zig -Msys=zig/src/platform/sys.zig
const std = @import("std");
const schema = @import("core").joint_schema;
const tiny = schema.tiny;

test "Clef-2 Accelerate: tiny head matches torch BF16, repeated records and invalid spans" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tiny.write(a, io, tmp.dir, tiny.cfg, .none);
    var why: schema.Problem = .{};
    var hd = try schema.load.open(gpa, io, try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path}), &why);
    defer hd.close(io);
    const table: schema.reference.Table = .{ .bytes = try tiny.table(a), .rows = tiny.vocab };
    const hidden = try a.alloc(u16, tiny.rows * tiny.cfg.hidden_size);
    for (hidden, try tiny.hidden(a)) |*v, src| v.* = tiny.bits(src);
    var rec: schema.reference.Record = .{
        .ids = try tiny.ids(a),
        .question_spans = &.{ .{ 5, 9 }, .{ 20, 23 }, .{ 31, 35 } },
        .question_types = &.{ 0, 1, 2 },
        .option_spans = &.{ .{ 12, 15 }, .{ 15, 19 }, .{ 24, 26 }, .{ 26, 29 }, .{ 29, 30 }, .{ 36, 38 }, .{ 38, 40 }, .{ 40, 42 }, .{ 42, 45 } },
        .option_question = &.{ 0, 0, 1, 1, 1, 2, 2, 2, 2 },
    };
    var result: [9]u16 = undefined;
    try schema.accelerate.forward(gpa, &hd.weights, hidden, rec, table, &result);
    const doc = try std.json.parseFromSliceLeaky(std.json.Value, a, tiny.fixture, .{});
    // Same absolute bound as reference_test.zig, four BF16 steps at the largest logit.
    var top: f64 = 0;
    for (doc.object.get("fp64").?.array.items) |value| top = @max(top, @abs(value.float));
    const step = std.math.ldexp(@as(f64, 1), std.math.frexp(top).exponent - 8);
    for (result, doc.object.get("bf16").?.array.items) |got, want| {
        const actual: f32 = @bitCast(@as(u32, got) << 16);
        const expected: f32 = @bitCast(@as(u32, @intCast(want.integer)) << 16);
        try std.testing.expect(@abs(actual - expected) <= 4 * step);
    }
    const scores = try schema.reference.logits(.{ .a = a, .mode = .bf16 }, &hd.weights, try tiny.hidden(a), rec, table);
    for (result, scores) |got, score| try std.testing.expectEqual(tiny.bits(score), got);
    var repeat: [9]u16 = undefined;
    try schema.accelerate.forward(gpa, &hd.weights, hidden, rec, table, &repeat);
    try std.testing.expectEqualSlices(u16, &result, &repeat);

    // Cross the 256-row projection boundary with a partial final tile.
    const long_rows = 257;
    const ids = try a.alloc(u32, long_rows);
    const wide = try a.alloc(f64, long_rows * tiny.cfg.hidden_size);
    const input = try a.alloc(u16, wide.len);
    const base = try tiny.hidden(a);
    for (ids, 0..) |*id, i| id.* = rec.ids[i % rec.ids.len];
    for (wide, input, 0..) |*dst, *bits, i| {
        dst.* = base[i % base.len];
        bits.* = tiny.bits(dst.*);
    }
    var long_rec = rec;
    long_rec.ids = ids;
    long_rec.question_spans = &.{ .{ 5, 9 }, .{ 20, 23 }, .{ 255, 257 } };
    const oracle = try schema.reference.logits(.{ .a = a, .mode = .bf16 }, &hd.weights, wide, long_rec, table);
    try schema.accelerate.forward(gpa, &hd.weights, input, long_rec, table, &repeat);
    for (repeat, oracle) |got, score| try std.testing.expectEqual(tiny.bits(score), got);

    rec.question_spans = &.{ .{ 5, 9 }, .{ 20, 23 }, .{ 31, 49 } };
    try std.testing.expectError(error.InvalidReadout, schema.accelerate.forward(gpa, &hd.weights, hidden, rec, table, &repeat));
}
