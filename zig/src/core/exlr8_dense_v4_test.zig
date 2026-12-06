//! Dense additions: independent Zig values against the actual shared device header, with planted invalid payloads.
const std = @import("std");
const d = @import("exlr8_dense.zig");
const f = @import("exlr8_fixture.zig");
const pack = @import("exlr8_pack.zig");
const xxh = @import("xxhash64.zig");
extern fn tf_exlr8_v4_host_dense(bytes: [*]const u8, format: c_uint, outs: c_uint, ins: c_uint, w: u64, s: u64, tag: c_uint, out: [*]f32) void;
const a = std.testing.allocator;
test "EXLR8 dense v4: int8 groups and FP8 b32 match shared GPU decode on both sharding sides" {
    if (comptime @hasField(d.Format, "int8")) try grouped() else return error.MissingExlr8DenseV4;
}
fn grouped() !void {
    for ([_]d.Side{ .output, .input }) |side| for ([_]u8{ 16, 32, 64, 128 }) |group| {
        var q: [128 * 128]u8 = undefined;
        for (&q, 0..) |*v, i| v.* = @bitCast(@as(i8, @intCast(@as(i16, @intCast(i % 255)) - 127)));
        var scales: [128 * 8]f16 = @splat(0.25);
        const m: d.Matrix = .{ .record = .{ .format = .int8, .out = 128, .in = 128, .k = 0, .side = side, .channels = 128, .rotation = 0, .solve = 1, .group = group }, .data = .{ tensor("I8", if (side == .input) &.{ 1, 128, 128 } else &.{ 128, 128 }, &q), tensor("F16", if (side == .input) &.{ 1, 128, 128 / @as(usize, group) } else &.{ 128, 128 / @as(usize, group) }, std.mem.sliceAsBytes(scales[0 .. 128 * 128 / @as(usize, group)])), undefined }, .checksum = null };
        try m.check();
        try parity(m);
        q[17] = 128;
        try std.testing.expectError(error.BadExlr8Int8Code, m.check());
        q[17] = 0;
        scales[0] = std.math.inf(f16);
        try std.testing.expectError(error.BadExlr8Int8Scale, m.check());
        scales[0] = -1;
        try std.testing.expectError(error.BadExlr8Int8Scale, m.check());
    };
    for ([_]d.Side{ .output, .input }) |side| {
        var q: [128 * 256]u8 = undefined;
        for (&q, 0..) |*v, i| v.* = @intCast(i % 126);
        var scales: [4 * 8]u8 = @splat(127);
        scales[0] = 0;
        scales[1] = 255;
        const m: d.Matrix = .{ .record = .{ .format = .fp8_b32, .out = 128, .in = 256, .k = 0, .side = side, .channels = 128, .rotation = 0, .solve = 0 }, .data = .{ tensor("U8", if (side == .input) &.{ 2, 128, 128 } else &.{ 128, 256 }, &q), tensor("U8", if (side == .input) &.{ 2, 4, 4 } else &.{ 4, 8 }, &scales), undefined }, .checksum = null };
        try m.check();
        try parity(m);
    }
}
test "EXLR8 MXFP8: exponent zero and tiny values retain FP32 weights in GPU decode and prompt packing" {
    const q: [128 * 256]u8 = @splat(1);
    var scales: [128 * 8]u8 = @splat(127);
    scales[0] = 0;
    scales[1] = 1;
    scales[2] = 2;
    scales[3] = 255;
    const m: d.Matrix = .{ .record = .{ .format = .mxfp8, .out = 128, .in = 256, .k = 0, .side = .output, .channels = 128, .rotation = 0, .solve = 0 }, .data = .{ tensor("U8", &.{ 128, 256 }, &q), tensor("U8", &.{ 128, 8 }, &scales), undefined }, .checksum = null };
    try m.check();
    var edge: [256]f32 = undefined;
    try m.rows(0, 1, &edge);
    try std.testing.expectEqual(@as(f32, 0x1p119), edge[96]);
    try parity(m);
}

fn tensor(dtype: []const u8, shape: []const usize, bytes: []const u8) @import("safetensors.zig").Tensor {
    var t: @import("safetensors.zig").Tensor = .{ .dtype = @import("safetensors.zig").DType.parse(dtype).?, .rank = @intCast(shape.len), .shape = @splat(1), .bytes = bytes };
    @memcpy(t.shape[0..shape.len], shape);
    return t;
}
fn parity(m: d.Matrix) !void {
    var p = pack.Pack.init(a);
    defer p.deinit();
    const linear = try p.linear(m, .{ 0, m.record.out }, .{ 0, m.record.in });
    const job = p.dense_jobs.items[linear.rows.job];
    const want = try a.alloc(f32, m.record.out * m.record.in);
    defer a.free(want);
    const got = try a.alloc(f32, want.len);
    defer a.free(got);
    try m.rows(0, m.record.out, want);
    tf_exlr8_v4_host_dense(p.bytes.items.ptr, job.format, job.outs, job.ins, job.w, job.s, job.pad0, got.ptr);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
}
test "EXLR8 dense v4: strict descriptions, legacy agreement, codebooks and exact row trellis" {
    if (comptime @hasDecl(d.Matrix, "fromView")) try descriptions() else return error.MissingExlr8Descriptions;
}
fn descriptions() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const rec = try f.record(gpa, .{ 9, 1, 256, -3, 1, 1, 0, 0 });
    var bytes: [48]u8 = undefined;
    for (&bytes, 0..) |*v, i| v.* = @truncate(37 * i + 11);
    const su: [256]f16 = @splat(1);
    const sv: [1]f16 = .{0.5};
    var hash = xxh.Hasher.init(0);
    hash.update(&bytes);
    hash.update(std.mem.sliceAsBytes(&sv));
    hash.update(std.mem.sliceAsBytes(&su));
    const sum: [1]u64 = .{hash.final()};
    const items = [_]f.Item{ .{ .name = "table.record", .dtype = "I64", .shape = &.{8}, .bytes = rec }, .{ .name = "table.rows.pmul1x-f16", .dtype = "U8", .shape = &.{ 1, 48 }, .bytes = &bytes }, .{ .name = "table.suh", .dtype = "F16", .shape = &.{256}, .bytes = std.mem.sliceAsBytes(&su) }, .{ .name = "table.svh", .dtype = "F16", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&sv) }, .{ .name = "table.checksum", .dtype = "U64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&sum) } };
    const desc = "{\"table\":{\"format\":\"row-trellis k1p5\",\"side\":\"out\",\"unit\":1,\"solve\":\"rtn\"}}";
    var view = try f.view(gpa, .{ .format = "exlr8-v4", .matrices = desc, .codebooks = "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16" }, &items);
    const m = try d.Matrix.fromView(view, gpa, "table");
    try std.testing.expect(try m.verify());
    try parity(m);
    try view.meta.put(gpa, "matrices", .{ .string = try std.mem.replaceOwned(u8, gpa, desc, "k1p5", "k2") });
    try std.testing.expectError(error.Exlr8LegacyDisagreement, d.Matrix.fromView(view, gpa, "table"));
    try view.meta.put(gpa, "matrices", .{ .string = try std.mem.replaceOwned(u8, gpa, desc, "\"solve\"", "\"unknown\"") });
    try std.testing.expectError(error.UnsupportedExlr8DescriptionKey, d.Matrix.fromView(view, gpa, "table"));
    try view.meta.put(gpa, "matrices", .{ .string = "{}" });
    try std.testing.expectError(error.MissingExlr8Description, d.Matrix.fromView(view, gpa, "table"));
}
test "EXLR8 dense files: multi-width selection binds shape and split records preserve row ranges" {
    if (comptime @hasDecl(d, "files")) try files() else return error.MissingExlr8DenseWidthSelection;
}
fn files() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const rec = try f.record(gpa, .{ 6, 300, 128, 0, 0, 0, 0, 0 });
    const data: [128 * 128]u16 = @splat(0x3f80);
    const sum: [1]u64 = .{xxh.hash(0, std.mem.sliceAsBytes(&data))};
    const view = try f.view(gpa, .{ .format = "exlr8-v4", .rows = "128-256", .parts = "3" }, &.{
        .{ .name = "table.record", .dtype = "I64", .shape = &.{8}, .bytes = rec },
        .{ .name = "table.bf16", .dtype = "BF16", .shape = &.{ 128, 128 }, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "table.checksum", .dtype = "U64", .shape = &.{1}, .bytes = std.mem.sliceAsBytes(&sum) },
    });
    const split = try d.files.Split.fromView(view, gpa, "table");
    try std.testing.expectEqual(@as(usize, 300), split.full.out);
    try std.testing.expectEqual(@as(usize, 128), split.first);
    try std.testing.expect(try split.matrix.verify());
    var checked_pack = pack.Pack.init(a);
    defer checked_pack.deinit();
    _ = try checked_pack.linear(split.matrix, .{ 0, 128 }, .{ 0, 128 });
    @constCast(split.matrix.checksum.?.bytes)[0] ^= 1;
    try std.testing.expectError(error.Exlr8ChecksumMismatch, checked_pack.linear(split.matrix, .{ 0, 128 }, .{ 0, 128 }));
    const scales: [128]f16 = @splat(1);
    var items: std.ArrayList(f.Item) = .empty;
    for ([_]u8{ 2, 3 }) |k| {
        const r = try f.record(gpa, .{ 1, 128, 128, k, 1, 128, 0, 0 });
        const bytes = try gpa.alloc(u8, 2048 * @as(usize, k));
        @memset(bytes, 0);
        for ([_][]const u8{ "record", "trellis", "suh", "svh" }, 0..) |suffix, index| {
            try items.append(gpa, .{ .name = try std.fmt.allocPrint(gpa, "m.k{d}.{s}", .{ k, suffix }), .dtype = if (index == 0) "I64" else if (index == 1) "U8" else "F16", .shape = if (index == 0) &.{8} else if (index == 1) try gpa.dupe(usize, &.{ 1, bytes.len }) else &.{128}, .bytes = if (index == 0) r else if (index == 1) bytes else std.mem.sliceAsBytes(&scales) });
        }
    }
    const widths = try f.view(gpa, .{ .format = "exlr8-v2" }, items.items);
    const document = try @import("exlr8_manifest.zig").Document.parse(gpa, "{\"format\":\"exlr8-v2-manifest\",\"name\":\"bit\",\"layers\":{},\"dense\":{\"0\":{\"m\":3}}}");
    try std.testing.expectEqual(@as(u8, 3), (try d.files.selected(widths, gpa, "m", document, 0)).record.k);
    try std.testing.expectError(error.MissingExlr8DenseWidth, d.files.selected(widths, gpa, "m", document, 1));
}
test "EXLR8 dense v4: int8 groups and FP8 b32 with a partial final input chunk pack and decode exactly" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    for ([_]usize{ 16, 32, 64, 144 }) |in| for ([_]usize{ 1, 3, 129 }) |out| for ([_]u8{ 16, 32, 64 }) |group| {
        if (in % group != 0) continue;
        const q = try gpa.alloc(u8, out * in);
        for (q, 0..) |*v, i| v.* = @bitCast(@as(i8, @intCast(@as(i16, @intCast(i * 7 % 253)) - 126)));
        // the last input of every row is nonzero, so a dropped tail changes the decode
        for (0..out) |o| q[o * in + in - 1] = 0x75;
        const scales = try gpa.alloc(f16, out * in / group);
        for (scales, 0..) |*v, i| v.* = @as(f16, 0.015625) * @as(f16, @floatFromInt(i % 9 + 1));
        const m: d.Matrix = .{ .record = .{ .format = .int8, .out = out, .in = in, .k = 0, .side = .output, .channels = 128, .rotation = 0, .solve = 0, .group = group }, .data = .{ tensor("I8", &.{ out, in }, q), tensor("F16", &.{ out, in / group }, std.mem.sliceAsBytes(scales)), undefined }, .checksum = null };
        try m.check();
        try lastInput(m);
        try parity(m);
        q[out * in - 1] = 128;
        try std.testing.expectError(error.BadExlr8Int8Code, m.check());
        q[out * in - 1] = 0x75;
        scales[scales.len - 1] = -1;
        try std.testing.expectError(error.BadExlr8Int8Scale, m.check());
    };
    for ([_]usize{ 1, 31, 32, 33, 129 }) |in| for ([_]usize{ 1, 3, 129 }) |out| {
        const q = try gpa.alloc(u8, out * in);
        for (q, 0..) |*v, i| v.* = @intCast(i * 5 % 126);
        for (0..out) |o| q[o * in + in - 1] = 0x41;
        const e8 = try gpa.alloc(u8, (out + 31) / 32 * ((in + 31) / 32));
        for (e8, 0..) |*v, i| v.* = @intCast(124 + i % 7);
        const m: d.Matrix = .{ .record = .{ .format = .fp8_b32, .out = out, .in = in, .k = 0, .side = .replicated, .channels = 0, .rotation = 0, .solve = 0 }, .data = .{ tensor("U8", &.{ out, in }, q), tensor("U8", &.{ (out + 31) / 32, (in + 31) / 32 }, e8), undefined }, .checksum = null };
        try m.check();
        try lastInput(m);
        try parity(m);
        if (out > 32) {
            // an output slice that starts on a scale row keeps the same tail
            var p = pack.Pack.init(a);
            defer p.deinit();
            const job = p.dense_jobs.items[(try p.linear(m, .{ 32, out }, .{ 0, in })).rows.job];
            const want = try gpa.alloc(f32, (out - 32) * in);
            const got = try gpa.alloc(f32, want.len);
            try m.rows(32, out - 32, want);
            tf_exlr8_v4_host_dense(p.bytes.items.ptr, job.format, job.outs, job.ins, job.w, job.s, job.pad0, got.ptr);
            try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want), std.mem.sliceAsBytes(got));
        }
    };
}
fn lastInput(m: d.Matrix) !void {
    var row: [144]f32 = undefined;
    for (0..m.record.out) |o| {
        try m.rows(o, 1, row[0..m.record.in]);
        try std.testing.expect(row[m.record.in - 1] != 0);
    }
}
