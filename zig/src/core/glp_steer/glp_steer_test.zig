const std = @import("std");
const t = std.testing;
const a = t.allocator;
const loader = @import("gguf_loader.zig");
const p = @import("project.zig");
const fixture = @import("fixture.zig");

fn refuses(expected: anyerror, options: fixture.Options) !void {
    const bytes = try fixture.make(a, options);
    defer a.free(bytes);
    try t.expectError(expected, loader.parse(a, bytes));
}

fn field(bytes: []const u8, name: []const u8) usize {
    return std.mem.indexOf(u8, bytes, name).? + name.len + 4;
}

test "GLP load: v1/v2/v3 verified digest, sorted layers, both hooks and canonical zero" {
    for ([_]u32{ 1, 2, 3 }) |spec| for ([_]bool{ false, true }) |reverse| {
        const bytes = try fixture.make(a, .{ .spec = spec, .reverse_offsets = reverse });
        defer a.free(bytes);
        const sha = field(bytes, "glp_steer.content_sha256") + 8;
        try t.expectEqualStrings("2f4843da54548f1a7d2238ef6dcbaae050c818817caf8c3744236c547a28ab40", bytes[sha..][0..64]);
        var model = try loader.parse(a, bytes);
        defer model.deinit();
        try t.expectEqual(spec, model.spec_version);
        try t.expect(model.content_verified);
        try t.expectEqual(loader.HookPoint.residual_stream_post_layer, model.hook_point);
        try t.expectEqual(@as(u32, 2), model.layers[0].index);
        try t.expectEqual(@as(u32, 7), model.layers[1].index);
        try t.expectEqualSlices(f32, &.{ 1, -0.0, 0, 0 }, model.layers[0].direction);
        try t.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(model.layers[0].direction[1])));
        try t.expectEqualSlices(f32, &.{ 0.5, -0.5, 0.5, -0.5 }, model.layers[1].direction);
    };
    const bytes = try fixture.make(a, .{ .hook = "hc_fold_pre_engram", .alpha = -0.0 });
    defer a.free(bytes);
    var model = try loader.parse(a, bytes);
    defer model.deinit();
    try t.expectEqual(loader.HookPoint.hc_fold_pre_engram, model.hook_point);
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(model.alpha)));
}

test "GLP load: optional checksum and legacy hook default, bounded unknown arrays" {
    for ([_]u32{ 1, 2 }) |spec| {
        const bytes = try fixture.make(a, .{ .spec = spec, .hook = null, .hash = false, .extra_array = true });
        defer a.free(bytes);
        var model = try loader.parse(a, bytes);
        defer model.deinit();
        try t.expect(!model.content_verified);
        try t.expectEqual(loader.HookPoint.residual_stream_post_layer, model.hook_point);
    }
    for ([_]u32{ 1, 2, 4, 16, 32, 65536 }) |alignment| {
        const bytes = try fixture.make(a, .{ .alignment = alignment, .alpha = 8 });
        defer a.free(bytes);
        var model = try loader.parse(a, bytes);
        defer model.deinit();
        try t.expectEqual(@as(f32, 8), model.alpha);
    }
}

test "GLP refusal: headers, alignment, metadata, rank and v3 hook" {
    try refuses(error.InvalidHeader, .{ .version = 2 });
    for ([_]u32{ 0, 3, 65537, 131072 }) |alignment|
        try refuses(error.InvalidAlignment, .{ .alignment = alignment });
    try refuses(error.InvalidMetadata, .{ .spec = 0 });
    try refuses(error.InvalidMetadata, .{ .spec = 4 });
    try refuses(error.InvalidMetadata, .{ .mode = "add" });
    try refuses(error.InvalidMetadata, .{ .rank = 2 });
    try refuses(error.InvalidMetadata, .{ .hook = null });
    try refuses(error.InvalidMetadata, .{ .hook = "unknown" });
    try refuses(error.InvalidMetadata, .{ .duplicate_key = true });
    const bytes = try fixture.make(a, .{});
    defer a.free(bytes);
    bytes[0] = 'X';
    try t.expectError(error.InvalidHeader, loader.parse(a, bytes));
}

test "GLP refusal: nonfinite and nonunit directions, alpha range, overlaps, duplicate layers, digest" {
    for ([_]f32{ -0.01, 8.01, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |alpha|
        try refuses(error.InvalidAlpha, .{ .alpha = alpha });
    for ([_]f32{ 0, 2, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |x| {
        var o: fixture.Options = .{};
        o.vectors[1][0] = x;
        try refuses(error.InvalidDirection, o);
    }
    try refuses(error.OverlappingTensors, .{ .overlap = true });
    try refuses(error.DuplicateLayer, .{ .ids = .{ 2, 2 } });
    try refuses(error.ContentMismatch, .{ .corrupt_hash = true });
    const bytes = try fixture.make(a, .{});
    defer a.free(bytes);
    bytes[bytes.len - 9] ^= 0x80;
    try t.expectError(error.ContentMismatch, loader.parse(a, bytes));
}

test "GLP refusal: every truncated prefix and hostile lengths, offsets, kinds, dimensions and checksums" {
    const bytes = try fixture.make(a, .{});
    defer a.free(bytes);
    for (0..bytes.len) |n| {
        if (loader.parse(a, bytes[0..n])) |value| {
            var unexpected = value;
            unexpected.deinit();
            return error.AcceptedTruncation;
        } else |_| {}
    }
    const copy = try a.dupe(u8, bytes);
    defer a.free(copy);
    const positions = [_]usize{ 8, 16, 24, field(bytes, "glp_steer.mode") };
    for (positions) |at| {
        @memcpy(copy, bytes);
        @memset(copy[at..][0..8], 0xff);
        try t.expectError(error.InvalidHeader, loader.parse(a, copy));
    }
    @memcpy(copy, bytes);
    const tensor = std.mem.indexOf(u8, copy, "direction.7").? + "direction.7".len;
    @memset(copy[tensor + 4 ..][0..8], 0xff);
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    std.mem.writeInt(u64, copy[tensor + 16 ..][0..8], std.math.maxInt(u64) - 31, .little);
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    std.mem.writeInt(u32, copy[tensor..][0..4], 2, .little);
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    std.mem.writeInt(u32, copy[tensor + 12 ..][0..4], 1, .little);
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    std.mem.writeInt(u64, copy[tensor + 16 ..][0..8], 1, .little);
    try t.expectError(error.InvalidAlignment, loader.parse(a, copy));
    @memcpy(copy, bytes);
    const sha = field(copy, "glp_steer.content_sha256");
    std.mem.writeInt(u64, copy[sha..][0..8], 63, .little);
    try t.expectError(error.InvalidMetadata, loader.parse(a, copy));
    @memcpy(copy, bytes);
    copy[sha + 8] = 'g';
    try t.expectError(error.InvalidMetadata, loader.parse(a, copy));
}

fn loadTrial(allocator: std.mem.Allocator, path: []const u8) !void {
    var model = try loader.load(allocator, t.io, path);
    defer model.deinit();
    try t.expect(model.content_verified);
}

test "GLP file: regular-file limit and all OOM sites with resizing refused leak zero bytes" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const bytes = try fixture.make(a, .{});
    defer a.free(bytes);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "steering.gguf", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(t.io, "steering.gguf", a);
    defer a.free(path);
    var growth = t.FailingAllocator.init(a, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(growth.allocator(), loadTrial, .{path});
    try t.expectEqual(growth.allocated_bytes, growth.freed_bytes);
    var fail = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
    try t.expectError(error.OutOfMemory, loader.load(fail.allocator(), t.io, path));
    try t.expectEqual(@as(usize, 0), fail.allocated_bytes);
    const directory = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(directory);
    try t.expectError(error.NotRegularFile, loader.load(a, t.io, directory));
    const file = try tmp.dir.createFile(t.io, "steering.gguf", .{});
    defer file.close(t.io);
    try file.setLength(t.io, loader.max_file_size + 1);
    try t.expectError(error.FileTooLarge, loader.load(fail.allocator(), t.io, path));
    try t.expectEqual(@as(usize, 0), fail.allocated_bytes);
    try file.setLength(t.io, loader.max_file_size);
    try t.expectError(error.OutOfMemory, loader.load(fail.allocator(), t.io, path));
}

test "GLP BF16: exhaustive inactive identity including both zeros, NaN payloads and invalid geometry" {
    const rows = try a.alloc(u16, 65536);
    defer a.free(rows);
    for (rows, 0..) |*h, i| h.* = @intCast(i);
    for ([_]f32{ 0.0, -0.0 }) |alpha| {
        try p.projectStreamsBf16(true, rows, 1, &.{}, alpha);
        try p.projectMeanFoldBf16(true, rows, &.{}, alpha);
    }
    try p.projectStreamsBf16(false, rows, 0, &.{}, std.math.nan(f32));
    try p.projectMeanFoldBf16(false, rows, &.{}, std.math.nan(f32));
    for (rows, 0..) |h, i| try t.expectEqual(@as(u16, @intCast(i)), h);
}

test "GLP BF16: nearest-even ties, subnormals, signed zero, overflow and special values" {
    const cases = [_][2]u32{
        .{ 0x3f808000, 0x3f80 }, .{ 0x3f818000, 0x3f82 }, .{ 0xbf808000, 0xbf80 },
        .{ 0xbf818000, 0xbf82 }, .{ 0x3f807fff, 0x3f80 }, .{ 0x3f808001, 0x3f81 },
        .{ 0x00008000, 0x0000 }, .{ 0x00018000, 0x0002 }, .{ 0x80008000, 0x8000 },
        .{ 0x80000000, 0x8000 }, .{ 0x7f7fffff, 0x7f80 }, .{ 0xff7fffff, 0xff80 },
        .{ 0x7f800000, 0x7f80 }, .{ 0xff800000, 0xff80 }, .{ 0x7f800001, 0x7fc0 },
    };
    for (cases) |c| try t.expectEqual(@as(u16, @intCast(c[1])), p.f32ToBf16Rne(@bitCast(c[0])));
    for (0..65536) |i| {
        const bits: u16 = @intCast(i);
        if (bits & 0x7f80 == 0x7f80 and bits & 0x7f != 0) continue;
        try t.expectEqual(bits, p.f32ToBf16Rne(p.bf16ToF32(bits)));
    }
}

fn encode(comptime n: usize, values: [n]f32) [n]u16 {
    var out: [n]u16 = undefined;
    for (&out, values) |*h, value| h.* = p.f32ToBf16Rne(value);
    return out;
}

test "GLP projection: exact orthogonality for independent non-axis streams at alpha one" {
    const d = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    var rows = encode(12, .{ 8, 4, 2, 6, -4, 8, 12, 0, 1, 3, 5, 7 });
    try p.projectStreamsBf16(true, &rows, 3, &d, 1);
    const expected = encode(12, .{ 8, 4, 2, 6, -4, 8, 12, 0, 2, 2, 6, 6 });
    try t.expectEqualSlices(u16, &expected, &rows);
    for (0..3) |s| {
        var dot: f32 = 0;
        for (d, 0..) |v, j| dot += p.bf16ToF32(rows[s * 4 + j]) * v;
        try t.expectEqual(@as(f32, 0), dot);
    }
}

test "GLP mean fold: exact common shift, zero mean dot and every inter-stream difference" {
    const d = [_]f32{ 0.5, -0.5, 0.5, -0.5 };
    const before = encode(16, .{ 2, 0, 2, 0, 4, 0, 4, 0, 6, 0, 6, 0, 8, 0, 8, 0 });
    var rows = before;
    try p.projectMeanFoldBf16(true, &rows, &d, 1);
    const expected = encode(16, .{ -0.5, 2.5, -0.5, 2.5, 1.5, 2.5, 1.5, 2.5, 3.5, 2.5, 3.5, 2.5, 5.5, 2.5, 5.5, 2.5 });
    try t.expectEqualSlices(u16, &expected, &rows);
    var mean_dot: f32 = 0;
    for (0..4) |j| {
        var sum: f32 = 0;
        for (0..4) |s| sum += p.bf16ToF32(rows[s * 4 + j]);
        mean_dot += 0.25 * sum * d[j];
        for (0..4) |s| for (0..4) |other| {
            const original = p.bf16ToF32(before[s * 4 + j]) - p.bf16ToF32(before[other * 4 + j]);
            const actual = p.bf16ToF32(rows[s * 4 + j]) - p.bf16ToF32(rows[other * 4 + j]);
            try t.expectEqual(original, actual);
        };
    }
    try t.expectEqual(@as(f32, 0), mean_dot);
}

test "GLP FP32: sequential accumulation avoids intermediate BF16 rounding and FP64 reassociation" {
    const d = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var rows = encode(8, .{ 256, 1, -256, 1, 33554432, 1, -33554432, 0 });
    try p.projectStreamsBf16(true, &rows, 2, &d, 1);
    const expected = encode(8, .{ 256, 0.5, -256, 0.5, 33554432, 1, -33554432, 0 });
    try t.expectEqualSlices(u16, &expected, &rows);
}

test "GLP projection: alpha scaling and invalid active geometry refuse before mutation" {
    const before = encode(4, .{ 4, 2, -2, 8 });
    for ([_]f32{ 0.5, 2, 8 }) |alpha| {
        var row = before;
        try p.projectStreamsBf16(true, &row, 1, &.{ 1, 0, 0, 0 }, alpha);
        const expected = encode(4, .{ 4 - alpha * 4, 2, -2, 8 });
        try t.expectEqualSlices(u16, &expected, &row);
    }
    var row = before;
    try t.expectError(error.InvalidShape, p.projectStreamsBf16(true, &row, 2, &.{ 1, 0, 0, 0 }, 1));
    try t.expectError(error.InvalidShape, p.projectStreamsBf16(true, &row, 1, &.{}, 1));
    try t.expectError(error.InvalidShape, p.projectMeanFoldBf16(true, &row, &.{ 1, 0 }, 1));
    try t.expectError(error.InvalidAlpha, p.projectMeanFoldBf16(true, &row, &.{1}, std.math.nan(f32)));
    try t.expectEqualSlices(u16, &before, &row);
}

test "GLP rounding limit: the common FP32 shift cannot preserve all rounded BF16 differences" {
    var rows = encode(4, .{ 256, 1, 1, 1 });
    try p.projectMeanFoldBf16(true, &rows, &.{1}, 1);
    const expected = encode(4, .{ 191, -63.75, -63.75, -63.75 });
    try t.expectEqualSlices(u16, &expected, &rows);
    try t.expectEqual(@as(f32, 254.75), p.bf16ToF32(rows[0]) - p.bf16ToF32(rows[1]));
}

test "GLP rounding limit: exact FP32 orthogonality can leave a nonzero BF16 dot" {
    var rows = encode(4, .{ 1.203125, 3.40625, 5.59375, 7.8125 });
    try p.projectStreamsBf16(true, &rows, 1, &.{ 0.5, 0.5, 0.5, 0.5 }, 1);
    const expected = encode(4, .{ -3.296875, -1.09375, 1.09375, 3.3125 });
    try t.expectEqualSlices(u16, &expected, &rows);
    var dot: f32 = 0;
    for (rows) |h| dot += p.bf16ToF32(h) * 0.5;
    try t.expectEqual(@as(f32, 0.0078125), dot);
}

test "GLP mean fold: mean accumulation remains FP32 until final BF16 rounding" {
    var rows = encode(4, .{ 256, 1, -256, 1 });
    try p.projectMeanFoldBf16(true, &rows, &.{1}, 1);
    const expected = encode(4, .{ 256, 0.5, -256, 0.5 });
    try t.expectEqualSlices(u16, &expected, &rows);
}

test "GLP admission: norm tolerance preserves original bits and malformed tensor geometry refuses" {
    var options: fixture.Options = .{};
    options.vectors[1][0] = 1.0004;
    const bytes = try fixture.make(a, options);
    defer a.free(bytes);
    var model = try loader.parse(a, bytes);
    defer model.deinit();
    try t.expectEqual(options.vectors[1][0], model.layers[0].direction[0]);
    options.vectors[1][0] = 1.001;
    try refuses(error.InvalidDirection, options);
    const copy = try a.dupe(u8, bytes);
    defer a.free(copy);
    const tensor = std.mem.indexOf(u8, bytes, "direction.7").? + "direction.7".len;
    std.mem.writeInt(u64, copy[tensor + 4 ..][0..8], 0, .little);
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    copy[tensor - 1] = 'x';
    try t.expectError(error.InvalidTensor, loader.parse(a, copy));
    @memcpy(copy, bytes);
    std.mem.writeInt(u32, copy[field(copy, "glp_steer.rank") - 4 ..][0..4], 6, .little);
    try t.expectError(error.InvalidMetadata, loader.parse(a, copy));
}

test "GLP byte mutations: deterministic malformed snapshots never escape cleanup" {
    const bytes = try fixture.make(a, .{ .extra_array = true });
    defer a.free(bytes);
    const copy = try a.dupe(u8, bytes);
    defer a.free(copy);
    for (0..bytes.len) |i| {
        @memcpy(copy, bytes);
        copy[i] ^= 0xff;
        if (loader.parse(a, copy)) |value| {
            var model = value;
            defer model.deinit();
            try t.expect(model.content_verified);
        } else |_| {}
    }
}
