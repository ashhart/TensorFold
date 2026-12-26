const std = @import("std");
const t = std.testing;
const c = @import("codec.zig");
const ue = @import("ue8m0.zig");
const Mode = c.RowEncoding;

fn expectedMode(row: []const u8) Mode {
    if (std.mem.indexOfScalar(u8, row, 255) != null) return .raw;
    const span = std.mem.max(u8, row) - std.mem.min(u8, row);
    if (span == 0) return .const_fill;
    if (span == 1) return .delta_1bit;
    if (span <= 3) return .delta_2bit;
    return .raw;
}

fn roundTrip(row: []const u8, mode: Mode) !void {
    var storage: [c.max_row_len + 3]u8 = undefined;
    var decoded: [c.max_row_len + 2]u8 = undefined;
    const size: usize = switch (mode) {
        .const_fill => 2,
        .delta_1bit => 2 + (row.len + 7) / 8,
        .delta_2bit => 2 + (row.len + 3) / 4,
        .raw => 1 + row.len,
    };
    storage[0] = 0xa5;
    storage[size + 1] = 0xa5;
    decoded[0] = 0x5a;
    decoded[row.len + 1] = 0x5a;
    const encoded = try c.encodeRow(row, storage[1 .. size + 1]);
    try t.expectEqual(size, try c.encodedSize(row));
    try t.expectEqual(size, encoded.len);
    try t.expectEqual(@backingInt(mode), encoded[0]);
    try c.decodeRow(encoded, decoded[1 .. row.len + 1]);
    try t.expect(std.mem.eql(u8, row, decoded[1 .. row.len + 1]));
    try t.expectEqual(@as(u8, 0xa5), storage[0]);
    try t.expectEqual(@as(u8, 0xa5), storage[size + 1]);
    try t.expectEqual(@as(u8, 0x5a), decoded[0]);
    try t.expectEqual(@as(u8, 0x5a), decoded[row.len + 1]);
}

test "UE8M0: all finite bytes are exact powers of two, including subnormal zero exponent" {
    try t.expectEqual(@as(u32, 0x00400000), @as(u32, @bitCast(ue.decodeF32(0))));
    try t.expectEqual(@as(u32, 0x00800000), @as(u32, @bitCast(ue.decodeF32(1))));
    try t.expectEqual(@as(u32, 0x3f800000), @as(u32, @bitCast(ue.decodeF32(127))));
    try t.expectEqual(@as(u32, 0x7f000000), @as(u32, @bitCast(ue.decodeF32(254))));
    for (0..255) |i| {
        const reference = std.math.ldexp(@as(f32, 1.0), @as(i32, @intCast(i)) - 127);
        try t.expectEqual(@as(u32, @bitCast(reference)), @as(u32, @bitCast(ue.decodeF32(@intCast(i)))));
        try t.expect(!ue.isSentinel(@intCast(i)));
    }
    try t.expect(ue.isSentinel(255));
    try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(ue.decodeF32(255))));
}

test "UE8M0 codec: exhaustive single bytes and all 65536 pairs" {
    for (0..256) |a| {
        const single = [_]u8{@intCast(a)};
        try roundTrip(&single, if (a == 255) .raw else .const_fill);
        for (0..256) |b| {
            const pair = [_]u8{ @intCast(a), @intCast(b) };
            try roundTrip(&pair, expectedMode(&pair));
        }
    }
}

test "UE8M0 codec: every base and span at row and packing boundaries" {
    var row: [c.max_row_len]u8 = undefined;
    for ([_]usize{ 1, 7, 8, 9, 160, 256, 1024, 4096 }) |n| {
        for (0..255) |base| {
            for (0..4) |span| {
                if (base + span >= 255) continue;
                for (row[0..n], 0..) |*value, i| value.* = @intCast(base + i % (span + 1));
                try roundTrip(row[0..n], expectedMode(row[0..n]));
            }
        }
        for (row[0..n], 0..) |*value, i| value.* = @truncate(i * 37);
        try roundTrip(row[0..n], expectedMode(row[0..n]));
        for (0..n) |sentinel_at| {
            @memset(row[0..n], 251);
            row[sentinel_at] = 255;
            try roundTrip(row[0..n], .raw);
        }
    }
}

test "UE8M0 codec: exhaustive four-symbol patterns through seven elements at both exponent edges" {
    var row: [7]u8 = undefined;
    for ([_]u8{ 0, 125, 251 }) |base| {
        for (1..8) |n| {
            const count = @as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(2 * n));
            for (0..count) |pattern| {
                var rest = pattern;
                for (row[0..n]) |*value| {
                    value.* = base + @as(u8, @intCast(rest & 3));
                    rest >>= 2;
                }
                try roundTrip(row[0..n], expectedMode(row[0..n]));
            }
        }
    }
}

test "UE8M0 codec: every supported row length preserves all four encodings and tails" {
    var row: [c.max_row_len]u8 = undefined;
    for (1..c.max_row_len + 1) |n| {
        for (0..5) |span| {
            for (row[0..n], 0..) |*value, i| value.* = @intCast(50 + i % (span + 1));
            try roundTrip(row[0..n], expectedMode(row[0..n]));
        }
    }
}

test "UE8M0 codec: independent wire bytes establish mode values and low-bit-first ordering" {
    var storage: [16]u8 = undefined;
    try t.expectEqualSlices(u8, &.{ 0, 0 }, try c.encodeRow(&.{ 0, 0, 0 }, &storage));
    try t.expectEqualSlices(u8, &.{ 1, 10, 0x96, 1 }, try c.encodeRow(&.{ 10, 11, 11, 10, 11, 10, 10, 11, 11 }, &storage));
    try t.expectEqualSlices(u8, &.{ 2, 251, 0xe4, 1 }, try c.encodeRow(&.{ 251, 252, 253, 254, 252 }, &storage));
    try t.expectEqualSlices(u8, &.{ 3, 0, 255, 254 }, try c.encodeRow(&.{ 0, 255, 254 }, &storage));
    var decoded: [5]u8 = undefined;
    try c.decodeRow(&.{ 2, 0, 0xe4, 1 }, &decoded);
    try t.expectEqualSlices(u8, &.{ 0, 1, 2, 3, 1 }, &decoded);
}

test "UE8M0 codec: N160 byte sizes and signed raw expansion telemetry" {
    var row: [160]u8 = undefined;
    for ([_]usize{ 0, 1, 3, 4 }, [_]usize{ 2, 22, 42, 161 }, [_]i32{ 9875, 8625, 7375, -62 }) |span, size, bps| {
        for (&row, 0..) |*value, i| value.* = @intCast(120 + i % (span + 1));
        var matrix = try c.packMatrix(t.allocator, &row, row.len);
        defer matrix.deinit();
        try t.expectEqual(size, matrix.data.len);
        try t.expectEqual(size, matrix.telemetry.packed_bytes);
        try t.expectEqual(bps, matrix.telemetry.savings_bps);
        try t.expectEqual(@as(usize, 2 * @sizeOf(usize)), matrix.telemetry.index_bytes);
    }
    var sentinel = try c.packMatrix(t.allocator, &.{255}, 1);
    defer sentinel.deinit();
    try t.expectEqual(@as(i32, -10000), sentinel.telemetry.savings_bps);
}

test "UE8M0 codec: synthetic expert-like rows exceed eighty percent including the row index" {
    var input: [128 * 160]u8 = undefined;
    for (0..128) |i| {
        const span: usize = if (i % 8 == 0) 0 else if (i % 8 == 7) 3 else 1;
        for (input[i * 160 ..][0..160], 0..) |*value, j| value.* = @intCast(112 + i % 24 + j % (span + 1));
    }
    var matrix = try c.packMatrix(t.allocator, &input, 160);
    defer matrix.deinit();
    try t.expectEqual(@as(usize, 20480), matrix.telemetry.raw_bytes);
    try t.expectEqual(@as(usize, 2816), matrix.telemetry.packed_bytes);
    try t.expectEqual(@as(i32, 8625), matrix.telemetry.savings_bps);
    try t.expectEqual([4]usize{ 16, 96, 16, 0 }, matrix.telemetry.mode_histogram);
    try t.expect((matrix.telemetry.packed_bytes + matrix.telemetry.index_bytes) * 5 < input.len);
    var decoded: [160]u8 = undefined;
    for (0..128) |j| {
        const i = 127 - j;
        try c.unpackRow(&matrix, i, &decoded);
        try t.expect(std.mem.eql(u8, input[i * 160 ..][0..160], &decoded));
    }
}

fn rejected(expected: c.Error, encoded: []const u8, n: usize) !void {
    var output: [c.max_row_len]u8 = @splat(0xa5);
    try t.expectError(expected, c.decodeRow(encoded, output[0..n]));
    for (output) |value| try t.expectEqual(@as(u8, 0xa5), value);
}

test "UE8M0 codec: every truncation and trailing byte of every mode fails before output" {
    var row: [9]u8 = undefined;
    var storage: [16]u8 = undefined;
    for ([_]usize{ 0, 1, 3, 4 }) |span| {
        for (&row, 0..) |*value, i| value.* = @intCast(120 + i % (span + 1));
        const encoded = try c.encodeRow(&row, &storage);
        for (0..encoded.len) |length| try rejected(error.Truncated, encoded[0..length], row.len);
        storage[encoded.len] = 0;
        try rejected(error.TrailingData, storage[0 .. encoded.len + 1], row.len);
    }
}

test "UE8M0 codec: unknown modes, illegal bases, delta overflow and nonzero padding fail closed" {
    for (4..256) |mode| try rejected(error.UnknownMode, &.{ @intCast(mode), 0, 0 }, 7);
    try rejected(error.InvalidBase, &.{ 0, 255 }, 7);
    try rejected(error.InvalidBase, &.{ 1, 255, 0 }, 7);
    try rejected(error.InvalidBase, &.{ 2, 255, 0, 0 }, 7);
    try rejected(error.InvalidDelta, &.{ 1, 254, 0x40 }, 7);
    try rejected(error.InvalidDelta, &.{ 2, 254, 0, 0x10 }, 7);
    try rejected(error.InvalidDelta, &.{ 2, 253, 0, 0x30 }, 7);
    try rejected(error.InvalidDelta, &.{ 2, 252, 0, 0x30 }, 7);
    try rejected(error.InvalidPadding, &.{ 1, 0, 0x80 }, 7);
    try rejected(error.InvalidPadding, &.{ 2, 0, 0, 0x40 }, 7);
    try rejected(error.InvalidPadding, &.{ 1, 0, 0, 0x02 }, 9);
    try rejected(error.InvalidPadding, &.{ 2, 0, 0, 0, 0x04 }, 9);
}

test "UE8M0 codec: row dimensions, capacities and aliases are refused without writes" {
    var output: [4097]u8 = @splat(0xa5);
    const before = output;
    try t.expectError(error.InvalidRowLength, c.encodeRow(&.{}, &output));
    try t.expectError(error.InvalidRowLength, c.encodeRow(&output, &output));
    try t.expectError(error.InvalidRowLength, c.decodeRow(&.{}, output[0..0]));
    try t.expectError(error.InvalidRowLength, c.decodeRow(&.{}, &output));
    try t.expectError(error.BufferTooSmall, c.encodeRow(&.{ 0, 1, 2, 3 }, output[0..2]));
    try t.expectError(error.BufferTooSmall, c.encodeRow(&.{ 0, 255 }, output[0..2]));
    try t.expectError(error.AliasedBuffers, c.encodeRow(output[0..7], output[1..]));
    try t.expectError(error.AliasedBuffers, c.encodeRow(output[1..8], &output));
    try t.expectEqualSlices(u8, &before, &output);
    var alias = [_]u8{ 3, 7, 8, 9, 0 };
    const alias_before = alias;
    try t.expectError(error.AliasedBuffers, c.decodeRow(alias[0..4], alias[1..4]));
    try t.expectEqualSlices(u8, &alias_before, &alias);
}

test "UE8M0 codec: indexed mixed rows, empty matrices and corrupt tables" {
    const input = [_]u8{ 9, 9, 9, 9, 0, 1, 0, 1, 251, 252, 253, 254, 255, 0, 254, 5 };
    var matrix = try c.packMatrix(t.allocator, &input, 4);
    defer matrix.deinit();
    try t.expectEqual([4]usize{ 1, 1, 1, 1 }, matrix.telemetry.mode_histogram);
    try t.expectEqualSlices(usize, &.{ 0, 2, 5, 8, 13 }, matrix.row_offsets);
    var output: [4]u8 = @splat(0xa5);
    for (0..4) |i| {
        try matrix.unpackRow(i, &output);
        try t.expect(std.mem.eql(u8, input[i * 4 ..][0..4], &output));
    }
    @memset(&output, 0xa5);
    try t.expectError(error.InvalidRowIndex, matrix.unpackRow(4, &output));
    try t.expectError(error.InvalidRowIndex, matrix.unpackRow(std.math.maxInt(usize), &output));
    try t.expectError(error.BufferSizeMismatch, matrix.unpackRow(0, output[0..3]));
    try t.expectError(error.AliasedBuffers, matrix.unpackRow(0, @constCast(matrix.data[0..4])));
    try t.expectError(error.AliasedBuffers, matrix.unpackRow(0, @constCast(std.mem.sliceAsBytes(matrix.row_offsets)[0..4])));
    var bad = matrix;
    for ([_][]const usize{ &.{}, &.{ 1, 13 }, &.{ 0, 12 }, &.{ 0, 14, 13 }, &.{ 0, 0, 13 } }) |table| {
        bad.row_offsets = table;
        try t.expectError(error.InvalidRowTable, bad.unpackRow(0, &output));
    }
    bad.row_offsets = &.{ 0, 2, 1, 13 };
    try t.expectError(error.InvalidRowTable, bad.unpackRow(1, &output));
    bad.row_offsets = &.{ 0, 3, 13 };
    try t.expectError(error.TrailingData, bad.unpackRow(0, &output));
    try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5, 0xa5, 0xa5 }, &output);
    var empty = try c.packMatrix(t.allocator, &.{}, 160);
    defer empty.deinit();
    try t.expectEqual(@as(usize, 0), empty.data.len);
    try t.expectEqualSlices(usize, &.{0}, empty.row_offsets);
    try t.expectEqual(@as(i32, 0), empty.telemetry.savings_bps);
    var empty_output: [160]u8 = undefined;
    try t.expectError(error.InvalidRowIndex, empty.unpackRow(0, &empty_output));
}

fn allocationTrial(allocator: std.mem.Allocator) !void {
    var input: [32 * 160]u8 = undefined;
    for (&input, 0..) |*value, i| value.* = @truncate(i * 31);
    var matrix = try c.packMatrix(allocator, &input, 160);
    defer matrix.deinit();
    var output: [160]u8 = undefined;
    for (0..32) |i| {
        try matrix.unpackRow(i, &output);
        try t.expect(std.mem.eql(u8, input[i * 160 ..][0..160], &output));
    }
}

test "UE8M0 codec: every allocation failure with resizing refused balances ownership" {
    var growth = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
    try t.checkAllAllocationFailures(growth.allocator(), allocationTrial, .{});
    try t.expectEqual(growth.allocated_bytes, growth.freed_bytes);
    for (0..3) |fail_index| {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_index, .resize_fail_index = 0 });
        if (fail_index < 2) {
            try t.expectError(error.OutOfMemory, allocationTrial(failing.allocator()));
            try t.expect(failing.has_induced_failure);
        } else {
            try allocationTrial(failing.allocator());
        }
        try t.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
    var no_allocations = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0, .resize_fail_index = 0 });
    const allocator = no_allocations.allocator();
    try t.expectError(error.InvalidRowLength, c.packMatrix(allocator, &.{1}, 0));
    try t.expectError(error.InvalidRowLength, c.packMatrix(allocator, &.{1}, 4097));
    try t.expectError(error.InvalidShape, c.packMatrix(allocator, &.{ 1, 2, 3 }, 2));
    try t.expectEqual(@as(usize, 0), no_allocations.allocations);
}

test "UE8M0 codec: SIMD tails, unaligned buffers, high-base invalid deltas and >2048-row matrices" {
    var backing: [67]u8 = undefined;
    var enc_buf: [68]u8 = undefined;
    var dec_buf: [67]u8 = undefined;
    for ([_]usize{ 15, 16, 17, 23, 24, 25, 31, 32, 33, 63, 64 }) |n| {
        const row = backing[1 .. 1 + n];
        for ([_]u8{ 0, 1, 3 }) |span| {
            for (row, 0..) |*v, i| v.* = @intCast(120 + (i * 5 + 3) % (span + 1));
            const enc = try c.encodeRow(row, enc_buf[1..]);
            try c.decodeRow(enc, dec_buf[1 .. 1 + n]);
            try t.expectEqualSlices(u8, row, dec_buf[1 .. 1 + n]);
        }
    }
    var bad_d1: [2 + 3]u8 = .{ 1, 254, 0, 0, 0x04 };
    try rejected(error.InvalidDelta, &bad_d1, 20);
    var bad_d2_254: [2 + 5]u8 = .{ 2, 254, 0, 0, 0, 0, 0x01 };
    try rejected(error.InvalidDelta, &bad_d2_254, 20);
    var bad_d2_253: [2 + 5]u8 = .{ 2, 253, 0, 0, 0, 0, 0x08 };
    try rejected(error.InvalidDelta, &bad_d2_253, 20);
    var bad_d2_252: [2 + 5]u8 = .{ 2, 252, 0, 0, 0, 0, 0x0C };
    try rejected(error.InvalidDelta, &bad_d2_252, 20);

    const many_rows: usize = 2060;
    const row_len: usize = 33;
    const mat_in = try t.allocator.alloc(u8, many_rows * row_len);
    defer t.allocator.free(mat_in);
    for (0..many_rows) |r| {
        const base: u8 = @intCast(90 + (r % 30));
        const span: usize = switch (r % 4) {
            0 => 1,
            1 => 2,
            2 => 4,
            else => 6,
        };
        for (mat_in[r * row_len ..][0..row_len], 0..) |*v, j| v.* = @intCast(base + (j * 3 + r) % span);
    }
    var matrix = try c.packMatrix(t.allocator, mat_in, row_len);
    defer matrix.deinit();
    var out_row: [row_len]u8 = undefined;
    for ([_]usize{ 0, 2047, 2048, 2059 }) |r| {
        try matrix.unpackRow(r, &out_row);
        try t.expectEqualSlices(u8, mat_in[r * row_len ..][0..row_len], &out_row);
    }
}
