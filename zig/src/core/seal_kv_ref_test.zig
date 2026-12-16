const std = @import("std");
const kv = @import("seal_kv_ref.zig");
const table = @import("seal_kv_table.zig");
const t = std.testing;
const budget: kv.Budget = .{ .scratch_bytes = 64 * 1024 * 1024, .work = 1 << 30 };

fn squared(x: []const f32, y: []const f32) f64 {
    var sum: f64 = 0;
    for (x, y) |a, b| {
        const d = @as(f64, a) - b;
        sum += d * d;
    }
    return sum / @as(f64, @floatFromInt(x.len));
}

// Independent enumeration uses an integer stream rather than the encoder's states or packed-window helper.
fn brute(c: kv.Config, book: []const f32, row: []const f32, means: []const f32, scale: f64) f64 {
    const total = c.dim * c.bits;
    var best = std.math.inf(f64);
    for (0..@as(usize, 1) << @as(std.math.Log2Int(usize), @intCast(total))) |stream| {
        var cost: f64 = 0;
        for (row, means, 0..) |value, mean, j| {
            var index: usize = 0;
            for (0..c.window) |k| {
                const end = (j + 1) * c.bits - 1;
                const bit = (end + total - ((c.window - 1 - k) % total)) % total;
                index = 2 * index + ((stream >> @as(std.math.Log2Int(usize), @intCast(bit))) & 1);
            }
            const decoded = @as(f64, mean) + scale * book[index];
            const delta = @as(f64, value) - decoded;
            cost += delta * delta;
        }
        best = @min(best, cost);
    }
    return best;
}

test "seal KV: exact tail-biting matches every tiny stream including repeated circular windows" {
    for ([_]u8{ 2, 4 }) |bits| {
        for (1..4) |dim| {
            if (bits * dim > 8) continue;
            for (bits..bits + 4) |width| {
                const c: kv.Config = .{ .bits = bits, .window = @intCast(width), .dim = dim };
                var book: [128]f32 = undefined;
                const count = @as(usize, 1) << @as(u6, @intCast(width));
                for (book[0..count], 0..) |*v, j| v.* = @as(f32, @floatFromInt((j * 37 + 11) % 71)) / 13 - 2.5;
                const input = [_]f32{ 0.25, -2.1, 1.6, -0.25, 2.1, -1.6 };
                var values: [6]f32 = undefined;
                @memcpy(values[0..dim], input[0..dim]);
                for (0..dim) |j| values[dim + j] = -values[j];
                var record: [64]u8 = undefined;
                var output: [6]f32 = undefined;
                const n = try kv.blockBytes(c, 2);
                try kv.sealBlockTrellis(t.allocator, c, book[0..count], values[0 .. 2 * dim], 2, budget, record[0..n]);
                try kv.unsealBlockTrellis(c, book[0..count], record[0..n], 2, output[0 .. 2 * dim]);
                var means: [3]f32 = undefined;
                for (0..dim) |j| means[j] = try kv.meanAt(c, record[0..n], j);
                const g = try kv.geometry(c, 2);
                for (0..2) |row| {
                    const sb = std.mem.readInt(u16, record[dim * 4 + row * g.stride ..][0..2], .little);
                    const scale: f64 = @as(f32, @bitCast(@as(u32, sb) << 16));
                    const expected = brute(c, book[0..count], values[row * dim ..][0..dim], means[0..dim], scale);
                    const actual = squared(values[row * dim ..][0..dim], output[row * dim ..][0..dim]) * @as(f64, @floatFromInt(dim));
                    try t.expectApproxEqAbs(expected, actual, 0.00001);
                }
            }
        }
    }
}

test "seal KV: table and byte determinism, common scalar layout and window-10 boundary" {
    var first: [1024]f32 = undefined;
    var second: [1024]f32 = undefined;
    try kv.fitTable(t.allocator, 10, 2048, 2, budget, &first);
    try kv.fitTable(t.allocator, 10, 2048, 2, budget, &second);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&first), std.mem.sliceAsBytes(&second));
    const c: kv.Config = .{ .bits = 2, .window = 10, .dim = 3 };
    const input = [_]f32{ 1, -2, 3, -1, 2, -3 };
    var a: [18]u8 = undefined;
    var b: [18]u8 = undefined;
    try t.expectEqual(a.len, try kv.blockBytes(c, 2));
    try kv.sealBlockTrellis(t.allocator, c, &first, &input, 2, budget, &a);
    for (0..5) |_| {
        try kv.sealBlockTrellis(t.allocator, c, &second, &input, 2, budget, &b);
        try t.expectEqualSlices(u8, &a, &b);
    }
    try kv.sealBlockScalar(t.allocator, c, first[0..4], &input, 2, budget, &b);
    try t.expectEqualSlices(u8, a[0..12], b[0..12]);
    try t.expectEqualSlices(u8, a[12..14], b[12..14]);
    try t.expectEqualSlices(u8, a[15..17], b[15..17]);
    try t.expectEqual(@as(u8, 0), a[14] & 0xc0);
}

fn allocationCase(a: std.mem.Allocator) !void {
    const c: kv.Config = .{ .bits = 2, .window = 4, .dim = 3 };
    var book: [16]f32 = @splat(123);
    kv.fitTable(a, 4, 64, 2, budget, &book) catch |err| {
        try t.expectEqualSlices(f32, &@as([16]f32, @splat(123)), &book);
        return err;
    };
    var record: [18]u8 = @splat(0xa5);
    kv.sealBlockTrellis(a, c, &book, &.{ 1, 2, 3, -1, -2, -3 }, 2, budget, &record) catch |err| {
        try t.expectEqualSlices(u8, &@as([18]u8, @splat(0xa5)), &record);
        return err;
    };
}

test "seal KV: every table/encoder allocation failure cleans up and preserves output" {
    try t.checkAllAllocationFailures(t.allocator, allocationCase, .{});
}

test "seal KV: budgets and invalid geometry refuse before any allocation" {
    const c: kv.Config = .{ .bits = 2, .window = 4, .dim = 3 };
    const need = try kv.requirements(c, 2, true);
    var allocator = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var record: [18]u8 = @splat(0xa5);
    const book: [16]f32 = @splat(1);
    const input = [_]f32{ 1, 2, 3, -1, -2, -3 };
    try t.expectError(error.ScratchBudget, kv.sealBlockTrellis(allocator.allocator(), c, &book, &input, 2, .{ .scratch_bytes = need.scratch_bytes - 1, .work = need.work }, &record));
    try t.expectError(error.WorkBudget, kv.sealBlockTrellis(allocator.allocator(), c, &book, &input, 2, .{ .scratch_bytes = need.scratch_bytes, .work = need.work - 1 }, &record));
    try t.expectEqual(@as(usize, 0), allocator.alloc_index);
    try t.expectEqualSlices(u8, &@as([18]u8, @splat(0xa5)), &record);
    for ([_]kv.Config{
        .{ .bits = 0, .window = 4, .dim = 3 },
        .{ .bits = 3, .window = 4, .dim = 3 },
        .{ .bits = 2, .window = 1, .dim = 3 },
        .{ .bits = 2, .window = 11, .dim = 3 },
        .{ .bits = 2, .window = 4, .dim = 0 },
        .{ .bits = 2, .window = 4, .dim = std.math.maxInt(usize) },
    }) |bad| try t.expectError(error.BadConfig, kv.geometry(bad, 2));
    try t.expectError(error.BadConfig, kv.geometry(c, 0));
    try t.expectError(error.BadConfig, kv.geometry(c, std.math.maxInt(usize)));
    const edge = try kv.geometry(.{ .bits = 4, .window = 10, .dim = 4096 }, 4096);
    try t.expectEqual(@as(usize, 16777216), edge.values);
    var fit_out: [16]f32 = @splat(7);
    try t.expectError(error.ScratchBudget, kv.fitTable(allocator.allocator(), 4, 64, 1, .{ .scratch_bytes = 0, .work = 0 }, &fit_out));
    try t.expectEqual(@as(usize, 0), allocator.alloc_index);
}

test "seal KV: exact budgets, malformed spans, aliases and nonfinite values are transactional" {
    const c: kv.Config = .{ .bits = 2, .window = 4, .dim = 3 };
    const book: [16]f32 = @splat(0.5);
    const input = [_]f32{ 1, -2, 3, -1, 2, -3 };
    var record: [18]u8 = @splat(0xa5);
    const need = try kv.requirements(c, 2, true);
    try kv.sealBlockTrellis(t.allocator, c, &book, &input, 2, .{ .scratch_bytes = need.scratch_bytes, .work = need.work }, &record);
    var out: [6]f32 = @splat(17);
    try t.expectError(error.BadLength, kv.unsealBlockTrellis(c, &book, record[0..17], 2, &out));
    try t.expectError(error.BadLength, kv.sealBlockTrellis(t.allocator, c, book[0..15], &input, 2, budget, &record));
    var bad = input;
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |value| {
        bad[5] = value;
        const saved = record;
        try t.expectError(error.NonFinite, kv.sealBlockTrellis(t.allocator, c, &book, &bad, 2, budget, &record));
        try t.expectEqualSlices(u8, &saved, &record);
    }
    var bad_book = book;
    bad_book[15] = std.math.nan(f32);
    try t.expectError(error.NonFinite, kv.unsealBlockTrellis(c, &bad_book, &record, 2, &out));
    var alias = input;
    try t.expectError(error.Aliasing, kv.sealBlockTrellis(t.allocator, c, &book, &alias, 2, budget, std.mem.sliceAsBytes(&alias)[0..18]));
    var alias_book = book;
    try t.expectError(error.Aliasing, kv.sealBlockTrellis(t.allocator, c, &alias_book, &input, 2, budget, std.mem.sliceAsBytes(&alias_book)[0..18]));
    const saved = record;
    for ([_]usize{ 2, 13, 17 }) |at| {
        record = saved;
        record[at] = 0xff;
        if (at == 2) record[3] = 0x7f;
        const result = kv.unsealBlockTrellis(c, &book, &record, 2, &out);
        try t.expectError(error.BadRecord, result);
        try t.expectEqualSlices(f32, &@as([6]f32, @splat(17)), &out);
    }
}

test "seal KV: zero, signed zero, subnormal and extreme finite accumulation" {
    const c: kv.Config = .{ .bits = 2, .window = 4, .dim = 1 };
    const book: [16]f32 = @splat(1);
    for ([_]f32{ 0, -0.0, 1.0e-40, 3.0e38 }) |value| {
        const input = [_]f32{ value, value };
        var record: [10]u8 = undefined;
        var out: [2]f32 = undefined;
        try kv.sealBlockTrellis(t.allocator, c, &book, &input, 2, budget, &record);
        try kv.unsealBlockTrellis(c, &book, &record, 2, &out);
        try t.expectEqualSlices(f32, &input, &out);
    }
    var record: [10]u8 = @splat(0xa5);
    try t.expectError(error.NonFinite, kv.sealBlockTrellis(t.allocator, c, &book, &.{ std.math.floatMax(f32), -std.math.floatMax(f32) }, 2, budget, &record));
    try t.expectEqualSlices(u8, &@as([10]u8, @splat(0xa5)), &record);
    const huge: [16]f32 = @splat(std.math.floatMax(f32));
    try t.expectError(error.NonFinite, kv.sealBlockTrellis(t.allocator, c, &huge, &.{ 4, -4 }, 2, budget, &record));
}

test "seal KV: Gaussian and offset quality at two/four bits, pinned frame ends and corrupted-code control" {
    for ([_]u8{ 8, 10 }) |width| {
        for ([_]u8{ 2, 4 }) |bits| {
            const c: kv.Config = .{ .bits = bits, .window = width, .dim = 32 };
            var joint_book: [1024]f32 = undefined;
            var scalar_book: [16]f32 = undefined;
            const alphabet = @as(usize, 1) << @as(u6, @intCast(bits));
            const entries = @as(usize, 1) << @as(u6, @intCast(width));
            const joint_table = joint_book[0..entries];
            try kv.fitTable(t.allocator, width, 2048, 4, budget, joint_table);
            try kv.fitTable(t.allocator, bits, 2048, 4, budget, scalar_book[0..alphabet]);
            for ([_]f32{ 0, 512 }) |offset| {
                var frame: [18 * 32]f32 = undefined;
                var seed: u64 = 0x7928;
                for (&frame, 0..) |*value, j| value.* = offset + @as(f32, @floatFromInt(j % 32)) * (offset / 64) + @as(f32, @floatCast(table.gaussian(&seed)));
                const before = frame;
                const middle = frame[32 .. 17 * 32];
                const n = try kv.blockBytes(c, 16);
                var record: [1200]u8 = undefined;
                var scalar_record: [1200]u8 = undefined;
                var joint: [512]f32 = undefined;
                var scalar: [512]f32 = undefined;
                try kv.sealBlockTrellis(t.allocator, c, joint_table, middle, 16, budget, record[0..n]);
                try kv.sealBlockScalar(t.allocator, c, scalar_book[0..alphabet], middle, 16, budget, scalar_record[0..n]);
                try kv.unsealBlockTrellis(c, joint_table, record[0..n], 16, &joint);
                try kv.unsealBlockScalar(c, scalar_book[0..alphabet], scalar_record[0..n], 16, &scalar);
                try t.expectEqualSlices(u8, record[0..128], scalar_record[0..128]);
                const joint_mse = squared(middle, &joint);
                const scalar_mse = squared(middle, &scalar);
                var variance: f64 = 0;
                for (middle, 0..) |value, j| {
                    const d = @as(f64, value) - try kv.meanAt(c, record[0..n], j % 32);
                    variance += d * d / 512;
                }
                try t.expect(joint_mse < scalar_mse);
                std.debug.print("SEAL_QUALITY bits={d} window={d} source={s} values=512 scalar_mse={d:.9} trellis_mse={d:.9} scalar_effective_bits={d:.6} trellis_effective_bits={d:.6}\n", .{ bits, width, if (offset == 0) @as([]const u8, "Gaussian") else "offset", scalar_mse, joint_mse, -0.5 * @log2(scalar_mse / variance), -0.5 * @log2(joint_mse / variance) });
                const g = try kv.geometry(c, 16);
                for (0..16) |row| for (record[128 + row * g.stride + 2 ..][0..g.code_bytes]) |*byte| {
                    byte.* ^= 0xff;
                };
                var corrupt: [512]f32 = undefined;
                try kv.unsealBlockTrellis(c, joint_table, record[0..n], 16, &corrupt);
                try t.expect(squared(middle, &corrupt) > joint_mse * 2);
                @memcpy(middle, &joint);
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(before[0..32]), std.mem.sliceAsBytes(frame[0..32]));
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(before[17 * 32 ..]), std.mem.sliceAsBytes(frame[17 * 32 ..]));
            }
        }
    }
}

test "seal KV: decoder alias/late overflow and hard work caps refuse without publication" {
    const c: kv.Config = .{ .bits = 2, .window = 4, .dim = 3 };
    var book: [16]f32 = @splat(1);
    var bytes: [24]u8 align(@alignOf(f32)) = @splat(0);
    try kv.sealBlockTrellis(t.allocator, c, &book, &.{ 1, 2, 3, -1, -2, -3 }, 2, budget, bytes[0..18]);
    const saved = bytes;
    const aliased = std.mem.bytesAsSlice(f32, &bytes);
    try t.expectError(error.Aliasing, kv.unsealBlockTrellis(c, &book, bytes[0..18], 2, aliased));
    try t.expectEqualSlices(u8, &saved, &bytes);
    try t.expectError(error.Aliasing, kv.unsealBlockTrellis(c, &book, bytes[0..18], 2, book[0..6]));
    var out: [6]f32 = @splat(19);
    const huge: [16]f32 = @splat(std.math.floatMax(f32));
    std.mem.writeInt(u16, bytes[15..17], 0x4000, .little);
    try t.expectError(error.NonFinite, kv.unsealBlockTrellis(c, &huge, bytes[0..18], 2, &out));
    try t.expectEqualSlices(f32, &@as([6]f32, @splat(19)), &out);
    const needed = try kv.requirements(.{ .bits = 2, .window = 10, .dim = 4096 }, 4096, true);
    try t.expectError(error.WorkBudget, table.admit(needed.scratch_bytes, needed.work, .{ .scratch_bytes = std.math.maxInt(usize), .work = std.math.maxInt(u64) }));
    var failed = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    var fitted: [16]f32 = @splat(7);
    for ([_]u8{ 0, 1, 11, 255 }) |width| try t.expectError(error.BadConfig, kv.fitTable(failed.allocator(), width, 64, 1, budget, &fitted));
    for ([_]u8{ 0, 33, 255 }) |iterations| try t.expectError(error.BadConfig, kv.fitTable(failed.allocator(), 4, 64, iterations, budget, &fitted));
    try t.expectError(error.BadConfig, kv.fitTable(failed.allocator(), 4, std.math.maxInt(usize), 1, budget, &fitted));
    try t.expectError(error.WorkBudget, kv.fitTable(failed.allocator(), 4, 64, 1, .{ .scratch_bytes = 10000, .work = 0 }, &fitted));
    try t.expectEqual(@as(usize, 0), failed.alloc_index);
    try t.expectEqualSlices(f32, &@as([16]f32, @splat(7)), &fitted);
}
