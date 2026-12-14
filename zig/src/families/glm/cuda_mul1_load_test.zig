//! Upload contracts at the pinned Spark checkpoint's config-derived dimensions, with independent decoded blocks.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const load = @import("cuda_mul1_load.zig");
const Mock = @import("cuda_exl3_test.zig").Mock;
const oracle = @import("cuda_mul1_oracle_test.zig");
const testing = std.testing;

const Shape = struct { name: []const u8, k: usize, n: usize, bits: usize = 4 };

/// The input index supplies the names; config.json supplies dimensions, and head_bits supplies the head's width.
const Fixture = struct { projections: []const Shape, config: std.json.Value };

fn synth(m: *Mock, s: Shape) !void {
    const a = m.arena.allocator();
    const bytes = try a.alloc(u8, s.k * s.n * s.bits / 8);
    var random: std.Random.DefaultPrng = .init(0x5ee0 + s.k + s.n);
    random.random().bytes(bytes);
    var buf: [192]u8 = undefined;
    try m.add(try std.fmt.bufPrint(&buf, "{s}.trellis", .{s.name}), .i16, &.{ s.k / 16, s.n / 16, s.bits * 16 }, bytes);
    var mark: [4]u8 = undefined;
    std.mem.writeInt(u32, &mark, 0x83dcd12d, .little);
    try m.add(try std.fmt.bufPrint(&buf, "{s}.mul1", .{s.name}), .i32, &.{1}, &mark);
    for ([_][]const u8{ "suh", "svh" }, [_]usize{ s.k, s.n }) |suffix, size| {
        const scales = try a.alloc(u8, size * 2);
        for (0..size) |i| {
            const value: f16 = @as(f16, @floatFromInt(1 + i % 5)) / 4 * (if (i % 3 == 0) @as(f16, -1) else 1);
            std.mem.writeInt(u16, scales[i * 2 ..][0..2], @bitCast(value), .little);
        }
        try m.add(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ s.name, suffix }), .f16, &.{size}, scales);
    }
}

fn uploaded(m: *const Mock, address: u64) ![]const u8 {
    for (m.puts.items) |p| if (p.ptr == address) return p.bytes;
    return error.MissingUpload;
}

/// The consumer's strides select uploaded tiles; the reference independently selects the original stored blocks.
fn compare(m: *Mock, s: Shape, w: cuda.exl3.Weight, kr: usize, nr: usize, fault: bool) !void {
    const a = m.gpa;
    var tiles: [8 * 8 * 128]i16 = undefined;
    const words = @as(usize, w.halves) * 8;
    const bytes = try uploaded(m, w.trellis);
    for (0..8) |ki| for (0..8) |ni| {
        const at = ((kr / 16 + ki) * w.stride_k + (nr / 128) * w.stride_nb + ni * w.halves * 4) * 4;
        @memcpy(std.mem.sliceAsBytes(tiles[(ki * 8 + ni) * words ..][0..words]), bytes[at..][0 .. words * 2]);
    };
    if (fault) tiles[0] ^= 0x4000;
    var su: [128]f16 = undefined;
    var sv: [128]f16 = undefined;
    const ub = try uploaded(m, w.suh);
    const vb = try uploaded(m, w.svh);
    @memcpy(std.mem.sliceAsBytes(&su), ub[kr * 2 ..][0..256]);
    @memcpy(std.mem.sliceAsBytes(&sv), vb[nr * 2 ..][0..256]);
    const got = try a.alloc(f64, 128 * 128);
    defer a.free(got);
    const want = try a.alloc(f64, got.len);
    defer a.free(want);
    const scratch = try a.alloc(f64, 2 * got.len);
    defer a.free(scratch);
    core.exl3_format.dequantize(.{ .halves = @intCast(w.halves) }, .mul1, tiles[0 .. 64 * words], 8, 8, &su, &sv, got, scratch);
    const t = try m.get("{s}.trellis", .{s.name});
    const u = try m.get("{s}.suh", .{s.name});
    const v = try m.get("{s}.svh", .{s.name});
    oracle.block(t.bytes, s.n, s.bits * 2, kr, nr, u.bytes, v.bytes, want);
    for (got, want) |g, e| if (@as(u64, @bitCast(g)) != @as(u64, @bitCast(e))) return error.Mul1Mismatch;
}

test "GLM EXL3: non-expert mul1 uploads decode bit-exactly at all checkpoint projection dimensions" {
    const fixture = try std.json.parseFromSlice(Fixture, testing.allocator, @embedFile("spark_mul1_fixture.json"), .{ .ignore_unknown_fields = true });
    defer fixture.deinit();
    try testing.expectEqual(@as(usize, 14), fixture.value.projections.len);
    const config_json = try std.json.Stringify.valueAlloc(testing.allocator, fixture.value.config, .{});
    defer testing.allocator.free(config_json);
    const c = try @import("config.zig").parse(testing.allocator, config_json);
    try testing.expect(c.exl3 and c.exl3_mul1 and c.head_unit == 128);
    var why: core.modelopt.Why = .{};
    try testing.expectError(error.UnsupportedQuant, @import("cuda_exl3.zig").admit(testing.allocator, config_json, &why));
    try testing.expectEqualStrings(@import("cuda_exl3.zig").mul1_refusal, why.text());
    for (fixture.value.projections) |s| {
        var m: Mock = .init(testing.allocator);
        defer m.deinit();
        try synth(&m, s);
        const w = try load.single(&m, "{s}", .{s.name}, s.k, s.n);
        try testing.expectEqual(@as(u32, @intCast(s.k)), w.k);
        try testing.expectEqual(@as(u32, @intCast(s.n)), w.n);
        try testing.expectEqual(@as(u32, @intCast(2 * s.bits)), w.halves);
        try testing.expectEqual(cuda.exl3.Codebook.mul1, w.codebook);
        try compare(&m, s, w, 0, 0, false);
        try compare(&m, s, w, s.k - 128, s.n - 128, false);
        try compare(&m, s, w, s.k / 256 * 128, s.n / 256 * 128, false);
        try testing.expectError(error.Mul1Mismatch, compare(&m, s, w, 0, 0, true));
    }
}

test "GLM EXL3: mul1 non-expert payload, scale and codebook refusals precede every upload" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    const s: Shape = .{ .name = "linear", .k = 128, .n = 256 };
    try synth(&m, s);
    const original = m.tensors.get("linear.trellis").?;
    var short = original;
    short.bytes = short.bytes[0 .. short.bytes.len - 1];
    try m.tensors.put(m.arena.allocator(), "linear.trellis", short);
    try testing.expectError(error.BadTrellis, load.single(&m, "linear", .{}, s.k, s.n));
    try m.tensors.put(m.arena.allocator(), "linear.trellis", original);
    const scales = m.tensors.get("linear.svh").?;
    var bad = scales;
    bad.bytes = bad.bytes[0 .. bad.bytes.len - 1];
    try m.tensors.put(m.arena.allocator(), "linear.svh", bad);
    try testing.expectError(error.BadScales, load.single(&m, "linear", .{}, s.k, s.n));
    try m.tensors.put(m.arena.allocator(), "linear.svh", scales);
    const marker = m.tensors.get("linear.mul1").?;
    try m.tensors.put(m.arena.allocator(), "linear.mcg", marker);
    try testing.expectError(error.BadCodebook, load.single(&m, "linear", .{}, s.k, s.n));
    try testing.expectEqual(@as(usize, 0), m.puts.items.len);
}

test "GLM EXL3: composed mul1 projections retain both independent rotations and output widths" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    try synth(&m, .{ .name = "q", .k = 128, .n = 256 });
    try synth(&m, .{ .name = "kv", .k = 128, .n = 128, .bits = 5 });
    const p = (try load.pair(&m, "q", "kv", .{}, 128, 256, 128)).exl3_pair;
    try testing.expect(p[0].suh != p[1].suh and p[0].svh != p[1].svh);
    try testing.expectEqual(@as(u32, 256), p[0].n);
    try testing.expectEqual(@as(u32, 128), p[1].n);
    try testing.expectEqual(@as(u32, 10), p[1].halves);
}
