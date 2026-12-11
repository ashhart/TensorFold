//! Actual packed row-table bytes decode to the independent core FP32 reference at every layer slice.
const std = @import("std");
const ex = @import("src/core/exlr8.zig");
const reference = @import("src/core/exlr8_dense_decode.zig");
const a = std.testing.allocator;
extern fn tf_exlr8_v4_host_dense(bytes: [*]const u8, format: c_uint, outs: c_uint, ins: c_uint, w: c_ulonglong, s: c_ulonglong, tag: c_uint, out: [*]f32) void;
fn bits(values: []const f32) []const u32 {
    return std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(values));
}
const Fixture = struct {
    codes: []u8,
    su: []f16,
    sv: []f16,
    m: ex.dense.Matrix,
    fn init(rows: usize, cols: usize) !Fixture {
        const codes = try a.alloc(u8, rows * cols / 2);
        errdefer a.free(codes);
        const su = try a.alloc(f16, cols);
        errdefer a.free(su);
        const sv = try a.alloc(f16, rows);
        errdefer a.free(sv);
        for (codes, 0..) |*b, i| b.* = @truncate(i *% 37 ^ (i >> 6) ^ (i >> 13));
        for (su, 0..) |*v, i| v.* = @as(f16, @floatFromInt(1 + i % 7)) / 8 * (if (i % 3 == 0) @as(f16, -1) else 1);
        for (sv, 0..) |*v, i| v.* = @as(f16, @floatFromInt(2 + i % 5)) / 4;
        const m: ex.dense.Matrix = .{ .record = .{ .format = .row_trellis, .out = rows, .in = cols, .k = 4, .side = .output, .channels = 1, .rotation = 0, .solve = 1 }, .book = .pmcgx, .data = .{
            .{ .dtype = .u8, .rank = 2, .shape = .{ rows, cols / 2, 1, 1, 1 }, .bytes = codes },
            .{ .dtype = .f16, .rank = 1, .shape = .{ cols, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(su) },
            .{ .dtype = .f16, .rank = 1, .shape = .{ rows, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sv) },
        }, .checksum = null, .source_file = false, .base_verified = true };
        try m.check();
        return .{ .codes = codes, .su = su, .sv = sv, .m = m };
    }
    fn deinit(f: Fixture) void {
        a.free(f.codes);
        a.free(f.su);
        a.free(f.sv);
    }
};
test "Gemma EXLR8 weights row table: all 42 layer slices equal core FP32 decode including repeated token rows" {
    const rows = 3;
    const cols = 42 * 256;
    const f = try Fixture.init(rows, cols);
    defer f.deinit();
    var p = ex.pack.Pack.init(a);
    defer p.deinit();
    const layout = (try p.linear(f.m, .{ 0, rows }, .{ 0, cols })).rows;
    const job = p.dense_jobs.items[layout.job];
    try std.testing.expectEqualSlices(u8, f.codes, p.bytes.items[job.w..][0..f.codes.len]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.su), p.bytes.items[job.s..][0 .. cols * 2]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(f.sv), p.bytes.items[job.s + cols * 2 ..][0 .. rows * 2]);
    const want = try a.alloc(f32, rows * cols);
    defer a.free(want);
    const served = try a.alloc(f32, rows * cols);
    defer a.free(served);
    try reference.rowTrellis(f.m, 0, rows, want);
    tf_exlr8_v4_host_dense(p.bytes.items.ptr, job.format, rows, cols, job.w, job.s, job.pad0, served.ptr);
    try std.testing.expectEqualSlices(u32, bits(want), bits(served));
    for ([_]usize{ 2, 0, 2, 1 }) |token| for (0..42) |layer| {
        const at = token * cols + layer * 256;
        try std.testing.expectEqualSlices(u32, bits(want[at..][0..256]), bits(served[at..][0..256]));
    };
    var differs: usize = 0;
    for (served) |v| if (@as(u32, @bitCast(v)) != @as(u32, @bitCast(@import("src/core/bf16_round.zig").round32(v)))) {
        differs += 1;
    };
    try std.testing.expect(differs > 0);
}
test "Gemma EXLR8 weights row table: wrong book width row layer slice and scale order are detected" {
    const f = try Fixture.init(3, 10752);
    defer f.deinit();
    var p = ex.pack.Pack.init(a);
    defer p.deinit();
    const layout = (try p.linear(f.m, .{ 0, 3 }, .{ 0, 10752 })).rows;
    const j = p.dense_jobs.items[layout.job];
    const want = try a.alloc(f32, 3 * 10752);
    defer a.free(want);
    const wrong = try a.alloc(f32, want.len);
    defer a.free(wrong);
    try reference.rowTrellis(f.m, 0, 3, want);
    for ([_]u32{ (try ex.codec.Trellis.init(8, .mcg)).gpuTag(), (try ex.codec.Trellis.init(4, .pmcgx)).gpuTag() }) |tag| {
        tf_exlr8_v4_host_dense(p.bytes.items.ptr, j.format, 3, 10752, j.w, j.s, tag, wrong.ptr);
        try std.testing.expect(!std.mem.eql(u32, bits(want), bits(wrong)));
    }
    try std.testing.expect(!std.mem.eql(u32, bits(want[0..256]), bits(want[10752..][0..256])));
    try std.testing.expect(!std.mem.eql(u32, bits(want[0..256]), bits(want[256..512])));
    std.mem.swap(u8, &p.bytes.items[j.s], &p.bytes.items[j.s + 2]);
    std.mem.swap(u8, &p.bytes.items[j.s + 1], &p.bytes.items[j.s + 3]);
    tf_exlr8_v4_host_dense(p.bytes.items.ptr, j.format, 3, 10752, j.w, j.s, j.pad0, wrong.ptr);
    try std.testing.expect(!std.mem.eql(u32, bits(want), bits(wrong)));
}
test "Gemma EXLR8 weights BF16 gate: real geometry preserves every stored scalar bit without affine conversion" {
    const n = 256;
    const k = 2560;
    const raw = try a.alloc(u16, n * k);
    defer a.free(raw);
    for (raw, 0..) |*v, i| v.* = @truncate(i);
    const m: ex.dense.Matrix = .{ .record = .{ .format = .bf16, .out = n, .in = k, .k = 0, .side = .output, .channels = 128, .rotation = 0, .solve = 0 }, .data = .{ .{ .dtype = .bf16, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(raw) }, undefined, undefined }, .checksum = null, .source_file = false, .base_verified = true };
    const decoded = try a.alloc(f32, n * k);
    defer a.free(decoded);
    try m.rows(0, n, decoded);
    for (raw, decoded) |v, f| try std.testing.expectEqual(@as(u32, v) << 16, @as(u32, @bitCast(f)));
}
