//! Calibrate the device contract's references and stress margins on the host; this executes no GPU kernel.
const std = @import("std");
const contract = struct {
    pub const spec = @import("contract/contract.zig");
    pub const gates = @import("contract/gates.zig");
    pub const rows = @import("contract/rows.zig");
};
const cases = @import("exlr8_contract_cases.zig");
const T = @import("exlr8_codec.zig").Trellis;
const a = std.testing.allocator;
const Host = struct {
    a: std.mem.Allocator,
    data: ?cases.Data = null,
    out: []f32 = &.{},
    pub fn reset(h: *Host) void {
        h.a.free(h.out);
        h.out = &.{};
    }
    pub fn deinit(h: *Host) void {
        h.reset();
    }
    pub fn prepare(h: *Host, d: cases.Data, rows: usize, _: ?contract.gates.Gate) !void {
        h.data = d;
        h.out = try h.a.alloc(f32, rows * 128);
        @memset(h.out, std.math.nan(f32));
    }
    pub fn run(h: *Host, rows: usize, _: ?contract.gates.Gate, _: usize) !void {
        try h.data.?.reference(rows, h.out);
    }
    pub fn outputBytes(h: *Host) ![]const u8 {
        return std.mem.sliceAsBytes(h.out);
    }
    pub fn inputBytes(h: *Host) ![]const u8 {
        return std.mem.sliceAsBytes(h.data.?.x);
    }
    pub fn intact(_: *Host) !bool {
        return true;
    }
    pub fn overlap(_: *Host) bool {
        return false;
    }
};
test "EXLR8 contract fixtures: FP32 reference meets FP64 bounds and reduced precision misses for all books" {
    const g = contract.gates;
    const was_quiet = g.quiet;
    g.quiet = true;
    defer g.quiet = was_quiet;
    inline for (std.meta.tags(T.Book)) |book| {
        var ctx: cases.Context(contract, Host) = .{ .rig = .{ .a = a }, .t = try T.init(if (book.pair()) 3 else 8, book), .name = "host fixture calibration" };
        defer ctx.deinit();
        const k = ctx.kernel();
        try std.testing.expectEqual(g.Verdict.pass, try g.nonfinite(a, k, 11));
        try std.testing.expectEqual(g.Verdict.pass, try g.repeat(a, k, 12));
        try std.testing.expectEqual(g.Verdict.pass, try g.shapes(a, k, 13));
        try std.testing.expectEqual(g.Verdict.pass, try g.sums(a, k, 14));
    }
}
test "EXLR8 dense contract fixtures: every new layout calibrates bounds and accumulator stress on the host" {
    const g = contract.gates;
    const was_quiet = g.quiet;
    g.quiet = false;
    defer g.quiet = was_quiet;
    for (cases.dense_cases) |kind| {
        std.debug.print("CALIBRATE {s} g{d} input={}\n", .{ @tagName(kind.format), kind.group, kind.input });
        var ctx: cases.Context(contract, Host) = .{ .rig = .{ .a = a }, .t = try T.init(3, .pmul1x_f16), .dense = kind, .name = "dense host fixture calibration" };
        defer ctx.deinit();
        const k = ctx.kernel();
        try std.testing.expectEqual(g.Verdict.pass, try g.nonfinite(a, k, 21));
        try std.testing.expectEqual(g.Verdict.pass, try g.repeat(a, k, 22));
        try std.testing.expectEqual(g.Verdict.pass, try g.shapes(a, k, 23));
        try std.testing.expectEqual(g.Verdict.pass, try g.sums(a, k, 24));
    }
}
