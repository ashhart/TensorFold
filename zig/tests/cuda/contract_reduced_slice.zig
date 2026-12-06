//! The count-zero replacement keeps the old explicit positive-zero slice and its signed-zero effect.
const std = @import("std");
const c = @import("core").contract.spec;

fn depth(_: c.Shape) usize {
    return 1;
}

pub fn spec(base: c.Spec, name: []const u8, control: bool, served: []const c.Shape) c.Spec {
    var s = base;
    s.name = if (control) switch (base.out) {
        .bf16 => "control: fn_sum_slices bf16 sentinel missing +0",
        .f32 => if (std.mem.indexOf(u8, name, "writeback") != null) "control: fn_hc_writeback_slices sentinel missing +0" else "control: fn_sum_slices f32 sentinel missing +0",
        else => "control: fn_hc_writeback_norm_slices sentinel missing +0",
    } else name;
    s.replaces = if (base.replaces != null) "fn_hc_writeback_slices count 2 (+0 second slice), then fn_hc_normalize" else "the same kernel with count 2 and an explicit +0 second slice";
    s.accum = .none;
    s.out = .raw;
    s.depth = depth;
    s.served = served;
    s.tiles[2] = .{};
    s.nan = .{ .stated = "all output bytes equal the old two-slice +0 path, including signed zero and nonfinite inputs" };
    return s;
}

pub fn plant(branch: []f32, h: []u16, inj: []u16, elements: usize) void {
    @memset(branch[elements..], 0.0);
    const bits = [_]u32{ 0x80000000, 0, 0x7fc01234, 0x7fa00001, 0x7f800000, 0xff800000, 1, 0x80000001 };
    for (branch[0..elements], 0..) |*v, i| v.* = @bitCast(bits[i % bits.len]);
    h[7] = 0x8000;
    inj[0] = 0x3f80;
    branch[7] = -0.0;
}

test "sentinel writeback fixture keeps a positive-zero slice and an observable negative-zero update" {
    var branch: [16]f32 = undefined;
    var h: [32]u16 = @splat(0);
    var inj: [4]u16 = @splat(0);
    plant(&branch, &h, &inj, 8);
    for (branch[8..]) |v| try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(v)));
    const old = branch[7] + branch[15];
    const kept = @mulAdd(f32, old, c.fromBf16(inj[0]), c.fromBf16(h[7]));
    const missing = @mulAdd(f32, branch[7], c.fromBf16(inj[0]), c.fromBf16(h[7]));
    try std.testing.expectEqual(@as(u16, 0), c.toBf16(kept));
    try std.testing.expectEqual(@as(u16, 0x8000), c.toBf16(missing));
}
