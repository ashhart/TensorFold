//! Independent checks for conservative screening, exact survivor bytes and deterministic NaN/tie selection.
const std = @import("std");
fn value(b: []const u8, i: usize) f32 {
    return @bitCast(@as(u32, std.mem.readInt(u16, b[2 * i ..][0..2], .little)) << 16);
}
pub fn winner(bytes: []const u8) usize {
    var best: usize = 0;
    for (1..bytes.len / 2) |i| {
        const a = value(bytes, i);
        const b = value(bytes, best);
        if ((std.math.isNan(a) and !std.math.isNan(b)) or (!std.math.isNan(a) and !std.math.isNan(b) and a > b)) best = i;
    }
    return best;
}
pub fn validate(exact: []const u8, got: []const u8, selected: []const bool, upper: []const f32, arg: []const i32, rows: usize, n: usize) ?[]const u8 {
    for (0..rows) |r| {
        const want = winner(exact[r * n * 2 ..][0 .. n * 2]);
        if (arg[r] != @as(i32, @intCast(want)) or !selected[want / 128]) return "the full-linear winner was pruned or the argmax/tie rule differs";
        for (0..n) |j| {
            const i = r * n + j;
            const v = value(exact, i);
            const bound = upper[(r * (n / 128) + j / 128) * 4 + (j % 128) / 32];
            if (std.math.isNan(bound) or (!std.math.isNan(v) and !(bound >= v))) return "a Stage 1 wave bound excludes an exact full-linear value";
            if (!std.math.isFinite(v) and !selected[j / 128]) return "a non-finite full-head column was pruned";
            if (selected[j / 128] and !std.mem.eql(u8, exact[2 * i ..][0..2], got[2 * i ..][0..2])) return "a rescored survivor differs from the full-linear bytes";
        }
    }
    return null;
}
test "EXL3 screen contract: ties, signed zero, NaN ordering and pruning/bound/nonfinite controls" {
    const t = std.testing;
    var exact: [512]u8 = @splat(0);
    var got = exact;
    var selected = [_]bool{ true, true };
    var upper: [8]f32 = @splat(1);
    var arg = [_]i32{0};
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) == null);
    std.mem.writeInt(u16, exact[0..2], 0x8000, .little);
    @memcpy(&got, &exact);
    try t.expectEqual(@as(usize, 0), winner(&exact));
    std.mem.writeInt(u16, exact[256..258], 0x7fc0, .little);
    @memcpy(&got, &exact);
    arg[0] = 128;
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) == null);
    selected[1] = false;
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) != null);
    selected[1] = true;
    upper[0] = -std.math.inf(f32);
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) != null);
    upper[0] = 1;
    std.mem.writeInt(u16, exact[2..4], 0x7f80, .little);
    @memcpy(&got, &exact);
    upper[0] = std.math.inf(f32);
    selected[0] = false;
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) != null);
    selected[0] = true;
    got[260] ^= 1;
    try t.expect(validate(&exact, &got, &selected, &upper, &arg, 1, 256) != null);
}
