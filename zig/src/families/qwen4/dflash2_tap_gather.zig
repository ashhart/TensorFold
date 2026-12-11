//! Draft-only tap gather arguments shared by the launcher and its byte contracts.
const std = @import("std");
pub const source = @embedFile("../../../kernels/metal/qwen4/dflash2_tap_gather.metal");
pub const Params = extern struct {
    count: u32,
    tap_count: u32,
    ring: u32,
    hidden: u32,
    start: u32,
    use_rows: u32 = 0,
    pad1: u32 = 0,
    pad2: u32 = 0,
    row_idx: [16]u32 = @splat(0),
    pub fn sourceBytes(p: Params) !usize {
        return std.math.mul(usize, try std.math.mul(usize, p.ring, p.hidden), p.tap_count * 2);
    }
    pub fn outputBytes(p: Params) !usize {
        return std.math.mul(usize, try std.math.mul(usize, p.count, p.hidden), p.tap_count * 2);
    }
};
pub fn plan(start: usize, count: usize, rows: ?[]const u32, taps: usize, ring: usize, hidden: usize) !Params {
    if (count == 0 or count > 128 or taps == 0 or taps > 8 or ring == 0 or hidden == 0 or hidden % 8 != 0)
        return error.DraftOperatorShape;
    var p: Params = .{
        .count = @intCast(count),
        .tap_count = @intCast(taps),
        .ring = std.math.cast(u32, ring) orelse return error.DraftOperatorShape,
        .hidden = std.math.cast(u32, hidden) orelse return error.DraftOperatorShape,
        .start = @intCast(start % ring),
    };
    if (rows) |rs| {
        if (rs.len != count or rs.len > 16) return error.DraftOperatorShape;
        p.use_rows = 1;
        @memcpy(p.row_idx[0..rs.len], rs);
    } else if (count > ring) return error.DraftOperatorShape;
    _ = try p.sourceBytes();
    _ = try p.outputBytes();
    return p;
}
pub fn encode(comptime M: type, e: M.ComputeEncoder, pipe: M.Pipeline, src: M.Buffer, dst: M.Buffer, p: Params) !void {
    if (src.id == dst.id or src.length() < try p.sourceBytes() or dst.length() < try p.outputBytes())
        return error.DraftOperatorShape;
    e.setPipeline(pipe);
    e.setBuffer(src, 0, 0);
    e.setBuffer(dst, 0, 1);
    e.setValue(p, 2);
    e.dispatchGroups(M.Size.of(p.tap_count, p.count, 1), M.Size.of(256, 1, 1));
    e.barrier();
}
