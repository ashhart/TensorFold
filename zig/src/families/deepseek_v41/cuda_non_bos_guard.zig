//! CUDA adapter: immutable bias pairs, position metadata and compacted text-row positions.
const std = @import("std");
const guard = @import("non_bos_guard.zig");
const named = @import("named.zig");

pub fn bias(n: named.Named, out: *align(16) [2 * guard.experts]f32, key: []u8) !?named.Named {
    if (!std.mem.startsWith(u8, n.name, "L") or !std.mem.endsWith(u8, n.name, ".moe.bias")) return null;
    const dot = std.mem.indexOfScalar(u8, n.name, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, n.name[1..dot], 10) catch return null;
    if (!guard.affected(layer)) return null;
    if (n.bytes.len != guard.experts * 4) return error.InvalidDsNonBosBiasWidth;
    @memcpy(std.mem.sliceAsBytes(out[0..guard.experts]), n.bytes);
    try guard.copy(layer, out[0..guard.experts], out[guard.experts..]);
    var result = n;
    result.name = try std.fmt.bufPrint(key, "{s}.non_bos", .{n.name});
    result.bytes = std.mem.sliceAsBytes(out);
    result.shape = .{ 2, guard.experts, 1, 1 };
    result.rank = 2;
    return result;
}

/// Attach the guarded ABI only to a backbone text-bias call; default-off calls keep every argument.
pub fn route(e: anytype, layer: u32, pos_role: []const u8, offset: i64) !void {
    if (!e.o.non_bos_guard or !guard.affected(layer)) return;
    const index = e.out.items.len - 1;
    const old = e.out.items[index].args[2].arg.t;
    @constCast(e.out.items[index].args)[2].arg = try e.weight("{s}.non_bos", .{old.role.weight}, .f32, &.{ 2, guard.experts });
    while (e.out.items[index].args.len < 22) {
        const empty = if (e.out.items[index].args.len == 20) @import("block_calls.zig").Arg{ .list = &.{} } else @import("block_calls.zig").Arg{ .f = 0 };
        try e.appendLast(&.{empty});
    }
    const rows = e.out.items[index].args[0].arg.t.shape[0];
    try e.appendLast(&.{try e.view(.{ .buf = pos_role }, .i64, &.{rows}, &.{1}, offset * 8)});
    e.out.items[index].name = "tf_dsv41_router_gemv_v2.route_guard";
}

/// The image split preserves order within text rows; position 0 remains 0 even if preceding rows are images.
pub fn textPositions(f: anytype, r: anytype) !void {
    const positions = try f.gpa.alloc(i64, f.ids.len);
    defer f.gpa.free(positions);
    var n: usize = 0;
    for (f.ids, 0..) |id, i| if (!@import("image_opts.zig").isVid(id)) {
        positions[n] = @intCast(f.slot.pending.?.start + i);
        n += 1;
    };
    if (n > 0) try f.upload(r.addressOf("w.guard.text_pos") orelse return error.Unbound, std.mem.sliceAsBytes(positions[0..n]));
}
