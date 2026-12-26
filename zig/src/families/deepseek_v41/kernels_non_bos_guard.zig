//! A separately owned CUDA router image: ordinary Args and symbols remain unchanged.
const std = @import("std");
const cuda = @import("cuda");
const rg = @import("kernels_shapes.zig").rg;

pub const Args = extern struct { base: rg.Args, positions: u64 };
comptime {
    std.debug.assert(@offsetOf(Args, "positions") == 168 and @sizeOf(Args) == 176);
}

pub const Set = struct {
    mod: cuda.Module,
    gemv: [rg.rts.len][rg.wide.len]cuda.Function,
    narrow: [rg.rts.len][rg.narrow.len]cuda.Function,

    pub fn load(d: *const cuda.Driver, image: []const u8) !Set {
        if (image.len == 0) return error.DsNonBosGuardKernelNotBuilt;
        var m = try cuda.Module.load(d, image);
        errdefer m.unload();
        var result: Set = .{ .mod = m, .gemv = undefined, .narrow = undefined };
        inline for (rg.rts, 0..) |rt, i| {
            inline for (rg.wide, 0..) |c, j| result.gemv[i][j] = try m.function(rg.gemvSymbol(rt, c[0], c[1]));
            inline for (rg.narrow, 0..) |nw, j| result.narrow[i][j] = try m.function(rg.narrowSymbol(rt, nw));
        }
        return result;
    }
};

pub fn launch(o: anytype, base: rg.Args, positions: u64, rt: u32, nw: u32, ew: u32, lg_len: usize, cnt_len: usize) !void {
    try rg.check(base, rt, nw, ew, lg_len, cnt_len);
    if (positions == 0 or base.E != 384) return error.InvalidDsNonBosRoute;
    if (base.R == 0) return;
    const set = o.f.non_bos_guard orelse return error.DsNonBosGuardKernelNotBuilt;
    var args: cuda.Args = .{};
    args.add(Args{ .base = base, .positions = positions });
    const ri = std.mem.indexOfScalar(u32, &rg.rts, rt).?;
    const E: usize = @intCast(base.E);
    const R: usize = @intCast(base.R);
    if (ew == 0) {
        const ni = std.mem.indexOfScalar(u32, &rg.narrow, nw).?;
        return o.go(set.narrow[ri][ni], .{ (E + nw - 1) / nw, (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
    }
    for (rg.wide, 0..) |c, j| if (c[0] == nw and c[1] == ew) {
        return o.go(set.gemv[ri][j], .{ (E + nw * ew - 1) / (nw * ew), (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
    };
    return error.InvalidDsNonBosRoute;
}
