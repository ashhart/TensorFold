//! Default and tiled launches of the ordinary DeepSeek router. The non-BOS image owns its separate ABI.
const std = @import("std");
const cuda = @import("cuda");
const Ops = @import("kernels_ops.zig").Ops;
const rg = @import("kernels_shapes.zig").rg;
const shared = 65536;

pub fn resolve(module: cuda.Module, optin: u32) !?cuda.Function {
    const name = "tf_dsv41_router_gemm_exact";
    const fun = try module.optionalFunction(name) orelse return null;
    if (!try cuda.qlinear.block.experts.fitShared(fun, name, shared, optin)) return null;
    return fun;
}

// Below two row tiles, the downstream prefill sweep used GEMV. Each uint4 load needs eight BF16s of alignment.
pub fn eligible(a: rg.Args, ew: u32) bool {
    return a.R >= 64 and ew != 0 and a.group == 0 and a.xs >= rg.D and @mod(a.xs, 8) == 0 and
        (a.x | a.w) & 15 == 0;
}

/// dsv41_rg_route_cuda: (rt, nw, ew) a wide instance, or ew 0 the narrow kernel (default carveout).
pub fn route(o: Ops, a: rg.Args, rt: u32, nw: u32, ew: u32, lg_len: usize, cnt_len: usize) !void {
    try rg.check(a, rt, nw, ew, lg_len, cnt_len);
    if (a.R == 0) return;
    const ri = std.mem.indexOfScalar(u32, &rg.rts, rt).?;
    const E: usize = @intCast(a.E);
    const R: usize = @intCast(a.R);
    var args: cuda.Args = .{};
    args.add(a);
    if (o.f.router_tiled) |tile| {
        if (eligible(a, ew)) return o.go(tile, .{ (E + 31) / 32, (R + 31) / 32, 1 }, 512, shared, null, &args);
    }
    if (ew == 0) {
        const ni = std.mem.indexOfScalar(u32, &rg.narrow, nw).?;
        return o.go(o.f.narrow[ri][ni], .{ (E + nw - 1) / nw, (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
    }
    var wi: usize = 0;
    for (rg.wide, 0..) |c, j| if (c[0] == nw and c[1] == ew) {
        wi = j;
    };
    try o.go(o.f.gemv[ri][wi], .{ (E + nw * ew - 1) / (nw * ew), (R + rt - 1) / rt, 1 }, nw * 32, 0, null, &args);
}

test "tiled router keeps small, grouped, narrow and unaligned launches on GEMV" {
    var a: rg.Args = .{ .R = 63, .xs = rg.D };
    try std.testing.expect(!eligible(a, 2));
    a.R = 64;
    try std.testing.expect(eligible(a, 2));
    try std.testing.expect(!eligible(a, 0));
    a.group = 1;
    try std.testing.expect(!eligible(a, 2));
    a.group = 0;
    a.xs += 1;
    try std.testing.expect(!eligible(a, 2));
    a.xs += 7;
    a.R = 65;
    try std.testing.expect(eligible(a, 1));
    a.w = 2;
    try std.testing.expect(!eligible(a, 1));
}
