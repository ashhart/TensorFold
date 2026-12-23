//! DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (MT=128 in 4 buckets, 0-ULP bfloat16).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ex = @import("experts.zig");

pub const Ref = ex.Ref;
pub const Route = ex.Route;
pub const Call = ex.Call;
pub const topk = ex.topk;
pub const tile_rows: u32 = 128;
/// The tile kernel's step below 128 routed pairs (tf_dsv41_xnax_tiles cuts 32-row tiles there).
pub const small_tile_rows: u32 = 32;
pub const col_tile: u32 = 64;
pub const threads: u32 = 128;
const up_col_tile: u32 = 32;

const TileArgs = extern struct { gx_up: u32, gx_dn: u32, max_tiles: u32 };
const XnaxArgs = extern struct { K: u32, N: u32, topk: u32, pairs: u32, limit: f32 };

/// Metal 4 NAX MXFP4 grouped prefill gate: Apple M5+ tensor units on macOS 26+.
pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

/// Upper bound on the tiles tf_dsv41_xnax_tiles cuts for `c` (MT=128, or 32-row tiles below 128 pairs).
pub fn maxTiles(c: Call) u32 {
    const pairs = c.rows * c.topk;
    const step = if (pairs >= tile_rows) tile_rows else small_tile_rows;
    return pairs / step + @min(c.experts, pairs);
}

pub const Pipelines = struct {
    tiles: mtl.Pipeline,
    gather_x: mtl.Pipeline,
    up: [4]mtl.Pipeline,
    down: [4]mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        return try loadSource(device, sources.dsv41.xnax);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const tiles_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xnax_tiles", false);
        errdefer tiles_p.deinit();
        const gather_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xnax_gather_x", false);
        errdefer gather_p.deinit();
        const up_names = [4][:0]const u8{ "tf_dsv41_xnax_up_128", "tf_dsv41_xnax_up_96", "tf_dsv41_xnax_up_64", "tf_dsv41_xnax_up_32" };
        const dn_names = [4][:0]const u8{ "tf_dsv41_xnax_down_128", "tf_dsv41_xnax_down_96", "tf_dsv41_xnax_down_64", "tf_dsv41_xnax_down_32" };
        var ups: [4]mtl.Pipeline = undefined;
        var u_done: usize = 0;
        errdefer for (ups[0..u_done]) |p| p.deinit();
        for (up_names, 0..) |name, i| {
            ups[i] = try mtl.Pipeline.init(device, lib, name, false);
            u_done += 1;
        }
        var dns: [4]mtl.Pipeline = undefined;
        var d_done: usize = 0;
        errdefer for (dns[0..d_done]) |p| p.deinit();
        for (dn_names, 0..) |name, i| {
            dns[i] = try mtl.Pipeline.init(device, lib, name, false);
            d_done += 1;
        }
        return .{ .tiles = tiles_p, .gather_x = gather_p, .up = ups, .down = dns };
    }

    pub fn deinit(p: *Pipelines) void {
        p.tiles.deinit();
        p.gather_x.deinit();
        for (p.up) |u| u.deinit();
        for (p.down) |d| d.deinit();
    }
};

pub fn eligible(c: Call) bool {
    return c.rows > 0 and c.k > 0 and c.k % 64 == 0 and c.n > 0 and c.n % 64 == 0 and c.topk > 0 and c.topk <= topk and c.experts > 0;
}

pub fn check(c: Call) !void {
    if (!eligible(c)) return error.BadExpertShape;
}

pub fn encodeTiles(p: *const Pipelines, e: mtl.ComputeEncoder, r: Route, table: Ref, ind: Ref, c: Call) void {
    std.debug.assert(eligible(c));
    e.setPipeline(p.tiles);
    e.setBuffer(r.slots.buf, r.slots.off, 0);
    e.setBuffer(r.nslots.buf, r.nslots.off, 1);
    e.setBuffer(table.buf, table.off, 2);
    e.setBuffer(ind.buf, ind.off, 3);
    e.setValue(TileArgs{ .gx_up = (c.n + up_col_tile - 1) / up_col_tile, .gx_dn = (c.k + col_tile - 1) / col_tile, .max_tiles = maxTiles(c) }, 4);
    e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(32, 1, 1));
}

pub fn encodeGatherX(p: *const Pipelines, e: mtl.ComputeEncoder, x_hq2: Ref, r: Route, x_gath: Ref, c: Call) void {
    std.debug.assert(eligible(c));
    const pairs = c.rows * c.topk;
    e.setPipeline(p.gather_x);
    e.setBuffer(x_hq2.buf, x_hq2.off, 0);
    e.setBuffer(r.pairs.buf, r.pairs.off, 1);
    e.setBuffer(x_gath.buf, x_gath.off, 2);
    e.setValue(XnaxArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = pairs, .limit = 0 }, 3);
    e.dispatchGroups(mtl.Size.of(pairs, 1, 1), mtl.Size.of(128, 1, 1));
}

pub fn encodeUp(p: *const Pipelines, e: mtl.ComputeEncoder, x_hq2: Ref, table: Ref, r: Route, tile_table: Ref, ind: Ref, act: Ref, c: Call, limit: f32) void {
    std.debug.assert(eligible(c));
    const args = XnaxArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = c.rows * c.topk, .limit = limit };
    const ths = [4]u32{ threads, threads, threads, threads };
    for (p.up, ths, 0..) |pipe, th, i| {
        e.setPipeline(pipe);
        e.setBuffer(x_hq2.buf, x_hq2.off, 0);
        e.setBuffer(table.buf, table.off, 1);
        e.setBuffer(tile_table.buf, tile_table.off, 2);
        e.setBuffer(r.pairs.buf, r.pairs.off, 3);
        e.setBuffer(r.weights.buf, r.weights.off, 4);
        e.setBuffer(act.buf, act.off, 5);
        e.setValue(args, 6);
        e.dispatchIndirect(ind.buf, ind.off + i * 16, mtl.Size.of(th, 1, 1));
    }
}

pub fn encodeDown(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, tile_table: Ref, ind: Ref, out: Ref, c: Call) void {
    std.debug.assert(eligible(c));
    const args = XnaxArgs{ .K = c.n, .N = c.k, .topk = c.topk, .pairs = c.rows * c.topk, .limit = 0 };
    for (p.down, 0..) |pipe, i| {
        e.setPipeline(pipe);
        e.setBuffer(act.buf, act.off, 0);
        e.setBuffer(table.buf, table.off, 1);
        e.setBuffer(tile_table.buf, tile_table.off, 2);
        e.setBuffer(out.buf, out.off, 3);
        e.setValue(args, 4);
        e.dispatchIndirect(ind.buf, ind.off + (4 + i) * 16, mtl.Size.of(threads, 1, 1));
    }
}

test "xnax shape guard requires 64-aligned hidden and expert width and MT=128 tile bound" {
    try check(.{ .rows = 256, .k = 5120, .n = 2048, .experts = 384, .topk = 6 });
    try check(.{ .rows = 64, .k = 5120, .n = 2304, .experts = 384, .topk = 6 });
    try std.testing.expect(!eligible(.{ .rows = 64, .k = 5120, .n = 96, .experts = 16, .topk = 6 }));
    try std.testing.expect(!eligible(.{ .rows = 64, .k = 96, .n = 2048, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 64, .k = 5120, .n = 32, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 64, .k = 5120, .n = 96, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 64, .k = 32, .n = 2048, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 64, .k = 96, .n = 2048, .experts = 16, .topk = 6 }));
    try std.testing.expectEqual(@as(u32, 128), tile_rows);
    try std.testing.expectEqual(@as(u32, 396), maxTiles(.{ .rows = 256, .k = 5120, .n = 2048, .experts = 384, .topk = 6 }));
}

test "xnax tile bound covers the 32-row tiles cut below 128 routed pairs" {
    // 96 pairs on one expert are three 32-row tiles; the bound must hold all of them.
    try std.testing.expectEqual(@as(u32, 99), maxTiles(.{ .rows = 16, .k = 5120, .n = 2048, .experts = 384, .topk = 6 }));
    try std.testing.expect(maxTiles(.{ .rows = 16, .k = 5120, .n = 2048, .experts = 1, .topk = 6 }) >= 3);
}
