//! DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (MT=128, 0-ULP bfloat16, indirect dispatch).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ex = @import("experts.zig");

pub const Ref = ex.Ref;
pub const Route = ex.Route;
pub const Call = ex.Call;
pub const topk = ex.topk;
pub const tile_rows: u32 = 128;
pub const col_tile: u32 = 64;
pub const threads: u32 = 256;

const TileArgs = extern struct { gx_up: u32, gx_dn: u32, max_tiles: u32 };
const XnaxArgs = extern struct { K: u32, N: u32, topk: u32, pairs: u32, limit: f32 };

/// Metal 4 NAX MXFP4 grouped prefill gate: Apple M5+ tensor units on macOS 26+.
pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

/// Upper bound on MT=128 tiles for `c`.
pub fn maxTiles(c: Call) u32 {
    const pairs = c.rows * c.topk;
    return pairs / tile_rows + @min(c.experts, pairs);
}

pub const Pipelines = struct {
    tiles: mtl.Pipeline,
    gather_x: mtl.Pipeline,
    up: mtl.Pipeline,
    down: mtl.Pipeline,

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
        const up_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xnax_up", false);
        errdefer up_p.deinit();
        const down_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xnax_down", false);
        return .{ .tiles = tiles_p, .gather_x = gather_p, .up = up_p, .down = down_p };
    }

    pub fn deinit(p: *Pipelines) void {
        p.tiles.deinit();
        p.gather_x.deinit();
        p.up.deinit();
        p.down.deinit();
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
    e.setValue(TileArgs{ .gx_up = (c.n + col_tile - 1) / col_tile, .gx_dn = (c.k + col_tile - 1) / col_tile, .max_tiles = maxTiles(c) }, 4);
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
    e.setPipeline(p.up);
    e.setBuffer(x_hq2.buf, x_hq2.off, 0);
    e.setBuffer(table.buf, table.off, 1);
    e.setBuffer(tile_table.buf, tile_table.off, 2);
    e.setBuffer(r.pairs.buf, r.pairs.off, 3);
    e.setBuffer(r.weights.buf, r.weights.off, 4);
    e.setBuffer(act.buf, act.off, 5);
    e.setValue(XnaxArgs{ .K = c.k, .N = c.n, .topk = c.topk, .pairs = c.rows * c.topk, .limit = limit }, 6);
    e.dispatchIndirect(ind.buf, ind.off, mtl.Size.of(threads, 1, 1));
}

pub fn encodeDown(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, tile_table: Ref, ind: Ref, out: Ref, c: Call) void {
    std.debug.assert(eligible(c));
    e.setPipeline(p.down);
    e.setBuffer(act.buf, act.off, 0);
    e.setBuffer(table.buf, table.off, 1);
    e.setBuffer(tile_table.buf, tile_table.off, 2);
    e.setBuffer(out.buf, out.off, 3);
    e.setValue(XnaxArgs{ .K = c.n, .N = c.k, .topk = c.topk, .pairs = c.rows * c.topk, .limit = 0 }, 4);
    e.dispatchIndirect(ind.buf, ind.off + 16, mtl.Size.of(threads, 1, 1));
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
