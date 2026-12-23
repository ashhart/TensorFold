//! DeepSeek V4.1 native MXFP4 decode on M5+ Metal 4 (seq W1->W3 U4 + 128T down + single-pass count<=8 + NAX).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ex = @import("experts.zig");

pub const Ref = ex.Ref;
pub const Route = ex.Route;
pub const Call = ex.Call;
pub const gemv_threads: u32 = 256;
pub const down_threads: u32 = 128;
pub const nax_threads: u32 = 128;

const XdecArgs = extern struct { K: u32, N: u32, topk: u32, rows_max: u32, limit: f32 };

pub fn available(device: mtl.Device) bool {
    return device.tensorUnits() and mtl.objc.osVersion().major >= 26;
}

pub const Pipelines = struct {
    up_r1: mtl.Pipeline,
    up: mtl.Pipeline,
    up_nax: mtl.Pipeline,
    down_r1: mtl.Pipeline,
    down: mtl.Pipeline,
    down_nax: mtl.Pipeline,

    pub fn load(device: mtl.Device) !?Pipelines {
        if (!available(device)) return null;
        return try loadSource(device, sources.dsv41.xdec);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const up1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_up_r1", false);
        errdefer up1.deinit();
        const up_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_up", false);
        errdefer up_p.deinit();
        const up_n = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_up_nax", false);
        errdefer up_n.deinit();
        const dn1 = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_down_r1", false);
        errdefer dn1.deinit();
        const dn_p = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_down", false);
        errdefer dn_p.deinit();
        const dn_n = try mtl.Pipeline.init(device, lib, "tf_dsv41_xdec_down_nax", false);
        return .{ .up_r1 = up1, .up = up_p, .up_nax = up_n, .down_r1 = dn1, .down = dn_p, .down_nax = dn_n };
    }

    pub fn deinit(p: *Pipelines) void {
        p.up_r1.deinit();
        p.up.deinit();
        p.up_nax.deinit();
        p.down_r1.deinit();
        p.down.deinit();
        p.down_nax.deinit();
    }
};

pub fn eligible(c: Call) bool {
    return c.rows > 0 and c.k > 0 and c.k % 32 == 0 and c.n > 0 and c.n % 64 == 0 and c.topk > 0 and c.topk <= ex.topk and c.experts > 0;
}

pub fn check(c: Call) !void {
    if (!eligible(c)) return error.BadExpertShape;
}

pub fn encodeUp(p: *const Pipelines, e: mtl.ComputeEncoder, x_hq2: Ref, table: Ref, r: Route, act: Ref, c: Call, limit: f32) void {
    std.debug.assert(eligible(c));
    const max_slots = @min(c.rows * c.topk, c.experts);
    const args = XdecArgs{ .K = c.k, .N = c.n, .topk = c.topk, .rows_max = c.rows, .limit = limit };
    e.setPipeline(if (c.rows == 1) p.up_r1 else p.up);
    e.setBuffer(x_hq2.buf, x_hq2.off, 0);
    e.setBuffer(table.buf, table.off, 1);
    e.setBuffer(r.slots.buf, r.slots.off, 2);
    e.setBuffer(r.nslots.buf, r.nslots.off, 3);
    e.setBuffer(r.pairs.buf, r.pairs.off, 4);
    e.setBuffer(r.weights.buf, r.weights.off, 5);
    e.setBuffer(act.buf, act.off, 6);
    e.setValue(args, 7);
    e.dispatchGroups(mtl.Size.of(c.n / 32, max_slots, 1), mtl.Size.of(gemv_threads, 1, 1));
    if (c.rows > 32) {
        e.setPipeline(p.up_nax);
        e.dispatchGroups(mtl.Size.of(c.n / 32, max_slots, 1), mtl.Size.of(nax_threads, 1, 1));
    }
}

pub fn encodeDown(p: *const Pipelines, e: mtl.ComputeEncoder, act: Ref, table: Ref, r: Route, out: Ref, c: Call) void {
    std.debug.assert(eligible(c));
    const max_slots = @min(c.rows * c.topk, c.experts);
    const args = XdecArgs{ .K = c.n, .N = c.k, .topk = c.topk, .rows_max = c.rows, .limit = 0 };
    e.setPipeline(if (c.rows == 1) p.down_r1 else p.down);
    e.setBuffer(act.buf, act.off, 0);
    e.setBuffer(table.buf, table.off, 1);
    e.setBuffer(r.slots.buf, r.slots.off, 2);
    e.setBuffer(r.nslots.buf, r.nslots.off, 3);
    e.setBuffer(out.buf, out.off, 4);
    e.setValue(args, 5);
    e.dispatchGroups(mtl.Size.of(c.k / 16, max_slots, 1), mtl.Size.of(down_threads, 1, 1));
    if (c.rows > 32) {
        e.setPipeline(p.down_nax);
        e.dispatchGroups(mtl.Size.of(c.k / 32, max_slots, 1), mtl.Size.of(nax_threads, 1, 1));
    }
}

test "xdec shape guard requires 64-aligned expert width" {
    try check(.{ .rows = 16, .k = 5120, .n = 2048, .experts = 384, .topk = 6 });
    try check(.{ .rows = 1, .k = 5120, .n = 2304, .experts = 384, .topk = 6 });
    try std.testing.expect(!eligible(.{ .rows = 16, .k = 5120, .n = 96, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 16, .k = 5120, .n = 32, .experts = 16, .topk = 6 }));
    try std.testing.expectError(error.BadExpertShape, check(.{ .rows = 16, .k = 5120, .n = 96, .experts = 16, .topk = 6 }));
}

test "xdec runs a lone row through the multi-row chain, so its bits never depend on its expert's rows" {
    const src = sources.dsv41.xdec;
    try std.testing.expect(std.mem.indexOf(u8, src, "pipe1") == null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (rem == 1u) xdec_up_multi<1>(") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "if (rem == 1u) xdec_down_multi<1>(") != null);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, src, "_multi<1>(X, table[e]") + std.mem.count(u8, src, "_multi<1>(act, table[e]"));
}
