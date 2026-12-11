//! EXLR8 uses the core's FP32 rotation and fused trellis operator; plain BF16 weights keep their stored bytes.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const xp = core.exlr8_projection;
const bf = core.sensenova_loop.linear_gpu;
pub const Weight = core.dflash_projection.Exlr8Weight;
pub const Runtime = struct {
    pipelines: xp.Pipelines,
    plain: bf.LinearGpu,
    scratch: mtl.Buffer,
    rows: ?@import("exlr8_rows.zig").Runtime = null,
    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Runtime {
        var pipelines = try xp.Pipelines.load(device);
        errdefer pipelines.deinit();
        return .{ .pipelines = pipelines, .plain = bf.LinearGpu.init(a, device), .scratch = try device.buffer(512 * 17408 * 4, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked) };
    }
    pub fn resident(r: Runtime, old: ?mtl.ResidencySet.Follow, next: ?mtl.ResidencySet.Follow) void {
        if (old) |f| mtl.resident.fields.one(r.scratch, f, false);
        if (next) |f| mtl.resident.fields.one(r.scratch, f, true);
    }
    pub fn deinit(r: *Runtime) void {
        if (r.rows) |*v| v.deinit();
        r.pipelines.deinit();
        r.plain.deinit();
        r.scratch.deinit();
    }
    pub fn encode(r: *Runtime, e: mtl.ComputeEncoder, w: Weight, x: xp.Ref, y: xp.Ref, rows: u32, stride: u32) !void {
        switch (w) {
            .rows => |m| try r.rows.?.encode(e, m, x, y, r.scratch, rows, stride),
            .bf16 => |m| try r.plain.encodeBf16(e, m, .{ .buf = x.buf, .off = x.off }, .{ .buf = y.buf, .off = y.off }, rows, stride, false, 1),
            .trellis => |m| {
                const t = m.layout;
                const fit = @max(@as(usize, 1), r.scratch.length() / (@as(usize, t.in) * 4));
                const chunk = if (fit >= 16) fit & ~@as(usize, 15) else fit;
                var at: usize = 0;
                while (at < rows) : (at += chunk) {
                    const take = @min(rows - at, chunk);
                    try xp.encodeRotate(&r.pipelines, e, .{ .buf = x.buf, .off = x.off + at * t.in * 2 }, m.tables.signs, m.tables.halves, .{ .buf = r.scratch }, .{ .rows = @intCast(take), .x_stride = t.in, .r_stride = t.in, .sign = t.sign, .scale = t.scale }, t.in / 128, 1, null);
                    e.barrier();
                    try xp.encodeProject(&r.pipelines, e, .{ .buf = r.scratch }, m.tables, .{ .buf = y.buf, .off = y.off + at * stride * 2 }, take, t.in, stride, false, null);
                    e.barrier();
                }
            },
        }
    }
};
