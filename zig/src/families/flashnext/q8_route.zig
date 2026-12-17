//! Opt-in Qwen4-35B Q8 router. The 16-row comparator is for the private lab only.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const Buf = fz.Buf;
const Run = fz.Run;

pub const Route = struct {
    pipe: [5]?mtl.Pipeline = @splat(null),
    compare: ?mtl.Pipeline = null,
    ref: Buf = undefined,
    stats: Buf = undefined,
    mode: usize = 0,
    audit: bool = false,
    target: usize = 0,
    draft: usize = 0,

    fn prepare(q: *Route, r: *Run, i: usize) !void {
        if (q.pipe[i] != null) return;
        const names = [_][]const u8{ "1", "2", "4", "8" };
        const base = i == 4;
        const src = if (base) @embedFile("q8_route_ref16.metal") else try std.mem.concat(r.arena, u8, &.{ "#define TILE ", names[i], "\n", @embedFile("q8_route.metal") });
        const lib = try mtl.Library.fromSource(r.device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        q.pipe[i] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "route_q8", false));
        if (!base and q.compare == null) {
            q.compare = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "route_compare", false));
            q.ref = .{ .b = try r.buffer(64 * 257 * 4) };
            q.stats = .{ .b = try r.buffer(8) };
        }
    }

    pub fn select(q: *Route, r: *Run, mode: usize, audit: bool) !void {
        if (mode > 6 or (audit and mode == 0)) return error.InvalidRouteMode;
        if (mode != 0) {
            if (r.shape.hidden != 2048 or r.shape.routerRows() != 257 or r.shape.layers != 40 or r.tp != null or !r.serial or r.fsr != null) return error.InvalidRouteShape;
            if (mode == 5) {
                try q.prepare(r, 0);
                try q.prepare(r, 1);
            } else try q.prepare(r, if (mode == 6) 4 else mode - 1);
            if (audit) {
                try q.prepare(r, 0);
                @memset(q.stats.b.slice(u32, 2), 0);
            }
        }
        q.mode = mode;
        q.audit = audit;
        q.target = 0;
        q.draft = 0;
    }

    pub fn encode(q: *Route, r: *Run, role: []const u8, x: Buf, w: Buf, rows_buf: Buf, out: Buf, rows: usize) !void {
        if (rows == 0 or rows > 64 or (q.mode == 6 and rows > 16)) return error.BadRouterRows;
        const i: usize = switch (q.mode) {
            5 => if (rows <= 2) 0 else 1,
            6 => 4,
            else => q.mode - 1,
        };
        if (q.audit) try r.call(role, &.{ x, w, rows_buf }, &.{q.ref});
        r.enc.setPipeline(q.pipe[i].?);
        for ([_]Buf{ x, w, rows_buf, out }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
        if (i == 4) {
            r.enc.dispatchGroups(mtl.Size.of(33, 1, 1), mtl.Size.of(256, 1, 1));
        } else {
            const tile = @as(usize, 1) << @intCast(i);
            r.enc.dispatchGroups(mtl.Size.of(129, (rows + tile - 1) / tile, 1), mtl.Size.of(64, 1, 1));
        }
        if (q.audit) {
            r.enc.setPipeline(q.compare.?);
            for ([_]Buf{ q.ref, out, rows_buf, q.stats }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
            r.enc.dispatchThreads(mtl.Size.of(257 * rows, 1, 1), mtl.Size.of(128, 1, 1));
        }
        if (std.mem.startsWith(u8, role, "mtp:")) q.draft += 1 else q.target += 1;
    }

    pub fn report(q: *Route, seq: u32) void {
        const n = if (q.audit) q.stats.b.slice(u32, 2) else &[_]u32{ 0, 0 };
        std.log.info("Q8_ROUTE {d} {d} {d} {d} {d} {d}", .{ seq, q.mode, q.target, q.draft, n[0], n[1] });
        q.mode = 0;
        q.audit = false;
    }
};
