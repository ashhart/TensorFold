//! Prefix cache snapshot save/restore hooks for Dory 2DSD-DFlash drafter rings.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const dc = @import("metal_dflash2_config.zig");
const backend = @import("metal_backend.zig");
const dp = @import("metal_dflash2_pipes.zig");
const ds = @import("metal_dflash2_state.zig");
const abs = @import("metal_dflash2_absorb.zig");
const parent = @import("metal_dflash2.zig");

const Stream = lanes.Stream;
const Drafter = parent.Drafter;
const Lane = ds.Lane;
const Snap = ds.Snap;
const failed = dp.failed;

pub fn snapBytes(d: *const Drafter, at: u32) u64 {
    const rows: u64 = @min(@as(u64, at), dc.global_window);
    return rows * @as(u64, d.config.layers) * 2 * @as(u64, d.config.kvDim()) * 2;
}

pub fn saveSnap(d: *Drafter, stream: *Stream, at: u32) !?Snap {
    try d.settleAbsorb();
    const l = d.lanes.get(stream) orelse return null;
    if (at == 0) return .{};
    if (!l.made or l.end != at) return error.DFlash2SnapshotOutOfStep;
    const lo: u64 = @max(l.end -| dc.global_window, l.from);
    const rows: usize = @intCast(l.end - lo);
    const row_bytes: usize = d.config.kvDim() * 2;
    const total: u64 = @as(u64, rows) * @as(u64, d.config.layers) * 2 * row_bytes;
    if (rows == 0) return .{ .from = lo, .end = l.end, .bytes = 0 };
    const buf = try d.target.device.buffer(@intCast(@max(total, 16)), mtl.ResourceOptions.private);
    errdefer buf.deinit();
    const ring_len: usize = d.ring;
    const first: usize = @intCast(lo % ring_len);
    const n0: usize = @min(rows, ring_len - first);
    const n1: usize = rows - n0;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = d.target.queue.commandBuffer();
    const e = cb.blit();
    var off: usize = 0;
    for (0..d.config.layers) |i| {
        e.copy(l.k[i], first * row_bytes, buf, off, n0 * row_bytes);
        off += n0 * row_bytes;
        if (n1 > 0) {
            e.copy(l.k[i], 0, buf, off, n1 * row_bytes);
            off += n1 * row_bytes;
        }
        e.copy(l.v[i], first * row_bytes, buf, off, n0 * row_bytes);
        off += n0 * row_bytes;
        if (n1 > 0) {
            e.copy(l.v[i], 0, buf, off, n1 * row_bytes);
            off += n1 * row_bytes;
        }
    }
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| return failed(msg);
    return .{ .buf = buf, .from = lo, .end = l.end, .bytes = total };
}

pub fn ensureLanePreOpen(d: *Drafter, stream: *Stream) !*Lane {
    if (d.lanes.get(stream)) |l| return l;
    const l = try d.gpa.create(Lane);
    errdefer d.gpa.destroy(l);
    l.* = .{ .k = undefined, .v = undefined, .pre_opened = true };
    try d.lanes.put(d.gpa, stream, l);
    return l;
}

pub fn restoreSnap(d: *Drafter, stream: *Stream, snap: ?*const Snap, at: usize) !void {
    try d.settleAbsorb();
    const l = try ensureLanePreOpen(d, stream);
    const s = snap orelse return error.DFlash2SnapshotMissing;
    if (s.end != at) return error.DFlash2SnapshotGeometry;
    try d.makeRing(l);
    const rows: usize = @intCast(s.end - s.from);
    if (rows > 0) {
        const buf = s.buf orelse return error.DFlash2SnapshotGeometry;
        const row_bytes: usize = d.config.kvDim() * 2;
        const ring_len: usize = d.ring;
        const first: usize = @intCast(s.from % ring_len);
        const n0: usize = @min(rows, ring_len - first);
        const n1: usize = rows - n0;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = d.target.queue.commandBuffer();
        const e = cb.blit();
        var off: usize = 0;
        for (0..d.config.layers) |i| {
            e.copy(buf, off, l.k[i], first * row_bytes, n0 * row_bytes);
            off += n0 * row_bytes;
            if (n1 > 0) {
                e.copy(buf, off, l.k[i], 0, n1 * row_bytes);
                off += n1 * row_bytes;
            }
            e.copy(buf, off, l.v[i], first * row_bytes, n0 * row_bytes);
            off += n0 * row_bytes;
            if (n1 > 0) {
                e.copy(buf, off, l.v[i], 0, n1 * row_bytes);
                off += n1 * row_bytes;
            }
        }
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| return failed(msg);
    }
    l.from = s.from;
    l.end = s.end;
    l.held_len = 0;
}

pub fn resetLane(d: *Drafter, stream: *Stream) void {
    d.settleAbsorb() catch {};
    if (d.lanes.get(stream)) |l| {
        l.from = 0;
        l.end = 0;
        l.held_len = 0;
    }
}

pub fn releasePreOpened(d: *Drafter, stream: *Stream) void {
    d.settleAbsorb() catch {};
    if (d.lanes.get(stream)) |l| if (l.pre_opened) {
        _ = d.lanes.remove(stream);
        d.dropLane(l);
    };
}

pub fn absorbTap(d: *Drafter, stream: *Stream, feat: lanes.backend.Features, start: u64) !void {
    try d.settleAbsorb();
    const l = try ensureLanePreOpen(d, stream);
    if (l.end >= start + feat.rows) return;
    try abs.absorbFn(d, &.{.{
        .stream = stream,
        .features = feat,
        .start = start,
        .follow = &.{},
        .prompt = true,
    }});
    try d.settleAbsorb();
}

pub fn snapHook(d: *Drafter) backend.DrafterSnap {
    const H = struct {
        fn bytesFn(ptr: *anyopaque, at: u32) u64 {
            return Drafter.cast(ptr).snapBytes(at);
        }
        fn saveFn(ptr: *anyopaque, s: *Stream, at: u32) anyerror!?*anyopaque {
            const self = Drafter.cast(ptr);
            const sn = (try self.saveSnap(s, at)) orelse return null;
            const box = try self.gpa.create(Snap);
            box.* = sn;
            return box;
        }
        fn restoreFn(ptr: *anyopaque, s: *Stream, raw: ?*anyopaque, at: usize) anyerror!void {
            const sn: ?*const Snap = if (raw) |r| @ptrCast(@alignCast(r)) else null;
            try Drafter.cast(ptr).restoreSnap(s, sn, at);
        }
        fn absorbTapFn(ptr: *anyopaque, s: *Stream, feat: lanes.backend.Features, start: u64) anyerror!void {
            try Drafter.cast(ptr).absorbTap(s, feat, start);
        }
        fn resetFn(ptr: *anyopaque, s: *Stream) void {
            Drafter.cast(ptr).resetLane(s);
        }
        fn releasePreOpenedFn(ptr: *anyopaque, s: *Stream) void {
            releasePreOpened(Drafter.cast(ptr), s);
        }
        fn dropFn(ptr: *anyopaque, raw: *anyopaque) void {
            const self = Drafter.cast(ptr);
            const box: *Snap = @ptrCast(@alignCast(raw));
            box.deinit();
            self.gpa.destroy(box);
        }
        fn resFn(_: *anyopaque, raw: *anyopaque, hook: ?mtl.ResidencySet.Follow) void {
            const box: *Snap = @ptrCast(@alignCast(raw));
            box.setResident(hook);
        }
    };
    return .{
        .ctx = d,
        .bytes = H.bytesFn,
        .save = H.saveFn,
        .restore = H.restoreFn,
        .absorb_tap = H.absorbTapFn,
        .reset = H.resetFn,
        .release_preopened = H.releasePreOpenedFn,
        .drop = H.dropFn,
        .set_resident = H.resFn,
    };
}
