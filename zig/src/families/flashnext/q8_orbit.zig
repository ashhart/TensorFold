//! Experimental full-vocabulary MTP screen. Only the draft samples from this list.
const std = @import("std");
const fz = @import("replay.zig");
const mtl = @import("metal");
const platform = @import("sys");
const Buf = fz.Buf;
const Run = fz.Run;
const N = 248320;
const ranks = [_]usize{ 128, 256, 512 };
fn alloc(r: *Run, n: usize) !Buf {
    return .{ .b = try r.buffer(n) };
}
pub const Filter = struct {
    mode: u32 = 0,
    audit: bool = false,
    ready: bool = false,
    calls: usize = 0,
    axis: Buf = undefined,
    w: [3]Buf = undefined,
    sb: [3]Buf = undefined,
    measurements: Buf = undefined,
    pages: [8]?*mtl.ComputeEncoder.Capture = @splat(null),
    selection: Buf = undefined,
    pipes: [10]mtl.Pipeline = undefined,
    q: Buf = undefined,
    est: Buf = undefined,
    bins: Buf = undefined,
    ids: Buf = undefined,
    full_ids: Buf = undefined,
    full: Buf = undefined,
    full_n: Buf = undefined,
    dense_word: Buf = undefined,
    stats: Buf = undefined,

    fn get(r: *Run, fd: platform.c.fd_t, offset: *usize, n: usize) !Buf {
        const b = try alloc(r, n);
        try fz.readAll(fd, b.b.slice(u8, n), offset.*);
        offset.* += n;
        return b;
    }
    fn count(a: *const Filter) usize {
        return if (a.mode <= 5) 4096 else 8192;
    }
    pub fn reset(a: *Filter, r: *Run, mode: u32, audit: bool) !void {
        a.mode = mode;
        a.calls = 0;
        a.audit = audit;
        if (mode == 0) return;
        if (!a.ready) {
            const path = platform.getenv("FZ_Q8_MTP_INDEX") orelse return error.OrbitFile;
            _ = try platform.environment.path("FZ_Q8_MTP_INDEX", path);
            const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .CLOEXEC = true });
            if (fd < 0) return error.OrbitRead;
            defer _ = platform.c.close(fd);
            const lib = try mtl.Library.fromSource(r.device, @embedFile("q8_orbit.metal"), mtl.CompileOptions.mlx());
            defer lib.deinit();
            inline for (.{ "om_axes", "om_128", "om_256", "om_512", "om_pick", "om_check", "ot_128", "ot_256", "om_switch", "om_play" }, 0..) |name, i| {
                a.pipes[i] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, name, false));
            }
            var pos: usize = 0;
            a.axis = try get(r, fd, &pos, 512 * 2048 * 2);
            for (ranks, 0..) |k, i| {
                a.w[i] = try get(r, fd, &pos, N * k / 2);
                a.sb[i] = try get(r, fd, &pos, N * k / 16);
            }
            a.q = try alloc(r, 512 * 4);
            a.est = try alloc(r, N * 4);
            a.bins = try alloc(r, 4);
            a.ids = try alloc(r, 8192 * 4);
            a.full = try alloc(r, N * 2);
            a.full_ids = try alloc(r, N * 4);
            a.dense_word = try alloc(r, 4);
            a.stats = try alloc(r, 16);
            a.measurements = try alloc(r, 64);
            a.selection = try alloc(r, 64);
            a.full_n = try alloc(r, 4);
            a.full_n.b.slice(u32, 1)[0] = N;
            for (a.full_ids.b.slice(u32, N), 0..) |*id, i| id.* = @intCast(i);
            a.ready = true;
        }
        a.bins.b.slice(u32, 1)[0] = @intCast(a.count());
        @memset(a.stats.b.slice(u32, 4), 0);
    }
    fn launch(a: *Filter, r: *Run, pipe: usize, args: []const Buf, n: usize) void {
        r.enc.setPipeline(a.pipes[pipe]);
        for (args, 0..) |b, i| r.enc.setBuffer(b.b, b.off, i);
        r.enc.dispatchThreads(mtl.Size.of(n, 1, 1), mtl.Size.of(if (pipe == 8) 256 else 128, 1, 1));
    }
    pub fn select(a: *Filter, m: *fz.Model, x: Buf, md: Buf, out: Buf) !void {
        const r = m.r;
        const h = &m.mtp;
        const f = r.q8_window.?.screen();
        if (f.mode != 1 or h.ids_n != 79616 or r.tp != null or !r.serial or !a.ready) return error.OrbitShape;
        const p = f.p;
        const i: usize = (a.mode - 1) % 3;
        const n = a.count();
        const sample = @import("sample.zig");
        if (a.audit) {
            try m.mtpLane(m.head, "lane_qmm_bytes_grouped@head", x, md, 1, 2048, a.full);
            // The first step precedes the position-keyed sampling loop.
            if (r.head_draw) |d| {
                sample.drawIdAt(r.enc, &r.draws, a.full, a.full_ids, N, d, a.dense_word);
            } else r.argmax(a.full, a.full_n, a.dense_word, a.full_ids, 1);
        }
        a.launch(r, 0, &.{ x, a.axis, a.q }, ranks[i] * 32);
        // Modes 4 and 5 keep the 4,096 buckets and reduce lanes per word.
        const small = a.mode == 4 or a.mode == 5;
        const lanes: usize = if (small) ranks[i] / 16 else 32;
        a.launch(r, if (small) 6 + i else 1 + i, &.{ a.q, a.w[i], a.sb[i], a.est }, N * lanes);
        a.launch(r, 4, &.{ x, p.w, p.s, p.b, a.est, a.bins, a.ids, h.logits }, n * 32);
        if (r.head_draw) |d| {
            sample.drawIdAt(r.enc, &r.draws, h.logits, a.ids, n, d, out);
        } else r.argmax(h.logits, a.bins, out, a.ids, 1);
        if (a.audit) a.launch(r, 5, &.{ a.ids, h.logits, a.full, out, a.dense_word, a.stats }, n);
        a.calls += 1;
    }

    pub fn resetPages(a: *Filter) void {
        for (a.pages) |v| if (v) |t| t.reset();
    }
    pub fn page(a: *Filter, r: *Run, round: usize, copy: bool) !*mtl.ComputeEncoder.Capture {
        const id = round % 4 + 4 * @as(usize, @intFromBool(copy));
        if (a.pages[id]) |v| return v;
        const t = try r.arena.create(mtl.ComputeEncoder.Capture);
        t.* = .{ .icb = try r.ownResource(try mtl.IndirectCommandBuffer.init(r.device, 8192, 31)), .constants = try r.buffer(1024 * 1024) };
        a.pages[id] = t;
        return t;
    }
    pub fn play(a: *Filter, r: *Run, t: *mtl.ComputeEncoder.Capture, turn: usize, mode: u32) void {
        const sizes = [4]u32{ t.lengths[0], t.lengths[1], t.lengths[2], mode };
        r.enc.setPipeline(a.pipes[9]);
        r.enc.setBuffer(a.measurements.b, 16 * ((turn - 1) % 4), 0);
        r.enc.setBytes(std.mem.asBytes(&sizes), 1);
        r.enc.setBuffer(a.selection.b, 0, 2);
        r.enc.dispatchThreads(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
        t.play(r.enc, a.selection.b);
        if (t.tail > 0) {
            const choice = [4]u32{ @as(u32, @intCast(t.commands)) - t.tail, t.tail, 0, mode + 128 };
            r.enc.setPipeline(a.pipes[9]);
            r.enc.setBuffer(a.measurements.b, 16 * (turn % 4), 0);
            r.enc.setBytes(std.mem.asBytes(&choice), 1);
            r.enc.setBuffer(a.selection.b, 0, 2);
            r.enc.dispatchThreads(mtl.Size.of(1, 1, 1), mtl.Size.of(1, 1, 1));
            t.replay(r.enc, a.selection.b);
        }
    }
    pub fn measure(a: *Filter, r: *Run, logits: Buf, w: Buf, turn: usize, j: usize) void {
        std.debug.assert(a.mode == 5 and a.count() == 4096 and j < 2);
        a.launch(r, 8, &.{ a.ids, logits, w.at(4 * (j + 1)), a.measurements.at(16 * (turn % 4) + 8 * j) }, 256);
    }
    pub fn scores(a: *Filter, turn: usize) [4]f32 {
        return a.measurements.b.slice(f32, 16)[4 * (turn % 4) ..][0..4].*;
    }
    pub fn report(a: *Filter, seq: u32) void {
        if (a.mode != 0) {
            const s = a.stats.b.slice(u32, 4);
            std.log.info("Q8_CREST {d} {d} {d} {d}", .{ seq, ranks[(a.mode - 1) % 3], a.count(), if (a.mode == 4 or a.mode == 5) ranks[(a.mode - 1) % 3] / 16 else @as(usize, 32) });
            std.log.info("FZ_Q8_MTP_INDEX {d} {d} {d} {d} {d} {d} {d} {d}", .{ seq, a.mode, @intFromBool(a.audit), a.calls, s[0], s[1], s[2], s[3] });
        }
        a.mode = 0;
    }
};
