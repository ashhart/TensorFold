//! Q8 vocabulary filtering for three- or four-row decode; seeds and surviving scores use unmodified Q8 weights.
const std = @import("std");
const fz = @import("replay.zig");
const mtl = @import("metal");
const Buf = fz.Buf;
const Run = fz.Run;
const N = 248320;
const Bins = N / 512;
const R = 3;
const Tiles = 2;
const rows = @import("rows_w.zig");

pub const Sieve = struct {
    tighter: bool = false,
    requested: u32 = 0,
    mode: u32 = 0,
    launches: usize = 0,
    prepared: bool = false,
    initialized: bool = false,
    pack_count: usize = 0,
    head_id: usize = 0,
    p: rows.Product = undefined,
    extra: bool = false,
    extended: bool = false,
    pipe: [8]mtl.Pipeline = undefined,
    coarse: Buf = undefined,
    rad: Buf = undefined,
    scores: Buf = undefined,
    leaders: Buf = undefined,
    cutoff: Buf = undefined,
    reference: Buf = undefined,
    stats: Buf = undefined,

    fn create(r: *Run, n: usize) !Buf {
        return .{ .b = try r.buffer(n) };
    }
    pub fn select(q: *Sieve, m: *fz.Model, supported: bool) !void {
        q.mode = 0;
        q.launches = 0;
        q.pack_count = 0;
        if (q.requested == 0 or !supported) return;
        const r = m.r;
        if (r.tp != null or !r.serial or r.device.tensorUnits() or r.fsr != null) return error.InvalidSieve;
        const d = m.head.rows orelse return error.MissingHeadRows;
        if (d.members.len != 1 or d.n != N or d.k != 2048 or d.members[0].col != 0) return error.ChangedSieveHead;
        const h = d.members[0].p;
        if (h.group != 64 or h.bits != 8 or h.n != N or h.k != 2048 or h.w.off != 0 or h.s.off != 0 or h.b.off != 0) return error.ChangedSieveWeights;
        if (!q.prepared) {
            const lib = try mtl.Library.fromSource(r.device, @embedFile("q8_facet.metal"), mtl.CompileOptions.mlx());
            defer lib.deinit();
            inline for (.{ "sv_pack", "sv_approx", "sv_seeds", "sv_cut", "sv_finish", "sv_audit" }, 0..) |name, i| {
                q.pipe[i] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, name, false));
            }
            q.coarse = try create(r, if (q.tighter) N * 1152 else N * 1024);
            q.rad = try create(r, N * 4);
            q.scores = try create(r, 4 * N * 4);
            q.leaders = try create(r, 4 * Bins * 4);
            q.cutoff = try create(r, 4 * 8);
            q.stats = try create(r, 6 * 4);
            q.reference = try create(r, 2 * 4 * N);
            q.p = h;
            q.head_id = @intFromPtr(d);
            q.prepared = true;
        }

        if (q.extra and !q.extended) {
            if (!q.tighter) return error.BadExtraSieve;
            inline for (.{ "2", "4" }, 0..) |digit, index| {
                const lib = try mtl.Library.fromSource(r.device, "#define SV_ROWS " ++ digit ++ "\n" ++ @embedFile("q8_facet.metal"), mtl.CompileOptions.mlx());
                defer lib.deinit();
                q.pipe[6 + index] = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "sv_approx", false));
            }
            q.extended = true;
        }
        if (@intFromPtr(d) != q.head_id or h.w.b.id != q.p.w.b.id or h.s.b.id != q.p.s.b.id or h.b.b.id != q.p.b.b.id) return error.StaleSieve;
        if (q.requested == 2) @memset(q.stats.b.slice(u32, 6), 0);
        q.mode = q.requested;
    }
    fn launch(q: *Sieve, r: *Run, i: usize, args: []const Buf, n: usize, batch: usize, threads: usize) void {
        r.enc.setPipeline(q.pipe[i]);
        for (args, 0..) |a, j| r.enc.setBuffer(a.b, a.off, j);
        r.enc.dispatchThreads(mtl.Size.of(n, batch, 1), mtl.Size.of(threads, 1, 1));
    }
    pub fn encode(q: *Sieve, m: *fz.Model, x: Buf, y: Buf, n: usize) !bool {
        if (q.mode == 0 or (n != R and !(q.extra and n >= 2 and n <= 4)) or m.r.limit != null or m.r.skip != 0) return false;
        const r = m.r;
        const p = q.p;
        if (q.mode == 2) try m.lane(x, 2048, m.head, "lane_qmm_bytes_grouped@head", q.reference);
        if (!q.initialized) {
            q.launch(r, 0, &.{ p.w, p.s, p.b, q.coarse, q.rad }, N * 32, 1, 256);
            q.initialized = true;
            q.pack_count += 1;
        }
        q.launch(r, switch (n) {
            2 => 6,
            4 => 7,
            else => 1,
        }, &.{ x, q.coarse, p.s, p.b, q.scores }, N * 32 / Tiles, 1, 64);
        q.launch(r, 2, &.{ x, p.w, p.s, p.b, q.scores, q.leaders }, Bins * 32, n, 32);
        q.launch(r, 3, &.{ x, q.leaders, q.cutoff }, 32, n, 32);
        q.launch(r, 4, &.{ x, p.w, p.s, p.b, q.scores, q.rad, q.cutoff, y }, N, n, 64);
        if (q.mode == 2) q.launch(r, 5, &.{ q.reference, y, q.scores, q.rad, q.cutoff, q.stats }, N, n, 128);
        q.launches += 1;
        return true;
    }
    pub fn report(q: *Sieve, seq: u32) void {
        const t = if (q.mode == 2) q.stats.b.slice(u32, 6) else &[_]u32{ 0, 0, 0, 0, 0, 0 };
        std.log.info("Q8_SIEVE {d} {d} {d} {d} {d} {d} {d} {d} {d} {d} {d}", .{ seq, q.requested, q.mode, q.launches, q.pack_count, t[0], t[1], t[2], t[3], t[4], t[5] });
        std.log.info("Q8_FACET {d} {d} {d}", .{ seq, @intFromBool(q.tighter), q.launches });
        q.mode = 0;
        q.requested = 0;
    }
};
