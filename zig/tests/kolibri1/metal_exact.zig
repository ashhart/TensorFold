//! The selftest's exact gate: Metal's every token and every route equal the float64 reference's, no exceptions.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const k1 = @import("kolibri1_metal");

const fwd = k1.forward;

/// Host plants on a copy of Metal's outputs: one row's winner moved, or one row's route reordered.
pub const Plant = enum { none, swap, route };

/// against's cache:1: each call past position 0 then flips the low bit of its first new K value on layer 0.
pub var plant_cache = false;

/// `ids` through `m` in calls of `chunk` rows (one row at a time from `singles` on): every row's logits.
pub fn run(a: std.mem.Allocator, m: *fwd.Model, ids: []const u32, chunk: usize, singles: usize, res: ?mtl.Buffer, picks: ?mtl.Buffer, top: ?fwd.Top) ![]f32 {
    const v = m.c.vocab;
    const out = try a.alloc(f32, ids.len * v);
    var at: usize = 0;
    while (at < ids.len) {
        const n = if (at >= singles) 1 else @min(chunk, singles - at);
        const t: fwd.Taps = .{ .buf = if (at == 0 and n == ids.len) res else null, .picks = if (picks) |b| .{ .buf = b, .rows = ids.len, .at = at } else null, .top = top };
        const lg = try m.forward(ids[at..][0..n], true, t);
        @memcpy(out[at * v ..][0 .. n * v], lg);
        if (plant_cache and m.p > n) { // later calls read it; a whole prompt in one call never does
            const kvd = m.c.kv_heads * m.c.head_dim;
            const slot = if (m.c.full[0]) m.p - n else (m.p - n) % m.ring;
            m.k[0].slice(u16, (slot + 1) * kvd)[slot * kvd] ^= 1;
        }
        at += n;
    }
    return out;
}

/// The smallest gaps the reference's choices stand on: top token over the next, each pick over the next (ties apart).
fn margins(c: k1.config.Config, want: []const f64, own: []const []u32, keys: []const []f64) struct { token: f64, route: f64, ties: usize } {
    var token: f64 = std.math.inf(f64);
    for (0..want.len / c.vocab) |r| {
        const w = want[r * c.vocab ..][0..c.vocab];
        const top = std.mem.indexOfMax(f64, w);
        for (w, 0..) |x, i| if (i != top) {
            token = @min(token, w[top] - x);
        };
    }
    var route: f64 = std.math.inf(f64);
    var ties: usize = 0;
    const slots = c.top_k + 1;
    for (own, keys) |o, kk| for (0..o.len / slots) |r| {
        const p = o[r * slots ..][0..c.top_k];
        const kr = kk[r * c.experts ..][0..c.experts];
        var out: f64 = -std.math.inf(f64);
        for (kr, 0..) |x, e| if (std.mem.indexOfScalar(u32, p, @intCast(e)) == null) {
            out = @max(out, x);
        };
        for (0..c.top_k) |s| {
            const g = kr[p[s]] - (if (s + 1 < c.top_k) kr[p[s + 1]] else out);
            if (g == 0) ties += 1 else route = @min(route, g);
        }
    };
    return .{ .token = token, .route = route, .ties = ties };
}

/// Rows whose Metal token or route differs from the reference's, the first one printed.
fn differ(name: []const u8, c: k1.config.Config, got: []const f32, want: []const f64, picks: []const u32, own: []const []u32) bool {
    const v = c.vocab;
    const slots = c.top_k + 1;
    const n = want.len / v;
    var tokens: usize = 0;
    var routes: usize = 0;
    for (0..n) |r| {
        const mine = std.mem.indexOfMax(f32, got[r * v ..][0..v]);
        const top = std.mem.indexOfMax(f64, want[r * v ..][0..v]);
        if (mine != top) {
            if (tokens == 0) std.debug.print("  row {d}: Metal's token {d}, the reference's {d}\n", .{ r, mine, top });
            tokens += 1;
        }
    }
    for (own, 0..) |o, l| for (0..n) |r| {
        const dev = picks[(l * n + r) * slots ..][0..slots];
        if (std.mem.eql(u32, dev, o[r * slots ..][0..slots])) continue;
        if (routes == 0) std.debug.print("  layer {d} row {d}: Metal's route {any}, the reference's {any}\n", .{ l, r, dev, o[r * slots ..][0..slots] });
        routes += 1;
    };
    const ok = tokens == 0 and routes == 0;
    std.debug.print("{s} exact {s}: tokens differ on {d} of {d} rows, routes on {d} of {d} rows x layers\n", .{ if (ok) "PASS" else "FAIL", name, tokens, n, routes, n * own.len });
    return ok;
}

/// The gate on `shape`'s decisive checkpoint (in `base`-exact): one call and 16-row calls, both exact.
pub fn gate(a: std.mem.Allocator, gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, base: []const u8, shape: k1.fixture.Shape, ids: []const u32, ctl: fwd.Ctl, plant: Plant) !bool {
    const path = try std.fmt.allocPrint(a, "{s}-exact", .{base});
    try std.Io.Dir.cwd().createDirPath(io, path);
    var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    if (dir.access(io, "config.json", .{})) |_| {} else |_| try k1.fixture.write(gpa, io, dir, k1.fixture.decisiveOf(shape));
    var w = try k1.weights.load(gpa, io, device, path);
    defer w.deinit();
    const c = w.config;
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, path);
    defer ck.close();
    var map = try k1.names.map(gpa, &ck, c);
    defer map.deinit();
    const n = ids.len;
    const slots = c.top_k + 1;
    const own = try a.alloc([]u32, c.layers);
    const keys = try a.alloc([]f64, c.layers);
    for (own, keys) |*o, *k| {
        o.* = try a.alloc(u32, n * slots);
        k.* = try a.alloc(f64, n * c.experts);
    }
    const want = try k1.ref.runWith(a, &map, c, ids, .{ .picks = own, .keys = keys }); // its own routes throughout
    const m = margins(c, want.logits, own, keys);
    std.debug.print("info exact reference: smallest top-1 margin {e:.3}, smallest route gap {e:.3}, {d} exact ties (experts 0 and 1)\n", .{ m.token, m.route, m.ties });
    var ok = true;
    const picks_buf = try device.buffer(c.layers * n * slots * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();
    for ([_]struct { name: []const u8, chunk: usize, singles: usize }{ .{ .name = "A one call", .chunk = n, .singles = n }, .{ .name = "B 16-row calls, 1-row from 592", .chunk = 16, .singles = 592 } }) |arm| {
        var model = try fwd.Model.init(gpa, device, &w, n, arm.chunk, ctl);
        defer model.deinit();
        const got = try run(a, &model, ids, arm.chunk, arm.singles, null, picks_buf, null);
        const picks = try a.dupe(u32, picks_buf.slice(u32, c.layers * n * slots));
        if (plant == .swap) { // row 0's second-best token lifted past its winner
            const row = got[0..c.vocab];
            const top = std.mem.indexOfMax(f32, row);
            row[if (top == 0) 1 else 0] = row[top] + 1;
        }
        if (plant == .route) std.mem.swap(u32, &picks[2], &picks[3]); // layer 0, row 0: two picks reordered
        ok = differ(arm.name, c, got, want.logits, picks, own) and ok;
    }
    return ok;
}
