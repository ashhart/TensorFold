//! The real layer's gate: one backend's logits and routes against the float64 reference (ref.zig), one bound for all.
const std = @import("std");
const names = @import("names.zig");
const ref = @import("ref.zig");
const fixture = @import("fixture.zig");
const Config = @import("config.zig").Config;

/// A bf16 rounding the other way moves a value by an ulp, at most 2^-7 of it; a threshold, not a worst case.
pub const ulp: f64 = 1.0 / 128.0;
/// bf16 steps to the keys: normed input, qkv, q/k after norm+RoPE, P numerator (CUDA), attention output, o, MoE input.
pub const key_steps = 7;
/// Then the expert activation, the MoE output and the head's normed input.
pub const logit_steps = 10;
/// First order, a step moves a row by at most an ulp of its largest value; steps add (of the largest |router logit|).
pub const key_bound = key_steps * ulp;
/// The same for the logits: 10 steps, of the row's largest |logit|.
pub const logit_bound = logit_steps * ulp;

/// Plants just past the bound: the widest row's first logit, or a route swap whose reference gap is past it.
pub const Plant = enum { none, logit, route };

/// The reference's own run: every layer's picks and fp32 keys, and the logits on its own routes.
pub const Reference = struct {
    map: *const names.Map,
    c: Config,
    ids: []const u32,
    picks: []const []u32, // [layer][row * (top_k + 1)]
    keys: []const []f64, // [layer][row * experts]
    logits: []const f64, // [row * vocab]
};

pub fn reference(a: std.mem.Allocator, map: *const names.Map, c: Config, ids: []const u32) !Reference {
    const n = ids.len;
    const picks = try a.alloc([]u32, c.layers);
    const keys = try a.alloc([]f64, c.layers);
    for (picks, keys) |*p, *k| {
        p.* = try a.alloc(u32, n * (c.top_k + 1));
        k.* = try a.alloc(f64, n * c.experts);
    }
    const out = try ref.runWith(a, map, c, ids, .{ .picks = picks, .keys = keys });
    return .{ .map = map, .c = c, .ids = ids, .picks = picks, .keys = keys, .logits = out.logits };
}

/// Each key may move by the key bound, so two keys' order may turn over a reference gap under twice it.
pub fn gapBound(r: *const Reference, layer: usize, row: usize) f64 {
    const e = r.c.experts;
    var most: f64 = 0;
    for (r.keys[layer][row * e ..][0..e], 0..) |k, i| most = @max(most, @abs(k - ref.bf16At(r.map.layers[layer].bias.?, i)));
    return 2 * key_bound * most;
}

/// The reference gap `route` needs: its largest order inversion or omitted key over its lowest pick (<= 0: its own).
pub fn need(r: *const Reference, layer: usize, row: usize, route: []const u32) f64 {
    const c = r.c;
    const ky = r.keys[layer][row * c.experts ..][0..c.experts];
    const picked = route[0..c.top_k];
    if (route[c.top_k] != c.experts) return std.math.inf(f64);
    var low = std.math.inf(f64);
    var worst = -std.math.inf(f64);
    for (picked) |e| {
        if (e >= c.experts) return std.math.inf(f64);
        if (low != std.math.inf(f64)) worst = @max(worst, ky[e] - low);
        low = @min(low, ky[e]);
    }
    for (ky, 0..) |k, e| if (std.mem.indexOfScalar(u32, picked, @intCast(e)) == null) {
        worst = @max(worst, k - low);
    };
    return worst;
}

/// Every row whose route in `got` differs from `want`'s, with each one's reference gap; returns how many are past.
pub fn flips(r: *const Reference, name: []const u8, got: []const u32, want: []const u32, info: bool) usize {
    const n = r.ids.len;
    const slots = r.c.top_k + 1;
    var past: usize = 0;
    var count: usize = 0;
    var worst: f64 = 0; // the largest gap needed, of the row's largest |router logit|
    for (0..got.len / slots) |i| {
        const x = got[i * slots ..][0..slots];
        const y = want[i * slots ..][0..slots];
        if (std.mem.eql(u32, x, y)) continue;
        count += 1;
        const lim = gapBound(r, i / n, i % n);
        const gx = need(r, i / n, i % n, x);
        if (!(gx < lim)) past += 1;
        worst = @max(worst, gx / lim * 2 * key_bound);
        std.debug.print("  {s} flip layer {d} row {d}: {any} for {any}, reference gap {e:.3} (other {e:.3}), bound {e:.3}{s}\n", .{ name, i / n, i % n, x, y, @max(gx, 0), @max(need(r, i / n, i % n, y), 0), lim, if (gx < lim) "" else " PAST THE BOUND" });
    }
    std.debug.print("{s} {s}: {d} route flips, {d} past the bound; largest gap needed {e:.3} of the row's largest |router logit| (bound {e:.3})\n", .{ if (info) "info" else if (past == 0) "PASS" else "FAIL", name, count, past, worst, 2 * key_bound });
    return past;
}

/// One arm: routes against the reference's keys, logits against the reference run on the arm's own routes.
pub fn judge(a: std.mem.Allocator, r: *const Reference, name: []const u8, logits: []const f32, routes: []const u32, plant: Plant) !bool {
    const c = r.c;
    const n = r.ids.len;
    const slots = c.top_k + 1;
    // an invalid route first: forced, the reference would index past the experts
    if (fixture.badRoute(routes, n, c.top_k, c.experts)) |w| {
        std.debug.print("FAIL {s}: layer {d} row {d} is not a route\n", .{ name, w.layer, w.row });
        return false;
    }
    var same = true;
    const forced = try a.alloc([]const u32, c.layers);
    for (forced, 0..) |*f, l| {
        f.* = routes[l * n * slots ..][0 .. n * slots];
        same = same and std.mem.eql(u32, f.*, r.picks[l]);
    }
    const want = if (same) r.logits else (try ref.runWith(a, r.map, c, r.ids, .{ .force = forced })).logits;
    var got = logits;
    if (plant == .logit) { // on the row with the largest scale, so an all-zero row cannot hide it
        var at: usize = 0;
        for (0..n) |row| if (rowMax(want[row * c.vocab ..][0..c.vocab]) > rowMax(want[at * c.vocab ..][0..c.vocab])) {
            at = row;
        };
        const scale = rowMax(want[at * c.vocab ..][0..c.vocab]);
        if (!(scale > 0)) return error.NoScaleToPlantOn;
        const g = try a.dupe(f32, logits);
        g[at * c.vocab] = @floatCast(want[at * c.vocab] + logit_bound * scale * 1.001);
        got = g;
    }
    var rt = routes;
    if (plant == .route) rt = try plantRoute(a, r, routes);
    var mine: std.ArrayList(u32) = .empty;
    for (r.picks) |p| try mine.appendSlice(a, p);
    const past = flips(r, try std.fmt.allocPrint(a, "{s} routes vs f64", .{name}), rt, mine.items, false);
    var worst: f64 = 0;
    var over: usize = 0;
    var tokens: usize = 0;
    for (0..n) |row| {
        const x = got[row * c.vocab ..][0..c.vocab];
        const y = want[row * c.vocab ..][0..c.vocab];
        var err: f64 = 0;
        var finite = true;
        for (x, y) |u, v| {
            finite = finite and std.math.isFinite(u) and std.math.isFinite(v);
            err = @max(err, @abs(@as(f64, u) - v));
        }
        const scale = rowMax(y);
        if (!finite or err > logit_bound * scale) over += 1;
        worst = @max(worst, if (!finite) std.math.inf(f64) else if (err == 0) 0 else err / scale);
        tokens += @intFromBool(std.mem.indexOfMax(f32, x) != std.mem.indexOfMax(f64, y));
    }
    std.debug.print("{s} {s} logits vs f64: worst row error {e:.3} of the row's largest |logit| (bound {e:.3}), {d} of {d} rows past; " ++
        "top-1 differs from the reference's on {d} rows; reference on {s} routes\n", .{ if (over == 0) "PASS" else "FAIL", name, worst, logit_bound, over, n, tokens, if (same) "its own" else "the backend's" });
    return past == 0 and over == 0;
}

/// A bug class run in float64 (ref.Fault) judged as a backend's arm: true when the bound lets it pass.
pub fn simulate(a: std.mem.Allocator, r: *const Reference, fault: ref.Fault) !bool {
    const c = r.c;
    const picks = try a.alloc([]u32, c.layers);
    var flat: std.ArrayList(u32) = .empty;
    for (picks) |*p| p.* = try a.alloc(u32, r.ids.len * (c.top_k + 1));
    const out = try ref.runWith(a, r.map, c, r.ids, .{ .picks = picks, .fault = fault });
    for (picks) |p| try flat.appendSlice(a, p);
    const lg = try a.alloc(f32, out.logits.len);
    for (lg, out.logits) |*x, y| x.* = @floatCast(y);
    return judge(a, r, try std.fmt.allocPrint(a, "fault {t}", .{fault}), lg, flat.items, .none);
}

fn rowMax(y: []const f64) f64 {
    var most: f64 = 0;
    for (y) |v| most = @max(most, @abs(v));
    return most;
}

/// Layer 0: the row and slot whose swap to the reference's best omitted expert needs the smallest gap past the bound.
fn plantRoute(a: std.mem.Allocator, r: *const Reference, routes: []const u32) ![]const u32 {
    const c = r.c;
    const slots = c.top_k + 1;
    const rt = try a.dupe(u32, routes);
    const try_route = try a.alloc(u32, slots);
    var best: ?[3]usize = null;
    var best_gap = std.math.inf(f64);
    for (0..r.ids.len) |row| {
        const ky = r.keys[0][row * c.experts ..][0..c.experts];
        const p = r.picks[0][row * slots ..][0..slots];
        var out: ?u32 = null; // the reference's best key it left out
        for (0..c.experts) |e| if (std.mem.indexOfScalar(u32, p[0..c.top_k], @intCast(e)) == null and (out == null or ky[e] > ky[out.?])) {
            out = @intCast(e);
        };
        if (out == null) continue; // top_k == experts: nothing omitted
        for (0..c.top_k) |j| {
            @memcpy(try_route, p);
            try_route[j] = out.?;
            const gap = need(r, 0, row, try_route);
            if (gap >= gapBound(r, 0, row) and gap < best_gap) {
                best_gap = gap;
                best = .{ row, j, out.? };
            }
        }
    }
    const at = best orelse return error.NoGapPastTheBound;
    @memcpy(rt[at[0] * slots ..][0..slots], r.picks[0][at[0] * slots ..][0..slots]);
    rt[at[0] * slots + at[1]] = @intCast(at[2]);
    std.debug.print("  planted: layer 0 row {d} slot {d} gets expert {d}, reference gap {e:.3}\n", .{ at[0], at[1], at[2], best_gap });
    return rt;
}

test "Kolibri bound: a flip inside the gap bound passes, one past it and a logit past the bound fail" {
    const testing = std.testing;
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const s: fixture.Shape = .{ .full = &.{false}, .experts = 8, .top_k = 2, .vocab = 32, .hidden = 128, .heads = 4, .kv_heads = 1, .width = 128, .eos = 31 };
    try fixture.write(testing.allocator, testing.io, tmp.dir, s);
    const cwd = try std.process.currentPathAlloc(testing.io, a);
    const path = try std.fmt.allocPrint(a, "{s}/.zig-cache/tmp/{s}", .{ cwd, tmp.sub_path });
    const c = try Config.read(a, testing.io, path);
    var ck = try @import("core").checkpoint.Checkpoint.openModel(testing.allocator, testing.io, path);
    defer ck.close();
    var m = try names.map(testing.allocator, &ck, c);
    defer m.deinit();
    const r = try reference(a, &m, c, &.{ 3, 9, 4, 27, 1, 30 });
    const lg = try a.alloc(f32, r.logits.len);
    for (lg, r.logits) |*x, y| x.* = @floatCast(y);
    try testing.expect(try judge(a, &r, "same", lg, r.picks[0], .none));
    try testing.expect(!try judge(a, &r, "logit", lg, r.picks[0], .logit));
    try testing.expect(!try judge(a, &r, "route", lg, r.picks[0], .route));
    try testing.expect(!try simulate(a, &r, .kv_shift));
    const swapped = try a.dupe(u32, r.picks[0]);
    std.mem.swap(u32, &swapped[0], &swapped[1]); // row 0's two picks swapped: the gap between them decides
    const k = r.keys[0][0..c.experts];
    try testing.expectEqual(k[swapped[1]] - k[swapped[0]], need(&r, 0, 0, swapped[0..3]));
    try testing.expectEqual(@intFromBool(!(k[swapped[1]] - k[swapped[0]] < gapBound(&r, 0, 0))), flips(&r, "swap", swapped, r.picks[0], true));
    // the second pick and the best omitted expert: both slot pairs look close, but the dropped top pick decides
    var out: u32 = 0;
    for (0..c.experts) |e| if (e != swapped[0] and e != swapped[1] and (out == swapped[0] or out == swapped[1] or k[e] > k[out])) {
        out = @intCast(e);
    };
    try testing.expectEqual(k[swapped[1]] - k[out], need(&r, 0, 0, &.{ swapped[0], out, 8 }));
}
