//! Inkling 2's XPU glue under the contract: the router's scores and top-k, the head's soft cap and the greedy pick.
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const ref = k_.ref;
const Xg = @import("inkling2_xpu").glue;
const core = @import("core");
const shim = @import("contract_inkling2_dev.zig");
const proj_k = @import("contract_inkling2_glue_proj.zig");

const floor: f64 = 0x1p-133;

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const router_mini = [_]c.Shape{ shp(8, 128, 2304), shp(1, 128, 2304), shp(9, 128, 2304), shp(33, 128, 2304), shp(300, 128, 2304) };
const router_tiny = [_]c.Shape{ shp(8, 16, 256), shp(1, 16, 256), shp(33, 16, 256), shp(300, 16, 256) };

pub const router = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &router_tiny else &router_mini;
    }

    // host slots: 0 x bf16 [R][C], 1 the router weight bf16 [E][C]
    pub fn prepare(s: *Case) !bool {
        const C = s.geo.hidden;
        const E = s.geo.experts;
        const R = s.shape.rows;
        if (s.shape.n != E or s.shape.k != C or R == 0) return false;
        const rng = s.rand();
        const x = try s.keep(u16, R * C);
        const w = try s.keep(u16, E * C);
        for (x) |*v| v.* = Case.bits(rng.floatNorm(f64));
        for (w) |*v| v.* = Case.bits(0.05 * rng.floatNorm(f64));
        if (s.fill == .nonfinite) {
            x[3] = c.toBf16(std.math.nan(f32));
            if (R > 1) x[C + 5] = c.toBf16(std.math.inf(f32));
            w[2 * C + 7] = c.toBf16(-std.math.inf(f32));
        }
        try s.upload(0, x);
        try s.upload(1, w);
        try s.output(.f32, R * E);
        return true;
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        try G.router(k, s.stream(), @intCast(s.shape.rows), s.in[0], s.in[1], dst[0]);
    }

    pub fn apart(s: *Case) !void {
        const C = s.geo.hidden;
        const E = s.geo.experts;
        try s.poison(s.alt[0], s.len[0]);
        for (0..s.shape.rows) |r| try G.router(&s.kern, s.stream(), 1, Xg.at(s.in[0], r * C * 2), s.in[1], Xg.at(s.alt[0], r * E * 4));
        try s.rig.dev.s.synchronize();
        try s.gatherAlt();
    }

    /// One score as `ink2_dense` sums it: 8 products a lane, the card's reduce of 16 lanes, 6 partials in order (fp32).
    fn chain(x: []const u16, w: []const u16, C: usize, cps: usize) f32 {
        var s: f32 = 0;
        for (0..6) |sg| {
            var lanes: [16]f32 = undefined;
            for (&lanes, 0..) |*l, lane| {
                var a: f32 = 0;
                for (0..cps) |u| {
                    const k = (sg * cps + u) * 128 + lane * 8;
                    if (k >= C) break;
                    for (0..8) |e| a += Case.bf32(w[k + e]) * Case.bf32(x[k + e]);
                }
                l.* = a;
            }
            const part = Case.reduce16(lanes);
            s = if (sg == 0) part else s + part;
        }
        return s;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const E = s.geo.experts;
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const w = std.mem.bytesAsSlice(u16, s.host[1]);
        const cps = (C + 767) / 768;
        // the raw sums: the same kernel with its activation off, against the host chain bit for bit
        const raw = try s.rig.scratch(R * E * 4);
        const grid = [3]u32{ @intCast(E), @intCast((R + 7) / 8), 1 };
        try shim.dispatch(s.kern.dense, s.stream(), grid, .{ s.in[0], s.in[1], raw, @as(i32, @intCast(E)), @as(i32, @intCast(C)), @as(i32, @intCast(R)), @as(i32, 0), @as(i32, 0), @as(i32, @intCast(cps)) });
        try s.rig.dev.s.synchronize();
        const sums = try a.alloc(f64, R * E);
        defer a.free(sums);
        for (0..R) |r| for (0..E) |e| {
            sums[r * E + e] = chain(x[r * C ..][0..C], w[e * C ..][0..C], C, cps);
        };
        if (s.exactBytes(.f32, try s.rig.bytes(raw, R * E * 4), sums, "router sum")) |why| return why;
        // the scores: `1 / (1 + exp(-s))` with the card's own exp of each sum, the divide correctly rounded
        const neg = try a.alloc(f32, R * E);
        defer a.free(neg);
        const ex = try a.alloc(f32, R * E);
        defer a.free(ex);
        for (sums, neg) |v, *ng| ng.* = -@as(f32, @floatCast(v));
        try k_.probe.runIn(&s.rig, .probe_glue, .exp, neg, ex);
        const want = try a.alloc(f64, R * E);
        defer a.free(want);
        for (ex, want) |e, *y| y.* = 1.0 / (1.0 + e);
        return s.exact(out, 0, want, "router score");
    }
};

const topk_mini = [_]c.Shape{ shp(64, 128, 2), shp(8, 128, 0), shp(8, 128, 1), shp(1, 128, 1), shp(9, 128, 1), shp(33, 128, 0), shp(300, 128, 1) };
const topk_tiny = [_]c.Shape{ shp(64, 16, 2), shp(8, 16, 0), shp(8, 16, 1), shp(33, 16, 1) };

/// The pick in float32: K rounds of the best untaken non-NaN (value, lowest id), else the lowest untaken id.
fn pickRow(scores: []const f32, bias: []const f32, K: usize, scale: f32, ids: []i32, wts: []f32) void {
    var sel: [128]f32 = undefined;
    var taken: [128]bool = @splat(false);
    for (scores, bias, 0..) |sc, b, e| sel[e] = sc + b;
    var cid: [16]usize = undefined;
    for (0..K) |kk| {
        var best: f32 = -std.math.inf(f32);
        var id: usize = std.math.maxInt(usize);
        for (0..scores.len) |e| {
            if (taken[e] or std.math.isNan(sel[e])) continue;
            if (sel[e] > best or (sel[e] == best and e < id)) {
                best = sel[e];
                id = e;
            }
        }
        if (id == std.math.maxInt(usize)) {
            id = 0;
            while (taken[id]) id += 1;
        }
        taken[id] = true;
        cid[kk] = id;
    }
    std.mem.sort(usize, cid[0..K], {}, std.sort.asc(usize));
    var t: f32 = 0;
    for (cid[0..K]) |e| t += scores[e];
    for (cid[0..K], 0..) |e, kk| {
        ids[kk] = @intCast(e);
        wts[kk] = scores[e] / (t + 1e-20) * scale;
    }
}

pub const topk = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &topk_tiny else &topk_mini;
    }

    // host slots: scores f32 [R][E], bias f32 [E]; shape k: 0 random bias, 1 none, 2 none and ties in every row
    pub fn prepare(s: *Case) !bool {
        const E = s.geo.experts;
        const R = s.shape.rows;
        if (s.shape.n != E or R == 0 or s.shape.k > 2) return false;
        const rng = s.rand();
        const sc = try s.keep(f32, R * E);
        const bias = try s.keep(f32, E);
        for (bias) |*v| v.* = if (s.shape.k == 0) @floatCast(0.2 * rng.floatNorm(f64)) else 0; // k 2: every row ties
        for (0..R) |r| {
            const row = sc[r * E ..][0..E];
            for (row) |*v| v.* = @floatCast(0.01 + 0.98 * rng.float(f64));
            if (s.shape.k == 2) { // four levels in every row, every third row flat: the ties cover most of the picks
                for (row) |*v| v.* = @as(f32, @floatFromInt(rng.uintLessThan(u32, 4))) / 4 + 0.125;
                if (r % 3 == 0) @memset(row, 0.5);
                continue;
            }
            switch (r % 4) {
                1 => for (row) |*v| {
                    v.* = @floor(v.* * 8) / 8 + 0.0625; // eight levels: many ties, the 8th place among them
                },
                2 => @memset(row, 0.5),
                3 => for (0..E / 4) |b| {
                    @memset(row[b * 4 ..][0..4], row[b * 4]); // blocks of four equal
                },
                else => {},
            }
        }
        if (s.fill == .nonfinite) {
            @memset(sc[0..E], std.math.nan(f32)); // a row of NaN scores
            if (R > 1) for (sc[E + 3 .. 2 * E]) |*v| {
                v.* = std.math.nan(f32); // three valid scores, fewer than K
            };
            if (R > 2) {
                sc[2 * E + 5] = std.math.inf(f32);
                sc[2 * E + 6] = -std.math.inf(f32);
            }
        }
        try s.upload(0, sc);
        try s.upload(1, bias);
        try s.output(.i32, R * s.geo.topk);
        try s.output(.f32, R * s.geo.topk);
        return true;
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        try G.topk(k, s.stream(), @intCast(s.shape.rows), s.in[0], s.in[1], dst[0], dst[1], 8.0);
    }

    pub fn apart(s: *Case) !void {
        const E = s.geo.experts;
        const K = s.geo.topk;
        for (s.alt[0..2], s.len[0..2]) |p, l| try s.poison(p, l);
        for (0..s.shape.rows) |r| try G.topk(&s.kern, s.stream(), 1, Xg.at(s.in[0], r * E * 4), s.in[1], Xg.at(s.alt[0], r * K * 4), Xg.at(s.alt[1], r * K * 4), 8.0);
        try s.rig.dev.s.synchronize();
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const E = s.geo.experts;
        const K = s.geo.topk;
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const sc = std.mem.bytesAsSlice(f32, s.host[0]);
        const bias = std.mem.bytesAsSlice(f32, s.host[1]);
        const wid = try a.alloc(f64, R * K);
        defer a.free(wid);
        const wwt = try a.alloc(f64, R * K);
        defer a.free(wwt);
        const none = try a.alloc(f64, R * K);
        defer a.free(none);
        @memset(none, 0);
        var ids: [16]i32 = undefined;
        var wts: [16]f32 = undefined;
        for (0..R) |r| {
            pickRow(sc[r * E ..][0..E], bias, K, 8.0, &ids, &wts);
            for (0..K) |kk| {
                wid[r * K + kk] = @floatFromInt(ids[kk]);
                wwt[r * K + kk] = wts[kk];
            }
        }
        // the picks are exact in every class; so are the weights: the kernel's divide is the correctly rounded one
        if (s.compare(out, 0, wid, none, .shapes, "pick")) |why| return why;
        return s.compare(out, 1, wwt, none, .shapes, "pick weight");
    }
};

const head_mini = [_]c.Shape{ shp(8, k_.head_real, 2304), shp(1, k_.head_real, 2304), shp(33, k_.head_real, 2304), shp(40, k_.head_real, 2304), shp(64, k_.head_real, 2304) };
const head_tiny = [_]c.Shape{ shp(8, k_.head_real, 256), shp(33, k_.head_real, 256), shp(64, k_.head_real, 256) };

/// The head's logits: each the K-sliced DPAS chain of its two rows, as `ink2_proj` makes them, over threads.
const Logits = struct {
    x: []const u32,
    w: []const u32,
    want: []f64,
    C: usize,
    V: usize,
    first: usize = 0,
    step: usize = 1,
    pub fn run(j: *Logits) void {
        var i = j.first;
        while (i < j.want.len) : (i += j.step) {
            const r = i / j.V;
            const v = i % j.V;
            const bits = proj_k.modeled(j.w[v * j.C ..][0..j.C], j.x[r * j.C ..][0..j.C]) catch unreachable;
            j.want[i] = Case.bf(bits);
        }
    }
};

fn logits(a: std.mem.Allocator, s: *const Case, x: []const u16, w: []const u16, want: []f64) !void {
    const xw = try a.alloc(u32, x.len);
    defer a.free(xw);
    const ww = try a.alloc(u32, w.len);
    defer a.free(ww);
    for (x, xw) |v, *o| o.* = v;
    for (w, ww) |v, *o| o.* = v;
    const n = core.reference_threads.count(6, want.len);
    var jobs: [core.reference_threads.maximum]Logits = undefined;
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .x = xw, .w = ww, .want = want, .C = s.geo.hidden, .V = s.geo.vocab, .first = i, .step = n };
    core.reference_threads.run(Logits, jobs[0..n], .normal);
}

/// Every bf16 value as a logit through `ink2_softcap` itself, against the probe: the kernel's whole domain.
fn capSweep(s: *Case) !?[]const u8 {
    const a = s.rig.a;
    const nb: usize = 65536;
    const bits = try a.alloc(u16, nb);
    defer a.free(bits);
    const fx = try a.alloc(f32, nb);
    defer a.free(fx);
    const want = try a.alloc(f32, nb);
    defer a.free(want);
    for (bits, fx, 0..) |*b, *f, i| {
        b.* = @intCast(i);
        f.* = Case.bf32(b.*);
    }
    try k_.probe.softcap(&s.rig, fx, 30.0, want);
    const xin = try s.rig.input(std.mem.sliceAsBytes(bits));
    const outp = try s.rig.scratch(nb * 4);
    const pv = try s.rig.scratch(16 * 4);
    const pid = try s.rig.scratch(16 * 4);
    try shim.dispatch(s.kern.softcap, s.stream(), .{ 16, 1, 1 }, .{ xin, @as(i64, nb), outp, @as(i64, nb), @as(i32, nb), @as(f32, 30.0), pv, pid, @as(i32, 16) });
    try s.rig.dev.s.synchronize();
    const got = try s.rig.bytes(outp, nb * 4);
    for (want, 0..) |w, i| {
        const d: f32 = @bitCast(std.mem.readInt(u32, got[i * 4 ..][0..4], .little));
        if (std.math.isNan(d) and std.math.isNan(w)) continue;
        if (@as(u32, @bitCast(d)) != @as(u32, @bitCast(w))) return s.fail("soft cap of the bf16 logit {x}: {x} where the probe gives {x}", .{ i, @as(u32, @bitCast(d)), @as(u32, @bitCast(w)) });
    }
    return null;
}

pub const head = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &head_tiny else &head_mini;
    }

    // host slots: 0 x bf16 [R][C], 1 the head weight bf16 [V][C], 2 its tiles
    pub fn prepare(s: *Case) !bool {
        const C = s.geo.hidden;
        const V = s.geo.vocab;
        const R = s.shape.rows;
        if (s.shape.n != s.geo.unpadded_vocab or s.shape.k != C or R == 0 or R > Xg.logit_rows) return false;
        const rng = s.rand();
        const x = try s.keep(u16, R * C);
        const w = try s.keep(u16, V * C);
        const tiles = try s.keep(Xg.proj.Tile, V / 16);
        for (x) |*v| v.* = Case.bits(rng.floatNorm(f64));
        for (w) |*v| v.* = Case.bits(0.04 * rng.floatNorm(f64));
        // two vocabulary rows equal and large, in two chunks and in one: a row positive on them ties across the cap
        for ([_][2]usize{ .{ 100, 4196 }, .{ 7000, 7001 } }) |pr| {
            for (0..C) |i| {
                const big = c.toBf16(@floatCast(8 * Case.bf(w[pr[0] * C + i])));
                w[pr[0] * C + i] = big;
                w[pr[1] * C + i] = big;
            }
        }
        if (s.fill == .nonfinite) {
            x[3] = c.toBf16(std.math.nan(f32));
            if (R > 1) x[C + 5] = c.toBf16(std.math.inf(f32));
        }
        try Xg.proj.uniform(V, tiles);
        try s.upload(0, x);
        try s.upload(1, w);
        try s.upload(2, tiles);
        const NV = s.geo.unpadded_vocab;
        const ch = s.geo.headChunks();
        try s.output(.bf16, R * V);
        try s.output(.f32, R * NV);
        try s.output(.f32, R * ch);
        try s.output(.i32, R * ch);
        try s.output(.f32, R);
        try s.output(.i32, R);
        return true;
    }

    fn headOf(s: *const Case, rows: u32, x: Ptr, dst: [6]Ptr) Xg.Head {
        return .{
            .rows = rows,
            .x = x,
            .w = .{ .w = s.in[1], .tiles = s.in[2], .n_tiles = s.geo.vocab / 16 },
            .logits = dst[0],
            .capped = dst[1],
            .best = dst[2],
            .best_id = dst[3],
            .top_v = dst[4],
            .top_id = dst[5],
        };
    }

    pub fn launch(s: *Case, k: *const G.Kernels, dst: [6]Ptr, _: bool) !void {
        try G.head(k, s.stream(), headOf(s, @intCast(s.shape.rows), s.in[0], dst), 30.0);
    }

    /// Each row alone: its logits, capped values, chunk bests and pick land where the grouped call's do.
    pub fn apart(s: *Case) !void {
        const C = s.geo.hidden;
        const V = s.geo.vocab;
        const NV = s.geo.unpadded_vocab;
        const ch = s.geo.headChunks();
        for (s.alt[0..6], s.len[0..6]) |p, l| try s.poison(p, l);
        for (0..s.shape.rows) |r| {
            const dst = [6]Ptr{ Xg.at(s.alt[0], r * V * 2), Xg.at(s.alt[1], r * NV * 4), Xg.at(s.alt[2], r * ch * 4), Xg.at(s.alt[3], r * ch * 4), Xg.at(s.alt[4], r * 4), Xg.at(s.alt[5], r * 4) };
            try G.head(&s.kern, s.stream(), headOf(s, 1, Xg.at(s.in[0], r * C * 2), dst), 30.0);
        }
        try s.rig.dev.s.synchronize();
        try s.gatherAlt();
    }

    /// The best of values (value, lowest id), a NaN never the best; -inf and id 0x7fffffff when nothing is.
    fn best(vals: []const f32, base: usize, v: *f32, id: *i32) void {
        v.* = -std.math.inf(f32);
        id.* = std.math.maxInt(i32);
        for (vals, base..) |x, i| {
            if (x > v.* or (x == v.* and @as(i32, @intCast(i)) < id.*)) {
                v.* = x;
                id.* = @intCast(i);
            }
        }
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const V = s.geo.vocab;
        const NV = s.geo.unpadded_vocab;
        const R = s.shape.rows;
        const ch = s.geo.headChunks();
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const w = std.mem.bytesAsSlice(u16, s.host[1]);
        const n = R * V;
        const buf = try a.alloc(f64, n + R * NV + 2 * R * ch + 2 * R);
        defer a.free(buf);
        const wl = buf[0..n];
        try logits(a, s, x, w, wl);
        if (s.exact(out, 0, wl, "logit")) |why| return why;
        // the rest is a function of the device's own logits: cap, chunk bests, pick
        const wc = buf[n..][0 .. R * NV];
        const none = buf[n + R * NV ..][0 .. 2 * R * ch + 2 * R];
        @memset(none, 0);
        const caps = try a.alloc(f32, R * NV);
        defer a.free(caps);
        const arg = try a.alloc(f32, R * NV);
        defer a.free(arg);
        const th = try a.alloc(f32, R * NV);
        defer a.free(th);
        for (0..R) |r| for (0..NV) |i| {
            arg[r * NV + i] = @floatCast(s.at(out, 0, r * V + i));
            caps[r * NV + i] = @floatCast(s.at(out, 1, r * NV + i)); // the device's capped value: the picks follow it
        };
        try k_.probe.softcap(&s.rig, arg, 30.0, th); // the card's own `tanh(x / cap) * cap` of each logit
        for (wc, th) |*v, t| v.* = t;
        if (R == 8) if (try capSweep(s)) |why| return why;
        if (s.exact(out, 1, wc, "capped logit")) |why| return why;
        var bv: [64 * 2]f64 = undefined;
        var bi: [64 * 2]f64 = undefined;
        var tv: [64]f64 = undefined;
        var ti: [64]f64 = undefined;
        for (0..R) |r| {
            var cv: [4]f32 = undefined;
            var ci: [4]i32 = undefined;
            for (0..ch) |q| {
                const lo = q * 4096;
                best(caps[r * NV + lo ..][0 .. @min(NV, lo + 4096) - lo], lo, &cv[q], &ci[q]);
                bv[r * ch + q] = cv[q];
                bi[r * ch + q] = @floatFromInt(ci[q]);
            }
            var v: f32 = -std.math.inf(f32);
            var id: i32 = std.math.maxInt(i32);
            for (0..ch) |q| if (cv[q] > v or (cv[q] == v and ci[q] < id)) {
                v = cv[q];
                id = ci[q];
            };
            tv[r] = v;
            ti[r] = @floatFromInt(if (id == std.math.maxInt(i32)) 0 else id);
        }
        if (s.compare(out, 2, bv[0 .. R * ch], none[0 .. R * ch], .shapes, "chunk best")) |why| return why;
        if (s.compare(out, 3, bi[0 .. R * ch], none[0 .. R * ch], .shapes, "chunk best id")) |why| return why;
        if (s.compare(out, 4, tv[0..R], none[0..R], .shapes, "top value")) |why| return why;
        return s.compare(out, 5, ti[0..R], none[0..R], .shapes, "top id");
    }
};
