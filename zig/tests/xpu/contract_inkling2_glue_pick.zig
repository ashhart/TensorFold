//! Inkling 2's XPU glue under the contract: the router's scores and top-k, the head's soft cap and the greedy pick.
const std = @import("std");
const k_ = @import("contract_inkling2_glue_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const G = k_.G;
const c = k_.c;
const ref = k_.ref;
const Xg = @import("inkling2_xpu").glue;

const ulp: f64 = 0x1p-7;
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

    pub fn refCheck(s: *Case, gate: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const E = s.geo.experts;
        const R = s.shape.rows;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const w = std.mem.bytesAsSlice(u16, s.host[1]);
        const want = try a.alloc(f64, R * E);
        defer a.free(want);
        const allow = try a.alloc(f64, R * E);
        defer a.free(allow);
        for (0..R) |r| for (0..E) |e| {
            var sum: f64 = 0;
            var mag: f64 = 0;
            for (0..C) |i| {
                const p = Case.bf(x[r * C + i]) * Case.bf(w[e * C + i]);
                sum += p;
                mag += @abs(p);
            }
            want[r * E + e] = 1 / (1 + @exp(-sum)); // fp32 chains of 2,304 products, then exp and a divide
            allow[r * E + e] = 2e-4 * mag * 0.25 + 4e-7 + floor;
        };
        return s.compare(out, 0, want, allow, gate, "router score");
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

    pub fn refCheck(s: *Case, gate: c.Gate) !?[]const u8 {
        const C = s.geo.hidden;
        const V = s.geo.vocab;
        const NV = s.geo.unpadded_vocab;
        const R = s.shape.rows;
        const ch = s.geo.headChunks();
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const w = std.mem.bytesAsSlice(u16, s.host[1]);
        const n = R * V;
        const buf = try a.alloc(f64, 2 * n + 2 * R * NV + 2 * R * ch + 2 * R);
        defer a.free(buf);
        const wl = buf[0..n];
        const al = buf[n .. 2 * n];
        for (0..R) |r| for (0..V) |v| {
            var sum: f64 = 0;
            var mag: f64 = 0;
            for (0..C) |i| {
                const p = Case.bf(x[r * C + i]) * Case.bf(w[v * C + i]);
                sum += p;
                mag += @abs(p);
            }
            wl[r * V + v] = ref.rn(sum);
            al[r * V + v] = ulp * @abs(sum) + 2e-4 * mag + floor; // the bf16 logit of an fp32 DPAS chain
        };
        if (s.compare(out, 0, wl, al, gate, "logit")) |why| return why;
        // the rest is a function of the device's own logits: cap, chunk bests, pick
        const wc = buf[2 * n ..][0 .. R * NV];
        const ac = buf[2 * n + R * NV ..][0 .. R * NV];
        const none = buf[2 * n + 2 * R * NV ..][0 .. 2 * R * ch + 2 * R];
        @memset(none, 0);
        const caps = try a.alloc(f32, R * NV);
        defer a.free(caps);
        for (0..R) |r| for (0..NV) |i| {
            const lg = s.at(out, 0, r * V + i);
            wc[r * NV + i] = std.math.tanh(lg / 30) * 30;
            ac[r * NV + i] = 4e-6 * @abs(wc[r * NV + i]) + 1e-30;
            caps[r * NV + i] = @floatCast(s.at(out, 1, r * NV + i)); // the device's capped value: the picks follow it
        };
        if (s.compare(out, 1, wc, ac, gate, "capped logit")) |why| return why;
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
