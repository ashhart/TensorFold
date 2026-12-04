//! Inkling 2's XPU DSpark kernels under the contract: silu, the Markov step's input and gates, the draft step's pick.
const std = @import("std");
const k_ = @import("contract_inkling2_dspark_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const D = k_.D;
const c = k_.c;
const Xd = @import("inkling2_xpu").dspark;

const C = 2304;
const rank = 256;
const nvoc = 200058;
const vocab = 201024;
const chunk = 4096;
const chunks = 49;
const no_id: i32 = 0x7fffffff;

fn shp(rows: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = C, .k = k };
}

pub const silu = struct {
    const shapes = [_]c.Shape{ shp(1, 0), shp(255, 0), shp(256, 0), shp(257, 1), shp(8 * 9216, 0), shp(1000, 1) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 gate bf16 [n], 1 up bf16 [n]; output 0 bf16 [n]; k 1 plants wide values (silu's saturation and its tail)
    pub fn prepare(s: *Case) !bool {
        const n = s.shape.rows;
        const rng = s.rand();
        const stress = s.fill == .stress or s.shape.k == 1;
        const gate = try s.keep(u16, n);
        const up = try s.keep(u16, n);
        k_.fillBf(rng, gate, 3, stress);
        k_.fillBf(rng, up, 1, s.fill == .stress);
        if (s.fill == .nonfinite) {
            gate[0] = Case.toBf(std.math.nan(f32));
            if (n > 2) gate[2] = Case.toBf(std.math.inf(f32));
            if (n > 3) gate[3] = Case.toBf(-std.math.inf(f32));
            up[n - 1] = Case.toBf(std.math.inf(f32));
        }
        try s.upload(0, gate);
        try s.upload(1, up);
        try s.output(.bf16, n);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.silu(k, s.stream(), s.in[0], s.in[1], dst[0], @intCast(s.shape.rows));
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const n = s.shape.rows;
        const a = s.rig.a;
        const gate = std.mem.bytesAsSlice(u16, s.host[0]);
        const up = std.mem.bytesAsSlice(u16, s.host[1]);
        const arg = try a.alloc(f32, n);
        defer a.free(arg);
        const e = try a.alloc(f32, n);
        defer a.free(e);
        for (arg, gate) |*o, h| o.* = -Case.bf32(h);
        try s.card(.exp, arg, e);
        const want = try a.alloc(f64, n);
        defer a.free(want);
        for (0..n) |i| {
            const x = Case.bf32(gate[i]);
            want[i] = Case.bf(Case.toBf(Case.bfr(x / (1.0 + e[i])) * Case.bf32(up[i])));
        }
        return s.exact(try s.rig.outputBytes(), 0, want, "silu");
    }
};

pub const rnn = struct {
    const table = 64;
    const shapes = [_]c.Shape{ shp(1, 0), shp(1, 63), shp(1, 17) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 token i32, 1 w1 bf16 [64][256], 2 state [256], 3 hidden [C], 4 f_rnn [C]; output 0 bf16 [256 + 256 + 2C]
    pub fn prepare(s: *Case) !bool {
        const rng = s.rand();
        const prev = try s.keep(i32, 1);
        const w1 = try s.keep(u16, table * rank);
        const state = try s.keep(u16, rank);
        const hid = try s.keep(u16, C);
        const f = try s.keep(u16, C);
        prev[0] = @intCast(s.shape.k);
        for ([_][]u16{ w1, state, hid, f }) |v| k_.fillBf(rng, v, 1, s.fill == .stress);
        if (s.fill == .nonfinite) {
            w1[s.shape.k * rank + 1] = Case.toBf(std.math.nan(f32));
            hid[3] = Case.toBf(std.math.inf(f32));
        }
        try s.upload(0, prev);
        try s.upload(1, w1);
        try s.upload(2, state);
        try s.upload(3, hid);
        try s.upload(4, f);
        try s.output(.bf16, 2 * rank + 2 * C);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.rnnIn(k, s.stream(), .{ .prev = s.in[0], .w1 = s.in[1], .state = s.in[2], .hid = s.in[3], .f = s.in[4], .x = dst[0] });
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const a = s.rig.a;
        const w1 = std.mem.bytesAsSlice(u16, s.host[1]);
        const state = std.mem.bytesAsSlice(u16, s.host[2]);
        const hid = std.mem.bytesAsSlice(u16, s.host[3]);
        const f = std.mem.bytesAsSlice(u16, s.host[4]);
        const want = try a.alloc(f64, 2 * rank + 2 * C);
        defer a.free(want);
        for (0..rank) |i| {
            want[i] = Case.bf(state[i]);
            want[rank + i] = Case.bf(w1[s.shape.k * rank + i]);
        }
        for (0..C) |i| {
            want[2 * rank + i] = Case.bf(hid[i]);
            want[2 * rank + C + i] = Case.bf(f[i]);
        }
        return s.exact(try s.rig.outputBytes(), 0, want, "x");
    }
};

pub const gates = struct {
    const shapes = [_]c.Shape{ shp(1, 0), shp(1, 1), shp(1, 2), shp(1, 3) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 rnn_proj output bf16 [768], 1 bias [768]; outputs: 0 state [256] (in place), 1 latent [256]
    pub fn prepare(s: *Case) !bool {
        const rng = s.rand();
        const stress = s.fill == .stress or s.shape.k == 2; // k 2: wide values drive each gate to its rails
        const pr = try s.keep(u16, 3 * rank);
        const bias = try s.keep(u16, 3 * rank);
        const st0 = try s.keep(u16, rank);
        k_.fillBf(rng, pr, if (s.shape.k == 3) 6 else 1, stress);
        k_.fillBf(rng, bias, 1, s.fill == .stress);
        k_.fillBf(rng, st0, 1, s.fill == .stress);
        if (s.fill == .nonfinite) {
            pr[2] = Case.toBf(std.math.nan(f32));
            pr[rank + 9] = Case.toBf(std.math.inf(f32));
            st0[4] = Case.toBf(-std.math.inf(f32));
        }
        try s.upload(0, pr);
        try s.upload(1, bias);
        try s.inplace(u16, st0);
        try s.output(.bf16, rank);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.gates(k, s.stream(), s.in[0], s.in[1], dst[0], dst[1]);
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const pr = std.mem.bytesAsSlice(u16, s.host[0]);
        const bias = std.mem.bytesAsSlice(u16, s.host[1]);
        const st0 = std.mem.bytesAsSlice(u16, s.host[2]);
        var gr: [rank]f32 = undefined;
        var cr: [rank]f32 = undefined;
        var orr: [rank]f32 = undefined;
        var neg: [rank]f32 = undefined;
        for (0..rank) |i| {
            gr[i] = Case.bfr(Case.bf32(pr[i]) + Case.bf32(bias[i]));
            cr[i] = Case.bfr(Case.bf32(pr[rank + i]) + Case.bf32(bias[rank + i]));
            orr[i] = Case.bfr(Case.bf32(pr[2 * rank + i]) + Case.bf32(bias[2 * rank + i]));
            neg[i] = -gr[i];
        }
        var e: [rank]f32 = undefined;
        var th: [rank]f32 = undefined;
        var lat: [rank]f32 = undefined;
        try s.card(.exp, &neg, &e);
        try s.card(.tanh, &cr, &th);
        try s.card(.tanh, &orr, &lat);
        var state: [rank]f64 = undefined;
        var latent: [rank]f64 = undefined;
        for (0..rank) |i| {
            const gate = Case.bfr(1.0 / (1.0 + e[i]));
            const cand = Case.bfr(th[i]);
            const kept = Case.bfr(gate * Case.bf32(st0[i]));
            const blend = Case.bfr(Case.bfr(1.0 - gate) * cand);
            state[i] = Case.bf(Case.toBf(kept + blend));
            latent[i] = Case.bf(Case.toBf(lat[i]));
        }
        const out = try s.rig.outputBytes();
        if (s.exact(out, 0, &state, "state")) |m| return m;
        return s.exact(out, 1, &latent, "latent");
    }
};

pub const step = struct {
    const shapes = [_]c.Shape{ shp(1, 0), shp(1, 1), shp(1, 2), shp(1, 3), shp(1, 4) };

    pub fn served() []const c.Shape {
        return &shapes;
    }

    // slots: 0 base logits, 1 fold, 2 fold bias; outputs: chunk bests, ids, sums, token, chance; k: the fill
    pub fn prepare(s: *Case) !bool {
        const rng = s.rand();
        const base = try s.keep(u16, vocab);
        const fold = try s.keep(u16, vocab);
        const fb = try s.keep(u16, vocab);
        k_.fillBf(rng, base, 4, s.fill == .stress or s.shape.k == 2);
        k_.fillBf(rng, fold, 0.5, false);
        k_.fillBf(rng, fb, 0.5, false);
        // padding past the real tokens must never win: it holds the largest value of all
        for (nvoc..vocab) |i| {
            base[i] = Case.toBf(1000);
            fold[i] = 0;
            fb[i] = 0;
        }
        switch (s.shape.k) {
            1 => for ([_]usize{ 5, 4100, 9000, 200000 }) |i| {
                base[i] = Case.toBf(2000);
                fold[i] = 0;
                fb[i] = 0;
            },
            3 => for (0..nvoc) |i| {
                base[i] = Case.toBf(1.5);
                fold[i] = 0;
                fb[i] = 0;
            },
            4 => {
                base[nvoc - 1] = Case.toBf(900);
                fold[nvoc - 1] = 0;
                fb[nvoc - 1] = 0;
            },
            else => {},
        }
        if (s.fill == .nonfinite) {
            base[33] = Case.toBf(std.math.nan(f32));
            base[70000] = Case.toBf(std.math.inf(f32));
            fold[123456] = Case.toBf(-std.math.inf(f32));
        }
        try s.upload(0, base);
        try s.upload(1, fold);
        try s.upload(2, fb);
        try s.output(.f32, chunks);
        try s.output(.i32, chunks);
        try s.output(.f32, chunks);
        try s.output(.i32, 1);
        try s.output(.f32, 1);
        return true;
    }

    pub fn launch(s: *Case, k: *const D.Kernels, dst: [5]Ptr) !void {
        try D.step(k, s.stream(), .{ .base = s.in[0], .fold = s.in[1], .fold_b = s.in[2], .pv = dst[0], .pid = dst[1], .ps = dst[2], .tok = dst[3], .conf = dst[4] });
    }

    pub fn apart(_: *Case) !void {
        return error.NotServed;
    }

    fn better(v: f32, i: i32, bv: f32, bi: i32) bool {
        return v > bv or (v == bv and i < bi);
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const a = s.rig.a;
        const base = std.mem.bytesAsSlice(u16, s.host[0]);
        const fold = std.mem.bytesAsSlice(u16, s.host[1]);
        const fb = std.mem.bytesAsSlice(u16, s.host[2]);
        const inf = std.math.inf(f32);
        // each real column's value: base + (fold + bias), the soft cap's tanh by the card
        const arg = try a.alloc(f32, nvoc);
        defer a.free(arg);
        const th = try a.alloc(f32, nvoc);
        defer a.free(th);
        for (0..nvoc) |i| arg[i] = Case.bfr(Case.bf32(base[i]) + (Case.bf32(fold[i]) + Case.bf32(fb[i]))) / 30.0;
        try s.card(.tanh, arg, th);
        const v = try a.alloc(f32, chunks * chunk); // -inf past the real tokens
        defer a.free(v);
        for (v, 0..) |*o, i| o.* = if (i < nvoc) Case.bfr(30.0 * th[i]) else -inf;
        var pv: [chunks]f32 = undefined;
        var pid: [chunks]i32 = undefined;
        var ps: [chunks]f32 = undefined;
        const ex_in = try a.alloc(f32, chunks * chunk);
        defer a.free(ex_in);
        const ex = try a.alloc(f32, chunks * chunk);
        defer a.free(ex);
        for (0..chunks) |ch| {
            var lane_bv: [256]f32 = undefined;
            var lane_bi: [256]i32 = undefined;
            for (0..256) |l| {
                var bv: f32 = -inf;
                var bi: i32 = no_id;
                for (0..16) |j| {
                    const i = ch * chunk + l + 256 * j;
                    if (i < nvoc and better(v[i], @intCast(i), bv, bi)) {
                        bv = v[i];
                        bi = @intCast(i);
                    }
                }
                lane_bv[l] = bv;
                lane_bi[l] = bi;
            }
            var best: f32 = 0;
            var best_i: i32 = 0;
            for (0..16) |sg| {
                var vm: f32 = -inf;
                for (lane_bv[sg * 16 ..][0..16]) |x| vm = @max(vm, x);
                var im: i32 = no_id;
                for (lane_bv[sg * 16 ..][0..16], lane_bi[sg * 16 ..][0..16]) |x, id| if (x == vm) {
                    im = @min(im, id);
                };
                if (sg == 0 or better(vm, im, best, best_i)) {
                    best = vm;
                    best_i = im;
                }
            }
            pv[ch] = best;
            pid[ch] = best_i;
            for (0..chunk) |q| ex_in[ch * chunk + q] = v[ch * chunk + q] - best;
        }
        try s.card(.exp, ex_in, ex);
        for (0..chunks) |ch| {
            var items: [256]f32 = undefined;
            for (&items, 0..) |*it, l| {
                var e: f32 = 0;
                for (0..16) |j| {
                    const q = ch * chunk + l + 256 * j;
                    e += if (v[q] == -inf) 0 else ex[q];
                }
                it.* = e;
            }
            ps[ch] = k_.wgSum(&items);
        }
        // step b: sixteen lanes scan the chunks, then the card's reductions
        var lane_bv: [16]f32 = undefined;
        var lane_bi: [16]i32 = undefined;
        for (0..16) |l| {
            var bv: f32 = -inf;
            var bi: i32 = no_id;
            var ch = l;
            while (ch < chunks) : (ch += 16) if (better(pv[ch], pid[ch], bv, bi)) {
                bv = pv[ch];
                bi = pid[ch];
            };
            lane_bv[l] = bv;
            lane_bi[l] = bi;
        }
        var m: f32 = -inf;
        for (lane_bv) |x| m = @max(m, x);
        var id: i32 = no_id;
        for (lane_bv, lane_bi) |x, i| if (x == m) {
            id = @min(id, i);
        };
        var zin: [chunks]f32 = undefined;
        var zex: [chunks]f32 = undefined;
        for (0..chunks) |ch| zin[ch] = pv[ch] - m;
        try s.card(.exp, &zin, &zex);
        var zl: [16]f32 = undefined;
        for (0..16) |l| {
            var z: f32 = 0;
            var ch = l;
            while (ch < chunks) : (ch += 16) z += ps[ch] * zex[ch];
            zl[l] = z;
        }
        const z = Case.reduce16(zl);
        const out = try s.rig.outputBytes();
        var w_pv: [chunks]f64 = undefined;
        var w_pid: [chunks]f64 = undefined;
        var w_ps: [chunks]f64 = undefined;
        for (0..chunks) |ch| {
            w_pv[ch] = pv[ch];
            w_pid[ch] = @floatFromInt(pid[ch]);
            w_ps[ch] = ps[ch];
        }
        if (s.exact(out, 0, &w_pv, "chunk best")) |e| return e;
        if (s.exact(out, 1, &w_pid, "chunk id")) |e| return e;
        if (s.exact(out, 2, &w_ps, "chunk sum")) |e| return e;
        if (s.exact(out, 3, &[_]f64{@floatFromInt(if (id == no_id) 0 else id)}, "token")) |e| return e;
        return s.exact(out, 4, &[_]f64{1.0 / z}, "chance");
    }
};
