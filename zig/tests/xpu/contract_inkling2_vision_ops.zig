//! Inkling 2's XPU image tower under the contract: the GEMM, LayerNorm, patch embedding, activation and residual ops.
const std = @import("std");
const k_ = @import("contract_inkling2_vision_case.zig");
const Case = k_.Case;
const Ptr = k_.Ptr;
const c = k_.c;
const dpas = k_.dpas;
const Xv = @import("inkling2_xpu").vision;

fn shp(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

fn nan16() u16 {
    return c.toBf16(std.math.nan(f32));
}

fn inf16() u16 {
    return c.toBf16(std.math.inf(f32));
}

fn fill16(rng: std.Random, v: []u16, sd: f64) void {
    for (v) |*x| x.* = Case.bits(sd * rng.floatNorm(f64));
}

/// The card's own erf and exp of fp32 arguments, taken from probe kernels built in the tower's module.
fn cardMap(s: *Case, f: k_.probe.Fn, in: []const f32) ![]f32 {
    const out = try s.rig.a.alloc(f32, in.len);
    try k_.probe.runIn(&s.rig, .vit_probe, f, in, out);
    return out;
}

fn f32of(bytes: []const u8, i: usize) f32 {
    return @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
}

// ---- XPU-VIT-GEMM-DPAS16: shape = rows, n weight rows, K ----

const gemm_mini = [_]c.Shape{ shp(9, 48, 1200), shp(33, 40, 1024), shp(70, 24, 4096), shp(1, 16, 1024), shp(8, 17, 1024) };
const gemm_tiny = [_]c.Shape{ shp(9, 48, 1200), shp(33, 40, 128), shp(33, 16, 512), shp(5, 40, 256) };

fn Gemm(comptime bf16_out: bool) type {
    return struct {
        pub fn served(tiny: bool) []const c.Shape {
            return if (tiny) &gemm_tiny else &gemm_mini;
        }

        pub fn prepare(s: *Case) !bool {
            const R = s.shape.rows;
            const N = s.shape.n;
            const K = s.shape.k;
            if (R == 0 or N == 0 or K % 16 != 0) return false;
            const rng = s.rand();
            const x = try s.keep(u16, R * K);
            const w = try s.keep(u16, N * K);
            fill16(rng, x, 1.0);
            fill16(rng, w, 0.05);
            // bf16 subnormals among both operands: the chain keeps them (the DPAS model's, and the card's)
            for (w) |*v| if (rng.uintLessThan(u32, 40) == 0) {
                v.* = @intCast(1 + rng.uintLessThan(u32, 127));
            };
            for (x) |*v| if (rng.uintLessThan(u32, 40) == 0) {
                v.* = @intCast(0x8000 | (1 + rng.uintLessThan(u32, 127)));
            };
            if (s.fill == .nonfinite) {
                x[3] = nan16();
                if (R > 1) x[K + 7] = inf16();
                if (R > 2) x[2 * K + 9] = c.toBf16(-std.math.inf(f32));
                if (N > 5) w[5 * K + 7] = 1;
            }
            try s.upload(0, x);
            try s.upload(1, w);
            try s.output(if (bf16_out) .bf16 else .f32, R * N);
            return true;
        }

        fn go(s: *Case, x: Ptr, out: Ptr, rows: usize) !void {
            const K: u32 = @intCast(s.shape.k);
            try k_.V.gemm(&s.kern, s.stream(), x, s.in[1], out, @intCast(rows), @intCast(s.shape.n), K, K, @intCast(s.shape.n), bf16_out);
        }

        pub fn launch(s: *Case, dst: [4]Ptr) !void {
            try go(s, s.in[0], dst[0], s.shape.rows);
        }

        /// Each row alone: a row's bits do not depend on the rows beside it.
        pub fn apart(s: *Case) !void {
            const R = s.shape.rows;
            const N = s.shape.n;
            const K = s.shape.k;
            const w: usize = if (bf16_out) 2 else 4;
            try s.poison(s.alt[0], s.len[0]);
            for (0..R) |r| try go(s, Xv.at(s.in[0], r * K * 2), Xv.at(s.alt[0], r * N * w), 1);
            try s.gatherAlt();
        }

        pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
            const R = s.shape.rows;
            const N = s.shape.n;
            const K = s.shape.k;
            const a = s.rig.a;
            const out = try s.rig.outputBytes();
            const x = std.mem.bytesAsSlice(u16, s.host[0]);
            const w = std.mem.bytesAsSlice(u16, s.host[1]);
            const xw = try a.alloc(u32, x.len);
            defer a.free(xw);
            const ww = try a.alloc(u32, w.len);
            defer a.free(ww);
            for (x, xw) |v, *o| o.* = v;
            for (w, ww) |v, *o| o.* = v;
            const want = try a.alloc(f64, R * N);
            defer a.free(want);
            for (0..R) |r| for (0..N) |n| {
                const sum = try dpas.dot(.bf16, xw[r * K ..][0..K], ww[n * K ..][0..K], 0.0);
                want[r * N + n] = if (bf16_out) Case.bf32(Case.toBf(sum)) else sum;
            };
            return s.exact(out, 0, want, "gemm");
        }
    };
}

pub const gemm = Gemm(false);
pub const gemm_bf = Gemm(true);

// ---- XPU-VIT-LN: shape = rows, width ----

const ln_mini = [_]c.Shape{ shp(9, 1024, 0), shp(5, 1024, 0), shp(1, 1024, 0), shp(97, 1024, 0) };
const ln_tiny = [_]c.Shape{ shp(9, 128, 0), shp(33, 128, 0), shp(2, 1200, 0) };
const ln_eps: f32 = 1e-5;

/// A row's sum in `vit_ln`: 256 strided partials, 16 lanes reduced by halves, the 16 sub-group partials in order.
pub fn rowSum(terms: []const f32) f32 {
    var part: [16]f32 = undefined;
    for (&part, 0..) |*p, sg| {
        var lanes: [16]f32 = undefined;
        for (&lanes, 0..) |*l, lane| {
            var a: f32 = 0;
            var col = sg * 16 + lane;
            while (col < terms.len) : (col += 256) a += terms[col];
            l.* = a;
        }
        p.* = Case.reduce16(lanes);
    }
    var t: f32 = 0;
    for (part) |p| t += p;
    return t;
}

pub const ln = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &ln_tiny else &ln_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const R = s.shape.rows;
        const W = s.shape.n;
        const rng = s.rand();
        const x = try s.keep(u16, R * W);
        const w = try s.keep(u16, W);
        const b = try s.keep(u16, W);
        for (x) |*v| v.* = Case.bits(3.0 * rng.floatNorm(f64) + 1.5);
        for (w) |*v| v.* = Case.bits(1.0 + 0.3 * rng.floatNorm(f64));
        fill16(rng, b, 0.2);
        if (s.fill == .stress) for (x[0..W]) |*v| {
            v.* = Case.bits(1000.0 + rng.float(f64)); // a mean far above the spread: the second pass matters
        };
        if (s.fill == .nonfinite) {
            x[3] = nan16();
            if (R > 1) x[W + 5] = inf16();
            if (R > 2) w[7] = inf16();
        }
        try s.upload(0, x);
        try s.upload(1, w);
        try s.upload(2, b);
        try s.output(.bf16, R * W);
        return true;
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        try k_.V.layerNorm(&s.kern, s.stream(), s.in[0], s.in[1], s.in[2], dst[0], @intCast(s.shape.rows), @intCast(s.shape.n), ln_eps);
    }

    pub fn apart(s: *Case) !void {
        const W = s.shape.n;
        try s.poison(s.alt[0], s.len[0]);
        for (0..s.shape.rows) |r| try k_.V.layerNorm(&s.kern, s.stream(), Xv.at(s.in[0], r * W * 2), s.in[1], s.in[2], Xv.at(s.alt[0], r * W * 2), 1, @intCast(W), ln_eps);
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const R = s.shape.rows;
        const W = s.shape.n;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const x = std.mem.bytesAsSlice(u16, s.host[0]);
        const w = std.mem.bytesAsSlice(u16, s.host[1]);
        const b = std.mem.bytesAsSlice(u16, s.host[2]);
        const row = try a.alloc(f32, W);
        defer a.free(row);
        const mean = try a.alloc(f32, R);
        defer a.free(mean);
        const arg = try a.alloc(f32, R);
        defer a.free(arg);
        for (0..R) |r| {
            for (x[r * W ..][0..W], row) |e, *v| v.* = Case.bf32(e);
            mean[r] = rowSum(row) / @as(f32, @floatFromInt(W));
            for (row) |*v| {
                const d = v.* - mean[r];
                v.* = d * d;
            }
            arg[r] = rowSum(row) / @as(f32, @floatFromInt(W)) + ln_eps;
        }
        const inv = try cardMap(s, .rsqrt, arg);
        defer a.free(inv);
        const want = try a.alloc(f64, R * W);
        defer a.free(want);
        for (0..R) |r| for (0..W) |j| {
            const v = ((Case.bf32(x[r * W + j]) - mean[r]) * inv[r]) * Case.bf32(w[j]) + Case.bf32(b[j]);
            want[r * W + j] = Case.bf32(Case.toBf(v));
        };
        return s.exact(out, 0, want, "layer_norm");
    }
};

// ---- XPU-VIT-EMBED (with the pixel pack): shape = patches, width, table rows ----

const embed_mini = [_]c.Shape{ shp(8, 1024, 40), shp(1, 1024, 40), shp(33, 1024, 40) };
const embed_tiny = [_]c.Shape{ shp(8, 128, 40), shp(5, 128, 40), shp(33, 128, 40) };

pub const embed = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &embed_tiny else &embed_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const P = s.shape.rows;
        const W = s.shape.n;
        const T = s.shape.k;
        const rng = s.rand();
        const pe = try s.keep(u16, P * W);
        const table = try s.keep(u16, T * W);
        const cls = try s.keep(u16, W);
        const cls_pos = try s.keep(u16, W);
        const taps = try s.keep(u32, P * 4);
        const wts = try s.keep(f32, P * 4);
        const px = try s.keep(f32, P * W);
        fill16(rng, pe, 1.0);
        fill16(rng, table, 0.5);
        fill16(rng, cls, 0.5);
        fill16(rng, cls_pos, 0.5);
        for (taps) |*v| v.* = rng.uintLessThan(u32, @intCast(T));
        for (wts) |*v| v.* = rng.float(f32);
        // fp32 pixels: ties to even on the 16th bit, subnormals, a NaN, an infinity
        for (px) |*v| v.* = @floatCast(rng.floatNorm(f64));
        if (P * W > 8) {
            px[0] = @bitCast(@as(u32, 0x3f808000)); // a tie, even below
            px[1] = @bitCast(@as(u32, 0x3f818000)); // a tie, odd below
            px[2] = @bitCast(@as(u32, 0x00000001));
            px[3] = @bitCast(@as(u32, 0x7fa00000)); // a signalling NaN's payload
            px[4] = std.math.inf(f32);
        }
        if (s.fill == .nonfinite) {
            pe[3] = nan16();
            wts[2] = std.math.inf(f32);
            table[taps[0] * W + 1] = inf16();
        }
        try s.upload(0, pe);
        try s.upload(1, table);
        try s.upload(2, taps);
        try s.upload(3, wts);
        try s.upload(4, cls);
        try s.upload(5, cls_pos);
        try s.upload(6, px);
        try s.output(.bf16, (P + 1) * W);
        try s.output(.bf16, P * W);
        return true;
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        const P: u32 = @intCast(s.shape.rows);
        const W: u32 = @intCast(s.shape.n);
        try k_.V.embed(&s.kern, s.stream(), s.in[0], s.in[1], s.in[2], s.in[3], s.in[4], s.in[5], dst[0], P, W);
        try k_.V.pack(&s.kern, s.stream(), s.in[6], dst[1], P * W);
    }

    /// Each patch row alone, last first (a launch writes the class row at its output: the next one, a row earlier.
    pub fn apart(s: *Case) !void {
        const P = s.shape.rows;
        const W = s.shape.n;
        for (s.alt[0..2], s.len[0..2]) |p, l| try s.poison(p, l);
        var i = P;
        while (i > 0) {
            i -= 1;
            try k_.V.embed(&s.kern, s.stream(), Xv.at(s.in[0], i * W * 2), s.in[1], Xv.at(s.in[2], i * 16), Xv.at(s.in[3], i * 16), s.in[4], s.in[5], Xv.at(s.alt[0], i * W * 2), 1, @intCast(W));
            try k_.V.pack(&s.kern, s.stream(), Xv.at(s.in[6], i * W * 4), Xv.at(s.alt[1], i * W * 2), @intCast(W));
        }
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const P = s.shape.rows;
        const W = s.shape.n;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const pe = std.mem.bytesAsSlice(u16, s.host[0]);
        const table = std.mem.bytesAsSlice(u16, s.host[1]);
        const cls = std.mem.bytesAsSlice(u16, s.host[2]);
        const cls_pos = std.mem.bytesAsSlice(u16, s.host[3]);
        const taps = std.mem.bytesAsSlice(u32, s.host[4]);
        const wts = std.mem.bytesAsSlice(f32, s.host[5]);
        const px = std.mem.bytesAsSlice(f32, s.host[6]);
        const want = try a.alloc(f64, (P + 1) * W);
        defer a.free(want);
        for (0..W) |j| want[j] = Case.bf32(Case.toBf(Case.bf32(cls[j]) + Case.bf32(cls_pos[j])));
        for (0..P) |i| for (0..W) |j| {
            var pos: f32 = 0;
            for (0..4) |q| pos += Case.bf32(table[taps[i * 4 + q] * W + j]) * wts[i * 4 + q];
            want[(i + 1) * W + j] = Case.bf32(Case.toBf(Case.bf32(pe[i * W + j]) + Case.bfr(pos)));
        };
        if (s.exact(out, 0, want, "embed")) |m| return m;
        const packed_want = try a.alloc(f64, P * W);
        defer a.free(packed_want);
        for (px, packed_want) |v, *o| o.* = Case.bf32(Case.toBf(v));
        return s.exact(out, 1, packed_want, "pack");
    }
};

// ---- the activations and the residual: shape = rows, width ----

const gelu_mini = [_]c.Shape{ shp(9, 4096, 0), shp(33, 1024, 0) };
const gelu_tiny = [_]c.Shape{ shp(9, 512, 0), shp(33, 256, 0) };
const root_half: f32 = 0.70710678118654752;

fn geluOf(v: f32, erf: f32) f32 {
    return 0.5 * v * (1.0 + erf);
}

pub const gelu = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &gelu_tiny else &gelu_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const R = s.shape.rows;
        const W = s.shape.n;
        const rng = s.rand();
        const acc = try s.keep(f32, R * W);
        const b = try s.keep(u16, W);
        const y = try s.keep(u16, R * W);
        for (acc) |*v| v.* = @floatCast(3.0 * rng.floatNorm(f64));
        fill16(rng, b, 0.5);
        fill16(rng, y, 2.0);
        if (s.fill == .nonfinite) {
            acc[2] = std.math.nan(f32);
            acc[3] = std.math.inf(f32);
            acc[4] = -std.math.inf(f32);
            y[5] = nan16();
            y[6] = inf16();
        }
        try s.upload(0, acc);
        try s.upload(1, b);
        try s.output(.bf16, R * W);
        try s.output(.bf16, R * W);
        return true;
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        try s.rig.put(dst[1], s.host[2]);
        try k_.V.biasGelu(&s.kern, s.stream(), s.in[0], s.in[1], dst[0], @intCast(s.shape.rows), @intCast(s.shape.n));
        try k_.V.geluRows(&s.kern, s.stream(), dst[1], @intCast(s.shape.rows * s.shape.n));
    }

    pub fn apart(s: *Case) !void {
        const W = s.shape.n;
        try s.poison(s.alt[0], s.len[0]);
        try s.rig.put(s.alt[1], s.host[2]);
        for (0..s.shape.rows) |r| {
            try k_.V.biasGelu(&s.kern, s.stream(), Xv.at(s.in[0], r * W * 4), s.in[1], Xv.at(s.alt[0], r * W * 2), 1, @intCast(W));
            try k_.V.geluRows(&s.kern, s.stream(), Xv.at(s.alt[1], r * W * 2), @intCast(W));
        }
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const R = s.shape.rows;
        const W = s.shape.n;
        const a = s.rig.a;
        const out = try s.rig.outputBytes();
        const acc = std.mem.bytesAsSlice(f32, s.host[0]);
        const b = std.mem.bytesAsSlice(u16, s.host[1]);
        const y = std.mem.bytesAsSlice(u16, s.host[2]);
        const v = try a.alloc(f32, 2 * R * W);
        defer a.free(v);
        const arg = try a.alloc(f32, 2 * R * W);
        defer a.free(arg);
        for (0..R * W) |i| {
            v[i] = Case.bfr(acc[i] + Case.bf32(b[i % W]));
            v[R * W + i] = Case.bf32(y[i]);
        }
        for (v, arg) |x, *o| o.* = x * root_half;
        const e = try cardMap(s, .erf, arg);
        defer a.free(e);
        const want = try a.alloc(f64, R * W);
        defer a.free(want);
        for (0..R * W) |i| want[i] = Case.bf32(Case.toBf(geluOf(v[i], e[i])));
        if (s.exact(out, 0, want, "bias_gelu")) |m| return m;
        for (0..R * W) |i| want[i] = Case.bf32(Case.toBf(geluOf(v[R * W + i], e[R * W + i])));
        return s.exact(out, 1, want, "gelu_rows");
    }
};

pub const resid = struct {
    pub fn served(tiny: bool) []const c.Shape {
        return if (tiny) &ln_tiny else &ln_mini;
    }

    pub fn prepare(s: *Case) !bool {
        const R = s.shape.rows;
        const W = s.shape.n;
        const rng = s.rand();
        const acc = try s.keep(f32, R * W);
        const b = try s.keep(u16, W);
        const lam = try s.keep(u16, W);
        const x = try s.keep(u16, R * W);
        for (acc) |*v| v.* = @floatCast(2.0 * rng.floatNorm(f64));
        fill16(rng, b, 0.5);
        for (lam) |*v| v.* = Case.bits(0.1 + 0.05 * rng.floatNorm(f64));
        fill16(rng, x, 2.0);
        if (s.fill == .nonfinite) {
            acc[1] = std.math.nan(f32);
            x[3] = inf16();
            lam[2] = inf16();
        }
        try s.upload(0, acc);
        try s.upload(1, b);
        try s.upload(2, lam);
        try s.output(.bf16, R * W);
        return true;
    }

    pub fn launch(s: *Case, dst: [4]Ptr) !void {
        try s.rig.put(dst[0], s.host[3]);
        try k_.V.residual(&s.kern, s.stream(), s.in[0], s.in[1], s.in[2], dst[0], @intCast(s.shape.rows), @intCast(s.shape.n));
    }

    pub fn apart(s: *Case) !void {
        const W = s.shape.n;
        try s.rig.put(s.alt[0], s.host[3]);
        for (0..s.shape.rows) |r| try k_.V.residual(&s.kern, s.stream(), Xv.at(s.in[0], r * W * 4), s.in[1], s.in[2], Xv.at(s.alt[0], r * W * 2), 1, @intCast(W));
        try s.gatherAlt();
    }

    pub fn refCheck(s: *Case, _: c.Gate) !?[]const u8 {
        const R = s.shape.rows;
        const W = s.shape.n;
        const out = try s.rig.outputBytes();
        const acc = std.mem.bytesAsSlice(f32, s.host[0]);
        const b = std.mem.bytesAsSlice(u16, s.host[1]);
        const lam = std.mem.bytesAsSlice(u16, s.host[2]);
        const x = std.mem.bytesAsSlice(u16, s.host[3]);
        const want = try s.rig.a.alloc(f64, R * W);
        defer s.rig.a.free(want);
        for (0..R * W) |i| {
            const j = i % W;
            const branch = Case.bfr(acc[i] + Case.bf32(b[j]));
            want[i] = Case.bf32(Case.toBf(Case.bf32(x[i]) + Case.bfr(Case.bf32(lam[j]) * branch)));
        }
        return s.exact(out, 0, want, "residual");
    }
};
