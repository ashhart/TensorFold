//! Drama 3's routed FP8 experts over mixed picks: gate-up against float64, and decode bytes against prompt bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const fp8_k = @import("contract_drama3_fp8.zig");
const modelopt = @import("contract_flashnext_modelopt.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const ex = cuda.experts;
const grouped = cuda.grouped;

const slots = 8; // experts a token picks
const experts = 12; // every token picks expert 0, so its group is as long as the pass; none picks the last (NaN codes)

const Form = enum { decode, prompt, both };

/// A planted fault: the last row's last 128-group scale at 1.5x, or gate and up exchanged.
const Fault = enum { none, row_scale, swapped };

pub const Entry = struct { name: []const u8, up: bool, form: Form, fault: Fault = .none };

pub const entries = [_]Entry{
    .{ .name = "cuda drama3_fp8 decode gate-up (SwiGLU in fp32, FP8 rows, 128-group row scales)", .up = true, .form = .decode },
    .{ .name = "cuda drama3_fp8 prompt gate-up (SwiGLU in fp32, FP8 rows, 128-group row scales)", .up = true, .form = .prompt },
    .{ .name = "cuda drama3_fp8 gate-up decode and prompt bytes on the same picks", .up = true, .form = .both },
    .{ .name = "cuda drama3_fp8 down decode and prompt bytes on the same picks", .up = false, .form = .both },
    .{ .name = "control: drama3_fp8 decode gate-up with one row scale at 1.5x", .up = true, .form = .decode, .fault = .row_scale },
    .{ .name = "control: drama3_fp8 prompt gate-up with one row scale at 1.5x", .up = true, .form = .prompt, .fault = .row_scale },
    .{ .name = "control: drama3_fp8 decode gate-up with gate and up exchanged", .up = true, .form = .decode, .fault = .swapped },
    .{ .name = "control: drama3_fp8 prompt gate-up with gate and up exchanged", .up = true, .form = .prompt, .fault = .swapped },
    .{ .name = "control: drama3_fp8 gate-up bytes, prompt with one row scale at 1.5x", .up = true, .form = .both, .fault = .row_scale },
    .{ .name = "control: drama3_fp8 down bytes, prompt with one row scale at 1.5x", .up = false, .form = .both, .fault = .row_scale },
};

fn depth(s: c.Shape) usize {
    return s.k / 16 + s.k / 128 + 24;
}

fn noSums(_: c.Shape) usize {
    return 0;
}

// Rows are tokens, and so expert 0's pairs: the engine runs decode tiles at 1 and 2 tokens and prompt tiles from 3.
const decode_served = [_]c.Shape{ .{ .rows = 1, .n = 512, .k = 2048 }, .{ .rows = 2, .n = 512, .k = 2048 } };
const prompt_served = [_]c.Shape{ .{ .rows = 3, .n = 512, .k = 2048 }, .{ .rows = 128, .n = 512, .k = 2048 } };

// Both sides of the 2/3-token switch, the 8-row fragment, the 16- and 64-pair tiles and the plan's 1,024-pair path.
const pass_tokens = [_]usize{ 3, 1, 2, 4, 7, 8, 9, 15, 16, 17, 31, 33, 63, 64, 65, 128, 129 };

fn passes(comptime n: usize, comptime k: usize) [pass_tokens.len]c.Shape {
    var out: [pass_tokens.len]c.Shape = undefined;
    for (&out, pass_tokens) |*s, t| s.* = .{ .rows = t, .n = n, .k = k };
    return out;
}
const up_passes = passes(512, 2048);
const down_passes = passes(2048, 512);

/// An odd-mantissa fp32 in [2^low, 2^high): products with it round, as they do with the engine's amax / 448.
fn anyScale(rng: std.Random, low: i32, high: i32) f32 {
    const e = rng.intRangeLessThan(i32, low, high);
    return std.math.ldexp(@as(f32, @bitCast(0x3f800001 | (rng.int(u32) & 0x7fffff))), e);
}

const Sum = struct { value: f64 = 0, abs: f64 = 0 };

fn silu(v: f64) f64 {
    return v / (1 + @exp(-v));
}

/// The most silu moves from silu(v) when its input moves by up to d: it turns only at its minimum.
fn siluMoves(v: f64, d: f64) f64 {
    const turn = -1.2784645427610738;
    const at = silu(v);
    var most = @max(@abs(silu(v - d) - at), @abs(silu(v + d) - at));
    if (v - d < turn and turn < v + d) most = @max(most, @abs(silu(turn) - at));
    return most;
}

/// The kernel's rounding of one SwiGLU output: both sums, their bf16 roundings, the fp32 epilogue and the store.
fn swigluBound(gate: Sum, up: Sum, sum_error: f64) f64 {
    const half = 0x1p-8; // bf16's unit roundoff
    const floor = 0x1p-133;
    const eg = sum_error * gate.abs;
    const eu = sum_error * up.abs;
    const dg = eg + half * (@abs(gate.value) + eg) + floor;
    const du = eu + half * (@abs(up.value) + eu) + floor;
    const s = @abs(silu(gate.value));
    const u = @abs(up.value);
    const ds = siluMoves(gate.value, dg);
    const fp32 = 8 * 0x1p-24 * (s + ds) * (u + du); // expf within 2 ulp, then the add, divide and multiply
    const work = s * du + u * ds + ds * du + fp32;
    return work + half * (s * u + work) + floor;
}

/// One pass: `rows` tokens of eight distinct experts, as gate-up (token rows) or down (pair rows).
pub const Routed = struct {
    rig: Rig,
    set: *const fp8_k.Set,
    entry: Entry,
    shape: c.Shape = undefined,
    exact: bool = false,
    x: []u16 = &.{},
    xs: []f32 = &.{}, // [x rows][k / 128]
    codes: []u8 = &.{}, // [experts][gate, up][n][k]
    scales: []f32 = &.{}, // [experts][gate, up][n / 128][k / 128]
    picks: []i32 = &.{},
    sums: []Sum = &.{}, // the last reference's sums, [outputs][gate, up]
    xd: u64 = 0,
    wd: u64 = 0,
    sd: u64 = 0,
    pd: u64 = 0,
    xsd: [2]u64 = undefined, // by form: a byte comparison's fault is in the prompt's alone
    plans: [2]grouped.Plan = undefined,
    outs: [2]u64 = undefined,
    msg: [256]u8 = undefined,

    const float64 = blk: {
        var v = g.hooks(Routed);
        v.check = null;
        break :blk v;
    };
    const bytes = g.hooks(Routed);

    pub fn deinit(self: *Routed) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Routed) void {
        const a = self.rig.gpu.gpa;
        inline for (.{ "x", "xs", "codes", "scales", "picks", "sums" }) |field| {
            a.free(@field(self, field));
            @field(self, field) = &.{};
        }
    }

    pub fn kernel(self: *Routed) g.Kernel {
        const e = self.entry;
        const control: ?g.Gate = if (e.fault == .none) null else .shapes;
        const wide: c.Tile = .{ .size = 128, .step = 128, .min = 128 };
        if (e.form == .both) return .{ .ctx = self, .vt = &bytes, .control = control, .spec = .{
            .name = e.name,
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "the prompt form writes the decode form's bytes, NaN and infinities included" },
            .tiles = .{ .{}, wide, wide },
            .served = if (e.up) &up_passes else &down_passes,
        } };
        return .{ .ctx = self, .vt = &float64, .control = control, .spec = .{
            .name = e.name,
            .accum = .f32,
            .depth = depth,
            .out = .bf16,
            .tiles = .{ .{ .size = tile(e.form == .prompt) }, wide, wide },
            .served = if (e.form == .prompt) &prompt_served else &decode_served,
            .sums = .{ .bf16 = 30, .why = "a collapsed gate or up sum misses by about the output, and three bf16 roundings allow 3 u of it: at most 85x" },
        } };
    }

    fn tile(prompt: bool) usize {
        return if (prompt) ex.promptTile(.fp8g) else 16;
    }

    fn runs(self: *const Routed, prompt: bool) bool {
        return self.entry.form == .both or (self.entry.form == .prompt) == prompt;
    }

    fn mats(self: *const Routed) usize {
        return if (self.entry.up) 2 else 1;
    }

    fn pairs(self: *const Routed) usize {
        return self.shape.rows * slots;
    }

    pub fn prepare(self: *Routed, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.n % 128 != 0 or shape.k % 128 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        self.exact = fill == .stress;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        try self.fillPicks(rng);
        try self.fillRows(rng, fill);
        try self.fillWeights(rng);
        try self.upload();
        return true;
    }

    /// Each token's eight distinct experts in random slots: expert 0 and seven of the next ten.
    fn fillPicks(self: *Routed, rng: std.Random) !void {
        self.picks = try self.rig.gpu.gpa.alloc(i32, self.pairs());
        for (0..self.shape.rows) |t| {
            var ids: [experts - 2]i32 = undefined;
            for (&ids, 1..) |*v, i| v.* = @intCast(i);
            rng.shuffle(i32, &ids);
            const row = self.picks[t * slots ..][0..slots];
            row[0] = 0;
            @memcpy(row[1..], ids[0 .. slots - 1]);
            rng.shuffle(i32, row);
        }
    }

    /// Rows in [-2, 2) under scales in [2^-2, 2^2); stress: mirrored multiples of 4 that leave small positive sums.
    fn fillRows(self: *Routed, rng: std.Random, fill: g.Fill) !void {
        const a = self.rig.gpu.gpa;
        const k = self.shape.k;
        const rows = if (self.entry.up) self.shape.rows else self.pairs();
        self.x = try a.alloc(u16, rows * k);
        self.xs = try a.alloc(f32, rows * k / 128);
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        for (self.xs) |*s| s.* = if (self.exact) 1 else anyScale(rng, -2, 2);
        switch (fill) {
            .random => {},
            .nonfinite => {
                const nan = std.math.nan(f32);
                const inf = std.math.inf(f32);
                const planted = [_]struct { usize, usize, f32 }{ .{ 0, k / 3, nan }, .{ 1, k / 2, inf }, .{ 2, k - 1, -inf }, .{ 3, 0, inf }, .{ 3, k - 1, -inf } };
                for (planted) |p| if (p[0] < rows) {
                    self.x[p[0] * k + p[1]] = c.toBf16(p[2]);
                };
            },
            .stress => for (0..rows) |r| for (0..k / 2) |i| {
                const v: f32 = @floatFromInt(4 * (1 + 2 * rng.uintLessThan(u32, 64)));
                self.x[r * k + i] = c.toBf16(v);
                self.x[r * k + k / 2 + i] = c.toBf16(if (i < 8) 4 - v else -v);
            },
        }
    }

    /// Any finite E4M3 code under scales in [2^-13, 2^-10); stress: 1 and 2, mirrored like the rows, under scales of 1.
    fn fillWeights(self: *Routed, rng: std.Random) !void {
        const a = self.rig.gpu.gpa;
        const n = self.shape.n;
        const k = self.shape.k;
        self.codes = try a.alloc(u8, experts * self.mats() * n * k);
        self.scales = try a.alloc(f32, experts * self.mats() * (n / 128) * (k / 128));
        if (self.exact) {
            const small = [2]u8{ try modelopt.codeOf(1), try modelopt.codeOf(2) };
            for (0..self.codes.len / k) |j| for (0..k / 2) |i| {
                const code = small[rng.uintLessThan(usize, 2)];
                self.codes[j * k + i] = code;
                self.codes[j * k + k / 2 + i] = code;
            };
        } else for (self.codes) |*code| {
            code.* = rng.int(u8);
            if (code.* & 0x7f == 0x7f) code.* ^= 1;
        }
        @memset(self.codes[(experts - 1) * self.mats() * n * k ..], 0x7f);
        for (self.scales) |*s| s.* = if (self.exact) 1 else anyScale(rng, -13, -10);
    }

    fn upload(self: *Routed) !void {
        const a = self.rig.gpu.gpa;
        const n = self.shape.n;
        const k = self.shape.k;
        const m = self.mats();
        const swap: usize = @intFromBool(self.entry.fault == .swapped);
        const words = try a.alloc(u32, self.codes.len / 4);
        defer a.free(words);
        const per = m * n * k;
        for (0..experts) |e| {
            const src = self.codes[e * per ..][0..per];
            const dst = words[e * per / 4 ..][0 .. per / 4];
            if (m == 2) try ex.Fp8Experts.packGateUp(a, dst, src[swap * n * k ..][0 .. n * k], src[(1 - swap) * n * k ..][0 .. n * k], n, k) else ex.Fp8Experts.packOne(dst, src, n, k);
        }
        const scales = try a.alloc(f32, self.scales.len);
        defer a.free(scales);
        const blocks = (n / 128) * (k / 128);
        for (0..experts * m) |i| @memcpy(scales[i * blocks ..][0..blocks], self.scales[(i ^ swap) * blocks ..][0..blocks]);
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.wd = try self.rig.input(std.mem.sliceAsBytes(words));
        self.sd = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.pd = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        const xs = try a.dupe(f32, self.xs);
        defer a.free(xs);
        const count_ = self.pairs();
        const wide = count_ > grouped.small;
        for ([_]bool{ false, true }, &self.plans, &self.outs, &self.xsd) |prompt, *plan, *out, *xsd| {
            if (!self.runs(prompt)) continue;
            if (self.entry.fault == .row_scale and (prompt or self.entry.form != .both)) xs[xs.len - 1] = self.xs[xs.len - 1] * 1.5;
            xsd.* = try self.rig.input(std.mem.sliceAsBytes(xs));
            plan.* = .{
                .members = try self.rig.scratch(count_ * 4),
                .items = try self.rig.scratch(grouped.maxItems(count_, experts, tile(prompt)) * 12),
                .counts = try self.rig.scratch(8),
                .rank = try self.rig.scratch(if (wide) count_ * 4 else 4),
                .hist = try self.rig.scratch(if (wide) (count_ + 1023) / 1024 * experts * 4 else 4),
            };
            out.* = try self.rig.output(count_ * n * self.width());
        }
    }

    /// Bytes an output takes: gate-up stores bf16, the down fp32.
    fn width(self: *const Routed) usize {
        return if (self.entry.up) 2 else 4;
    }

    /// The router's plan at each form's tile, then that form, as drama3/cuda/forward.zig's routedExperts runs them.
    pub fn run(self: *Routed) !void {
        for ([_]bool{ false, true }, self.plans, self.outs, self.xsd) |prompt, plan, out, xsd| {
            if (!self.runs(prompt)) continue;
            try self.set.router.route(self.rig.s, self.pd, self.pairs(), experts, tile(prompt), plan);
            try self.set.launch(self.rig.s, .{
                .up = self.entry.up,
                .prompt = prompt,
                .x = self.xd,
                .slots = if (self.entry.up) slots else 0,
                .xsc = xsd,
                .w = self.wd,
                .scale = self.sd,
                .n = self.shape.n,
                .k = self.shape.k,
                .plan = plan,
                .items = grouped.maxItems(self.pairs(), experts, tile(prompt)),
                .out = out,
            });
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Routed) usize {
        return self.pairs() * self.shape.n * (if (self.entry.form == .both) 2 * self.width() else 1);
    }

    /// Pair p's products with column j of its expert's gate (m 0) or up (m 1), in input order.
    fn terms(self: *const Routed, p: usize, m: usize, j: usize, t: []f64) void {
        const n = self.shape.n;
        const k = self.shape.k;
        const groups = k / 128;
        const mat = @as(usize, @intCast(self.picks[p])) * 2 + m;
        const row = p / slots;
        const code = self.codes[(mat * n + j) * k ..][0..k];
        const scale = self.scales[(mat * (n / 128) + j / 128) * groups ..][0..groups];
        for (t, code, self.x[row * k ..][0..k], 0..) |*o, w, x, i| {
            o.* = c.fromBf16(x) * self.xs[row * groups + i / 128] * (core.quant.fp8.e4m3(w) * scale[i / 128]);
        }
    }

    pub fn reference(self: *Routed, want: []f64, mag: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        a.free(self.sums);
        self.sums = &.{};
        self.sums = try a.alloc(Sum, 2 * want.len);
        for (want, mag, 0..) |*w, *most, o| {
            for (self.sums[2 * o ..][0..2], 0..) |*s, m| {
                self.terms(o / self.shape.n, m, o % self.shape.n, t);
                s.* = .{};
                for (t) |v| {
                    s.value += v;
                    s.abs += @abs(v);
                }
            }
            const gate = self.sums[2 * o];
            const up = self.sums[2 * o + 1];
            w.* = silu(gate.value) * up.value;
            most.* = @max(gate.abs, up.abs);
        }
    }

    pub fn bounds(self: *Routed, _: []const f64, _: []const f64, allow: []f64) !void {
        const sum_error = if (self.exact) 0 else c.gamma(@floatFromInt(depth(self.shape)), c.unit(.f32));
        for (allow, 0..) |*l, o| l.* = swigluBound(self.sums[2 * o], self.sums[2 * o + 1], sum_error);
    }

    pub fn simulate(self: *Routed, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.rig.gpu.gpa;
        const t = try a.alloc(f64, self.shape.k);
        defer a.free(t);
        for (out, 0..) |*w, o| {
            var s: [2]f64 = undefined;
            for (&s, 0..) |*v, m| {
                self.terms(o / self.shape.n, m, o % self.shape.n, t);
                v.* = core.contract.rows.sumIn(acc, order, t);
            }
            w.* = silu(s[0]) * s[1];
        }
    }

    /// The two forms' bytes are equal, every output was written, and NaN or infinities appear only where planted.
    pub fn check(self: *Routed, at: g.Gate) !?[]const u8 {
        const all = try self.rig.outputBytes();
        const size = self.width();
        const elem: c.Elem = if (self.entry.up) .bf16 else .f32;
        const decode = all[0 .. all.len / 2];
        const prompt = all[all.len / 2 ..];
        if (std.mem.indexOfDiff(u8, decode, prompt)) |b| {
            const o = b / size;
            const p = o / self.shape.n;
            return try std.fmt.bufPrint(&self.msg, "token {d} slot {d} (expert {d}) column {d}: decode {x} ({e}), prompt {x} ({e})", .{ p / slots, p % slots, self.picks[p], o % self.shape.n, decode[o * size ..][0..size], c.read(elem, decode, o), prompt[o * size ..][0..size], c.read(elem, prompt, o) });
        }
        var odd: usize = 0;
        for (0..decode.len / size) |o| odd += @intFromBool(c.classOf(c.read(elem, decode, o)) != .finite);
        if (at == .nonfinite and odd > 0 and odd < decode.len / size) return null;
        if (at != .nonfinite and odd == 0) return null;
        return try std.fmt.bufPrint(&self.msg, "{d} of {d} outputs are non-finite", .{ odd, decode.len / size });
    }
};

test "silu's movement covers its minimum and the bound holds a correctly rounded SwiGLU" {
    try std.testing.expect(siluMoves(-1.3, 0.1) >= @abs(silu(-1.2784645427610738) - silu(-1.3)));
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    for (0..10000) |_| {
        const gate: f32 = rng.float(f32) * 40 - 20;
        const up: f32 = rng.float(f32) * 40 - 20;
        const gr = c.fromBf16(c.toBf16(gate));
        const ur = c.fromBf16(c.toBf16(up));
        const got = c.fromBf16(c.toBf16(@floatCast(silu(gr) * ur)));
        const limit = swigluBound(.{ .value = gate, .abs = @abs(gate) }, .{ .value = up, .abs = @abs(up) }, 0);
        try std.testing.expect(@abs(got - silu(gate) * up) <= limit);
        try std.testing.expect(limit <= 0.1 * @abs(silu(gate) * up) + 0x1p-130);
    }
}
