//! FITQ 2.0's two output steps under the contract on CUDA: gate and up through the SwiGLU, and down.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_fitq2_ref.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const ex = cuda.exl3_experts;
const tiles = cuda.exl3.fitq2_tiles;
const experts = ref.experts;
const slots = ref.slots;
const held = ref.held;
const picks = ref.picks;
const Side = ref.Side;
const sh = ref.sh;

/// The two output steps on random partial sums: gate and up through the SwiGLU, or down with its slots' weighted sum.
pub const Step = struct {
    rig: rig_.Rig,
    mod: cuda.Module,
    side: Side,
    fault: enum { none, unsigned, full } = .none, // the outputs' signs left out; every expert's share given as whole
    shape: c.Shape = undefined,
    sk: usize = 1,
    pick: []i32 = &.{},
    z: []f32 = &.{},
    s: [2][]f32 = @splat(&.{}), // [experts][n]
    suh: []u16 = &.{},
    wts: []f32 = &.{},
    in: [6]u64 = undefined,
    table: [2]u64 = .{ 0, 0 }, // gate's shares and up's
    y: u64 = 0,
    out: u64 = 0,

    const vt = g.hooks(Step);
    const down_vt = blk: {
        var v = g.hooks(Step);
        v.bounds = null; // plain fp32 sums: the spec's own bound
        break :blk v;
    };
    const served = [_]c.Shape{ sh(3, 256, 512), sh(1, 1024, 2048), sh(17, 128, 256) };

    fn depth(_: c.Shape) usize {
        return 4 + 7 + slots + 2;
    }

    pub fn kernel(self: *Step) g.Kernel {
        const up = self.side == .gate_up;
        return .{
            .spec = .{
                .name = if (self.fault == .full) "control: tf_exl3_gateup_fitq past an expert's share" else if (self.fault == .unsigned) (if (up) "control: tf_exl3_gateup_fitq without the outputs' signs" else "control: tf_exl3_down_fitq without the outputs' signs") else if (up) "cuda FITQ 2.0 output step tf_exl3_gateup_fitq" else "cuda FITQ 2.0 output step tf_exl3_down_fitq",
                .accum = .f32,
                .depth = depth,
                .ops = 4,
                .out = if (up) .f16 else .f32,
                .served = &served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "partial sums past fp16's range: gate 4 proves fp16's overflow alone" },
            },
            .ctx = self,
            .vt = if (up) &vt else &down_vt,
            .control = if (self.fault != .none) .shapes else null,
        };
    }

    /// GLM-5.4's widths: 2 bits for gate and up, 2.5 for down.
    fn halves(self: *const Step) u32 {
        return ref.fitq + @as(u32, if (self.side == .gate_up) 4 else 5);
    }

    fn mats(self: *const Step) usize {
        return if (self.side == .gate_up) 2 else 1;
    }

    fn drop(self: *Step) void {
        const a = self.rig.gpu.gpa;
        a.free(self.pick);
        a.free(self.z);
        for (&self.s) |*v| {
            a.free(v.*);
            v.* = &.{};
        }
        a.free(self.suh);
        a.free(self.wts);
        self.pick = &.{};
        self.z = &.{};
        self.suh = &.{};
        self.wts = &.{};
    }

    pub fn deinit(self: *Step) void {
        self.drop();
        self.rig.deinit();
    }

    pub fn prepare(self: *Step, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n % 128 != 0 or s.k % 256 != 0) return false;
        const a = self.rig.gpu.gpa;
        self.drop();
        self.rig.reset();
        self.shape = s;
        self.sk = if (self.side == .gate_up) try ex.plan(s.k, s.n, true) else 2;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const pairs = s.rows * slots;
        self.pick = try a.alloc(i32, pairs);
        picks(rng, self.pick);
        self.z = try a.alloc(f32, self.mats() * self.sk * pairs * s.n);
        for (self.z) |*v| v.* = if (fill == .stress) 60000 else rng.float(f32) * 8 - 4;
        if (fill == .nonfinite and pairs > 3) {
            self.z[s.n + 3] = std.math.nan(f32);
            self.z[2 * s.n + 5] = std.math.inf(f32);
            self.z[3 * s.n + 9] = -std.math.inf(f32);
        }
        if (self.side == .gate_up) for (0..self.mats() * self.sk) |q| for (self.pick, 0..) |e, i| { // no product writes past a share
            @memset(self.z[(q * pairs + i) * s.n ..][self.share(@intCast(e))..s.n], std.math.nan(f32));
        };
        for (self.s[0..self.mats()]) |*v| {
            v.* = try a.alloc(f32, experts * s.n);
            ref.scales(rng, v.*);
            if (fill == .stress) for (v.*) |*x| {
                x.* *= 0x1p-19; // the splits' sums, past fp16's range, back to the size of 1
            };
        }
        self.suh = try a.alloc(u16, experts * s.n);
        ref.signs(rng, self.suh);
        self.wts = try a.alloc(f32, pairs);
        for (self.wts) |*v| v.* = 0.25 + rng.float(f32) / 2;
        self.in[0] = try self.rig.input(std.mem.sliceAsBytes(self.z));
        self.in[1] = try self.rig.input(std.mem.sliceAsBytes(self.pick));
        for (self.s[0..self.mats()], 2..) |v, i| {
            const sent = try a.dupe(f32, v);
            defer a.free(sent);
            if (self.fault == .unsigned) for (sent) |*x| {
                x.* = @abs(x.*);
            };
            self.in[i] = try self.rig.input(std.mem.sliceAsBytes(sent));
        }
        var table: [experts]i32 = undefined;
        for (&self.table, [_]*const fn (usize, usize) usize{ held, ref.heldUp }) |*t, own| {
            const side: tiles.Side = .{ .halves = ref.fitq + 4, .blocks = s.n / 128, .across = 1 };
            for (&table, 0..) |*v, e| v.* = try side.entry(16, 1 << 30, if (self.fault == .full) s.n / 128 else own(s.n / 128, e)); // no tiles are read
            t.* = try self.rig.input(std.mem.sliceAsBytes(&table));
        }
        self.in[4] = try self.rig.input(std.mem.sliceAsBytes(self.suh));
        self.in[5] = try self.rig.input(std.mem.sliceAsBytes(self.wts));
        self.y = try self.rig.scratch(pairs * s.n * 4);
        self.out = try self.rig.output(self.count() * @as(usize, if (self.side == .gate_up) 2 else 4));
        return true;
    }

    pub fn run(self: *Step) !void {
        const s = self.shape;
        const pairs: i32 = @intCast(s.rows * slots);
        const n: i32 = @intCast(s.n);
        const sk: i32 = @intCast(self.sk);
        var args: cuda.Args = .{};
        if (self.side == .gate_up) {
            inline for (.{ self.in[0], self.in[1], self.in[2], self.in[3], self.in[4], self.out, pairs, n, sk, @as(i32, experts), @as(f32, 0), @as(i32, 0), self.table[0], self.table[1], ref.unit(self.halves()) }) |v| args.add(v);
            try cuda.launch.launch(try self.mod.function("tf_exl3_gateup_fitq"), .{ .grid = .{ .x = @intCast(pairs), .y = @intCast(s.n / 128) }, .block = .{ .x = 32 } }, self.rig.s, &args);
        } else {
            inline for (.{ self.in[0], self.in[1], self.in[2], self.y, self.in[5], self.out, pairs, n, sk, @as(i32, experts), @as(i32, slots), @as(i32, 0), ref.unit(self.halves()) }) |v| args.add(v);
            try cuda.launch.launch(try self.mod.function("tf_exl3_down_fitq"), .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast(s.n / 128) }, .block = .{ .x = 32 * slots } }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Step) usize {
        return self.shape.rows * self.shape.n * @as(usize, if (self.side == .gate_up) slots else 1);
    }

    /// The outputs expert `e` holds: what its gate and up both do, all of down.
    fn share(self: *const Step, e: usize) usize {
        return if (self.side == .gate_up) 128 * ref.heldBoth(self.shape.n / 128, e) else self.shape.n;
    }

    /// Pair p's split sums of matrix m, rotated and scaled, zero past the share; `mag`: the size of their terms.
    fn half(self: *Step, m: usize, p: usize, out: []f64, mag: []f64, acc: ?c.Accum, order: g.Order) !void {
        const s = self.shape;
        const pairs = s.rows * slots;
        var t: [4]f64 = undefined;
        const e: usize = @intCast(self.pick[p]);
        const scale = self.s[m][e * s.n ..][0..s.n];
        const unit: f64 = ref.unit(self.halves());
        @memset(out, 0);
        @memset(mag, 0);
        for (out[0..self.share(e)], mag[0..self.share(e)], 0..) |*o, *b, j| {
            var sum: f64 = 0;
            for (t[0..self.sk], 0..) |*v, q| {
                v.* = self.z[((m * self.sk + q) * pairs + p) * s.n + j];
                sum += v.*;
                b.* += @abs(v.*);
            }
            o.* = (if (acc) |ac| contract.rows.sumIn(ac, order, t[0..self.sk]) else sum) * unit * @abs(scale[j]);
            b.* *= unit * @abs(scale[j]);
        }
        ref.finish(out, mag, scale);
    }

    /// The step in float64, and with `err` the most its bf16 and fp32 roundings can move each output.
    fn outputs(self: *Step, want: []f64, mag: ?[]f64, err: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const s = self.shape;
        const buf = try a.alloc(f64, 5 * s.n);
        defer a.free(buf);
        const gv, const gm = .{ buf[0..s.n], buf[s.n .. 2 * s.n] };
        const uv, const um = .{ buf[2 * s.n .. 3 * s.n], buf[3 * s.n .. 4 * s.n] };
        const moved = buf[4 * s.n ..];
        if (self.side == .down) {
            @memset(want, 0);
            if (mag) |v| @memset(v, 0);
        }
        for (self.pick, 0..) |e, p| {
            try self.half(0, p, gv, gm, acc, order);
            if (self.side == .down) {
                for (gv, gm, 0..) |v, b, j| {
                    want[p / slots * s.n + j] += self.wts[p] * v;
                    if (mag) |x| x[p / slots * s.n + j] += self.wts[p] * b;
                }
                continue;
            }
            try self.half(1, p, uv, um, acc, order);
            const act = want[p * s.n ..][0..s.n];
            const u = 0x1p-8; // a bf16 rounding
            const f = contract.spec.gamma(@floatFromInt(depth(s)), 0x1p-24);
            for (act, moved, gv, gm, uv, um, self.suh[@as(usize, @intCast(e)) * s.n ..][0..s.n]) |*o, *d, x, xm, y, ym, sign| {
                const silu = x / (1 + @exp(-x));
                o.* = silu * y * ref.f16Of(sign);
                const dx = u * @abs(x) + f * xm; // silu's slope is under 1.1
                d.* = 1.05 * (@abs(y) * (1.1 * dx + u * @abs(silu)) + @abs(silu) * (u * @abs(y) + f * ym) + u * @abs(silu * y));
            }
            ref.rotate(act, 1, s.n, 1);
            ref.spread(moved);
            if (err) |v| for (v[p * s.n ..][0..s.n], moved, act) |*o, d, w| {
                o.* = d * (1 + 0x1p-10) + 0x1p-11 * @abs(w) + 0x1p-24;
            };
            if (mag) |v| @memcpy(v[p * s.n ..][0..s.n], moved);
        }
    }

    pub fn reference(self: *Step, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, null, .sequential);
    }
    pub fn bounds(self: *Step, want: []const f64, _: []const f64, allow: []f64) !void {
        const a = self.rig.gpu.gpa;
        const again = try a.alloc(f64, want.len);
        defer a.free(again);
        try self.outputs(again, null, allow, null, .sequential);
        for (allow) |*v| if (!std.math.isFinite(v.*)) {
            v.* = 0;
        };
    }
    pub fn simulate(self: *Step, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, null, acc, order);
    }
};
