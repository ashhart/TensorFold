//! Looped Flash Next adapter operators through independent FP64 references and half-accumulator controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

pub const Kind = enum { entry, mixer, lora };
pub const Fault = enum { none, half };
pub const Entry = struct { kind: Kind, fault: Fault = .none };
pub const entries = [_]Entry{ .{ .kind = .entry }, .{ .kind = .mixer }, .{ .kind = .lora }, .{ .kind = .lora, .fault = .half } };

fn depth(s: c.Shape) usize {
    return s.k + 8;
}

pub fn spec(e: Entry) c.Spec {
    return .{
        .name = if (e.fault == .half) "control: Looped BF16 reductions use fp16" else "cuda flashnext_looped adapter operators",
        .accum = .f32,
        .depth = depth,
        .ops = if (e.kind == .lora) 0 else 4,
        .mids = if (e.kind == .lora) 1 else 0,
        .out = if (e.kind == .lora) .bf16 else .f32,
        .nan = if (e.kind == .lora) .propagate else .{ .stated = "FP32 entry/mixer nonfinite classes match the independent float64 reference" },
        .tiles = .{ .{ .size = 4 }, .{ .size = 4 }, .{ .size = 8 } },
        .served = switch (e.kind) {
            .entry => &.{.{ .rows = 1, .n = 4, .k = 8 }},
            .mixer => &.{.{ .rows = 1, .n = 4, .k = 4 }},
            .lora => &.{.{ .rows = 2, .n = 2, .k = 64 }},
        },
        .sums = .{ .exact = e.kind == .lora, .why = "both low-rank reductions are ordered FP32 sums; intermediate and output BF16 roundings remain explicit" },
    };
}

fn series(out: []f32, factor: f32, offset: f32) void {
    for (0..7) |j| for (0..4) |i| {
        out[j * 4 + i] = @as(f32, @floatFromInt(j)) * factor * (@as(f32, @floatFromInt(i)) + offset);
    };
}

pub const Case = struct {
    rig: Rig,
    kernels: *const cuda.flashnext_looped.Kernels,
    entry: Entry,
    shape: c.Shape = undefined,
    arena: ?std.heap.ArenaAllocator = null,
    x: []f32 = &.{},
    y: []f32 = &.{},
    z: []f32 = &.{},
    a: []f32 = &.{},
    b: []f32 = &.{},
    w0: []f32 = &.{},
    w1: []f32 = &.{},
    tables: [6][]f32 = .{ &.{}, &.{}, &.{}, &.{}, &.{}, &.{} },
    xb: []u16 = &.{},
    ab: []u16 = &.{},
    bb: []u16 = &.{},
    base: []u16 = &.{},
    dx: u64 = 0,
    dy: u64 = 0,
    dz: u64 = 0,
    da: u64 = 0,
    db: u64 = 0,
    dbase: u64 = 0,
    dw0: u64 = 0,
    dw1: u64 = 0,
    dt: [6]u64 = .{ 0, 0, 0, 0, 0, 0 },
    dns: u64 = 0,
    dna: u64 = 0,
    dj: u64 = 0,
    dh: u64 = 0,
    dd: u64 = 0,
    drms: u64 = 0,
    dout: u64 = 0,

    pub fn deinit(self: *Case) void {
        if (self.arena) |*a| a.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault == .half) .sums else null };
    }

    fn f32in(r: *Rig, values: []const f32) !u64 {
        return r.input(std.mem.sliceAsBytes(values));
    }
    fn bf16in(r: *Rig, values: []const u16) !u64 {
        return r.input(std.mem.sliceAsBytes(values));
    }
    fn copy(r: *Rig, dst: u64, src: u64, n: usize) !void {
        const b: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = dst, .len = n };
        try b.copyFrom(0, src, n, r.s.handle);
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        _ = seed;
        const e = self.entry;
        if (s.rows == 0 or s.rows > 8 or
            (e.kind == .entry and (s.n != 4 or s.k != 8)) or
            (e.kind == .mixer and (s.n != 4 or s.k != 4)) or
            (e.kind == .lora and (s.n != 2 or s.k != 64))) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = std.heap.ArenaAllocator.init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = s;
        if (e.kind == .lora) {
            self.xb = try a.alloc(u16, s.rows * s.k);
            self.ab = try a.alloc(u16, 2 * s.k);
            self.base = try a.alloc(u16, s.rows * 2);
            for (self.xb, 0..) |*v, i| v.* = c.toBf16(@as(f32, @floatFromInt(i % 7)) * 0.1 - 0.3);
            for (self.ab, 0..) |*v, i| v.* = c.toBf16(@as(f32, @floatFromInt(i % 5)) * 0.05 - 0.1);
            for (self.base, 0..) |*v, i| v.* = c.toBf16(if (i % 2 == 0) 1 else -0.5);
            if (fill == .stress) {
                for (self.xb, 0..) |*v, i| v.* = c.toBf16(if (i % 64 < 16) 2048 else if (i % 64 < 48) 1 else -2048);
                for (0..s.k) |k| {
                    self.ab[k] = c.toBf16(1);
                    self.ab[s.k + k] = c.toBf16(if (k >= 16 and k < 48) 2 else 1);
                }
            }
            self.tables[0] = try a.dupe(f32, &.{ 0.01, 0.02, 0.02, 0.03, 0.03, 0.04, 0.04, 0.05, 0.05, 0.06, 0.06, 0.07, 0.07, 0.08 });
            self.tables[1] = try a.dupe(f32, &.{ -0.06, -0.04, -0.04, -0.02, -0.02, 0, 0, 0.02, 0.02, 0.04, 0.04, 0.06, 0.06, 0.08 });
            const b_values = [_]f32{ 0.2, -0.1, 0.3, 0.05 };
            self.bb = try a.alloc(u16, 4);
            for (self.bb, b_values, 0..) |*v, value, n| {
                const j = n % 2;
                const gate = 1 + self.tables[0][2 + j] + self.tables[1][4 + j];
                v.* = c.toBf16(value * 2 * gate);
            }
            if (fill == .stress) for (self.bb, 0..) |*v, i| {
                v.* = c.toBf16(if (i % 2 == 0) -1 else 0.25);
            };
            if (fill == .nonfinite) {
                self.xb[0] = 0x7fc0;
                self.xb[1] = 0x7f80;
                self.xb[2] = 0xff80;
            }
            self.dx = try bf16in(&self.rig, self.xb);
            self.da = try bf16in(&self.rig, self.ab);
            self.db = try bf16in(&self.rig, self.bb);
            self.dbase = try bf16in(&self.rig, self.base);
            self.dh = try self.rig.scratch(s.rows * 2 * 2);
            self.dout = try self.rig.output(self.base.len * 2);
            return true;
        }

        self.x = try a.alloc(f32, s.rows * 4);
        self.y = try a.alloc(f32, s.rows * 4);
        const bx = [_]f32{ 1, 2, 3, 4 };
        const by = [_]f32{ 0.5, -1, 2, 1.5 };
        for (0..s.rows) |row| for (0..4) |i| {
            const scale = 1 + @as(f32, @floatFromInt(row)) * 0.125;
            self.x[row * 4 + i] = bx[i] * scale;
            self.y[row * 4 + i] = by[i] * scale;
        };
        self.w0 = try a.dupe(f32, &.{ 0.9, 1.1, 1.2, 0.8 });
        self.w1 = try a.dupe(f32, &.{ 1.0, 0.95, 1.05, 1.1 });
        if (e.kind == .entry) {
            self.z = self.x;
            self.a = try a.dupe(f32, &.{ 0.1, -0.2, 0.05, 0.3, -0.15, 0.25, 0.2, -0.05, 0.05, -0.1, 0.2, -0.3, 0.1, 0.15, -0.25, 0.2 });
            self.b = try a.dupe(f32, &.{ 0.2, -0.1, 0.3, 0.05, -0.25, 0.15, 0.4, -0.2 });
            self.tables[0] = try a.dupe(f32, &.{ 0.01, -0.02, 0.03, -0.04 });
            self.tables[3] = try a.dupe(f32, &.{ 0.02, 0.01, -0.01, 0.03 });
            for ([_]usize{ 1, 2, 4, 5 }) |i| self.tables[i] = try a.alloc(f32, 28);
            series(self.tables[1], 0.001, 1);
            series(self.tables[2], 0.002, -2);
            series(self.tables[4], 0.003, -1);
            series(self.tables[5], 0.001, 2);
        } else {
            self.z = try a.alloc(f32, s.rows * 4);
            const bz = [_]f32{ 0.3, -0.4, 0.8, 1.2 };
            for (self.z, 0..) |*v, i| v.* = bz[i % 4] * (1 + @as(f32, @floatFromInt(i / 4)) * 0.125);
            self.a = try a.dupe(f32, &.{ 0.2, 0.1, -0.1, 0.3, 0.05, -0.2, 0.25, 0.15 });
            self.b = try a.dupe(f32, &.{ 0.1, -0.2, 0.2, 0.05, -0.1, 0.3, 0.2, -0.15 });
            self.w0 = try a.dupe(f32, &.{ 1.1, 0.9, 1.0, 1.2 });
            self.w1 = try a.dupe(f32, &.{1});
            self.tables[0] = try a.dupe(f32, &.{ 0.01, 0.02, -0.02, 0.03 });
            self.tables[3] = try a.dupe(f32, &.{ 0.1, -0.1, 0.05, -0.05 });
            for ([_]usize{ 1, 2, 4, 5 }) |i| self.tables[i] = try a.alloc(f32, 28);
            series(self.tables[1], 0.002, 1);
            series(self.tables[2], 0.001, -1);
            series(self.tables[4], 0.001, -2);
            series(self.tables[5], 0.002, 1);
        }
        if (fill == .nonfinite) {
            const values = if (e.kind == .entry) self.x else self.y;
            values[0] = std.math.nan(f32);
            values[1] = std.math.inf(f32);
            values[2] = -std.math.inf(f32);
        }
        if (fill == .stress) {
            for (self.a, 0..) |*v, i| v.* = if (i % 4 == 0) 2048 else if (i % 4 == 2) -2048 else 1;
            @memset(self.b, 1);
        }
        self.dx = try f32in(&self.rig, self.x);
        self.dy = try f32in(&self.rig, self.y);
        self.dz = try f32in(&self.rig, self.z);
        self.da = try f32in(&self.rig, self.a);
        self.db = try f32in(&self.rig, self.b);
        self.dw0 = try f32in(&self.rig, self.w0);
        self.dw1 = try f32in(&self.rig, self.w1);
        for (&self.dt, self.tables) |*ptr, values| ptr.* = try f32in(&self.rig, values);
        self.dns = try self.rig.scratch(s.rows * 4 * 4);
        self.dh = try self.rig.scratch(s.rows * 2 * 4);
        self.dd = try self.rig.scratch(s.rows * 4 * 4);
        self.dout = try self.rig.output(s.rows * 4 * 4);
        if (e.kind == .entry) {
            self.dna = try self.rig.scratch(s.rows * 4 * 4);
            self.dj = try self.rig.scratch(s.rows * 8 * 4);
            self.drms = try self.rig.scratch(s.rows * 2 * 4);
        }
        return true;
    }

    pub fn run(self: *Case) !void {
        const e = self.entry;
        const rows = self.shape.rows;
        if (e.kind == .lora) {
            if (e.fault == .half) {
                try self.kernels.mmAtHalf(self.rig.s, self.dx, self.da, self.dh, rows, self.shape.k, 2);
                try self.kernels.mmBtAddHalf(self.rig.s, self.dh, self.db, self.dbase, self.dout, rows, 2, 2);
            } else {
                try self.kernels.mmAtBf16(self.rig.s, self.dx, self.da, self.dh, rows, self.shape.k, 2);
                try self.kernels.mmBtAddBf16(self.rig.s, self.dh, self.db, self.dbase, self.dout, rows, 2, 2);
            }
        } else {
            try self.kernels.groupNorm(self.rig.s, self.dy, self.dw0, self.dns, rows, 2, 2);
            if (e.kind == .entry) {
                try self.kernels.groupNorm(self.rig.s, self.dx, self.dw1, self.dna, rows, 2, 2);
                for (0..rows) |row| {
                    try copy(&self.rig, self.dj + row * 8 * 4, self.dns + row * 4 * 4, 4 * 4);
                    try copy(&self.rig, self.dj + row * 8 * 4 + 4 * 4, self.dna + row * 4 * 4, 4 * 4);
                }
                try self.kernels.rmsRows(self.rig.s, self.dx, self.drms, rows, 2, 2);
                try self.kernels.mmAtF32(self.rig.s, self.dj, self.da, self.dh, rows, 8, 2);
                try self.kernels.mmBtF32(self.rig.s, self.dh, self.db, self.dd, rows, 2, 4);
                try self.kernels.entry(self.rig.s, self.dx, self.dns, self.dd, self.drms, self.dt[0], self.dt[1], self.dt[2], self.dt[3], self.dt[4], self.dt[5], self.dout, rows, 2, 2, 1, 2);
            } else {
                try self.kernels.mmAtF32(self.rig.s, self.dns, self.da, self.dh, rows, 4, 2);
                try self.kernels.mmBtF32(self.rig.s, self.dh, self.db, self.dd, rows, 2, 4);
                try self.kernels.mixer(self.rig.s, self.dz, self.dd, self.dt[0], self.dt[1], self.dt[2], self.dt[3], self.dt[4], self.dt[5], self.dout, rows, 2, 2, 1, 2);
            }
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, out: []f64, mag: []f64) !void {
        const e = self.entry;
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        if (e.kind == .lora) {
            const hidden = try a.alloc(f64, rows * 2);
            defer a.free(hidden);
            for (0..rows) |row| for (0..2) |j| {
                var sum: f64 = 0;
                for (0..self.shape.k) |k| sum += @as(f64, c.fromBf16(self.xb[row * self.shape.k + k])) * c.fromBf16(self.ab[j * self.shape.k + k]);
                hidden[row * 2 + j] = sum;
            };
            for (0..rows) |row| for (0..2) |n| {
                var sum: f64 = 0;
                var first_mag: f64 = 0;
                for (0..2) |j| {
                    const mid: f32 = @floatCast(hidden[row * 2 + j]);
                    sum += @as(f64, c.fromBf16(c.toBf16(mid))) * c.fromBf16(self.bb[n * 2 + j]);
                    for (0..self.shape.k) |k| first_mag += @abs(c.fromBf16(self.xb[row * self.shape.k + k]) * c.fromBf16(self.ab[j * self.shape.k + k]));
                    first_mag += @abs(c.fromBf16(c.toBf16(mid)) * c.fromBf16(self.bb[n * 2 + j]));
                }
                const i = row * 2 + n;
                out[i] = @as(f64, c.fromBf16(self.base[i])) + sum;
                mag[i] = @abs(c.fromBf16(self.base[i])) + first_mag;
            };
            return;
        }
        const ns = try a.alloc(f64, 4);
        defer a.free(ns);
        const na = try a.alloc(f64, 4);
        defer a.free(na);
        const hidden = try a.alloc(f64, 2);
        defer a.free(hidden);
        const delta = try a.alloc(f64, 4);
        defer a.free(delta);
        const low_mag = try a.alloc(f64, 4);
        defer a.free(low_mag);
        const joined = try a.alloc(f64, 8);
        defer a.free(joined);
        for (0..rows) |row| {
            const x = self.x[row * 4 ..][0..4];
            const y = self.y[row * 4 ..][0..4];
            for (0..2) |h| {
                var ss: f64 = 0;
                for (0..2) |i| ss += @as(f64, y[h * 2 + i]) * y[h * 2 + i];
                const inv = 1 / @sqrt(ss / 2 + 1e-6);
                for (0..2) |i| ns[h * 2 + i] = y[h * 2 + i] * inv * self.w0[h * 2 + i];
            }
            const cols: usize = if (e.kind == .entry) 8 else 4;
            @memcpy(joined[0..4], ns);
            if (e.kind == .entry) {
                for (0..2) |h| {
                    var ss: f64 = 0;
                    for (0..2) |i| ss += @as(f64, x[h * 2 + i]) * x[h * 2 + i];
                    const inv = 1 / @sqrt(ss / 2 + 1e-6);
                    for (0..2) |i| na[h * 2 + i] = x[h * 2 + i] * inv * self.w1[h * 2 + i];
                }
                @memcpy(joined[4..8], na);
            }
            @memset(hidden, 0);
            @memset(low_mag, 0);
            for (0..2) |j| for (0..cols) |k| {
                hidden[j] += joined[k] * self.a[j * cols + k];
            };
            for (0..4) |n| {
                var sum: f64 = 0;
                for (0..2) |j| {
                    sum += hidden[j] * self.b[n * 2 + j];
                    for (0..cols) |k| low_mag[n] += @abs(joined[k] * self.a[j * cols + k]);
                    low_mag[n] += @abs(hidden[j] * self.b[n * 2 + j]);
                }
                delta[n] = sum;
            }
            for (0..4) |i| {
                const gs = self.tables[0][i] + self.tables[1][4 + i] + self.tables[2][8 + i];
                const gm = self.tables[3][i] + self.tables[4][4 + i] + self.tables[5][8 + i];
                const o = row * 4 + i;
                if (e.kind == .entry) {
                    var ss: f64 = 0;
                    for (0..2) |j| ss += @as(f64, x[(i / 2) * 2 + j]) * x[(i / 2) * 2 + j];
                    const ref_rms = @sqrt(ss / 2 + 1e-6);
                    const s_hat = ns[i] * ref_rms;
                    out[o] = x[i] + std.math.tanh(gs) * (s_hat - x[i]) + gm * delta[i];
                    mag[o] = @abs(x[i]) + @abs(std.math.tanh(gs) * (s_hat - x[i])) + @abs(gm) * low_mag[i];
                } else {
                    const z = self.z[row * 4 + i];
                    out[o] = z + gm * z + gs * delta[i];
                    mag[o] = @abs(z) + @abs(gm * z) + @abs(gs) * low_mag[i];
                }
            }
        }
    }

    pub fn check(self: *Case, at: g.Gate) !?[]const u8 {
        if (at != .nonfinite) return null;
        const a = self.rig.gpu.gpa;
        const want = try a.alloc(f64, self.count());
        defer a.free(want);
        const mag = try a.alloc(f64, self.count());
        defer a.free(mag);
        try self.reference(want, mag);
        const out = try self.rig.outputBytes();
        var planted: usize = 0;
        for (want, 0..) |w, i| {
            if (!std.math.isFinite(w)) planted += 1;
            if (c.classOf(c.read(spec(self.entry).out, out, i)) != c.classOf(w)) return "entry/mixer nonfinite class differs from float64";
        }
        if (planted == 0 or planted == want.len) return "nonfinite fixture has no mixed finite/nonfinite outputs";
        return null;
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const e = self.entry;
        const a = self.rig.gpu.gpa;
        const rows = self.shape.rows;
        const terms = try a.alloc(f64, self.shape.k);
        defer a.free(terms);
        if (e.kind == .lora) {
            for (0..rows) |row| for (0..2) |n| {
                var second: [2]f64 = undefined;
                for (0..2) |j| {
                    for (0..self.shape.k) |k| terms[k] = @as(f64, c.fromBf16(self.xb[row * self.shape.k + k])) * c.fromBf16(self.ab[j * self.shape.k + k]);
                    const mid = core.contract.rows.sumIn(acc, order, terms);
                    second[j] = @as(f64, c.fromBf16(c.toBf16(@floatCast(mid)))) * c.fromBf16(self.bb[n * 2 + j]);
                }
                out[row * 2 + n] = core.contract.rows.sumIn(acc, order, &second) + c.fromBf16(self.base[row * 2 + n]);
            };
            return;
        }
        const ns = try a.alloc(f64, 4);
        defer a.free(ns);
        const na = try a.alloc(f64, 4);
        defer a.free(na);
        const joined = try a.alloc(f64, 8);
        defer a.free(joined);
        for (0..rows) |row| {
            const x = self.x[row * 4 ..][0..4];
            const y = self.y[row * 4 ..][0..4];
            for (0..2) |h| {
                for (0..2) |i| terms[i] = @as(f64, y[h * 2 + i]) * y[h * 2 + i];
                const inv = 1 / @sqrt(core.contract.rows.sumIn(acc, order, terms[0..2]) / 2 + 1e-6);
                for (0..2) |i| ns[h * 2 + i] = y[h * 2 + i] * inv * self.w0[h * 2 + i];
            }
            const cols: usize = if (e.kind == .entry) 8 else 4;
            @memcpy(joined[0..4], ns);
            if (e.kind == .entry) {
                for (0..2) |h| {
                    for (0..2) |i| terms[i] = @as(f64, x[h * 2 + i]) * x[h * 2 + i];
                    const inv = 1 / @sqrt(core.contract.rows.sumIn(acc, order, terms[0..2]) / 2 + 1e-6);
                    for (0..2) |i| na[h * 2 + i] = x[h * 2 + i] * inv * self.w1[h * 2 + i];
                }
                @memcpy(joined[4..8], na);
            }
            var delta: [4]f64 = undefined;
            for (0..4) |n| {
                var second: [2]f64 = undefined;
                for (0..2) |j| {
                    for (0..cols) |k| terms[k] = joined[k] * self.a[j * cols + k];
                    second[j] = core.contract.rows.sumIn(acc, order, terms[0..cols]) * self.b[n * 2 + j];
                }
                delta[n] = core.contract.rows.sumIn(acc, order, &second);
            }
            for (0..4) |i| {
                const gs = self.tables[0][i] + self.tables[1][4 + i] + self.tables[2][8 + i];
                const gm = self.tables[3][i] + self.tables[4][4 + i] + self.tables[5][8 + i];
                if (e.kind == .entry) {
                    for (0..2) |j| terms[j] = @as(f64, x[(i / 2) * 2 + j]) * x[(i / 2) * 2 + j];
                    const ref_rms = @sqrt(core.contract.rows.sumIn(acc, order, terms[0..2]) / 2 + 1e-6);
                    const s_hat = ns[i] * ref_rms;
                    out[row * 4 + i] = x[i] + std.math.tanh(gs) * (s_hat - x[i]) + gm * delta[i];
                } else {
                    const z = self.z[row * 4 + i];
                    out[row * 4 + i] = z + gm * z + gs * delta[i];
                }
            }
        }
    }
};

test "Looped adapter contract: three production cases and one half-accumulator control" {
    try std.testing.expectEqual(@as(usize, 3), entries.len - 1);
    try std.testing.expectEqual(c.Accum.f32, spec(.{ .kind = .lora }).accum);
}
