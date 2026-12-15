//! tf_ck_mxf8_quant against its host mirror byte for byte, and tf_ck_mxf8_128's segments against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ref = @import("ck_mxf8_ref.zig");
const Rig = @import("contract_rig.zig").Rig;
const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const mx = cuda.w4a8.ck_mxf8;

/// Uploads `bytes` over a device range a rig owns.
pub fn put(rig: *Rig, ptr: u64, bytes: []const u8) !void {
    try rig.s.synchronize();
    try (cuda.DeviceBuffer{ .d = rig.gpu.d, .ptr = ptr, .len = bytes.len, .borrowed = true }).upload(0, bytes);
}

fn noSums(_: c.Shape) usize {
    return 0;
}

/// A k32 mma a step, after the 32 products inside it.
fn mmaDepth(s: c.Shape) usize {
    return s.k / 32 + 32;
}

/// Random bf16 rows of mixed magnitudes, with a zero block and subnormal-scale blocks; nonfinite: NaN, +Inf, -Inf.
fn rows(x: []u16, ldx: usize, m: usize, k: usize, fill: g.Fill, r: std.Random) void {
    for (0..m) |row| for (0..k / 32) |b| {
        const e = r.intRangeAtMost(i32, -24, 24);
        for (0..32) |i| x[row * ldx + b * 32 + i] = c.toBf16(if (fill == .stress) @floatFromInt(8 + (i + b) % 8) else (r.float(f32) * 2 - 1) * std.math.ldexp(@as(f32, 1), e));
        if (fill == .random and (row + b) % 7 == 3) @memset(x[row * ldx + b * 32 ..][0..32], 0);
        if (fill == .random and (row + b) % 11 == 5) for (0..32) |i| {
            x[row * ldx + b * 32 + i] = c.toBf16((r.float(f32) * 2 - 1) * 0x1p-128);
        };
    };
    if (fill != .nonfinite) return;
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| x[(i % m) * ldx + (i * 32 + 5) % k] = c.toBf16(v);
}

const quant_served = [_]c.Shape{ .{ .rows = 128, .n = 1, .k = 2048 }, .{ .rows = 1, .n = 1, .k = 1024 }, .{ .rows = 17, .n = 1, .k = 5120 }, .{ .rows = 300, .n = 1, .k = 2688 }, .{ .rows = 4096, .n = 1, .k = 64 } };
const lane_served = [_]c.Shape{ .{ .rows = 129, .n = 300, .k = 1024 }, .{ .rows = 1, .n = 128, .k = 64 }, .{ .rows = 128, .n = 4096, .k = 512 }, .{ .rows = 512, .n = 1024, .k = 2048 }, .{ .rows = 17, .n = 2880, .k = 640 } };

pub const QuantFault = enum { none, guard, scale };

/// tf_ck_mxf8_quant: rows `ldx` = k + 8 apart, codes then scales in one output, every byte the mirror's.
pub const Quant = struct {
    rig: Rig,
    k: *const mx.Kernels,
    fault: QuantFault = .none,
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    want: []u8 = &.{},
    dx: u64 = 0,
    out: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Quant) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Quant) void {
        self.rig.gpu.gpa.free(self.x);
        self.rig.gpu.gpa.free(self.want);
        self.x = &.{};
        self.want = &.{};
    }

    pub fn kernel(self: *Quant) g.Kernel {
        return .{ .spec = .{
            .name = switch (self.fault) {
                .none => "cuda ck_experts tf_ck_mxf8_quant (bf16 rows to MXFP8)",
                .guard => "cuda ck_experts CONTROL MXFP8 quantizer writes a guard byte",
                .scale => "cuda ck_experts CONTROL MXFP8 quantizer's scale one power high",
            },
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .nan = .{ .stated = "a block holding NaN or an infinity takes scale byte 255 and NaN codes; every byte equals the host mirror" },
            .tiles = .{ .{ .size = 16 }, .{}, .{ .size = 64, .step = 32, .min = 32 } },
            .served = &quant_served,
        }, .ctx = self, .vt = &vt, .control = switch (self.fault) {
            .none => null,
            .guard => .repeat,
            .scale => .shapes,
        } };
    }

    const vt = g.hooks(Quant);

    pub fn prepare(self: *Quant, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.k % 32 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const ldx = shape.k + 8;
        self.x = try a.alloc(u16, shape.rows * ldx);
        @memset(self.x, 0);
        var prng = std.Random.DefaultPrng.init(seed);
        rows(self.x, ldx, shape.rows, shape.k, fill, prng.random());
        self.want = try a.alloc(u8, mx.rowsBytes(shape.rows, shape.k));
        ref.quantRows(self.x, ldx, shape.rows, shape.k, self.want);
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.out = try self.rig.output(self.want.len);
        return true;
    }

    pub fn run(self: *Quant) !void {
        const s = self.shape;
        try self.k.quantize(self.rig.s, self.dx, s.k + 8, s.rows, s.k, self.out);
        try self.rig.s.synchronize();
        if (self.fault == .guard) try put(&self.rig, self.out - 1, &.{0});
        if (self.fault == .scale) try put(&self.rig, self.out + s.rows * s.k, &.{(try self.rig.bytes(self.out + s.rows * s.k, 1))[0] +% 1});
    }

    pub fn count(self: *Quant) usize {
        return self.want.len;
    }

    pub fn reference(self: *Quant, want: []f64, mag: []f64) !void {
        for (want, self.want) |*w, b| w.* = @floatFromInt(b);
        @memset(mag, 0);
    }

    /// Every code and scale byte equals the mirror's (a NaN code of either sign for a NaN); gate 1 needs a 255.
    pub fn check(self: *Quant, at: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        const codes = self.shape.rows * self.shape.k;
        var poisoned = false;
        for (got, self.want, 0..) |b, w, i| {
            if (i >= codes and w == 255) poisoned = true;
            if (b == w or (i < codes and ref.isNanCode(b) and ref.isNanCode(w))) continue;
            return try std.fmt.bufPrint(&self.msg, "{s} byte {d} is {x:0>2}, the mirror's {x:0>2}", .{ if (i < codes) "code" else "scale", if (i < codes) i else i - codes, b, w });
        }
        if (at == .nonfinite and !poisoned) return "no block took scale byte 255: the planted values prove nothing";
        return null;
    }
};

/// One weight segment of the lane, or three sharing the quantized rows; fp32 or bf16 stores.
pub const LaneKind = enum { one_f32, three_bf16 };
pub const LaneFault = enum { none, alpha, narrow };

/// tf_ck_mxf8_128: MXFP8 rows times 1 or 3 MXFP8 weight segments; n splits n / 2, n / 4 and the rest.
pub const Lane = struct {
    rig: Rig,
    k: *const mx.Kernels,
    kind: LaneKind,
    fault: LaneFault = .none,
    shape: c.Shape = undefined,
    x: []u8 = &.{}, // codes [m][k], then scales [m][k/32]
    w: []u8 = &.{}, // codes [n][k] (the segments' rows in order), then scales [n][k/32]
    alpha: [3]f32 = .{ 1, 1, 1 },
    widths: [3]usize = .{ 0, 0, 0 },
    segs: [3]mx.Seg = undefined,
    nseg: usize = 1,
    xd: u64 = 0,

    pub fn deinit(self: *Lane) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Lane) void {
        self.rig.gpu.gpa.free(self.x);
        self.rig.gpu.gpa.free(self.w);
        self.x = &.{};
        self.w = &.{};
    }

    pub fn kernel(self: *Lane) g.Kernel {
        var name: []const u8 = if (self.kind == .one_f32) "cuda ck_experts tf_ck_mxf8_128 (one segment, fp32)" else "cuda ck_experts tf_ck_mxf8_128 (three segments, bf16)";
        if (self.fault == .alpha) name = "cuda ck_experts CONTROL MXFP8 lane's first segment at twice its alpha";
        if (self.fault == .narrow) name = "cuda ck_experts CONTROL MXFP8 lane summing in bf16";
        return .{ .spec = .{
            .name = name,
            .accum = .f32,
            .depth = mmaDepth,
            .ops = 1,
            .out = self.elem(),
            .tiles = .{ .{ .size = 128 }, .{ .size = 128, .step = 1, .min = 3 }, .{ .size = 128, .step = 64, .min = 64 } },
            .served = &lane_served,
        }, .ctx = self, .vt = &vt, .control = switch (self.fault) {
            .none => null,
            .alpha => .shapes,
            .narrow => .sums,
        } };
    }

    const vt = g.hooks(Lane);

    fn elem(self: *const Lane) c.Elem {
        return if (self.kind == .one_f32) .f32 else .bf16;
    }

    pub fn prepare(self: *Lane, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n < 3 or shape.k == 0 or shape.k % 64 != 0) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        self.nseg = if (self.kind == .one_f32) 1 else 3;
        self.widths = if (self.nseg == 1) .{ n, 0, 0 } else .{ n / 2, n / 4, n - n / 2 - n / 4 };
        const bf = try a.alloc(u16, m * k);
        defer a.free(bf);
        rows(bf, k, m, k, if (fill == .nonfinite) .random else fill, r);
        self.x = try a.alloc(u8, mx.rowsBytes(m, k));
        ref.quantRows(bf, k, m, k, self.x);
        self.w = try a.alloc(u8, mx.rowsBytes(n, k));
        for (self.w[0 .. n * k]) |*v| v.* = r.int(u8) & 0xf7; // finite codes only: 0x7f and 0xff have bit 3 set
        for (self.w[n * k ..]) |*v| v.* = 120 + r.uintLessThan(u8, 10);
        for (&self.alpha) |*v| v.* = 0.25 + r.float(f32);
        if (fill == .stress) self.stress();
        if (fill == .nonfinite) {
            self.x[0] = 0x7f; // a NaN code in row 0, a NaN scale for row 1's first block when there is one
            if (m > 1) self.x[m * k + k / 32] = 255;
            if (self.nseg == 3) self.alpha[1] = std.math.inf(f32);
            if (self.nseg == 3) self.alpha[2] = -std.math.inf(f32);
        }
        self.xd = try self.rig.input(self.x);
        var col: usize = 0;
        for (0..self.nseg) |s| {
            const ns = self.widths[s];
            const bytes = ref.laneBytes(ns, k);
            const pw = try a.alloc(u8, bytes[0] + bytes[1]);
            defer a.free(pw);
            ref.packLane(self.w[col * k ..][0 .. ns * k], self.w[n * k + col * (k / 32) ..][0 .. ns * (k / 32)], ns, k, pw[0..bytes[0]], pw[bytes[0]..]);
            const dw = try self.rig.input(pw);
            self.segs[s] = .{ .w = dw, .ws = dw + bytes[0], .n = ns, .alpha = if (self.fault == .alpha and s == 0) self.alpha[0] * 2 else self.alpha[s] };
            col += ns;
        }
        for (0..self.nseg) |s| self.segs[s].out = try self.rig.output(m * self.widths[s] * c.size(self.elem()));
        return true;
    }

    /// Gate 4: e4m3 integers 8 to 15 at scale 1, the second half of each weight row the first's negation.
    fn stress(self: *Lane) void {
        const m = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        for (0..m) |row| for (0..k / 2) |i| {
            self.x[row * k + k / 2 + i] = if (i < 8) self.x[row * k + i] - 1 else self.x[row * k + i];
        };
        @memset(self.x[m * k ..], 127);
        for (0..n) |j| for (0..k / 2) |i| {
            const v: u8 = 0x50 + @as(u8, @intCast((i * 5 + j) % 8));
            self.w[j * k + i] = v;
            self.w[j * k + k / 2 + i] = v | 0x80;
        };
        @memset(self.w[n * k ..], 127);
        self.alpha = .{ 1, 1, 1 };
    }

    pub fn run(self: *Lane) !void {
        try self.k.lane128(self.rig.s, self.xd, self.shape.rows, self.shape.k, self.segs[0..self.nseg], self.kind == .one_f32);
        try self.rig.s.synchronize();
        if (self.fault != .narrow) return;
        const a = self.rig.gpu.gpa;
        const vals = try a.alloc(f64, self.count());
        defer a.free(vals);
        try self.simulate(.bf16, .sequential, vals);
        const out = self.elem();
        const bytes = try a.alloc(u8, vals.len * c.size(out));
        defer a.free(bytes);
        for (vals, 0..) |v, i| switch (out) {
            .f32 => std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(@as(f32, @floatCast(v))), .little),
            else => std.mem.writeInt(u16, bytes[i * 2 ..][0..2], c.toBf16(@floatCast(v)), .little),
        };
        var at: usize = 0;
        for (self.segs[0..self.nseg], self.widths[0..self.nseg]) |seg, ns| {
            const len = self.shape.rows * ns * c.size(out);
            try put(&self.rig, seg.out, bytes[at..][0..len]);
            at += len;
        }
    }

    pub fn count(self: *Lane) usize {
        return self.shape.rows * self.shape.n;
    }

    /// Output i in the segments' order: the segment, its row and the weight row it reads.
    fn place(self: *const Lane, i: usize) struct { seg: usize, row: usize, col: usize } {
        var rest = i;
        var col: usize = 0;
        for (self.widths[0..self.nseg], 0..) |ns, s| {
            if (rest < self.shape.rows * ns) return .{ .seg = s, .row = rest / ns, .col = col + rest % ns };
            rest -= self.shape.rows * ns;
            col += ns;
        }
        unreachable;
    }

    fn terms(self: *const Lane, row: usize, col: usize, t: []f64) void {
        const m = self.shape.rows;
        const n = self.shape.n;
        const k = self.shape.k;
        for (t, 0..) |*o, i| o.* = ref.value(self.x[row * k + i], self.x[m * k + row * (k / 32) + i / 32]) * ref.value(self.w[col * k + i], self.w[n * k + col * (k / 32) + i / 32]);
    }

    pub fn reference(self: *Lane, want: []f64, mag: []f64) !void {
        const t = try self.rig.gpu.gpa.alloc(f64, self.shape.k);
        defer self.rig.gpu.gpa.free(t);
        for (want, mag, 0..) |*w, *mg, i| {
            const p = self.place(i);
            self.terms(p.row, p.col, t);
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (t) |v| {
                sum += v;
                abs += @abs(v);
            }
            w.* = sum * self.alpha[p.seg];
            mg.* = abs * @abs(self.alpha[p.seg]);
        }
    }

    pub fn simulate(self: *Lane, acc: c.Accum, order: g.Order, out: []f64) !void {
        const t = try self.rig.gpu.gpa.alloc(f64, self.shape.k);
        defer self.rig.gpu.gpa.free(t);
        for (out, 0..) |*o, i| {
            const p = self.place(i);
            self.terms(p.row, p.col, t);
            o.* = contract.rows.sumIn(acc, order, t) * self.alpha[p.seg];
        }
    }
};

/// Both quantizer registrations' controls and both lane forms with theirs, over one resolved set of kernels.
pub const Group = struct {
    quants: [3]Quant,
    lanes: [4]Lane,

    pub fn create(a: std.mem.Allocator, gpu: @import("check.zig").Gpu, s: cuda.Stream, k: *const mx.Kernels, kernels: *std.ArrayList(g.Kernel)) !*Group {
        const self = try a.create(Group);
        for (&self.quants, [_]QuantFault{ .none, .guard, .scale }) |*q, f| q.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = k, .fault = f };
        const forms = [4]struct { LaneKind, LaneFault }{ .{ .one_f32, .none }, .{ .three_bf16, .none }, .{ .three_bf16, .alpha }, .{ .one_f32, .narrow } };
        for (&self.lanes, forms) |*l, f| l.* = .{ .rig = .{ .gpu = gpu, .s = s }, .k = k, .kind = f[0], .fault = f[1] };
        for (&self.quants) |*q| try kernels.append(a, q.kernel());
        for (&self.lanes) |*l| try kernels.append(a, l.kernel());
        return self;
    }

    pub fn destroy(self: *Group, a: std.mem.Allocator) void {
        for (&self.quants) |*q| q.deinit();
        for (&self.lanes) |*l| l.deinit();
        a.destroy(self);
    }
};
