//! tf_q4wide_hc_norm under the contract: the prompt's branch writeback and next MLP norm in one launch.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const options = @import("contract_options");

const c = core.contract.spec;
const g = core.contract.gates;
const Hc = family.cuda_hc.Kernels(cuda);
const Pw = core.hc_pointwise_cuda_adapter(core.hc_pointwise, cuda).Kernels;
const Rounding = core.hc_pointwise.Rounding;

const dims = 2048;
const streams = 4;
const wide = dims * streams;
const served = [_]c.Shape{
    .{ .rows = 17, .n = wide, .k = 1 },
    .{ .rows = 128, .n = wide, .k = 1 },
    .{ .rows = 129, .n = wide, .k = 1 },
    .{ .rows = 1000, .n = wide, .k = 1 },
    .{ .rows = 2048, .n = wide, .k = 1 },
};

pub const Fault = enum { none, eps, last_row, bf16_sums };
pub const Entry = struct { name: []const u8, mid: Rounding, fault: Fault = .none };
pub const entries = [_]Entry{
    .{ .name = "q4wide_dense tf_q4wide_hc_norm (native rounding)", .mid = .native },
    .{ .name = "q4wide_dense tf_q4wide_hc_norm (hf rounding)", .mid = .hf },
    .{ .name = "control: tf_q4wide_hc_norm with eps 1e-2", .mid = .hf, .fault = .eps },
    .{ .name = "control: tf_q4wide_hc_norm skips the last row", .mid = .native, .fault = .last_row },
    .{ .name = "control: tf_q4wide_hc_norm summing its squares in bf16", .mid = .native, .fault = .bf16_sums },
};

/// A square, five warp adds, eight ordered warp sums, then eight slice sums.
fn depth(_: c.Shape) usize {
    return 22;
}

/// After the sums: the mean's add of eps, the root, the inverse and two products (the mean's division is exact).
const ops = 6;
const eps: f32 = 1e-6;
const gamma: f32 = 1.015625;

pub fn spec(e: Entry) c.Spec {
    return .{
        .name = e.name,
        .accum = .f32,
        .depth = depth,
        .ops = ops,
        .out = .bf16,
        // After the root a bf16 sum moves an output by about one bf16 step, not 100 bounds; the intervals catch it.
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "each stress output is pinned to the one bf16 value fp32 sums give" },
        .nan = .{ .stated = "the written residual and the normalized rows bit-equal to the launches they replace" },
        .replaces = "qwen4_hc_pointwise branch then fn_hc_writeback0 then fn_hc_normalize_cols",
        .served = &served,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    set: *const Set,
    rows: usize = 0,
    h: u64 = 0,
    branch: u64 = 0,
    inj: u64 = 0,
    scale: u64 = 0,
    sums: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    len: usize = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [96]u8 = undefined,
    /// Gate 4's stress residuals and scales on the host, for the float64 reference; empty otherwise.
    hh: []u16 = &.{},
    hs: []f32 = &.{},

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        const control: ?g.Gate = switch (self.entry.fault) {
            .none => null,
            .eps, .last_row => .shapes,
            .bf16_sums => .sums,
        };
        const missing = self.entry.fault == .bf16_sums and self.set.ctl == null;
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = control, .init_error = if (missing) error.BuiltWithoutControls else null };
    }

    fn buf(self: *const Case, ptr: u64, len: usize) cuda.DeviceBuffer {
        return .{ .d = self.rig.gpu.d, .ptr = ptr, .len = len };
    }

    fn fill(r: std.Random, slice: []u16, lo: f32, hi: f32) void {
        for (slice) |*v| v.* = c.toBf16(lo + r.float(f32) * (hi - lo));
    }

    pub fn prepare(self: *Case, shape: c.Shape, mode: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != wide) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x71346863);
        const r = prng.random();
        const m = shape.rows;
        self.rows = m;
        const h = try a.alloc(u16, m * wide);
        defer a.free(h);
        const br = try a.alloc(u16, m * dims);
        defer a.free(br);
        const inj = try a.alloc(u16, m * streams);
        defer a.free(inj);
        const sc = try a.alloc(f32, wide);
        defer a.free(sc);
        fill(r, h, -2.0, 2.0);
        fill(r, br, -1.5, 1.5);
        fill(r, inj, -1.0, 1.0);
        for (sc) |*v| v.* = 0.5 + r.float(f32);
        self.freeHost();
        if (mode == .stress) {
            stress(h, m);
            @memset(br, 0);
            @memset(inj, c.toBf16(1.0));
            @memset(sc, gamma);
            self.hh = try a.dupe(u16, h);
            self.hs = try a.dupe(f32, sc);
        }
        if (mode == .nonfinite) for (0..m) |row| {
            h[row * wide + (row % streams) * dims + 7] = ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000 })[row % 4];
        };
        self.h = try self.rig.input(std.mem.sliceAsBytes(h));
        self.branch = try self.rig.input(std.mem.sliceAsBytes(br));
        self.inj = try self.rig.input(std.mem.sliceAsBytes(inj));
        self.scale = try self.rig.input(std.mem.sliceAsBytes(sc));
        self.sums = try self.rig.scratch(m * (wide / 256) * 4);
        // The written residual, then the normalized rows, so both are compared byte for byte.
        self.len = m * wide * 4;
        self.out = try self.rig.output(self.len);
        self.base = try self.rig.scratch(self.len);
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const bytes = self.rows * wide * 2;
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out, self.h, bytes, s.handle), "hc copy");
        var a: cuda.Args = .{};
        inline for (.{ "out", "branch", "inj", "scale" }) |f| a.add(@field(self, f));
        a.add(self.out + bytes);
        a.add(if (self.entry.fault == .eps) @as(f32, 1e-2) else @as(f32, 1e-6));
        a.add(@as(c_int, @backingInt(self.entry.mid)));
        const rows: u32 = @intCast(self.rows - @intFromBool(self.entry.fault == .last_row));
        const f = if (self.entry.fault == .bf16_sums) self.set.ctl_fn.? else self.set.fused;
        try cuda.launch.launch(f, .{ .grid = .{ .x = rows, .y = streams }, .block = .{ .x = 256 } }, s, &a);
        try s.synchronize();
    }

    /// The prompt path's launches: the branch writeback, then sums and norm, each in 128-row tiles.
    fn baseline(self: *Case) ![]const u8 {
        const s = self.rig.s;
        const m = self.rows;
        const bytes = m * wide * 2;
        var first: usize = 0;
        while (first < m) : (first += 128) {
            const n: usize = @min(128, m - first);
            const hin = self.buf(self.h + first * wide * 2, n * wide * 2);
            const br = self.buf(self.branch + first * dims * 2, n * dims * 2);
            const inj = self.buf(self.inj + first * streams * 2, n * streams * 2);
            const hout = self.buf(self.base + first * wide * 2, n * wide * 2);
            const p: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = dims, .streams = streams, .op = .branch, .round_mid = self.entry.mid };
            try self.set.pw.encode(s, p, .{ .{ .buffer = &hin, .len = hin.len }, .{ .buffer = &br, .len = br.len }, .{ .buffer = &inj, .len = inj.len }, .{ .buffer = &hout, .len = hout.len } });
        }
        const sc = self.buf(self.scale, wide * 4);
        first = 0;
        while (first < m) : (first += 128) {
            const n: usize = @min(128, m - first);
            const x = self.buf(self.base + first * wide * 2, n * wide * 2);
            const sums = self.buf(self.sums + first * (wide / 256) * 4, n * (wide / 256) * 4);
            const y = self.buf(self.base + bytes + first * wide * 2, n * wide * 2);
            const call: family.hc_layout.Call = .{ .rows = n, .eps = 1e-6 };
            try self.set.hc.encode(s, .sum, call, &.{ .{ .buffer = &x, .len = x.len }, .{ .buffer = &sums, .len = sums.len } });
            try self.set.hc.encode(s, .norm, call, &.{ .{ .buffer = &x, .len = x.len }, .{ .buffer = &sums, .len = sums.len }, .{ .buffer = &sc, .len = sc.len }, .{ .buffer = &y, .len = y.len } });
        }
        try s.synchronize();
        return self.rig.bytes(self.base, self.len);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        const at = std.mem.indexOfDiff(u8, self.seen.items, want) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from the replaced launches at byte {d}", .{at});
    }

    pub fn count(self: *Case) usize {
        return self.len / 2;
    }

    fn freeHost(self: *Case) void {
        const a = self.rig.gpu.gpa;
        a.free(self.hh);
        a.free(self.hs);
        self.hh = &.{};
        self.hs = &.{};
    }

    /// The written residual (the stress branch adds zero), then each row and stream normalized with sums in `acc`.
    fn outputs(self: *Case, acc: ?c.Accum, order: g.Order, out: []f64, mag: ?[]f64) !void {
        if (self.hh.len == 0) return error.NoFloat64Reference;
        const half = self.rows * wide;
        for (self.hh, 0..) |b, i| out[i] = c.fromBf16(b);
        if (mag) |x| @memset(x[0..half], 0);
        for (0..self.rows * streams) |rs| {
            const at = rs * dims;
            const rinv = rms(acc, order, self.hh[at..][0..dims]);
            for (at..at + dims) |i| {
                const y = out[i] * rinv * self.hs[i % wide];
                out[half + i] = y;
                if (mag) |x| x[half + i] = @abs(y);
            }
        }
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        return self.outputs(null, .sequential, want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(acc, order, out, null);
    }

    /// Each output's bf16 values reachable from fp32 sums: exact on these inputs, then `ops` fp32 roundings.
    pub fn intervals(self: *Case, low: []f64, high: []f64) !void {
        try self.outputs(null, .sequential, low, null);
        for (low, high) |*l, *h| {
            const r = reach(l.*);
            l.* = r[0];
            h.* = r[1];
        }
    }
};

/// Alternating 1 and 1/16 in every (row, stream): fp32 sums of the squares give 1,028 in any order, bf16 sums 1,024.
fn stress(h: []u16, rows: usize) void {
    for (0..rows * streams) |rs| for (0..dims) |d| {
        h[rs * dims + d] = c.toBf16(if ((d + rs) % 2 == 0) 1.0 else 0.0625);
    };
}

/// The inverse root of a row's mean square plus eps, its sum of squares in `acc` (null: exact).
fn rms(acc: ?c.Accum, order: g.Order, row: []const u16) f64 {
    var sq: [dims]f64 = undefined;
    for (row, &sq) |b, *q| q.* = @as(f64, c.fromBf16(b)) * c.fromBf16(b);
    const total = if (acc) |x| core.contract.rows.sumIn(x, order, &sq) else blk: {
        var t: f64 = 0;
        for (sq) |q| t += q;
        break :blk t;
    };
    return 1 / @sqrt(total / dims + @as(f64, eps));
}

/// The bf16 outputs a value reaches after `ops` fp32 roundings and its store, lowest and highest.
fn reach(y: f64) [2]f64 {
    const e = (ops + 2) * 0x1p-24 * @abs(y);
    return .{ c.fromBf16(c.toBf16(@floatCast(y - e))), c.fromBf16(c.toBf16(@floatCast(y + e))) };
}

test "q4wide hc stress rows: fp32 sums pin every output, bf16 sums in any order leave it" {
    var h: [2 * streams * dims]u16 = undefined;
    stress(&h, 2);
    for (0..2 * streams) |rs| {
        const row = h[rs * dims ..][0..dims];
        const exact = rms(null, .sequential, row);
        for (row[0..2]) |b| {
            const r = reach(@as(f64, c.fromBf16(b)) * exact * gamma);
            try std.testing.expectEqual(r[0], r[1]);
            for ([_]g.Order{ .sequential, .pairwise, .strided }) |o| {
                const f32_out = c.fromBf16(c.toBf16(@floatCast(@as(f64, c.fromBf16(b)) * rms(.f32, o, row) * gamma)));
                try std.testing.expectEqual(r[0], f32_out);
                const bf16_out = c.fromBf16(c.toBf16(@floatCast(@as(f64, c.fromBf16(b)) * rms(.bf16, o, row) * gamma)));
                try std.testing.expect(bf16_out != r[0]);
            }
        }
    }
}

pub const Set = struct {
    hc: Hc,
    pw: Pw,
    mod: cuda.Module,
    fused: cuda.Function,
    ctl: ?cuda.Module = null,
    ctl_fn: ?cuda.Function = null,
    stream: cuda.Stream,
    cases: [entries.len]Case = undefined,

    /// Null off sm_121, where the prompt never loads tf_q4wide_hc_norm and keeps the separate launches.
    pub fn create(gpu: tc.Gpu, stream: cuda.Stream, image: []const u8, kernels: *std.ArrayList(g.Kernel)) !?*Set {
        if (try gpu.ctx.capability() != 121) return null;
        const a = gpu.gpa;
        var mod = try cuda.Module.load(gpu.d, image);
        errdefer mod.unload();
        const fused = try mod.function("tf_q4wide_hc_norm");
        const self = try a.create(Set);
        errdefer a.destroy(self);
        var hc = try Hc.load(gpu.d, cuda.kernels.flashnext_hc, .{ .hidden = dims, .streams = streams });
        errdefer hc.close(stream) catch {};
        var pw = try Pw.load(gpu.d, cuda.kernels.qwen4_hc, false);
        errdefer pw.module.unload();
        self.* = .{ .hc = hc, .pw = pw, .mod = mod, .fused = fused, .stream = stream };
        errdefer if (self.ctl) |*m| m.unload();
        if (options.controls) {
            self.ctl = try cuda.Module.load(gpu.d, &@import("contract_control_image.zig").controls);
            self.ctl_fn = try self.ctl.?.function("tf_ctl_q4wide_hc_norm_bf16_sums");
        }
        for (&self.cases, entries) |*case, e| {
            case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .entry = e, .set = self };
            try kernels.append(a, case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Set) void {
        const a = self.cases[0].rig.gpu.gpa;
        self.stream.synchronize() catch {};
        for (&self.cases) |*case| {
            case.seen.deinit(a);
            case.freeHost();
            case.rig.deinit();
        }
        if (self.ctl) |*m| m.unload();
        self.pw.module.unload();
        self.hc.close(self.stream) catch {};
        self.mod.unload();
        a.destroy(self);
    }
};
