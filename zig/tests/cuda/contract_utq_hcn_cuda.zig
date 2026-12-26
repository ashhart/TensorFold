//! UTQ CUDA fused HCN gs64 (down+inject and up+mix) float64 CPU-ref cases under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const hcn_down_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 260, .k = 8192 },
    .{ .rows = 4, .n = 260, .k = 8192 },
    .{ .rows = 16, .n = 260, .k = 8192 },
    .{ .rows = 64, .n = 260, .k = 8192 },
};
const hcn_up_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 256 },
    .{ .rows = 4, .n = 2048, .k = 256 },
    .{ .rows = 16, .n = 2048, .k = 256 },
    .{ .rows = 64, .n = 2048, .k = 256 },
};

fn depthOf(s: c.Shape) usize {
    return s.k;
}

fn bf16RoundF64(v: f64) f64 {
    return @floatCast(c.fromBf16(c.toBf16(@floatCast(v))));
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
}

/// Float64 CPU-ref for tf_qwen4_hcn_downinj_gs64_m1 (8192 -> 256 low + 4 gates).
pub const HcnDownInjGs64Case = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    fn_down: cuda.Function,
    rows: usize = 0,
    want_f64: []f64 = &.{},
    mag_f64: []f64 = &.{},
    x_ptr: u64 = 0,
    wd_ptr: u64 = 0,
    sd_ptr: u64 = 0,
    bad_sd_ptr: u64 = 0,
    wg_ptr: u64 = 0,
    sg_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *HcnDownInjGs64Case) void {
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.deinit();
    }

    const vt = g.hooks(HcnDownInjGs64Case);

    pub fn kernel(self: *HcnDownInjGs64Case) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = &hcn_down_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *HcnDownInjGs64Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n != 260 or shape.k != 8192) return false;
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.reset();
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545164);
        const r = prng.random();
        const x = try a.alloc(u16, shape.rows * 8192);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 0.5);
        if (fill == .nonfinite and shape.rows >= 4) {
            x[1 * 8192] = 0x7fc1;
            x[2 * 8192] = 0x7fc1;
        }
        const wd = try a.alloc(i8, 256 * 8192);
        defer a.free(wd);
        const sd = try a.alloc(f16, 256 * 128);
        defer a.free(sd);
        const bad_sd = try a.alloc(f16, 256 * 128);
        defer a.free(bad_sd);
        const wg = try a.alloc(i8, 4 * 8192);
        defer a.free(wg);
        const sg = try a.alloc(f16, 4 * 128);
        defer a.free(sg);
        for (wd) |*v| v.* = r.intRangeAtMost(i8, -60, 60);
        for (sd) |*v| v.* = @floatCast(0.002 + r.float(f32) * 0.004);
        for (bad_sd, sd) |*b, s| b.* = @floatCast(@as(f32, @floatCast(s)) * 2.0);
        for (wg) |*v| v.* = r.intRangeAtMost(i8, -60, 60);
        for (sg) |*v| v.* = @floatCast(0.002 + r.float(f32) * 0.004);
        self.want_f64 = try a.alloc(f64, shape.rows * 260);
        self.mag_f64 = try a.alloc(f64, shape.rows * 260);
        const low_n = shape.rows * 256;
        for (0..shape.rows) |row| {
            const xr = x[row * 8192 ..][0..8192];
            for (0..256) |col| {
                var sum: f64 = 0;
                var m: f64 = 0;
                for (0..8192) |kk| {
                    const sc: f64 = @floatCast(sd[col * 128 + kk / 64]);
                    const p = @as(f64, c.fromBf16(xr[kk])) * @as(f64, @floatFromInt(wd[col * 8192 + kk])) * sc;
                    sum += p;
                    m += @abs(p);
                }
                const div = bf16RoundF64(bf16RoundF64(sum) / 4.0);
                self.want_f64[row * 256 + col] = siluF64(div);
                self.mag_f64[row * 256 + col] = m;
            }
            for (0..4) |col| {
                var sum: f64 = 0;
                var m: f64 = 0;
                for (0..8192) |kk| {
                    const sc: f64 = @floatCast(sg[col * 128 + kk / 64]);
                    const p = @as(f64, c.fromBf16(xr[kk])) * @as(f64, @floatFromInt(wg[col * 8192 + kk])) * sc;
                    sum += p;
                    m += @abs(p);
                }
                const div = bf16RoundF64(bf16RoundF64(sum) / 4.0);
                self.want_f64[low_n + row * 4 + col] = 2.0 * bf16RoundF64(sigmoidF64(div));
                self.mag_f64[low_n + row * 4 + col] = m;
            }
        }
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.wd_ptr = try self.rig.input(std.mem.sliceAsBytes(wd));
        self.sd_ptr = try self.rig.input(std.mem.sliceAsBytes(sd));
        self.bad_sd_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_sd));
        self.wg_ptr = try self.rig.input(std.mem.sliceAsBytes(wg));
        self.sg_ptr = try self.rig.input(std.mem.sliceAsBytes(sg));
        self.out_ptr = try self.rig.output(shape.rows * 260 * 2);
        return true;
    }

    pub fn run(self: *HcnDownInjGs64Case) !void {
        const gates_ptr = self.out_ptr + self.rows * 256 * 2;
        var a: cuda.Args = .{};
        inline for (.{ self.x_ptr, self.wd_ptr, if (self.control) self.bad_sd_ptr else self.sd_ptr, self.out_ptr, self.wg_ptr, self.sg_ptr, gates_ptr, @as(c_int, @intCast(self.rows)) }) |v| a.add(v);
        try cuda.launch.launch(self.fn_down, .{ .grid = .{ .x = 260, .y = @intCast(self.rows) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *HcnDownInjGs64Case) usize {
        return self.want_f64.len;
    }

    pub fn reference(self: *HcnDownInjGs64Case, want: []f64, mag: []f64) !void {
        @memcpy(want, self.want_f64);
        @memcpy(mag, self.mag_f64);
    }

    pub fn bounds(_: *HcnDownInjGs64Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| {
            l.* = 0x1p-5 * @abs(w) + 0x1p-10 * m + 4e-3;
        }
    }
};

/// Float64 CPU-ref for tf_qwen4_hcn_upmix_gs64_m1 (256 -> 8192 -> 2048).
pub const HcnUpMixGs64Case = struct {
    rig: rig_.Rig,
    name: []const u8,
    control: bool = false,
    fn_up: cuda.Function,
    rows: usize = 0,
    want_f64: []f64 = &.{},
    mag_f64: []f64 = &.{},
    x_ptr: u64 = 0,
    w_ptr: u64 = 0,
    s_ptr: u64 = 0,
    bad_s_ptr: u64 = 0,
    normed_ptr: u64 = 0,
    out_ptr: u64 = 0,

    pub fn deinit(self: *HcnUpMixGs64Case) void {
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.deinit();
    }

    const vt = g.hooks(HcnUpMixGs64Case);

    pub fn kernel(self: *HcnUpMixGs64Case) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .none,
                .depth = depthOf,
                .out = .bf16,
                .nan = .propagate,
                .served = &hcn_up_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *HcnUpMixGs64Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 64 or shape.n != 2048 or shape.k != 256) return false;
        const a = self.rig.gpu.gpa;
        if (self.want_f64.len > 0) a.free(self.want_f64);
        if (self.mag_f64.len > 0) a.free(self.mag_f64);
        self.want_f64 = &.{};
        self.mag_f64 = &.{};
        self.rig.reset();
        self.rows = shape.rows;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x55545165);
        const r = prng.random();
        const x = try a.alloc(u16, shape.rows * 256);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 1.0);
        const normed = try a.alloc(u16, shape.rows * 8192);
        defer a.free(normed);
        for (normed) |*v| v.* = c.toBf16((r.float(f32) - 0.5) * 2.0);
        if (fill == .nonfinite and shape.rows >= 4) {
            x[1 * 256] = 0x7fc1;
            normed[2 * 8192] = 0x7fc1;
        }
        const w = try a.alloc(i8, 8192 * 256);
        defer a.free(w);
        const s = try a.alloc(f16, 8192 * 4);
        defer a.free(s);
        const bad_s = try a.alloc(f16, 8192 * 4);
        defer a.free(bad_s);
        for (w) |*v| v.* = r.intRangeAtMost(i8, -80, 80);
        for (s) |*v| v.* = @floatCast(0.01 + r.float(f32) * 0.02);
        for (bad_s, s) |*b, sv| b.* = @floatCast(-@as(f32, @floatCast(sv)) * 2.0);
        self.want_f64 = try a.alloc(f64, shape.rows * 2048);
        self.mag_f64 = try a.alloc(f64, shape.rows * 2048);
        for (0..shape.rows) |row| {
            const xr = x[row * 256 ..][0..256];
            const nr = normed[row * 8192 ..][0..8192];
            for (0..2048) |ch| {
                var acc: f64 = 0;
                var m: f64 = 0;
                for (0..4) |st| {
                    const col = st * 2048 + ch;
                    var dot: f64 = 0;
                    for (0..256) |kk| {
                        const sc: f64 = @floatCast(s[col * 4 + kk / 64]);
                        dot += @as(f64, c.fromBf16(xr[kk])) * @as(f64, @floatFromInt(w[col * 256 + kk])) * sc;
                    }
                    const term = bf16RoundF64(bf16RoundF64(sigmoidF64(bf16RoundF64(dot))) * @as(f64, c.fromBf16(nr[col])));
                    acc += term;
                    m += @abs(term);
                }
                self.want_f64[row * 2048 + ch] = acc / 4.0;
                self.mag_f64[row * 2048 + ch] = m;
            }
        }
        self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
        self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(w));
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(s));
        self.bad_s_ptr = try self.rig.input(std.mem.sliceAsBytes(bad_s));
        self.normed_ptr = try self.rig.input(std.mem.sliceAsBytes(normed));
        self.out_ptr = try self.rig.output(shape.rows * 2048 * 2);
        return true;
    }

    pub fn run(self: *HcnUpMixGs64Case) !void {
        var a: cuda.Args = .{};
        inline for (.{ self.x_ptr, self.w_ptr, if (self.control) self.bad_s_ptr else self.s_ptr, self.normed_ptr, self.out_ptr, @as(c_int, @intCast(self.rows)) }) |v| a.add(v);
        try cuda.launch.launch(self.fn_up, .{ .grid = .{ .x = 512, .y = @intCast(self.rows) }, .block = .{ .x = 128 } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *HcnUpMixGs64Case) usize {
        return self.want_f64.len;
    }

    pub fn reference(self: *HcnUpMixGs64Case, want: []f64, mag: []f64) !void {
        @memcpy(want, self.want_f64);
        @memcpy(mag, self.mag_f64);
    }

    pub fn bounds(_: *HcnUpMixGs64Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| {
            l.* = 0x1p-5 * @abs(w) + 0x1p-6 * m + 4e-3;
        }
    }
};
