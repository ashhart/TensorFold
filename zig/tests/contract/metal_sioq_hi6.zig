//! Kernel contract tests and planted red controls for SiOQ v0.9.8 Metal HI6 and FWHT-128 quant kernels.
const std = @import("std");
const M = @import("metal");
const c = @import("contract").spec;
const g = @import("contract").gates;
const sources = @import("kernel_sources");
const R = @import("rig.zig");

const GemmArgs = extern struct { m: u32, n: u32, k: u32, rate_q4: u32 };
const RmsArgs = extern struct { m: u32, k: u32, eps: f32, flags: u32 };

const Mode = enum { decode, prefill, rms_fwht };
const Fault = enum { none, drop_last_block, bad_scale };

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn float16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fwht128Cpu(x: *[128]f32) void {
    var h: usize = 1;
    while (h < 128) : (h <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += h * 2) {
            for (0..h) |j| {
                const a = x[i + j];
                const b = x[i + j + h];
                x[i + j] = a + b;
                x[i + j + h] = a - b;
            }
        }
    }
    const inv: f32 = 0.088388347648318443;
    for (x) |*v| v.* *= inv;
}

fn rintTiesEven(v: f32) i32 {
    const fl = @floor(v);
    const fr = v - fl;
    if (fr > 0.5) return @intFromFloat(fl + 1.0);
    if (fr < 0.5) return @intFromFloat(fl);
    const iv: i32 = @intFromFloat(fl);
    return if (@mod(iv, 2) == 0) iv else iv + 1;
}

const hi6_dec_served = [_]c.Shape{
    .{ .rows = 1, .n = 4, .k = 128 },
    .{ .rows = 4, .n = 11, .k = 256 },
    .{ .rows = 8, .n = 16, .k = 384 },
};
const hi6_pre_served = [_]c.Shape{
    .{ .rows = 16, .n = 19, .k = 128 },
    .{ .rows = 64, .n = 64, .k = 256 },
};
const rms_served = [_]c.Shape{
    .{ .rows = 1, .n = 1, .k = 128 },
    .{ .rows = 3, .n = 1, .k = 256 },
    .{ .rows = 4, .n = 1, .k = 384 },
};

const Case = struct {
    a: std.mem.Allocator,
    rig: R.Rig,
    pipe: M.Pipeline,
    mode: Mode,
    fault: Fault,
    shape: c.Shape = .{ .rows = 1, .n = 1, .k = 128 },
    act_i8: []i8 = &.{},
    act_sc: []f32 = &.{},
    codes: []u8 = &.{},
    scales_packed: []u8 = &.{},
    lut: [64]i8 = undefined,
    x_in: []f32 = &.{},
    norm_w: []f32 = &.{},
    rot_s: []f32 = &.{},
    want_f32: []f32 = &.{},
    want_i8: []i8 = &.{},
    in_bufs: [4]R.Ref = undefined,
    in_count: usize = 0,
    out_ref: R.Ref = undefined,
    out_ref2: R.Ref = undefined,
    has_out2: bool = false,

    const vtable = g.hooks(Case);

    fn spec(self: *const Case) c.Spec {
        const name: []const u8 = switch (self.mode) {
            .decode => if (self.fault == .none) "metal sioq k_sioq_hi6_lut64_decode" else "control: metal sioq k_sioq_hi6_lut64_decode drops last block",
            .prefill => if (self.fault == .none) "metal sioq k_sioq_hi6_lut64_prefill" else "control: metal sioq k_sioq_hi6_lut64_prefill drops last block",
            .rms_fwht => if (self.fault == .none) "metal sioq k_sioq_rmsnorm_fwht128_quant_i8_blk128" else "control: metal sioq rmsnorm_fwht128 bad scale",
        };
        return .{
            .name = name,
            .accum = .none,
            .depth = noDepth,
            .out = if (self.mode == .rms_fwht) .raw else .f32,
            .nan = .{ .stated = "integer LUT codes with exact FP32 partial sums; rmsnorm validates finite + exact mirror" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 128, .step = 128, .min = 128 } },
            .served = switch (self.mode) {
                .decode => &hi6_dec_served,
                .prefill => &hi6_pre_served,
                .rms_fwht => &rms_served,
            },
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "per-blk128 int8 dot <= 2^21 is exact in FP32 and matches CPU reference" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{
            .spec = self.spec(),
            .ctx = self,
            .vt = &vtable,
            .control = if (self.fault == .none) null else .shapes,
        };
    }

    fn clearData(self: *Case) void {
        if (self.act_i8.len > 0) self.a.free(self.act_i8);
        if (self.act_sc.len > 0) self.a.free(self.act_sc);
        if (self.codes.len > 0) self.a.free(self.codes);
        if (self.scales_packed.len > 0) self.a.free(self.scales_packed);
        if (self.x_in.len > 0) self.a.free(self.x_in);
        if (self.norm_w.len > 0) self.a.free(self.norm_w);
        if (self.rot_s.len > 0) self.a.free(self.rot_s);
        if (self.want_f32.len > 0) self.a.free(self.want_f32);
        if (self.want_i8.len > 0) self.a.free(self.want_i8);
        self.act_i8 = &.{};
        self.act_sc = &.{};
        self.codes = &.{};
        self.scales_packed = &.{};
        self.x_in = &.{};
        self.norm_w = &.{};
        self.rot_s = &.{};
        self.want_f32 = &.{};
        self.want_i8 = &.{};
        self.rig.reset();
        self.in_count = 0;
        self.has_out2 = false;
    }

    fn deinit(self: *Case) void {
        self.clearData();
        self.rig.deinit();
        self.pipe.deinit();
    }

    fn buildHi6(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const m = shape.rows;
        const n = shape.n;
        const k = shape.k;
        if (m == 0 or n == 0 or k == 0 or (k & 127) != 0) return false;
        if (self.mode == .decode and m > 8) return false;
        const nb = k / 128;
        const lo_b = k / 2;
        const row_b = lo_b + k / 4;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 131 +% n *% 17 +% k);
        const rnd = prng.random();
        self.act_i8 = try self.a.alloc(i8, m * k);
        self.act_sc = try self.a.alloc(f32, m * nb);
        self.codes = try self.a.alloc(u8, n * row_b);
        self.scales_packed = try self.a.alloc(u8, 64 + n * nb * 2);
        self.want_f32 = try self.a.alloc(f32, m * n);
        for (&self.lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
        for (self.lut, 0..) |v, i| self.scales_packed[i] = @bitCast(v);
        for (self.act_i8, 0..) |*v, i| v.* = switch (fill) {
            .stress => if (i % 128 < 64) 64 else -64,
            else => rnd.intRangeAtMost(i8, -32, 32),
        };
        for (self.act_sc) |*v| v.* = switch (fill) {
            .stress => 1.0,
            else => 0.125 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 7))) * 0.0625,
        };
        for (self.codes) |*v| v.* = rnd.int(u8);
        for (0..n * nb) |i| {
            const h = f32ToF16(if (fill == .stress) 1.0 else 0.0625 * @as(f32, @floatFromInt(1 + (i % 8))));
            std.mem.writeInt(u16, self.scales_packed[64 + i * 2 ..][0..2], h, .little);
        }
        const eff_nb: usize = if (self.fault == .drop_last_block and nb > 1) nb - 1 else nb;
        for (0..m) |r| {
            for (0..n) |col| {
                var acc: f32 = 0.0;
                for (0..eff_nb) |kb| {
                    var dot: i32 = 0;
                    const cbase = col * row_b;
                    for (0..128) |j| {
                        const kk = kb * 128 + j;
                        const lo: u8 = (self.codes[cbase + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                        const hi: u8 = (self.codes[cbase + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                        const w: i32 = self.lut[lo | (hi << 4)];
                        dot += @as(i32, self.act_i8[r * k + kk]) * w;
                    }
                    const as = self.act_sc[r * nb + kb];
                    const ws = float16ToF32(std.mem.readInt(u16, self.scales_packed[64 + (col * nb + kb) * 2 ..][0..2], .little));
                    acc += (@as(f32, @floatFromInt(dot)) * as) * ws;
                }
                self.want_f32[r * n + col] = acc;
            }
        }
        self.in_bufs[0] = try self.rig.input(std.mem.sliceAsBytes(self.act_i8));
        self.in_bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.act_sc));
        self.in_bufs[2] = try self.rig.input(self.codes);
        self.in_bufs[3] = try self.rig.input(self.scales_packed);
        self.in_count = 4;
        self.out_ref = try self.rig.output(m * n * 4);
        return true;
    }

    fn buildRms(self: *Case, shape: c.Shape, seed: u64) !bool {
        const m = shape.rows;
        const k = shape.k;
        if (m == 0 or k == 0 or (k & 127) != 0) return false;
        const nb = k / 128;
        const eps: f32 = 1e-5;
        var prng = std.Random.DefaultPrng.init(seed +% m *% 19 +% k);
        const rnd = prng.random();
        self.x_in = try self.a.alloc(f32, m * k);
        self.norm_w = try self.a.alloc(f32, k);
        self.rot_s = try self.a.alloc(f32, k);
        self.want_i8 = try self.a.alloc(i8, m * k);
        self.want_f32 = try self.a.alloc(f32, m * nb);
        for (self.x_in) |*v| v.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.01;
        for (self.norm_w) |*v| v.* = 0.5 + @as(f32, @floatFromInt(rnd.intRangeAtMost(u8, 0, 15))) * 0.0625;
        for (self.rot_s) |*v| v.* = if (rnd.boolean()) 1.0 else -1.0;
        for (0..m) |r| {
            var ss: f32 = 0.0;
            for (0..k) |j| ss += self.x_in[r * k + j] * self.x_in[r * k + j];
            const inv_rms = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(k)) + eps);
            for (0..nb) |kb| {
                var blk: [128]f32 = undefined;
                for (0..128) |j| {
                    const off = kb * 128 + j;
                    blk[j] = self.x_in[r * k + off] * self.norm_w[off] * inv_rms * self.rot_s[off];
                }
                fwht128Cpu(&blk);
                var amax: f32 = 0.0;
                for (blk) |v| amax = @max(amax, @abs(v));
                const sc: f32 = if (amax > 1e-12) amax / 127.0 else 1.0;
                self.want_f32[r * nb + kb] = if (self.fault == .bad_scale) sc * 2.0 else sc;
                const inv_sc = 1.0 / sc;
                for (0..128) |j| {
                    const q = std.math.clamp(rintTiesEven(blk[j] * inv_sc), -127, 127);
                    self.want_i8[r * k + kb * 128 + j] = @intCast(q);
                }
            }
        }
        self.in_bufs[0] = try self.rig.input(std.mem.sliceAsBytes(self.x_in));
        self.in_bufs[1] = try self.rig.input(std.mem.sliceAsBytes(self.norm_w));
        self.in_bufs[2] = try self.rig.input(std.mem.sliceAsBytes(self.rot_s));
        self.in_count = 3;
        self.out_ref = try self.rig.output(m * k);
        self.out_ref2 = try self.rig.output(m * nb * 4);
        self.has_out2 = true;
        return true;
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.clearData();
        self.shape = shape;
        if (self.mode == .rms_fwht) return self.buildRms(shape, seed);
        return self.buildHi6(shape, fill, seed);
    }

    pub fn run(self: *Case) !void {
        const out_bytes = if (self.mode == .rms_fwht) self.shape.rows * self.shape.k else self.shape.rows * self.shape.n * 4;
        @memset(self.rig.bytes(self.out_ref, out_bytes), 0xFF);
        if (self.has_out2) @memset(self.rig.bytes(self.out_ref2, self.shape.rows * (self.shape.k / 128) * 4), 0xFF);
        const pass = self.rig.begin();
        pass.e.setPipeline(self.pipe);
        for (0..self.in_count) |i| pass.e.setBuffer(self.in_bufs[i].buf, self.in_bufs[i].off, @intCast(i));
        if (self.mode == .rms_fwht) {
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 3);
            pass.e.setBuffer(self.out_ref2.buf, self.out_ref2.off, 4);
            const args: RmsArgs = .{ .m = @intCast(self.shape.rows), .k = @intCast(self.shape.k), .eps = 1e-5, .flags = 3 };
            pass.e.setValue(args, 5);
            pass.e.dispatchGroups(M.Size.of(@intCast(self.shape.rows), 1, 1), M.Size.of(128, 1, 1));
        } else {
            pass.e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
            const args: GemmArgs = .{ .m = @intCast(self.shape.rows), .n = @intCast(self.shape.n), .k = @intCast(self.shape.k), .rate_q4 = 0 };
            pass.e.setValue(args, 5);
            const gx: u32 = if (self.mode == .decode) @intCast((self.shape.n + 7) / 8) else @intCast((self.shape.n + 63) / 64);
            const gy: u32 = if (self.mode == .decode) 1 else @intCast((self.shape.rows + 63) / 64);
            pass.e.dispatchGroups(M.Size.of(gx, gy, 1), M.Size.of(128, 1, 1));
        }
        try self.rig.finish(pass);
    }

    pub fn count(self: *Case) usize {
        return if (self.mode == .rms_fwht) self.shape.rows * self.shape.k else self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.mode == .rms_fwht) {
            for (want, mag, self.want_i8) |*w, *mg, v| {
                w.* = @floatFromInt(v);
                mg.* = 0.0;
            }
            return;
        }
        for (want, mag, self.want_f32) |*w, *mg, v| {
            w.* = @floatCast(v);
            mg.* = @abs(w.*);
        }
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        if (gate == .nonfinite) return null;
        if (self.mode == .rms_fwht) {
            const got = self.rig.bytes(self.out_ref, self.want_i8.len);
            const sc_got = std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref2, self.want_f32.len * 4));
            for (sc_got, self.want_f32) |x, y| {
                if (!std.math.isFinite(x) or @abs(x - y) > @max(@as(f32, 1e-5), @abs(y) * 1e-4)) {
                    return "rmsnorm_fwht128 scale mismatch";
                }
            }
            for (got, std.mem.sliceAsBytes(self.want_i8)) |x, y| {
                const dx = @as(i32, @as(i8, @bitCast(x))) - @as(i32, @as(i8, @bitCast(y)));
                if (@abs(dx) > 1) return "rmsnorm_fwht128 int8 mismatch";
            }
            return null;
        }
        const got = std.mem.bytesAsSlice(f32, self.rig.bytes(self.out_ref, self.want_f32.len * 4));
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(x) or @as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
                if (@abs(x - y) > @max(@as(f32, 1e-4), @abs(y) * 1e-5)) return "hi6 output mismatch";
            }
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: std.ArrayList(*Case),

    pub fn create(a: std.mem.Allocator, device: M.Device, queue: M.Queue, list: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const self = try a.create(Suite);
        self.* = .{ .a = a, .cases = .empty };
        errdefer self.destroy();
        const specs = [_]struct { sym: [:0]const u8, mode: Mode, fault: Fault, need_nax: bool }{
            .{ .sym = "k_sioq_hi6_lut64_decode", .mode = .decode, .fault = .none, .need_nax = false },
            .{ .sym = "k_sioq_hi6_lut64_decode", .mode = .decode, .fault = .drop_last_block, .need_nax = false },
            .{ .sym = "k_sioq_hi6_lut64_prefill", .mode = .prefill, .fault = .none, .need_nax = true },
            .{ .sym = "k_sioq_hi6_lut64_prefill", .mode = .prefill, .fault = .drop_last_block, .need_nax = true },
            .{ .sym = "k_sioq_rmsnorm_fwht128_quant_i8_blk128", .mode = .rms_fwht, .fault = .none, .need_nax = false },
            .{ .sym = "k_sioq_rmsnorm_fwht128_quant_i8_blk128", .mode = .rms_fwht, .fault = .bad_scale, .need_nax = false },
        };
        for (specs) |sp| {
            if (sp.need_nax and !device.tensorUnits()) continue;
            if (only) |needle| {
                if (std.mem.indexOf(u8, sp.sym, needle) == null and std.mem.indexOf(u8, "sioq", needle) == null) continue;
            }
            const item = try a.create(Case);
            errdefer a.destroy(item);
            item.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .pipe = try R.pipeline(device, sources.core_sioq_hi6_lut64, sp.sym),
                .mode = sp.mode,
                .fault = sp.fault,
            };
            try self.cases.append(a, item);
            try list.append(a, item.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite) void {
        for (self.cases.items) |item| {
            item.deinit();
            self.a.destroy(item);
        }
        self.cases.deinit(self.a);
        self.a.destroy(self);
    }
};
