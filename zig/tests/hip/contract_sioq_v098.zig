//! HIP kernel contract entry for SiOQ v0.9.8 (HI6_LUT64, HSQ4_GAUSS_G16, cast, FWHT-128 quant, MoE).
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const Rig = @import("contract_rig.zig").Rig;
const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { hi6_dec, hi6_unif_dec, hsq4_dec, f32_to_bf16 };
const Fault = enum { none, drop_last_block, bad_cast };
const Entry = struct { kind: Kind, fault: Fault = .none, name: []const u8 };

const entries = [_]Entry{
    .{ .kind = .hi6_dec, .name = "hip sioq_v098 tf_hip_sioq_hi6_lut64_decode_m1" },
    .{ .kind = .hi6_dec, .fault = .drop_last_block, .name = "control: hip sioq_hi6_lut64_decode_m1 drops last block" },
    .{ .kind = .hi6_unif_dec, .name = "hip sioq_v098 tf_hip_sioq_hi6_unif_decode_m1" },
    .{ .kind = .hi6_unif_dec, .fault = .drop_last_block, .name = "control: hip sioq_hi6_unif_decode_m1 drops last block" },
    .{ .kind = .hsq4_dec, .name = "hip sioq_v098 tf_hip_sioq_hsq4_g16_decode_m1" },
    .{ .kind = .hsq4_dec, .fault = .drop_last_block, .name = "control: hip sioq_hsq4_g16_decode_m1 drops last block" },
    .{ .kind = .f32_to_bf16, .name = "hip sioq_v098 tf_hip_sioq_f32_to_bf16" },
    .{ .kind = .f32_to_bf16, .fault = .bad_cast, .name = "control: hip sioq_f32_to_bf16 wrong value" },
};

const hsq4_tab = [256]i8{
    -8,   -6,   -5,  -4,  -3,  -2,  -1,  0,  0, 1,  2,  3,  4,  5,  6,   8,
    -16,  -13,  -10, -8,  -6,  -4,  -3,  -1, 1, 3,  4,  6,  8,  10, 13,  16,
    -23,  -19,  -15, -12, -9,  -6,  -4,  -1, 1, 4,  6,  9,  12, 15, 19,  23,
    -31,  -25,  -20, -16, -12, -9,  -5,  -2, 2, 5,  9,  12, 16, 20, 25,  31,
    -39,  -31,  -25, -20, -15, -11, -6,  -2, 2, 6,  11, 15, 20, 25, 31,  39,
    -47,  -38,  -30, -24, -18, -13, -8,  -3, 3, 8,  13, 18, 24, 30, 38,  47,
    -54,  -44,  -35, -28, -21, -15, -9,  -3, 3, 9,  15, 21, 28, 35, 44,  54,
    -62,  -50,  -40, -32, -24, -17, -10, -4, 4, 10, 17, 24, 32, 40, 50,  62,
    -70,  -56,  -45, -35, -27, -19, -11, -4, 4, 11, 19, 27, 35, 45, 56,  70,
    -78,  -63,  -50, -39, -30, -21, -13, -4, 4, 13, 21, 30, 39, 50, 63,  78,
    -85,  -69,  -55, -43, -33, -23, -14, -5, 5, 14, 23, 33, 43, 55, 69,  85,
    -93,  -75,  -60, -47, -36, -26, -15, -5, 5, 15, 26, 36, 47, 60, 75,  93,
    -101, -81,  -65, -51, -39, -28, -16, -6, 6, 16, 28, 39, 51, 65, 81,  101,
    -109, -88,  -70, -55, -42, -30, -18, -6, 6, 18, 30, 42, 55, 70, 88,  109,
    -116, -94,  -75, -59, -45, -32, -19, -7, 7, 19, 32, 45, 59, 75, 94,  116,
    -124, -100, -80, -63, -48, -34, -20, -7, 7, 20, 34, 48, 63, 80, 100, 124,
};

const dec_shapes = [_]c.Shape{ .{ .rows = 1, .n = 4, .k = 128 }, .{ .rows = 1, .n = 11, .k = 256 } };
const cast_shapes = [_]c.Shape{ .{ .rows = 1, .n = 33, .k = 1 }, .{ .rows = 1, .n = 256, .k = 1 } };

fn noDepth(_: c.Shape) usize {
    return 0;
}

fn f16ToF32(h: u16) f32 {
    return @floatCast(@as(f16, @bitCast(h)));
}

fn f32ToF16(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% (0x7FFF + ((bits >> 16) & 1))) >> 16);
}

fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const Case = struct {
    rig: Rig,
    mod: *const hip.Module,
    fn_hi6: hip.Function,
    fn_unif: hip.Function,
    fn_hsq4: hip.Function,
    fn_cast: hip.Function,
    entry: Entry,
    shape: c.Shape = .{ .rows = 1, .n = 4, .k = 128 },
    in0: u64 = 0,
    in1: u64 = 0,
    in2: u64 = 0,
    in3: u64 = 0,
    out0: u64 = 0,
    want_f32: []f32 = &.{},
    want_bf16: []u16 = &.{},

    const vtable = g.hooks(Case);

    fn spec(self: *const Case) c.Spec {
        return .{
            .name = self.entry.name,
            .accum = .none,
            .depth = noDepth,
            .out = if (self.entry.kind == .f32_to_bf16) .bf16 else .f32,
            .nan = .{ .stated = "exact SiOQ v0.9.8 HIP reference parity" },
            .tiles = .{ .{ .size = 1, .step = 1, .min = 1 }, .{ .size = 1, .step = 1, .min = 1 }, .{ .size = if (self.entry.kind == .f32_to_bf16) 0 else 128, .step = 128, .min = 128 } },
            .served = if (self.entry.kind == .f32_to_bf16) &cast_shapes else &dec_shapes,
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "exact int32/FP32 reference verified on CPU" },
        };
    }

    fn kernel(self: *Case) g.Kernel {
        return .{ .spec = self.spec(), .ctx = self, .vt = &vtable, .control = if (self.entry.fault == .none) null else .shapes };
    }

    fn freeHost(self: *Case) void {
        if (self.want_f32.len > 0) self.rig.a.free(self.want_f32);
        if (self.want_bf16.len > 0) self.rig.a.free(self.want_bf16);
        self.want_f32 = &.{};
        self.want_bf16 = &.{};
    }

    fn deinit(self: *Case) void {
        self.freeHost();
        self.rig.deinit();
    }

    pub fn prepare(self: *Case, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        self.freeHost();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        const n = shape.n;
        const k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed +% n *% 17 +% k);
        const rnd = prng.random();
        switch (self.entry.kind) {
            .hi6_dec, .hi6_unif_dec => {
                if (k == 0 or (k & 127) != 0) return false;
                const use_lut = self.entry.kind == .hi6_dec;
                const nb = k / 128;
                const lo_b = k / 2;
                const row_b = lo_b + k / 4;
                const act = try a.alloc(i8, k);
                defer a.free(act);
                const asc = try a.alloc(f32, nb);
                defer a.free(asc);
                const codes = try a.alloc(u8, n * row_b);
                defer a.free(codes);
                const hdr: usize = if (use_lut) 64 else 0;
                const sp = try a.alloc(u8, hdr + n * nb * 2);
                defer a.free(sp);
                var lut: [64]i8 = undefined;
                for (&lut, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i)) * 3 - 96);
                if (use_lut) for (lut, 0..) |v, i| {
                    sp[i] = @bitCast(v);
                };
                for (act) |*v| v.* = rnd.intRangeAtMost(i8, -32, 32);
                for (asc) |*v| v.* = 0.25;
                for (codes) |*v| v.* = rnd.int(u8);
                for (0..n * nb) |i| std.mem.writeInt(u16, sp[hdr + i * 2 ..][0..2], f32ToF16(0.125), .little);
                self.want_f32 = try a.alloc(f32, n);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const lo: u8 = (codes[col * row_b + kk / 2] >> @intCast((kk & 1) * 4)) & 0xF;
                            const hi: u8 = (codes[col * row_b + lo_b + kk / 4] >> @intCast((kk & 3) * 2)) & 0x3;
                            const w: i32 = if (use_lut) lut[lo | (hi << 4)] else (@as(i32, lo | (hi << 4)) - 32) * 4;
                            dot += @as(i32, act[kk]) * w;
                        }
                        const ws = f16ToF32(std.mem.readInt(u16, sp[hdr + (col * nb + kb) * 2 ..][0..2], .little));
                        acc += (@as(f32, @floatFromInt(dot)) * asc[kb]) * ws;
                    }
                    self.want_f32[col] = acc;
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(sp);
                self.out0 = try self.rig.output(n * 4);
                return true;
            },
            .hsq4_dec => {
                if (k == 0 or (k & 127) != 0) return false;
                const nb = k / 128;
                const act = try a.alloc(i8, k);
                defer a.free(act);
                const asc = [_]f32{0.25};
                const codes = try a.alloc(u8, n * (k / 2));
                defer a.free(codes);
                const sub_b = (k + 31) / 32;
                const hsc = try a.alloc(u8, n * 2 + n * sub_b);
                defer a.free(hsc);
                for (act) |*v| v.* = rnd.intRangeAtMost(i8, -24, 24);
                for (codes) |*v| v.* = rnd.int(u8);
                for (0..n) |col| std.mem.writeInt(u16, hsc[col * 2 ..][0..2], f32ToF16(0.125), .little);
                for (hsc[n * 2 ..]) |*v| v.* = rnd.int(u8);
                self.want_f32 = try a.alloc(f32, n);
                const eff_nb: usize = if (self.entry.fault == .drop_last_block and nb > 1) nb - 1 else nb;
                for (0..n) |col| {
                    var acc: f32 = 0.0;
                    for (0..eff_nb) |kb| {
                        var dot: i32 = 0;
                        for (0..128) |j| {
                            const kk = kb * 128 + j;
                            const cb = codes[col * (k / 2) + kk / 2];
                            const q4: u8 = if ((kk & 1) == 0) (cb & 0xF) else (cb >> 4);
                            const sb = hsc[n * 2 + col * sub_b + kk / 32];
                            const mg4: u8 = if (((kk / 16) & 1) == 0) (sb & 0xF) else (sb >> 4);
                            dot += @as(i32, act[kk]) * hsq4_tab[(@as(usize, mg4) << 4) | q4];
                        }
                        acc += @as(f32, @floatFromInt(dot)) * asc[0];
                    }
                    self.want_f32[col] = acc * 0.125;
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(act));
                self.in1 = try self.rig.input(std.mem.sliceAsBytes(&asc));
                self.in2 = try self.rig.input(codes);
                self.in3 = try self.rig.input(hsc);
                self.out0 = try self.rig.output(n * 4);
                return true;
            },
            .f32_to_bf16 => {
                const src = try a.alloc(f32, n);
                defer a.free(src);
                self.want_bf16 = try a.alloc(u16, n);
                for (src, self.want_bf16) |*x, *y| {
                    x.* = @as(f32, @floatFromInt(rnd.intRangeAtMost(i16, -200, 200))) * 0.125;
                    y.* = f32ToBf16(if (self.entry.fault == .bad_cast) x.* + 4.0 else x.*);
                }
                self.in0 = try self.rig.input(std.mem.sliceAsBytes(src));
                self.out0 = try self.rig.output(n * 2);
                return true;
            },
        }
    }

    pub fn run(self: *Case) !void {
        const n: u32 = @intCast(self.shape.n);
        const k: u32 = @intCast(self.shape.k);
        var args: hip.launch.Args = .{};
        switch (self.entry.kind) {
            .hi6_dec => {
                try args.add(self.in0);
                try args.add(self.in1);
                try args.add(self.in2);
                try args.add(self.in3);
                try args.add(self.out0);
                try args.add(@as(u32, 1));
                try args.add(n);
                try args.add(k);
                try hip.launch.launch(self.fn_hi6, .{ .grid = .{ .x = (n + 3) / 4 }, .block = .{ .x = 64 } }, self.rig.s, &args);
            },
            .hi6_unif_dec => {
                try args.add(self.in0);
                try args.add(self.in1);
                try args.add(self.in2);
                try args.add(self.in3);
                try args.add(self.out0);
                try args.add(@as(u32, 1));
                try args.add(n);
                try args.add(k);
                try hip.launch.launch(self.fn_unif, .{ .grid = .{ .x = (n + 3) / 4 }, .block = .{ .x = 128 } }, self.rig.s, &args);
            },
            .hsq4_dec => {
                try args.add(self.in0);
                try args.add(self.in1);
                try args.add(self.in2);
                try args.add(self.in3);
                try args.add(self.out0);
                try args.add(@as(u32, 1));
                try args.add(n);
                try args.add(k);
                try hip.launch.launch(self.fn_hsq4, .{ .grid = .{ .x = (n + 3) / 4 }, .block = .{ .x = 128 } }, self.rig.s, &args);
            },
            .f32_to_bf16 => {
                try args.add(self.in0);
                try args.add(self.out0);
                try args.add(n);
                try hip.launch.launch(self.fn_cast, .{ .grid = .{ .x = (n + 255) / 256 }, .block = .{ .x = 256 } }, self.rig.s, &args);
            },
        }
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Case) usize {
        return self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        if (self.entry.kind == .f32_to_bf16) {
            for (want, mag, self.want_bf16) |*w, *mg, v| {
                w.* = @floatCast(bf16ToF32(v));
                mg.* = @abs(w.*);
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
        if (self.entry.kind == .f32_to_bf16) {
            const raw = try self.rig.bytes(self.out0, self.want_bf16.len * 2);
            const got = std.mem.bytesAsSlice(u16, raw);
            for (got, self.want_bf16) |x, y| {
                if (x != y) return "hip f32_to_bf16 mismatch";
            }
            return null;
        }
        const raw = try self.rig.bytes(self.out0, self.want_f32.len * 4);
        const got = std.mem.bytesAsSlice(f32, raw);
        for (got, self.want_f32) |x, y| {
            if (!std.math.isFinite(x) or @abs(x - y) > @max(@as(f32, 1e-4), @abs(y) * 1e-5)) {
                return "hip sioq f32 output mismatch";
            }
        }
        return null;
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: @import("contract_entry.zig").Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    const bytes = hip.kernels.images[@backingInt(hip.kernels.Group.sioq_v098)];
    var mod = try hip.Module.load(&r, bytes);
    defer mod.unload();
    const fn_hi6 = try mod.function("tf_hip_sioq_hi6_lut64_decode_m1");
    const fn_unif = try mod.function("tf_hip_sioq_hi6_unif_decode_m1");
    const fn_hsq4 = try mod.function("tf_hip_sioq_hsq4_g16_decode_m1");
    const fn_cast = try mod.function("tf_hip_sioq_f32_to_bf16");
    var cases: [entries.len]Case = undefined;
    var list: [entries.len]g.Kernel = undefined;
    for (entries, &cases, &list) |e, *cs, *k| {
        cs.* = .{
            .rig = .{ .a = a, .r = &r, .s = s },
            .mod = &mod,
            .fn_hi6 = fn_hi6,
            .fn_unif = fn_unif,
            .fn_hsq4 = fn_hsq4,
            .fn_cast = fn_cast,
            .entry = e,
        };
        k.* = cs.kernel();
    }
    defer for (&cases) |*cs| cs.deinit();
    var t: g.Tally = .{};
    try g.runAll(a, &list, 0x5109, &t);
    return t;
}
