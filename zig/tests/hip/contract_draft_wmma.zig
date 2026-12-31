//! gfx12 BF16 WMMA DFlash2 drafter kernels under the contract: all 10 BF16 GEMM tiles and cross-m bit-invariance.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const Profile = @import("contract_entry.zig").Profile;

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const draft = hip.launches.draft;

pub const GemmTile = enum {
    t16x64,
    t32x32_k128,
    t32x32_k256,
    t64x64,
    t64x64_k128,
    t128x64,
    t128x64_k128,
    t128x128,
    t16x16_wk8,
    t32x16_wk8,
    dispatch,
    ctl_shifted,
};

fn gemmDepth(s: c.Shape) usize {
    return s.k + 16;
}

const dispatch_shapes = [_]c.Shape{
    .{ .rows = 16, .n = 256, .k = 256 },  .{ .rows = 160, .n = 256, .k = 256 },
    .{ .rows = 16, .n = 256, .k = 2048 }, .{ .rows = 16, .n = 576, .k = 256 },
    .{ .rows = 32, .n = 576, .k = 256 },  .{ .rows = 32, .n = 576, .k = 128 },
    .{ .rows = 64, .n = 576, .k = 128 },  .{ .rows = 160, .n = 576, .k = 128 },
    .{ .rows = 32, .n = 576, .k = 192 },  .{ .rows = 64, .n = 576, .k = 192 },
    .{ .rows = 128, .n = 576, .k = 192 }, .{ .rows = 193, .n = 4096, .k = 64 },
};
const s_16x64 = [_]c.Shape{ .{ .rows = 16, .n = 64, .k = 192 }, .{ .rows = 16, .n = 64, .k = 2048 } };
const s_32x32_k128 = [_]c.Shape{ .{ .rows = 32, .n = 64, .k = 128 }, .{ .rows = 32, .n = 64, .k = 2048 } };
const s_32x32_k256 = [_]c.Shape{ .{ .rows = 32, .n = 64, .k = 256 }, .{ .rows = 32, .n = 64, .k = 2048 } };
const s_64x64 = [_]c.Shape{ .{ .rows = 64, .n = 64, .k = 192 }, .{ .rows = 64, .n = 64, .k = 2048 } };
const s_64x64_k128 = [_]c.Shape{ .{ .rows = 64, .n = 64, .k = 128 }, .{ .rows = 64, .n = 64, .k = 2048 } };
const s_128x64 = [_]c.Shape{ .{ .rows = 128, .n = 64, .k = 192 }, .{ .rows = 16, .n = 64, .k = 2048 } };
const s_128x64_k128 = [_]c.Shape{ .{ .rows = 130, .n = 64, .k = 128 }, .{ .rows = 16, .n = 64, .k = 2048 } };
const s_128x128 = [_]c.Shape{ .{ .rows = 129, .n = 130, .k = 128 }, .{ .rows = 16, .n = 128, .k = 2048 } };
const s_16x16_wk8 = [_]c.Shape{ .{ .rows = 16, .n = 64, .k = 192 }, .{ .rows = 16, .n = 64, .k = 2048 } };
const s_32x16_wk8 = [_]c.Shape{ .{ .rows = 33, .n = 64, .k = 192 }, .{ .rows = 32, .n = 64, .k = 2048 } };
const s_ctl = [_]c.Shape{.{ .rows = 16, .n = 64, .k = 256 }};
const inv_shapes = [_]c.Shape{
    .{ .rows = 129, .n = 256, .k = 256 }, .{ .rows = 129, .n = 576, .k = 128 },
    .{ .rows = 129, .n = 576, .k = 256 }, .{ .rows = 129, .n = 576, .k = 192 },
    .{ .rows = 193, .n = 4096, .k = 64 },
};

fn tileMeta(t: GemmTile) struct { name: []const u8, bm: usize, bn: usize, thr: u32, k_step: usize, served: []const c.Shape } {
    return switch (t) {
        .t16x64 => .{ .name = "hip tf_draft_bf16_gemm_16x64", .bm = 16, .bn = 64, .thr = 128, .k_step = 64, .served = &s_16x64 },
        .t32x32_k128 => .{ .name = "hip tf_draft_bf16_gemm_32x32_k128", .bm = 32, .bn = 32, .thr = 128, .k_step = 128, .served = &s_32x32_k128 },
        .t32x32_k256 => .{ .name = "hip tf_draft_bf16_gemm_32x32_k256", .bm = 32, .bn = 32, .thr = 128, .k_step = 256, .served = &s_32x32_k256 },
        .t64x64 => .{ .name = "hip tf_draft_bf16_gemm_64x64", .bm = 64, .bn = 64, .thr = 128, .k_step = 64, .served = &s_64x64 },
        .t64x64_k128 => .{ .name = "hip tf_draft_bf16_gemm_64x64_k128", .bm = 64, .bn = 64, .thr = 256, .k_step = 128, .served = &s_64x64_k128 },
        .t128x64 => .{ .name = "hip tf_draft_bf16_gemm_128x64", .bm = 128, .bn = 64, .thr = 256, .k_step = 64, .served = &s_128x64 },
        .t128x64_k128 => .{ .name = "hip tf_draft_bf16_gemm_128x64_k128", .bm = 128, .bn = 64, .thr = 256, .k_step = 128, .served = &s_128x64_k128 },
        .t128x128 => .{ .name = "hip tf_draft_bf16_gemm_128x128", .bm = 128, .bn = 128, .thr = 256, .k_step = 64, .served = &s_128x128 },
        .t16x16_wk8 => .{ .name = "hip tf_draft_bf16_gemm_16x16_wk8", .bm = 16, .bn = 16, .thr = 256, .k_step = 64, .served = &s_16x16_wk8 },
        .t32x16_wk8 => .{ .name = "hip tf_draft_bf16_gemm_32x16_wk8", .bm = 32, .bn = 16, .thr = 256, .k_step = 64, .served = &s_32x16_wk8 },
        .dispatch => .{ .name = "hip draft bf16Gemm dispatch (all 10 tiles)", .bm = 16, .bn = 16, .thr = 256, .k_step = 64, .served = &dispatch_shapes },
        .ctl_shifted => .{ .name = "control: tf_draft_bf16_gemm reads x one row late", .bm = 16, .bn = 16, .thr = 256, .k_step = 64, .served = &s_ctl },
    };
}

pub fn gemmSpec(t: GemmTile) c.Spec {
    const m = tileMeta(t);
    return .{
        .name = m.name,
        .accum = .f32,
        .depth = gemmDepth,
        .out = .bf16,
        .served = m.served,
    };
}

pub const GemmCase = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    tile: GemmTile,
    d: ?Dense = null,
    x: u64 = 0,
    w: u64 = 0,
    out: u64 = 0,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, tile: GemmTile) GemmCase {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .tile = tile };
    }

    pub fn deinit(self: *GemmCase) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *GemmCase) g.Kernel {
        const ctl: ?g.Gate = if (self.tile == .ctl_shifted) .shapes else null;
        return .{ .spec = gemmSpec(self.tile), .ctx = self, .vt = &vt, .control = ctl };
    }

    const vt = g.hooks(GemmCase);

    pub fn prepare(self: *GemmCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const meta = tileMeta(self.tile);
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % meta.k_step != 0) return false;
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        const a = self.rig.a;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 1);
        const bits = try a.alloc(u16, d.w.len);
        defer a.free(bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xD7);
        const rng = prng.random();
        const k = shape.k;
        for (bits) |*b| b.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .stress) for (0..shape.n) |j| for (0..k / 2) |i| {
            const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 7));
            bits[j * k + i] = c.toBf16(v);
            bits[j * k + k / 2 + i] = c.toBf16(-v);
        };
        if (fill == .nonfinite and shape.n > 5) {
            bits[1 * k + k / 4] = c.toBf16(std.math.nan(f32));
            bits[5 * k] = c.toBf16(std.math.inf(f32));
        }
        for (d.w, bits) |*w, b| w.* = c.fromBf16(b);
        if (self.tile == .ctl_shifted) {
            const pad = try a.alloc(u16, (shape.rows + 1) * k);
            defer a.free(pad);
            @memcpy(pad[0 .. shape.rows * k], d.x);
            @memcpy(pad[shape.rows * k ..], d.x[0..k]);
            self.x = try self.rig.input(std.mem.sliceAsBytes(pad));
        } else {
            self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        }
        self.w = try self.rig.input(std.mem.sliceAsBytes(bits));
        self.out = try self.rig.output(d.outputs() * 2);
        return true;
    }

    pub fn run(self: *GemmCase) !void {
        const s = self.d.?.shape;
        const st = self.rig.s.handle;
        if (self.tile == .dispatch or self.tile == .ctl_shifted) {
            const x_ptr = self.x + @as(u64, @intFromBool(self.tile == .ctl_shifted)) * s.k * 2;
            try draft.bf16Gemm(self.l, x_ptr, self.w, self.out, s.rows, s.n, s.k, st);
            return self.rig.s.synchronize();
        }
        const meta = tileMeta(self.tile);
        const f = switch (self.tile) {
            .t16x64 => self.l.draft.bf16_gemm_16x64,
            .t32x32_k128 => self.l.draft.bf16_gemm_32x32_k128,
            .t32x32_k256 => self.l.draft.bf16_gemm_32x32_k256,
            .t64x64 => self.l.draft.bf16_gemm_64x64,
            .t64x64_k128 => self.l.draft.bf16_gemm_64x64_k128,
            .t128x64 => self.l.draft.bf16_gemm_128x64,
            .t128x64_k128 => self.l.draft.bf16_gemm_128x64_k128,
            .t128x128 => self.l.draft.bf16_gemm_128x128,
            .t16x16_wk8 => self.l.draft.bf16_gemm_16x16_wk8,
            .t32x16_wk8 => self.l.draft.bf16_gemm_32x16_wk8,
            .dispatch, .ctl_shifted => unreachable,
        };
        var a: hip.launch.Args = .{};
        try a.add(draft.Bf16GemmArgs{ .x = self.x, .words = self.w, .out16 = self.out, .m = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.k) });
        const gx: u32 = @intCast((s.n + meta.bn - 1) / meta.bn);
        const gy: u32 = @intCast((s.rows + meta.bm - 1) / meta.bm);
        try hip.launch.launch(f, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = meta.thr } }, self.rig.s, &a);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *GemmCase) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *GemmCase, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *GemmCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

pub const BatchInvCase = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    shape: c.Shape = undefined,
    x: u64 = 0,
    w: u64 = 0,
    outs: [5]u64 = @splat(0),
    ms: [5]usize = .{ 1, 16, 17, 33, 129 },
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher) BatchInvCase {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l };
    }
    pub fn deinit(self: *BatchInvCase) void {
        self.rig.deinit();
    }
    pub fn kernel(self: *BatchInvCase) g.Kernel {
        const sp: c.Spec = .{ .name = "hip draft bf16Gemm cross-m bit-invariance", .accum = .none, .depth = gemmDepth, .out = .raw, .nan = .{ .stated = "every prefix row is bit-identical across m = 1, 16, 17, 33, max_m" }, .served = &inv_shapes };
        return .{ .spec = sp, .ctx = self, .vt = &vt };
    }
    const vt = blk: {
        var v = g.hooks(BatchInvCase);
        v.simulate = null;
        break :blk v;
    };
    pub fn prepare(self: *BatchInvCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        self.rig.reset();
        self.shape = shape;
        self.ms = .{ 1, @min(16, shape.rows), @min(17, shape.rows), @min(33, shape.rows), shape.rows };
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xB3);
        const rng = prng.random();
        const x_b = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x_b);
        for (x_b) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) x_b[3] = c.toBf16(std.math.nan(f32));
        const w_b = try a.alloc(u16, shape.n * shape.k);
        defer a.free(w_b);
        for (w_b) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x_b));
        self.w = try self.rig.input(std.mem.sliceAsBytes(w_b));
        for (&self.outs, self.ms) |*o, m| o.* = try self.rig.output(m * shape.n * 2);
        return true;
    }
    pub fn run(self: *BatchInvCase) !void {
        for (self.outs, self.ms) |o, m| try draft.bf16Gemm(self.l, self.x, self.w, o, m, self.shape.n, self.shape.k, self.rig.s.handle);
        try self.rig.s.synchronize();
    }
    pub fn count(_: *BatchInvCase) usize {
        return 1;
    }
    pub fn reference(_: *BatchInvCase, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }
    pub fn check(self: *BatchInvCase, _: g.Gate) !?[]const u8 {
        const ref = try self.rig.a.dupe(u8, try self.rig.bytes(self.outs[4], self.ms[4] * self.shape.n * 2));
        defer self.rig.a.free(ref);
        for (0..4) |idx| {
            const m = self.ms[idx];
            const got = try self.rig.bytes(self.outs[idx], m * self.shape.n * 2);
            if (!std.mem.eql(u8, got, ref[0..got.len])) {
                return try std.fmt.bufPrint(&self.msg, "m={d} differs from m={d} for n={d} k={d}", .{ m, self.ms[4], self.shape.n, self.shape.k });
            }
        }
        return null;
    }
};

pub fn run(a: std.mem.Allocator, _: std.Io, _: Profile) anyerror!g.Tally {
    var r = try hip.Runtime.open();
    defer r.close();
    var ctx = try hip.Context.init(&r, 0);
    defer ctx.deinit();
    var s = try hip.Stream.init(&r);
    defer s.deinit();
    var l = try hip.Launcher.load(&r, .{ .products = .{ .gfx12 = true } }, hip.kernels.images);
    defer l.unload();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    const gemm_tiles = comptime std.enums.values(GemmTile);
    var gemms: [gemm_tiles.len]GemmCase = undefined;
    for (&gemms, gemm_tiles) |*x, t| x.* = .init(a, &r, s, &l, t);
    defer for (&gemms) |*x| x.deinit();
    for (&gemms) |*x| try kernels.append(a, x.kernel());
    var inv = BatchInvCase.init(a, &r, s, &l);
    defer inv.deinit();
    try kernels.append(a, inv.kernel());
    var tally: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &tally);
    return tally;
}

test "draft_wmma contract specs cover all 10 bf16 tiles and dispatch" {
    for (std.enums.values(GemmTile)) |t| try std.testing.expect(gemmSpec(t).served.len > 0);
}
