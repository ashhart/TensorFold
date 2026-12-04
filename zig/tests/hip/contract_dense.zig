//! dense_gemm_block and wave32 dense_decode_wave under the contract on HIP: fp32 and BF16 out, byte-equal at m <= 4.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const Shape = hip.launches.dense.Shape;

pub const Mode = enum {
    block_f32,
    block_bf16,
    dec1_f32,
    dec1_bf16,
    dec4_f32,
    dec4_bf16,
    ctl_dec1_fold64,

    fn wide(m: Mode) bool {
        return m == .block_f32 or m == .dec1_f32 or m == .dec4_f32 or m == .ctl_dec1_fold64;
    }

    fn shape(m: Mode) Shape {
        return switch (m) {
            .block_f32, .block_bf16 => .dot2,
            .dec1_f32, .dec1_bf16, .ctl_dec1_fold64 => .dot2_dec1,
            .dec4_f32, .dec4_bf16 => .dot2_dec4,
        };
    }

    fn isParity(m: Mode) bool {
        return m == .dec1_f32 or m == .dec1_bf16 or m == .dec4_f32 or m == .dec4_bf16;
    }

    fn isControl(m: Mode) bool {
        return m == .ctl_dec1_fold64;
    }

    fn hasReplaces(m: Mode) bool {
        return m.isParity() or m.isControl();
    }

    fn name(m: Mode) []const u8 {
        return switch (m) {
            .block_f32 => "hip dense_gemm_block (bf16 weights, fp32 out)",
            .block_bf16 => "hip dense_gemm_block (bf16 weights, bf16 out)",
            .dec1_f32 => "hip dense_decode_wave<1> (bf16 weights, fp32 out)",
            .dec1_bf16 => "hip dense_decode_wave<1> (bf16 weights, bf16 out)",
            .dec4_f32 => "hip dense_decode_wave<4> (bf16 weights, fp32 out)",
            .dec4_bf16 => "hip dense_decode_wave<4> (bf16 weights, bf16 out)",
            .ctl_dec1_fold64 => "control: dense_decode_wave<1> folds every 64 K elements",
        };
    }
};

/// The kernel's own chain (launches/dense.zig): a group's dot2s, then one add a group into the accumulator.
fn depth(s: c.Shape) usize {
    return @FieldType(hip.Launcher, "dense").chain(s.k);
}

/// Qwen3-8B's projections as float64 runs them: 2,048-row passes, 12,288-wide gate/up, K to 12,288, both tile edges.
const served_block = [_]c.Shape{
    .{ .rows = 1, .n = 4096, .k = 4096 },
    .{ .rows = 7, .n = 1024, .k = 12288 },
    .{ .rows = 16, .n = 12288, .k = 4096 },
    .{ .rows = 129, .n = 130, .k = 4096 },
    .{ .rows = 300, .n = 256, .k = 4096 },
    .{ .rows = 2048, .n = 128, .k = 4096 },
};

const served_dec1 = [_]c.Shape{
    .{ .rows = 1, .n = 4096, .k = 4096 },
    .{ .rows = 1, .n = 12288, .k = 4096 },
    .{ .rows = 1, .n = 1024, .k = 4096 },
    .{ .rows = 1, .n = 4096, .k = 2048 },
    .{ .rows = 1, .n = 2048, .k = 512 },
    .{ .rows = 1, .n = 130, .k = 4096 },
    .{ .rows = 1, .n = 1024, .k = 12288 },
    .{ .rows = 1, .n = 33, .k = 256 },
};

const served_dec4 = [_]c.Shape{
    .{ .rows = 2, .n = 4096, .k = 4096 },
    .{ .rows = 4, .n = 12288, .k = 4096 },
    .{ .rows = 2, .n = 1024, .k = 4096 },
    .{ .rows = 2, .n = 4096, .k = 2048 },
    .{ .rows = 4, .n = 2048, .k = 512 },
    .{ .rows = 3, .n = 130, .k = 4096 },
    .{ .rows = 4, .n = 1024, .k = 12288 },
    .{ .rows = 4, .n = 33, .k = 256 },
};

pub fn spec(m: Mode) c.Spec {
    return .{
        .name = m.name(),
        .accum = .f32,
        .depth = depth,
        .out = if (m.wide()) .f32 else .bf16,
        .replaces = if (m.hasReplaces()) "dense_gemm_block<DotBF16, 8>" else null,
        .served = switch (m.shape()) {
            .dot2 => &served_block,
            .dot2_dec1 => &served_dec1,
            .dot2_dec4 => &served_dec4,
            else => unreachable,
        },
        .tiles = switch (m.shape()) {
            .dot2 => .{ .{ .size = 128 }, .{ .size = 128 }, .{ .size = 12288, .step = 128, .min = 128 } },
            .dot2_dec1, .dot2_dec4 => .{ .{}, .{ .size = 32 }, .{ .size = 1024, .step = 128, .min = 128 } },
            else => unreachable,
        },
    };
}

pub const DenseGemm = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    mode: Mode,
    planted: ?hip.Function = null,
    d: ?Dense = null,
    x: u64 = 0,
    w: u64 = 0,
    out: u64 = 0,
    out_ref: u64 = 0,

    pub fn init(
        a: std.mem.Allocator,
        rt: *const hip.Runtime,
        s: hip.Stream,
        l: *const hip.Launcher,
        mode: Mode,
    ) DenseGemm {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .mode = mode };
    }

    pub fn deinit(self: *DenseGemm) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    pub fn release(self: *DenseGemm) void {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
    }

    pub fn kernel(self: *DenseGemm) g.Kernel {
        return .{
            .spec = spec(self.mode),
            .ctx = self,
            .vt = &vt,
            .control = if (self.mode.isControl()) .shapes else null,
        };
    }

    const vt: g.VTable = blk: {
        var v = g.hooks(DenseGemm);
        v.release = releaseHook;
        break :blk v;
    };

    fn releaseHook(ctx: *anyopaque) void {
        const self: *DenseGemm = @ptrCast(@alignCast(ctx));
        self.release();
    }

    /// x from the dense family; W as BF16 in [-1, 1), or the stress fill's mirrored integers; FP16 builds serve none.
    pub fn prepare(self: *DenseGemm, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        self.release();
        const a = self.rig.a;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 1);
        const bits = try a.alloc(u16, d.w.len);
        defer a.free(bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xD3);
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
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.w = try self.rig.input(std.mem.sliceAsBytes(bits));
        const out_bytes = d.outputs() * @as(usize, if (self.mode.wide()) 4 else 2);
        self.out = try self.rig.output(out_bytes);
        self.out_ref = if (self.mode.hasReplaces()) try self.rig.scratch(out_bytes) else 0;
        return true;
    }

    fn launchShape(self: *DenseGemm, sh: Shape, dst: u64) !void {
        const s = self.d.?.shape;
        const out32: u64 = if (self.mode.wide()) dst else 0;
        const out16: u64 = if (self.mode.wide()) 0 else dst;
        try self.l.dense.gemmOn(
            self.l.r,
            .dot2,
            sh,
            self.x,
            self.w,
            out32,
            out16,
            @intCast(s.rows),
            @intCast(s.n),
            @intCast(s.k),
            self.rig.s.handle,
        );
        try self.rig.s.synchronize();
    }

    pub fn run(self: *DenseGemm) !void {
        if (self.planted) |f| {
            const s = self.d.?.shape;
            const out32: u64 = if (self.mode.wide()) self.out else 0;
            const out16: u64 = if (self.mode.wide()) 0 else self.out;
            try self.l.dense.gemmWith(
                self.l.r,
                f,
                self.mode.shape(),
                self.x,
                self.w,
                out32,
                out16,
                @intCast(s.rows),
                @intCast(s.n),
                @intCast(s.k),
                self.rig.s.handle,
            );
            try self.rig.s.synchronize();
            return;
        }
        try self.launchShape(self.mode.shape(), self.out);
    }

    pub fn replaced(self: *DenseGemm) ![]const u8 {
        try self.launchShape(.dot2, self.out_ref);
        return self.rig.bytes(self.out_ref, self.d.?.outputs() * @as(usize, if (self.mode.wide()) 4 else 2));
    }

    pub fn count(self: *DenseGemm) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *DenseGemm, want: []f64, mag: []f64) !void {
        try self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *DenseGemm, acc: c.Accum, order: g.Order, out: []f64) !void {
        try self.d.?.simulate(acc, order, out);
    }
};
