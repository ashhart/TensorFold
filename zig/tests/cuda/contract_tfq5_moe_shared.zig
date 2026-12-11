//! The TFQ5 MoE launches with a BF16 shared expert's blocks under the contract on CUDA: the side stream's bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const q = cuda.qmmf;
const sx = cuda.tfq5_shared;
const tf5 = cuda.tfq5;

const top: u32 = 8;
const stride: u32 = top + 1; // the routed picks and the shared slot, as Flash Next lays them out
const rule = "as the lane matmul and SwiGLU they replace give them: NaN and infinite inputs";

pub const Op = enum { gu, down };

fn noDepth(_: c.Shape) usize {
    return 0;
}

/// shape.rows token rows, shape.n outputs and shape.k inputs; Qwen4-35B-A3B's shared expert is 512 by 2,048.
pub fn spec(op: Op, control: bool) c.Spec {
    const names = [_][]const u8{ "cuda tfq5 moe shared gate / up tf_tfq5_moe_gu_swiglu_sx", "cuda tfq5 moe shared down tf_tfq5_moe_down_sx" };
    const faults = [_][]const u8{ "control: tfq5 moe shared gate / up at 1.5x the gate's scale", "control: tfq5 moe shared down at 1.5x its scale" };
    const i: usize = @backingInt(op);
    const gu = &[_]c.Shape{ .{ .rows = 1, .n = 512, .k = 2048 }, .{ .rows = 3, .n = 512, .k = 2048 }, .{ .rows = 24, .n = 512, .k = 2048 }, .{ .rows = 64, .n = 512, .k = 2048 } };
    const dn = &[_]c.Shape{ .{ .rows = 1, .n = 2048, .k = 512 }, .{ .rows = 3, .n = 2048, .k = 512 }, .{ .rows = 24, .n = 2048, .k = 512 }, .{ .rows = 64, .n = 2048, .k = 512 } };
    const n: c.Tile = if (op == .gu) .{ .size = 64, .step = 64, .min = 64 } else .{ .size = 128, .step = 128, .min = 128 };
    const k: c.Tile = if (op == .gu) .{ .size = 512, .step = 128, .min = 128 } else .{ .size = 64, .step = 64, .min = 64 };
    return .{
        .name = if (control) faults[i] else names[i],
        .accum = .none,
        .depth = noDepth,
        .out = if (op == .gu) .bf16 else .f32,
        .replaces = if (op == .gu) "BF16 lane matmul gate and up, then fn_shared_swiglu" else "tf_qmmf_shared16_half into the slot",
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 16, .step = 1, .min = 1 }, n, k },
        .served = if (op == .gu) gu else dn,
    };
}

/// One shared-in-MoE launch with every routed pick empty, and the shared expert's side-stream kernels it replaces.
pub const Case = struct {
    rig: rig_.Rig,
    op: Op,
    control: bool,
    f: sx.Fns,
    lane: *const q.Lane,
    swiglu: cuda.Function,
    shape: c.Shape = undefined,
    w: [2]q.Weight = undefined, // gate and up, or down
    x: u64 = 0,
    picks: u64 = 0,
    act: u64 = 0, // the routed fp32 activations (never written: no pick is live)
    ey: u64 = 0,
    out: u64 = 0,
    tmp: [2]u64 = .{ 0, 0 },
    part: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Case) void {
        self.rig.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.op, self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    fn dims(self: *Case) u32 {
        return @intCast(if (self.op == .gu) self.shape.k else self.shape.n);
    }

    fn width(self: *Case) u32 {
        return @intCast(if (self.op == .gu) self.shape.n else self.shape.k);
    }

    fn weight(self: *Case, rng: std.Random, n: usize, k: usize) !q.Weight {
        const a = self.rig.gpu.gpa;
        const w = try a.alloc(u16, n * k);
        defer a.free(w);
        for (w) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 0.2);
        const tiled = try a.alloc(u16, cuda.modelopt.padded(n) * k);
        defer a.free(tiled);
        q.packBf16(tiled, w, n, k);
        return cuda.modelopt.bf16Weight(try self.rig.input(std.mem.sliceAsBytes(tiled)), n, k);
    }

    fn shared(self: *Case) sx.Shared {
        const d = self.dims();
        const wd = self.width();
        const none = cuda.modelopt.bf16Weight(0, if (self.op == .gu) d else wd, if (self.op == .gu) wd else d);
        if (self.op == .gu) return .{ .gate = self.w[0], .up = self.w[1], .down = none, .act = self.out, .y = 0, .ldy = 0 };
        return .{ .gate = none, .up = none, .down = self.w[0], .act = self.x, .y = self.ey + top * d * 4, .ldy = stride * d };
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        const d = self.dims();
        const wd = self.width();
        if (d % 128 != 0 or wd % 64 != 0) return false;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.w[0] = try self.weight(rng, shape.n, shape.k);
        if (self.op == .gu) self.w[1] = try self.weight(rng, shape.n, shape.k);
        if (!sx.fits(self.shared(), shape.rows, d)) return false;
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (fill == .nonfinite) {
            x[3] = 0x7fc0;
            if (x.len > shape.k + 5) x[shape.k + 5] = 0x7f80;
            if (x.len > 2 * shape.k + 9) x[2 * shape.k + 9] = 0xff80;
        }
        const picks = try a.alloc(i32, shape.rows * stride);
        defer a.free(picks);
        @memset(picks, -1);
        const rig = &self.rig;
        self.x = try rig.input(std.mem.sliceAsBytes(x));
        self.picks = try rig.input(std.mem.sliceAsBytes(picks));
        self.act = try rig.scratch(shape.rows * top * 512 * 4);
        self.ey = try rig.scratch(shape.rows * stride * d * 4);
        self.out = try rig.output(self.count() * self.size());
        self.tmp = .{ try rig.scratch(shape.rows * shape.n * 2), try rig.scratch(shape.rows * shape.n * 2) };
        self.part = try rig.scratch(8 * shape.rows * shape.n * 4);
        self.base = try rig.scratch(self.count() * self.size());
        return true;
    }

    fn size(self: *Case) usize {
        return if (self.op == .gu) 2 else 4;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    /// No routed weights: every pick is empty, so the routed blocks only skip (gate/up) or zero their slot (down).
    fn layer(self: *Case) tf5.MoeLayer {
        return .{ .words = 0, .scales = 0, .su_sv = 0, .metas = 0, .lut_fp16 = 0, .dims = self.dims(), .inter = 512, .experts = 1 };
    }

    /// The served launchers on one chunk; a control runs them with the gate's or the down's scale at 1.5x.
    pub fn run(self: *Case) !void {
        const s = self.shape;
        const d = self.dims();
        var args = sx.args(self.shared(), self.x, s.k, s.rows, d);
        if (self.op == .gu) {
            if (self.control) args.gate_scale = 1.5;
            try sx.launchGu(self.f, self.rig.s, self.layer(), self.x, s.k, self.picks, stride, self.act, s.rows, top, .swiglu_plain, args);
            return self.rig.s.synchronize();
        }
        if (self.control) args.down_scale = 1.5;
        const poison: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.ey, .len = s.rows * stride * d * 4 };
        try poison.fill8(0xff, self.rig.s.handle);
        try sx.launchDown(self.f, self.rig.s, self.layer(), self.act, self.picks, stride, self.ey, stride, s.rows, top, args);
        const bytes = try self.rig.bytes(self.ey, s.rows * stride * d * 4);
        for (0..s.rows) |row| for (bytes[row * stride * d * 4 ..][0 .. top * d * 4]) |v| if (v != 0) return error.SharedDownLeftRoutedSlot;
        for (0..s.rows) |row| try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(
            self.out + row * d * 4,
            self.ey + (row * stride + top) * d * 4,
            d * 4,
            self.rig.s.handle,
        ), "cuMemcpyDtoDAsync");
        try self.rig.s.synchronize();
    }

    /// The side stream's kernels on the same inputs: lane gate and up, fn_shared_swiglu; or the strided down.
    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.shape;
        const l = self.lane.*;
        if (self.op == .down) {
            try cuda.qmmf_shared.matmulF32Strided(l, self.rig.s, self.x, s.k, s.rows, self.w[0], self.base, s.n);
            return self.rig.bytes(self.base, self.count() * 4);
        }
        try l.matmulOut(self.rig.s, self.x, s.k, s.rows, self.w[0], self.tmp[0], .bf16, self.part);
        try l.matmulOut(self.rig.s, self.x, s.k, s.rows, self.w[1], self.tmp[1], .bf16, self.part);
        var a: cuda.Args = .{};
        inline for (.{ self.tmp[0], self.tmp[1], self.base }) |v| a.add(v);
        a.add(@as(i32, @intCast(s.n)));
        try cuda.launch.launch(self.swiglu, .{ .grid = .{ .x = @intCast(s.rows), .y = @intCast((s.n + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &a);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    /// Gate 1: the replaced kernels' bytes, with some output non-finite: the planted values.
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from the side stream's", .{ at, got.len });
        const out: c.Elem = if (self.op == .gu) .bf16 else .f32;
        for (0..self.count()) |i| if (c.classOf(c.read(out, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    /// Never asked: a replacement's gates 1 and 3 compare bytes, and it declares no sums for gate 4.
    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.ReplacementHasNoFloat64Reference;
    }
};

/// Gate/up and down, then each at a 1.5x scale as its planted control.
pub const Set = struct {
    a: std.mem.Allocator,
    k5: tf5.Kernels,
    lane: q.Lane,
    hc: cuda.Module,
    tests: [4]Case,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.k5 = try tf5.Kernels.load(gpu.d);
        errdefer self.k5.unload();
        self.lane = try q.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
        errdefer self.lane.unload();
        self.hc = try cuda.Module.load(gpu.d, cuda.kernels.flashnext_hc);
        errdefer self.hc.unload();
        const f = try sx.Fns.init(self.k5.mod);
        const swiglu = try self.hc.function("fn_shared_swiglu");
        for (&self.tests, 0..) |*t, i| {
            const op: Op = if (i % 2 == 0) .gu else .down;
            t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .op = op, .control = i >= 2, .f = f, .lane = &self.lane, .swiglu = swiglu };
        }
        errdefer for (&self.tests) |*t| t.deinit();
        for (&self.tests) |*t| try list.append(a, t.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.tests) |*t| t.deinit();
        self.hc.unload();
        self.lane.unload();
        self.k5.unload();
        self.a.destroy(self);
    }
};
