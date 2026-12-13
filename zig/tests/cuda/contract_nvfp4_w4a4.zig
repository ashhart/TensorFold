//! Normal CUDA contracts for sm_120a W4A4 NVFP4 quantizer, SwiGLU gate-up, and FP32 down tiles with FACT128 checks.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check_ = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_nvfp4_w4a4_ref.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const fx = cuda.experts.Nvfp4Experts;
const grouped = cuda.grouped;
const w4 = cuda.nvfp4_w4a4;

pub const TileFault = enum { none, scale, skip };

const experts_count = 4;
const slots = 2;

const up_served = [_]c.Shape{
    .{ .rows = 32, .n = 64, .k = 64 },
    .{ .rows = 64, .n = 128, .k = 128 },
    .{ .rows = 130, .n = 256, .k = 256 },
};

const down_served = [_]c.Shape{
    .{ .rows = 32, .n = 64, .k = 64 },
    .{ .rows = 64, .n = 128, .k = 128 },
    .{ .rows = 130, .n = 256, .k = 256 },
};

fn depth(s: c.Shape) usize {
    return s.k / 16 + 16;
}

fn readOut(bytes: []const u8, idx: usize, epi: cuda.experts.Epi) f64 {
    return switch (epi) {
        .down_f32 => @as(f64, std.mem.bytesAsSlice(f32, bytes)[idx]),
        .up, .down_bf16 => @as(f64, c.fromBf16(std.mem.bytesAsSlice(u16, bytes)[idx])),
    };
}

pub const TileCase = struct {
    rig: rig_.Rig,
    arena: std.heap.ArenaAllocator,
    w4a4: *w4.W4a4,
    pred: *const fx,
    router: grouped.Router,
    epi: cuda.experts.Epi,
    fault: TileFault = .none,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    fill: g.Fill = .random,
    x: []u16 = &.{},
    x_deq: []f64 = &.{},
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    globals: [experts_count * 2]f32 = undefined,
    picks: []i32 = &.{},
    xd: u64 = 0,
    wd: u64 = 0,
    sd: u64 = 0,
    plan_w4: grouped.Plan = undefined,
    plan_pred: grouped.Plan = undefined,
    out: u64 = 0,
    base: u64 = 0,
    message: [160]u8 = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, w4a4: *w4.W4a4, pred: *const fx, router: grouped.Router, epi: cuda.experts.Epi, fault: TileFault) TileCase {
        return .{ .rig = .{ .gpu = gpu, .s = s }, .arena = .init(gpu.gpa), .w4a4 = w4a4, .pred = pred, .router = router, .epi = epi, .fault = fault };
    }

    pub fn deinit(self: *TileCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    const vt = g.hooks(TileCase);

    fn parts(self: *const TileCase) usize {
        return if (self.epi == .up) 2 else 1;
    }

    fn pairs(self: *const TileCase) usize {
        return self.shape.rows * slots;
    }

    fn xRows(self: *const TileCase) usize {
        return if (self.epi == .up) self.shape.rows else self.pairs();
    }

    fn rowOf(self: *const TileCase, pair: usize) usize {
        return if (self.epi == .up) pair / slots else pair;
    }

    fn elemBytes(self: *const TileCase) usize {
        return if (self.epi == .down_f32) 4 else 2;
    }

    pub fn kernel(self: *TileCase) g.Kernel {
        const name = switch (self.fault) {
            .scale => if (self.epi == .up) "control: CUDA nvfp4_w4a4 swiglu 2x global scale" else "control: CUDA nvfp4_w4a4 down_f32 2x global scale",
            .skip => "control: CUDA nvfp4_w4a4 down_f32 skips item",
            .none => if (self.epi == .up) "cuda nvfp4_w4a4 tf_nvfp4_w4a4_swiglu_sm120" else "cuda nvfp4_w4a4 tf_nvfp4_w4a4_down_f32_sm120",
        };
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .ops = if (self.epi == .up) 2 else 1,
                .out = if (self.epi == .down_f32) .f32 else .bf16,
                .served = if (self.epi == .up) &up_served else &down_served,
                .tiles = .{ .{ .size = 128, .min = 32 }, .{ .size = 64, .min = 32, .step = 32 }, .{ .size = 64, .min = 64, .step = 64 } },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.fault == .none) null else .shapes,
        };
    }

    fn codesOf(self: *const TileCase, e: usize, part: usize) []u8 {
        const per = self.shape.n * (self.shape.k / 2);
        return self.codes[(e * self.parts() + part) * per ..][0..per];
    }

    fn scalesOf(self: *const TileCase, e: usize, part: usize) []u8 {
        const per = self.shape.n * (self.shape.k / 16);
        return self.scales[(e * self.parts() + part) * per ..][0..per];
    }

    fn route(self: *TileCase, ids: u64, tile: usize, zeros: []const u8) !grouped.Plan {
        const blocks = (self.pairs() + 1023) / 1024;
        const p: grouped.Plan = .{
            .members = try self.rig.input(zeros[0 .. self.pairs() * 4]),
            .items = try self.rig.input(zeros[0 .. grouped.maxItems(self.pairs(), experts_count, tile) * 12]),
            .counts = try self.rig.input(zeros[0..8]),
            .rank = try self.rig.scratch(self.pairs() * 4),
            .hist = try self.rig.scratch(blocks * experts_count * 4),
        };
        try self.router.route(self.rig.s, ids, self.pairs(), experts_count, tile, p);
        return p;
    }

    pub fn prepare(self: *TileCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows < w4.min_rows or shape.n == 0 or shape.n % 32 != 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        if (fill == .nonfinite) return false;
        self.shape = shape;
        self.fill = fill;
        const a = self.arena.allocator();
        const n = shape.n;
        const k = shape.k;
        self.x = try a.alloc(u16, self.xRows() * k);
        self.x_deq = try a.alloc(f64, self.xRows() * k);
        self.codes = try a.alloc(u8, experts_count * self.parts() * n * (k / 2));
        self.scales = try a.alloc(u8, experts_count * self.parts() * n * (k / 16));
        self.picks = try a.alloc(i32, self.pairs());
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4a40);
        const rng = prng.random();
        for (self.picks, 0..) |*p, i| p.* = @intCast(if (i < experts_count) i else rng.uintLessThan(usize, experts_count));

        if (fill == .stress) {
            ref.fillW4a4Stress(self.x, self.codes, self.scales, self.globals[0 .. experts_count * self.parts()], self.xRows(), experts_count, self.parts(), n, k);
        } else {
            rng.bytes(self.codes);
            for (self.scales) |*s| s.* = 0x20 + rng.uintLessThan(u8, 0x28);
            for (self.globals[0 .. experts_count * self.parts()]) |*v| v.* = 0.01 + rng.float(f32) * 0.02;
            for (self.x) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 2.0);
        }

        // Precompute exact W4A4 quantized-then-dequantized activations for reference and simulation.
        const x_row = try a.alloc(f32, k);
        const q_codes = try a.alloc(u8, k / 2);
        const q_scales = try a.alloc(u8, k / 16);
        const scratch = try a.alloc(u32, k);
        for (0..self.xRows()) |r| {
            for (0..k) |kk| x_row[kk] = c.fromBf16(self.x[r * k + kk]);
            const inv_g = w4.reference.quantRow(x_row, q_codes, q_scales, scratch);
            ref.dequantRow(q_codes, q_scales, inv_g, k, self.x_deq[r * k ..][0..k]);
        }

        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const per = fx.bytes(1, n, k, self.parts()) / 4;
        const words = try a.alloc(u32, experts_count * per);
        for (0..experts_count) |e| {
            const o = words[e * per ..][0..per];
            if (self.parts() == 2)
                fx.packGateUp(o, .{ self.codesOf(e, 0), self.scalesOf(e, 0) }, .{ self.codesOf(e, 1), self.scalesOf(e, 1) }, n, k)
            else
                fx.packOne(o, self.codesOf(e, 0), self.scalesOf(e, 0), n, k);
        }
        self.wd = try self.rig.input(std.mem.sliceAsBytes(words));
        var g_upload = self.globals;
        if (self.fault == .scale) for (g_upload[0 .. experts_count * self.parts()]) |*v| {
            v.* *= 2.0;
        };
        self.sd = try self.rig.input(std.mem.sliceAsBytes(g_upload[0 .. experts_count * self.parts()]));
        const ids = try self.rig.input(std.mem.sliceAsBytes(self.picks));
        const zeros = try a.alloc(u8, @max(self.pairs() * 4, grouped.maxItems(self.pairs(), experts_count, 16) * 12, 8));
        @memset(zeros, 0);
        self.plan_w4 = try self.route(ids, w4.tile_rows, zeros);
        self.plan_pred = try self.route(ids, 16, zeros);
        try self.rig.s.synchronize();
        self.out = try self.rig.output(self.count() * self.elemBytes());
        self.base = try self.rig.scratch(self.count() * self.elemBytes());
        return true;
    }

    fn layer(self: *const TileCase) cuda.experts.Layer {
        return .{
            .dims = if (self.epi == .up) self.shape.k else self.shape.n,
            .width = if (self.epi == .up) self.shape.n else self.shape.k,
            .up = if (self.epi == .up) self.wd else 0,
            .up_scale = if (self.epi == .up) self.sd else 0,
            .down = if (self.epi == .down_f32) self.wd else 0,
            .down_scale = if (self.epi == .down_f32) self.sd else 0,
            .limit = 0.0,
        };
    }

    pub fn run(self: *TileCase) !void {
        const items = grouped.maxItems(self.pairs(), experts_count, w4.tile_rows);
        const skip: i32 = if (self.fault == .skip) 0 else -1;
        const in: cuda.experts.Rows = .{ .x = self.xd, .stride = self.shape.k, .slots = slots };
        try self.w4a4.run(self.rig.s, self.epi, in, self.layer(), self.plan_w4, self.out, items, skip, self.xRows());
        try self.rig.s.synchronize();
    }

    pub fn check(self: *TileCase, at: g.Gate) !?[]const u8 {
        if (at != .shapes or self.fill == .stress) return null;
        const pred_items = grouped.maxItems(self.pairs(), experts_count, 16);
        const in: cuda.experts.Rows = .{ .x = self.xd, .stride = self.shape.k, .slots = slots };
        try self.pred.run(self.rig.s, self.epi, in, self.layer(), self.plan_pred, self.base, pred_items, -1);
        const got_b = try self.rig.outputBytes();
        const pred_b = try self.rig.bytes(self.base, self.count() * self.elemBytes());
        var dot: f64 = 0;
        var na: f64 = 0;
        var nb: f64 = 0;
        for (0..self.count()) |i| {
            const gv = readOut(got_b, i, self.epi);
            const pv = readOut(pred_b, i, self.epi);
            if (!std.math.isFinite(gv)) return try std.fmt.bufPrint(&self.message, "nonfinite W4A4 output at [{d}]", .{i});
            dot += gv * pv;
            na += gv * gv;
            nb += pv * pv;
        }
        const cos = dot / (@sqrt(na * nb) + 1e-30);
        if (cos < 0.98) return try std.fmt.bufPrint(&self.message, "W4A4 vs predecessor Nvfp4Experts cosine {d:.5} below 0.98", .{cos});
        return null;
    }

    pub fn count(self: *TileCase) usize {
        return self.pairs() * self.shape.n;
    }

    fn terms(self: *const TileCase, pair: usize, part: usize, col: usize, out: []f64) void {
        const e: usize = @intCast(self.picks[pair]);
        const r = self.rowOf(pair);
        const k = self.shape.k;
        const cs = self.codesOf(e, part)[col * (k / 2) ..][0 .. k / 2];
        const ss = self.scalesOf(e, part)[col * (k / 16) ..][0 .. k / 16];
        const xv = self.x_deq[r * k ..][0..k];
        for (0..k / 16) |b| {
            const sf: f64 = w4.reference.e4m3(ss[b]);
            for (0..16) |j| {
                const byte = cs[b * 8 + j / 2];
                const nib: u32 = if (j & 1 == 0) byte & 0xF else byte >> 4;
                out[b * 16 + j] = xv[b * 16 + j] * @as(f64, w4.reference.e2m1Value(nib)) * sf;
            }
        }
    }

    fn epilogue(self: *const TileCase, pair: usize, s0: f64, s1: f64) f64 {
        const e: usize = @intCast(self.picks[pair]);
        if (self.epi == .down_f32) return s0 * @as(f64, self.globals[e]);
        const gs = @as(f64, w4.reference.bf16(@floatCast(s0 * @as(f64, self.globals[e * 2]))));
        const us = @as(f64, w4.reference.bf16(@floatCast(s1 * @as(f64, self.globals[e * 2 + 1]))));
        return @as(f64, w4.reference.bf16(@floatCast(@as(f64, w4.reference.bf16(@floatCast(ref.siluF64(gs)))) * us)));
    }

    pub fn reference(self: *TileCase, want: []f64, mag: []f64) !void {
        const a = self.arena.allocator();
        const t = try a.alloc(f64, self.shape.k);
        const n = self.shape.n;
        for (0..self.pairs()) |p| for (0..n) |j| {
            var s = [2]f64{ 0, 0 };
            var m = [2]f64{ 0, 0 };
            for (0..self.parts()) |part| {
                self.terms(p, part, j, t);
                for (t) |v| {
                    s[part] += v;
                    m[part] += @abs(v);
                }
            }
            const o = p * n + j;
            want[o] = self.epilogue(p, s[0], s[1]);
            const e: usize = @intCast(self.picks[p]);
            mag[o] = if (self.epi == .down_f32) @abs(self.globals[e]) * m[0] else @max(@abs(self.globals[e * 2]) * m[0], @abs(self.globals[e * 2 + 1]) * m[1]);
        };
    }

    pub fn simulate(self: *TileCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const a = self.arena.allocator();
        const t = try a.alloc(f64, self.shape.k);
        const n = self.shape.n;
        for (0..self.pairs()) |p| for (0..n) |j| {
            var s = [2]f64{ 0, 0 };
            for (0..self.parts()) |part| {
                self.terms(p, part, j, t);
                s[part] = core.contract.rows.sumIn(acc, order, t);
            }
            out[p * n + j] = if (!std.math.isFinite(s[0]) or (self.parts() == 2 and !std.math.isFinite(s[1]))) std.math.nan(f64) else self.epilogue(p, s[0], s[1]);
        };
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    active: bool = false,
    w4a4: w4.W4a4 = undefined,
    pred: fx = undefined,
    experts_mod: cuda.Module = undefined,
    quants: [2]ref.QuantCase = undefined,
    tiles: [5]TileCase = undefined,

    pub fn init(gpu: check_.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        if (try gpu.ctx.capability() < w4.min_capability or cuda.kernels.nvfp4_experts_w4a4_sm120.len == 0) return self;
        self.w4a4 = try w4.W4a4.load(gpu.d);
        errdefer self.w4a4.unload();
        self.pred = try fx.load(gpu.d, 170);
        errdefer self.pred.unload();
        self.experts_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.experts_mod.unload();
        const router = try grouped.Router.resolve(self.experts_mod);
        self.quants = .{ .init(gpu, s, self.w4a4.quant, .none), .init(gpu, s, self.w4a4.quant, .dropped_tail) };
        self.tiles = .{
            .init(gpu, s, &self.w4a4, &self.pred, router, .up, .none),
            .init(gpu, s, &self.w4a4, &self.pred, router, .down_f32, .none),
            .init(gpu, s, &self.w4a4, &self.pred, router, .up, .scale),
            .init(gpu, s, &self.w4a4, &self.pred, router, .down_f32, .scale),
            .init(gpu, s, &self.w4a4, &self.pred, router, .down_f32, .skip),
        };
        self.active = true;
        errdefer self.deinitCases();
        for (&self.quants) |*item| try kernels.append(a, item.kernel());
        for (&self.tiles) |*item| try kernels.append(a, item.kernel());
        return self;
    }

    fn deinitCases(self: *Set) void {
        for (&self.quants) |*item| item.deinit();
        for (&self.tiles) |*item| item.deinit();
    }

    pub fn deinit(self: *Set) void {
        if (self.active) {
            self.deinitCases();
            self.experts_mod.unload();
            self.pred.unload();
            self.w4a4.unload();
        }
        self.a.destroy(self);
    }
};

pub fn run(gpu: check_.Gpu) !void {
    try check_.expect(try gpu.ctx.capability() >= w4.min_capability, "nvfp4_w4a4 requires sm_120 or sm_121", .{});
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    const set = try Set.init(gpu, stream, gpu.gpa, &list);
    defer set.deinit();
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x57344134, &tally);
    std.debug.print("SUMMARY nvfp4_w4a4 gates 1-4: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{ tally.passed, tally.failed, tally.controls_red, tally.controls_missed });
    try check_.expect(tally.failed == 0 and tally.controls_missed == 0, "nvfp4_w4a4 contract failed", .{});
}
