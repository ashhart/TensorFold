//! Contract gates for mul1 4-bit prompt GEMMs (tf_exl3_prompt_gu_mul1, tf_exl3_prompt_down_mul1) with controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fmt = core.exl3_format;

const experts: usize = 4;
const slots: usize = 2;

fn randF16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2 - 1) * scale)));
}

fn fillPicks(rng: std.Random, rows: usize, pick: []i32) void {
    for (0..rows) |r| {
        const a = rng.uintLessThan(usize, experts);
        const b = (a + 1 + rng.uintLessThan(usize, experts - 1)) % experts;
        pick[r * slots] = @intCast(a);
        pick[r * slots + 1] = @intCast(b);
    }
}

fn matDepth(s: c.Shape) usize {
    return s.k + 64;
}

const down_served = [_]c.Shape{
    .{ .rows = 1, .n = 256, .k = 128 },
    .{ .rows = 4, .n = 512, .k = 256 },
    .{ .rows = 17, .n = 256, .k = 256 },
    .{ .rows = 33, .n = 512, .k = 128 },
};
const gu_served = [_]c.Shape{
    .{ .rows = 1, .n = 128, .k = 256 },
    .{ .rows = 4, .n = 256, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 512 },
    .{ .rows = 33, .n = 256, .k = 256 },
};

/// Mul1 4-bit prompt down (tf_exl3_prompt_down_mul1) against float64; control scales svh_d by 1.5x.
const PromptDown = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    router: cuda.grouped.Router,
    control: bool,
    shape: c.Shape = undefined,
    xd: []u16 = &.{},
    pick: []i32 = &.{},
    svh: []u16 = &.{},
    trellis: [experts][]i16 = @splat(&.{}),
    d_xd: u64 = 0,
    d_td: u64 = 0,
    d_svh: u64 = 0,
    d_pick: u64 = 0,
    plan: cuda.grouped.Plan = undefined,
    out: u64 = 0,

    fn deinit(self: *PromptDown) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *PromptDown) void {
        const a = self.rig.gpu.gpa;
        a.free(self.xd);
        a.free(self.pick);
        a.free(self.svh);
        for (&self.trellis) |*t| {
            a.free(t.*);
            t.* = &.{};
        }
        self.xd = &.{};
        self.pick = &.{};
        self.svh = &.{};
        self.rig.reset();
    }

    const vt = g.hooks(PromptDown);

    fn kernel(self: *PromptDown) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: tf_exl3_prompt_down_mul1 with svh_d scaled 1.5x" else "cuda exl3 prompt down tf_exl3_prompt_down_mul1 (4-bit mul1)",
                .accum = .f32,
                .depth = matDepth,
                .ops = 4,
                .out = .f32,
                .tiles = .{ .{ .size = 32 }, .{ .size = 256, .step = 256, .min = 256 }, .{ .size = 128, .step = 128, .min = 128 } },
                .served = &down_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "K sums of decoded fp16 weights: gate 4 proves fp16's overflow while fp32 stays within bound" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *PromptDown, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.n == 0 or shape.k % 128 != 0 or shape.n % 256 != 0) return false;
        self.drop();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x50d1);
        const rng = prng.random();
        const pairs = shape.rows * slots;
        self.xd = try a.alloc(u16, pairs * shape.k);
        self.pick = try a.alloc(i32, pairs);
        self.svh = try a.alloc(u16, experts * shape.n);
        fillPicks(rng, shape.rows, self.pick);
        if (fill == .stress) {
            @memset(self.svh, 0x3c00);
            @memset(self.xd, @bitCast(@as(f16, 4096.0)));
        } else {
            randF16(rng, self.svh, 1.0);
            randF16(rng, self.xd, 1.0);
            if (fill == .nonfinite and pairs > 3) {
                self.xd[shape.k + 3] = 0x7e00;
                self.xd[2 * shape.k + 5] = 0x7c00;
                self.xd[3 * shape.k + 9] = 0xfc00;
            }
        }
        const svh_dev = try a.dupe(u16, self.svh);
        defer a.free(svh_dev);
        if (self.control) for (svh_dev) |*v| {
            v.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatCast(@as(f16, @bitCast(v.*)))) * 1.5)));
        };
        var tp: [experts]u64 = undefined;
        const words = (shape.k / 16) * (shape.n / 16) * 8 * 8;
        for (&self.trellis, &tp) |*t, *p| {
            t.* = try a.alloc(i16, words);
            if (fill == .stress) {
                @memset(t.*, @bitCast(@as(u16, 0xffff)));
            } else {
                for (t.*) |*v| v.* = rng.int(i16);
            }
            p.* = try self.rig.input(std.mem.sliceAsBytes(t.*));
        }
        self.d_xd = try self.rig.input(std.mem.sliceAsBytes(self.xd));
        self.d_td = try self.rig.input(std.mem.sliceAsBytes(&tp));
        self.d_svh = try self.rig.input(std.mem.sliceAsBytes(svh_dev));
        self.d_pick = try self.rig.input(std.mem.sliceAsBytes(self.pick));
        const wide = pairs > cuda.grouped.small;
        self.plan = .{
            .members = try self.rig.scratch(pairs * 4),
            .items = try self.rig.scratch(cuda.grouped.maxItems(pairs, experts, cuda.exl3_experts.prompt.mul1_tile) * 12),
            .counts = try self.rig.scratch(8),
            .rank = try self.rig.scratch((if (wide) pairs else 1) * 4),
            .hist = try self.rig.scratch((if (wide) (pairs + 1023) / 1024 * experts else 1) * 4),
        };
        self.out = try self.rig.output(self.count() * 4);
        return true;
    }

    pub fn run(self: *PromptDown) !void {
        const pairs = self.shape.rows * slots;
        const tile = cuda.exl3_experts.prompt.mul1_tile;
        try self.router.route(self.rig.s, self.d_pick, pairs, experts, tile, self.plan);
        const items = cuda.grouped.maxItems(pairs, experts, tile);
        var args: cuda.Args = .{};
        inline for (.{ self.d_xd, self.d_td, self.plan.items, self.plan.counts, self.plan.members, self.d_svh, self.out, @as(i32, @intCast(self.shape.k)), @as(i32, @intCast(self.shape.n)), @as(i32, -1) }) |v| args.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.n / 256), .y = @intCast(items), .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *PromptDown) usize {
        return self.shape.rows * slots * self.shape.n;
    }

    fn outputs(self: *PromptDown, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const k = self.shape.k;
        const n = self.shape.n;
        const pairs = self.shape.rows * slots;
        var wq: [experts][]f16 = undefined;
        for (0..experts) |e| {
            wq[e] = try a.alloc(f16, k * n);
            fmt.unpack(.{ .halves = 8 }, .mul1, self.trellis[e], k / 16, n / 16, wq[e]);
        }
        defer for (wq) |w| a.free(w);
        const ypre = try a.alloc(f64, n);
        defer a.free(ypre);
        const s1 = try a.alloc(f64, n);
        defer a.free(s1);
        const t = try a.alloc(f64, k);
        defer a.free(t);
        for (0..pairs) |p| {
            const e: usize = @intCast(self.pick[p]);
            for (0..n) |j| {
                var abs: f64 = 0;
                for (0..k) |q| {
                    const xv: f64 = @floatCast(@as(f16, @bitCast(self.xd[p * k + q])));
                    t[q] = xv * @as(f64, @floatCast(wq[e][q * n + j]));
                    abs += @abs(t[q]);
                }
                var sum: f64 = 0;
                if (acc) |ac| {
                    sum = contract.rows.sumIn(ac, order, t);
                } else {
                    for (t) |v| sum += v;
                }
                ypre[j] = sum;
                s1[j] = abs;
            }
            fmt.rotate(ypre, 1, n, 1);
            for (0..n) |j| {
                const sc: f64 = @floatCast(@as(f16, @bitCast(self.svh[e * n + j])));
                out[p * n + j] = ypre[j] * sc;
                if (mag) |mg| {
                    var s: f64 = 0;
                    const b0 = j / 128 * 128;
                    for (b0..b0 + 128) |q| s += s1[q];
                    mg[p * n + j] = @abs(sc) * s / @sqrt(128.0);
                }
            }
        }
    }

    pub fn reference(self: *PromptDown, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *PromptDown, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

/// Mul1 4-bit prompt gate+up+SwiGLU (tf_exl3_prompt_gu_mul1) against float64; control swaps svh_g and svh_u.
const PromptGu = struct {
    rig: rig_.Rig,
    f: cuda.Function,
    router: cuda.grouped.Router,
    control: bool,
    shape: c.Shape = undefined,
    xg: []u16 = &.{},
    xu: []u16 = &.{},
    pick: []i32 = &.{},
    svh_g: []u16 = &.{},
    svh_u: []u16 = &.{},
    suh_d: []u16 = &.{},
    tg: [experts][]i16 = @splat(&.{}),
    tu: [experts][]i16 = @splat(&.{}),
    d_xg: u64 = 0,
    d_xu: u64 = 0,
    d_tg: u64 = 0,
    d_tu: u64 = 0,
    d_svh_g: u64 = 0,
    d_svh_u: u64 = 0,
    d_suh_d: u64 = 0,
    d_pick: u64 = 0,
    plan: cuda.grouped.Plan = undefined,
    out: u64 = 0,

    fn deinit(self: *PromptGu) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *PromptGu) void {
        const a = self.rig.gpu.gpa;
        a.free(self.xg);
        a.free(self.xu);
        a.free(self.pick);
        a.free(self.svh_g);
        a.free(self.svh_u);
        a.free(self.suh_d);
        for (&self.tg, &self.tu) |*g_, *u_| {
            a.free(g_.*);
            a.free(u_.*);
            g_.* = &.{};
            u_.* = &.{};
        }
        self.xg = &.{};
        self.xu = &.{};
        self.pick = &.{};
        self.svh_g = &.{};
        self.svh_u = &.{};
        self.suh_d = &.{};
        self.rig.reset();
    }

    const vt = g.hooks(PromptGu);

    fn kernel(self: *PromptGu) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.control) "control: tf_exl3_prompt_gu_mul1 with gate/up svh swapped" else "cuda exl3 prompt gate/up tf_exl3_prompt_gu_mul1 (4-bit mul1)",
                .accum = .f32,
                .depth = matDepth,
                .ops = 8,
                .out = .f16,
                .tiles = .{ .{ .size = 32 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 256, .step = 256, .min = 256 } },
                .served = &gu_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = "K sums of decoded fp16 weights inside fused SwiGLU: gate 4 proves fp16's overflow alone" },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.control) .shapes else null,
        };
    }

    pub fn prepare(self: *PromptGu, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.n == 0 or shape.k % 256 != 0 or shape.n % 128 != 0) return false;
        self.drop();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x90a1);
        const rng = prng.random();
        const pairs = shape.rows * slots;
        self.xg = try a.alloc(u16, pairs * shape.k);
        self.xu = try a.alloc(u16, pairs * shape.k);
        self.pick = try a.alloc(i32, pairs);
        self.svh_g = try a.alloc(u16, experts * shape.n);
        self.svh_u = try a.alloc(u16, experts * shape.n);
        self.suh_d = try a.alloc(u16, experts * shape.n);
        fillPicks(rng, shape.rows, self.pick);
        if (fill == .stress) {
            @memset(self.svh_g, @bitCast(@as(f16, 0.001953125))); // 2^-9 keeps post-scale gate small after fp32 sum
            @memset(self.svh_u, @bitCast(@as(f16, 0.001953125)));
            @memset(self.suh_d, 0x3c00);
            @memset(self.xg, @bitCast(@as(f16, 4096.0)));
            @memset(self.xu, @bitCast(@as(f16, 1.0)));
        } else {
            randF16(rng, self.svh_g, 0.25);
            randF16(rng, self.svh_u, 0.25);
            randF16(rng, self.suh_d, 0.5);
            randF16(rng, self.xg, 0.5);
            randF16(rng, self.xu, 0.5);
            if (fill == .nonfinite and pairs > 3) {
                self.xg[shape.k + 3] = 0x7e00;
                self.xg[2 * shape.k + 5] = 0x7c00;
                self.xu[3 * shape.k + 9] = 0xfc00;
            }
        }
        var tgp: [experts]u64 = undefined;
        var tup: [experts]u64 = undefined;
        const words = (shape.k / 16) * (shape.n / 16) * 8 * 8;
        for (&self.tg, &self.tu, &tgp, &tup) |*g_, *u_, *gp, *up| {
            g_.* = try a.alloc(i16, words);
            u_.* = try a.alloc(i16, words);
            if (fill == .stress) {
                @memset(g_.*, @bitCast(@as(u16, 0xffff)));
                @memset(u_.*, @bitCast(@as(u16, 0xffff)));
            } else {
                for (g_.*) |*v| v.* = rng.int(i16);
                for (u_.*) |*v| v.* = rng.int(i16);
            }
            gp.* = try self.rig.input(std.mem.sliceAsBytes(g_.*));
            up.* = try self.rig.input(std.mem.sliceAsBytes(u_.*));
        }
        self.d_xg = try self.rig.input(std.mem.sliceAsBytes(self.xg));
        self.d_xu = try self.rig.input(std.mem.sliceAsBytes(self.xu));
        self.d_tg = try self.rig.input(std.mem.sliceAsBytes(&tgp));
        self.d_tu = try self.rig.input(std.mem.sliceAsBytes(&tup));
        self.d_svh_g = try self.rig.input(std.mem.sliceAsBytes(self.svh_g));
        self.d_svh_u = try self.rig.input(std.mem.sliceAsBytes(self.svh_u));
        self.d_suh_d = try self.rig.input(std.mem.sliceAsBytes(self.suh_d));
        self.d_pick = try self.rig.input(std.mem.sliceAsBytes(self.pick));
        const wide = pairs > cuda.grouped.small;
        self.plan = .{
            .members = try self.rig.scratch(pairs * 4),
            .items = try self.rig.scratch(cuda.grouped.maxItems(pairs, experts, cuda.exl3_experts.prompt.mul1_tile) * 12),
            .counts = try self.rig.scratch(8),
            .rank = try self.rig.scratch((if (wide) pairs else 1) * 4),
            .hist = try self.rig.scratch((if (wide) (pairs + 1023) / 1024 * experts else 1) * 4),
        };
        self.out = try self.rig.output(self.count() * 2);
        return true;
    }

    pub fn run(self: *PromptGu) !void {
        const pairs = self.shape.rows * slots;
        const tile = cuda.exl3_experts.prompt.mul1_tile;
        try self.router.route(self.rig.s, self.d_pick, pairs, experts, tile, self.plan);
        const items = cuda.grouped.maxItems(pairs, experts, tile);
        const sg = if (self.control) self.d_svh_u else self.d_svh_g;
        const su = if (self.control) self.d_svh_g else self.d_svh_u;
        var args: cuda.Args = .{};
        inline for (.{ self.d_xg, self.d_xu, self.d_tg, self.d_tu, self.plan.items, self.plan.counts, self.plan.members, sg, su, self.d_suh_d, self.out, @as(i32, @intCast(self.shape.k)), @as(i32, @intCast(self.shape.n)), @as(i32, 1), @as(f32, 0.0), @as(i32, 1), @as(i32, -1) }) |v| args.add(v);
        try cuda.launch.launch(self.f, .{ .grid = .{ .x = @intCast(self.shape.n / 128), .y = @intCast(items), .z = 1 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn count(self: *PromptGu) usize {
        return self.shape.rows * slots * self.shape.n;
    }

    fn outputs(self: *PromptGu, out: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const a = self.rig.gpu.gpa;
        const k = self.shape.k;
        const n = self.shape.n;
        const pairs = self.shape.rows * slots;
        var wg: [experts][]f16 = undefined;
        var wu: [experts][]f16 = undefined;
        for (0..experts) |e| {
            wg[e] = try a.alloc(f16, k * n);
            wu[e] = try a.alloc(f16, k * n);
            fmt.unpack(.{ .halves = 8 }, .mul1, self.tg[e], k / 16, n / 16, wg[e]);
            fmt.unpack(.{ .halves = 8 }, .mul1, self.tu[e], k / 16, n / 16, wu[e]);
        }
        defer for (wg, wu) |g_, u_| {
            a.free(g_);
            a.free(u_);
        };
        const gpre = try a.alloc(f64, n);
        defer a.free(gpre);
        const upre = try a.alloc(f64, n);
        defer a.free(upre);
        const act = try a.alloc(f64, n);
        defer a.free(act);
        const s1 = try a.alloc(f64, n);
        defer a.free(s1);
        const tg = try a.alloc(f64, k);
        defer a.free(tg);
        const tu = try a.alloc(f64, k);
        defer a.free(tu);
        for (0..pairs) |p| {
            const e: usize = @intCast(self.pick[p]);
            for (0..n) |j| {
                for (0..k) |q| {
                    tg[q] = @as(f64, @floatCast(@as(f16, @bitCast(self.xg[p * k + q])))) * @as(f64, @floatCast(wg[e][q * n + j]));
                    tu[q] = @as(f64, @floatCast(@as(f16, @bitCast(self.xu[p * k + q])))) * @as(f64, @floatCast(wu[e][q * n + j]));
                }
                if (acc) |ac| {
                    gpre[j] = contract.rows.sumIn(ac, order, tg);
                    upre[j] = contract.rows.sumIn(ac, order, tu);
                } else {
                    var sg: f64 = 0;
                    var su: f64 = 0;
                    for (tg, tu) |gv, uv| {
                        sg += gv;
                        su += uv;
                    }
                    gpre[j] = sg;
                    upre[j] = su;
                }
            }
            fmt.rotate(gpre, 1, n, 1);
            fmt.rotate(upre, 1, n, 1);
            for (0..n) |j| {
                const gg = gpre[j] * @as(f64, @floatCast(@as(f16, @bitCast(self.svh_g[e * n + j]))));
                const uu = upre[j] * @as(f64, @floatCast(@as(f16, @bitCast(self.svh_u[e * n + j]))));
                const sd: f64 = @floatCast(@as(f16, @bitCast(self.suh_d[e * n + j])));
                const silu = gg / (1.0 + @exp(-gg));
                act[j] = silu * uu * sd;
                s1[j] = @abs(act[j]);
            }
            fmt.rotate(act, 1, n, 1);
            for (0..n) |j| {
                out[p * n + j] = act[j];
                if (mag) |mg| {
                    var s: f64 = 0;
                    const b0 = j / 128 * 128;
                    for (b0..b0 + 128) |q| s += s1[q];
                    mg[p * n + j] = s / @sqrt(128.0);
                }
            }
        }
    }

    pub fn reference(self: *PromptGu, want: []f64, mag: []f64) !void {
        return self.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(self: *PromptGu, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.outputs(out, null, acc, order);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    exl3_mod: cuda.Module,
    exp_mod: cuda.Module,
    down: [2]PromptDown,
    gu: [2]PromptGu,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.exl3_mod = try cuda.Module.load(gpu.d, cuda.kernels.exl3_experts);
        errdefer self.exl3_mod.unload();
        self.exp_mod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
        errdefer self.exp_mod.unload();
        const router = try cuda.grouped.Router.resolve(self.exp_mod);
        const f_down = try self.exl3_mod.function("tf_exl3_prompt_down_mul1");
        const f_gu = try self.exl3_mod.function("tf_exl3_prompt_gu_mul1");
        for (&self.down, [_]bool{ false, true }) |*d, ctl| d.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_down, .router = router, .control = ctl };
        for (&self.gu, [_]bool{ false, true }) |*u, ctl| u.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f_gu, .router = router, .control = ctl };
        errdefer self.deinitEntries();
        for (&self.down) |*d| try kernels.append(a, d.kernel());
        for (&self.gu) |*u| try kernels.append(a, u.kernel());
        return self;
    }

    fn deinitEntries(self: *Set) void {
        for (&self.down) |*d| d.deinit();
        for (&self.gu) |*u| u.deinit();
    }

    pub fn deinit(self: *Set) void {
        self.deinitEntries();
        self.exp_mod.unload();
        self.exl3_mod.unload();
        self.a.destroy(self);
    }
};
