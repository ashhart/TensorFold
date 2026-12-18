//! route_rows' router logits under the contract: tf_route_logits against float64, its other row forms bit-equal.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const topk_k = @import("contract_route_topk.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const rr = cuda.route_rows;

pub const Kind = enum { logits, few, wide, slice, mid32, mid64, w1, eb2_k256, eb4_k128 };

/// One fp32 MMA chain over the inputs from zero.
fn chain(s: c.Shape) usize {
    return s.k / 16 + 16;
}

/// Flash Next's router: 2560 inputs, 512 experts and the shared one.
const fn_e = 513;
const fn_d = 2560;

/// RouteRows.logits' default up to 16 rows; E511/510/37 and K1040/2688 tails beside Flash Next's router.
const slice_served = [_]c.Shape{
    .{ .rows = 8, .n = fn_e, .k = fn_d },
    .{ .rows = 1, .n = fn_e, .k = fn_d },
    .{ .rows = 3, .n = fn_e, .k = fn_d },
    .{ .rows = 16, .n = fn_e, .k = fn_d },
    .{ .rows = 16, .n = 511, .k = fn_d },
    .{ .rows = 8, .n = 510, .k = 1040 },
    .{ .rows = 3, .n = 37, .k = 1040 },
    .{ .rows = 1, .n = 128, .k = 2688 },
};
/// RouteRows.logitsMid's 17 to 64 rows (no serving caller yet).
const mid32_served = [_]c.Shape{
    .{ .rows = 32, .n = fn_e, .k = fn_d },
    .{ .rows = 17, .n = fn_e, .k = fn_d },
    .{ .rows = 33, .n = fn_e, .k = fn_d },
    .{ .rows = 64, .n = fn_e, .k = fn_d },
    .{ .rows = 33, .n = 37, .k = 1040 },
    .{ .rows = 64, .n = 510, .k = 1040 },
    .{ .rows = 32, .n = 128, .k = 2688 },
};
/// RouteRows.logitsMid's 65 to 128 rows (no serving caller yet).
const mid64_served = [_]c.Shape{
    .{ .rows = 128, .n = fn_e, .k = fn_d },
    .{ .rows = 65, .n = fn_e, .k = fn_d },
    .{ .rows = 96, .n = 511, .k = fn_d },
    .{ .rows = 128, .n = 37, .k = 1040 },
    .{ .rows = 65, .n = 128, .k = 2688 },
};
/// 1-warp 8-expert weight-first PDL logits for small M on sm_121.
const w1_served = [_]c.Shape{
    .{ .rows = 1, .n = fn_e, .k = fn_d },
    .{ .rows = 8, .n = fn_e, .k = fn_d },
    .{ .rows = 16, .n = fn_e, .k = fn_d },
    .{ .rows = 32, .n = fn_e, .k = fn_d },
    .{ .rows = 8, .n = 37, .k = 1040 },
    .{ .rows = 16, .n = 128, .k = 2688 },
};
/// sm_121 decode logits (rows <= 8, 2 experts/CTA, 2 stages of 256, weight-first PDL).
const eb2_served = [_]c.Shape{
    .{ .rows = 1, .n = fn_e, .k = fn_d },
    .{ .rows = 3, .n = fn_e, .k = fn_d },
    .{ .rows = 8, .n = fn_e, .k = fn_d },
    .{ .rows = 8, .n = 257, .k = fn_d },
    .{ .rows = 3, .n = 37, .k = 1040 },
    .{ .rows = 1, .n = 128, .k = 2688 },
};
/// sm_121 verify/small-batch logits (rows 9..32, 4 experts/CTA, 3 stages of 128, weight-first PDL).
const eb4_served = [_]c.Shape{
    .{ .rows = 9, .n = fn_e, .k = fn_d },
    .{ .rows = 16, .n = fn_e, .k = fn_d },
    .{ .rows = 32, .n = fn_e, .k = fn_d },
    .{ .rows = 17, .n = 257, .k = fn_d },
    .{ .rows = 9, .n = 37, .k = 1040 },
    .{ .rows = 16, .n = 128, .k = 2688 },
};

/// A logits form bit-equal to tf_route_logits: its row, expert and K tiles (K in steps of 16) and served shapes.
fn replacement(name: []const u8, tile: [3]usize, served: []const c.Shape) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = chain,
        .out = .f32,
        .replaces = "tf_route_logits",
        .tiles = .{
            .{ .size = tile[0] },
            .{ .size = tile[1], .step = 1, .min = 1 },
            .{ .size = tile[2], .step = 16, .min = 16 },
        },
        .served = served,
    };
}

pub fn spec(kind: Kind) c.Spec {
    return switch (kind) {
        .logits => .{ .name = "cuda route_rows tf_route_logits", .accum = .f32, .depth = chain, .out = .f32, .tiles = .{ .{ .size = 16 }, .{ .size = 32, .step = 1, .min = 1 }, .{ .size = 128, .step = 16, .min = 16 } }, .served = &.{ .{ .rows = 32, .n = fn_e, .k = fn_d }, .{ .rows = 17, .n = fn_e, .k = fn_d }, .{ .rows = 63, .n = fn_e, .k = fn_d } } },
        .few => .{ .name = "cuda route_rows tf_route_logits_few", .accum = .f32, .depth = chain, .out = .f32, .replaces = "tf_route_logits", .tiles = .{ .{ .size = 16 }, .{ .size = 32, .step = 1, .min = 1 }, .{ .size = 256, .step = 16, .min = 16 } }, .served = &.{ .{ .rows = 16, .n = fn_e, .k = fn_d }, .{ .rows = 1, .n = fn_e, .k = fn_d } } },
        .wide => .{ .name = "cuda route_rows tf_route_logits_wide", .accum = .f32, .depth = chain, .out = .f32, .replaces = "tf_route_logits", .tiles = .{ .{ .size = 128 }, .{ .size = 64, .step = 1, .min = 1 }, .{ .size = 64, .step = 16, .min = 16 } }, .served = &.{ .{ .rows = 64, .n = fn_e, .k = fn_d }, .{ .rows = 300, .n = fn_e, .k = fn_d } } },
        .slice => replacement("cuda route_rows tf_route_logits_slice", .{ 8, 8, 256 }, &slice_served),
        .mid32 => replacement("cuda route_rows tf_route_logits_m32", .{ 32, 16, 512 }, &mid32_served),
        .mid64 => replacement("cuda route_rows tf_route_logits_m64", .{ 64, 16, 256 }, &mid64_served),
        .w1 => replacement("cuda route_rows tf_route_logits_w1", .{ 16, 8, 256 }, &w1_served),
        .eb2_k256 => replacement("cuda route_rows tf_route_logits_eb2_k256", .{ 16, 2, 256 }, &eb2_served),
        .eb4_k128 => replacement("cuda route_rows tf_route_logits_eb4_k128", .{ 16, 4, 128 }, &eb4_served),
    };
}

/// RouteRows' launch of one logits form for x [rows, k] (x_ld apart) and w [n, k], whatever the row count.
pub fn launchForm(
    r: *const rr.RouteRows,
    kind: Kind,
    s: cuda.Stream,
    x: u64,
    x_ld: usize,
    w: u64,
    out: u64,
    sh: c.Shape,
) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(@as(i32, @intCast(x_ld)));
    a.add(w);
    a.add(out);
    for ([_]usize{ sh.rows, sh.k, sh.n }) |v| a.add(@as(i32, @intCast(v)));
    const f = switch (kind) {
        .logits => r.logits_fn,
        .few => r.few_fn,
        .wide => r.wide_fn,
        .slice => r.slice_fn,
        .mid32 => r.mid32_fn,
        .mid64 => r.mid64_fn,
        .w1 => r.w1_fn,
        .eb2_k256 => r.eb2_k256_fn,
        .eb4_k128 => r.eb4_k128_fn,
    };
    const shared: u32 = switch (kind) {
        .logits => rr.many_shared,
        .few => rr.few_shared,
        .wide => rr.wide_shared,
        .slice => @intCast(rr.sliceShared(sh.rows, sh.k)),
        .mid32 => rr.mid32_shared,
        .mid64 => rr.mid64_shared,
        .w1 => rr.w1_shared,
        .eb2_k256 => rr.eb2_k256_shared,
        .eb4_k128 => rr.eb4_k128_shared,
    };
    const tm: usize = switch (kind) {
        .logits, .few, .w1, .eb2_k256, .eb4_k128 => 16,
        .wide => 128,
        .slice => 8,
        .mid32 => 32,
        .mid64 => 64,
    };
    const te: usize = switch (kind) {
        .logits, .few => 32,
        .wide => 64,
        .slice, .w1 => 8,
        .eb2_k256 => 2,
        .eb4_k128 => 4,
        .mid32, .mid64 => 16,
    };
    const threads: u32 = switch (kind) {
        .w1, .eb2_k256, .eb4_k128 => 32,
        .logits, .few, .slice => 128,
        .wide, .mid32, .mid64 => 256,
    };
    const row_blocks: u32 = @intCast((sh.rows + tm - 1) / tm);
    const expert_blocks: u32 = @intCast((sh.n + te - 1) / te);
    // wide's x walks the expert blocks, so a row tile's run together
    const grid: cuda.launch.Dim3 = if (kind == .wide)
        .{ .x = expert_blocks, .y = row_blocks }
    else
        .{ .x = row_blocks, .y = expert_blocks };
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads }, .shared = shared }, s, &a);
}

pub const Logits = struct {
    rig: rig_.Rig,
    kind: Kind,
    route: *const rr.RouteRows,
    d: ?Dense = null,
    x: u64 = 0,
    w: u64 = 0,
    base: u64 = 0,
    out: u64 = 0,

    pub fn deinit(self: *Logits) void {
        if (self.d) |d| d.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *Logits) g.Kernel {
        return .{ .spec = spec(self.kind), .ctx = self, .vt = &vt };
    }

    const vt = g.hooks(Logits);

    pub fn prepare(self: *Logits, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.d) |d| d.deinit();
        self.d = null;
        self.rig.reset();
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 16 != 0) return false;
        if (self.kind == .slice and rr.sliceShared(shape.rows, shape.k) > rr.slice_most) return false;
        const a = self.rig.gpu.gpa;
        const d = try Dense.init(a, shape, 1);
        self.d = d;
        d.fillX(fill, seed, 1);
        const w = try a.alloc(u16, shape.n * shape.k);
        defer a.free(w);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x726f7574);
        const rng = prng.random();
        const k = shape.k;
        for (0..shape.n) |j| for (0..k) |i| {
            // gate 4: integers mirrored into the second half, so fp32 sums are exact in any order
            const v: f32 = if (fill != .stress) (rng.float(f32) - 0.5) * 0.1 else if (i < k / 2) @floatFromInt(1 + rng.uintLessThan(u32, 7)) else -c.fromBf16(w[j * k + i - k / 2]);
            w[j * k + i] = c.toBf16(v);
            d.w[j * k + i] = c.fromBf16(w[j * k + i]);
        };
        self.x = try self.rig.input(std.mem.sliceAsBytes(d.x));
        self.w = try self.rig.input(std.mem.sliceAsBytes(w));
        self.out = try self.rig.output(shape.rows * shape.n * 4);
        if (self.kind != .logits) self.base = try self.rig.scratch(shape.rows * shape.n * 4);
        return true;
    }

    pub fn run(self: *Logits) !void {
        try self.launch(self.kind, self.out);
        try self.rig.s.synchronize();
    }

    fn launch(self: *Logits, kind: Kind, out: u64) !void {
        const sh = self.d.?.shape;
        try launchForm(self.route, kind, self.rig.s, self.x, sh.k, self.w, out, sh);
    }

    /// tf_route_logits on the same inputs.
    pub fn replaced(self: *Logits) ![]const u8 {
        if (self.kind == .logits) return error.NotAReplacement;
        try self.launch(.logits, self.base);
        return self.rig.bytes(self.base, self.count() * 4);
    }

    pub fn count(self: *Logits) usize {
        return self.d.?.outputs();
    }

    pub fn reference(self: *Logits, want: []f64, mag: []f64) !void {
        return self.d.?.reference(want, mag);
    }

    pub fn simulate(self: *Logits, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.d.?.simulate(acc, order, out);
    }
};

/// Every route_rows registration: the logits forms here, the top-k, EP and fused decode forms and their controls.
pub const Set = struct {
    route: ?rr.RouteRows = null,
    logits: [std.enums.values(Kind).len]Logits = undefined,
    topks: [topk_k.forms.len]topk_k.TopK = undefined,

    pub fn add(self: *Set, gpu: check.Gpu, s: cuda.Stream, kernels: *std.ArrayList(g.Kernel)) !void {
        self.route = try rr.RouteRows.load(gpu.d);
        const r = &self.route.?;
        const rig: rig_.Rig = .{ .gpu = gpu, .s = s };
        for (std.enums.values(Kind), &self.logits) |kind, *x| x.* = .{ .rig = rig, .kind = kind, .route = r };
        for (topk_k.forms, &self.topks) |f, *x| x.* = .{ .rig = rig, .form = f, .route = r };
        for (&self.logits) |*x| try kernels.append(gpu.gpa, x.kernel());
        for (&self.topks) |*x| try kernels.append(gpu.gpa, x.kernel());
    }

    pub fn deinit(self: *Set) void {
        const r = &(self.route orelse return);
        for (&self.logits) |*x| x.deinit();
        for (&self.topks) |*x| x.deinit();
        r.unload();
    }
};

test "each served route logits shape is one RouteRows.logits or logitsMid launches in that form" {
    const t = std.testing;
    for (std.enums.values(Kind)) |kind| for (spec(kind).served) |x| {
        try t.expect(x.rows > 0 and x.n > 0 and x.k % 16 == 0);
        const mid = x.rows > 16 and x.rows <= 128 and x.rows * x.n < rr.wide_from;
        switch (kind) {
            .slice => try t.expect(x.rows <= 16 and rr.sliceShared(x.rows, x.k) <= rr.slice_most),
            .mid32 => try t.expect(mid and x.rows <= 64),
            .mid64 => try t.expect(mid and x.rows > 64),
            .w1 => try t.expect(x.rows <= 32),
            .eb2_k256 => try t.expect(x.rows <= 8),
            .eb4_k128 => try t.expect(x.rows > 8 and x.rows <= 32),
            else => {},
        }
    };
    _ = &Set.add;
    _ = &Set.deinit;
    _ = &Logits.kernel;
    _ = @import("contract_route_topk.zig");
}
