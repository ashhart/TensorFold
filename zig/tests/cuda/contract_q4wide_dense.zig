//! Dense prompt tiles must match the scalar CUDA projection, including across 128-row views.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const c = core.contract.spec;
const g = core.contract.gates;
const wo = core.weight_only;
const fx = core.weight_only_contract;
const api = core.weight_only_cuda_adapter(wo, cuda);
const Rig = @import("contract_rig.zig").Rig;
const Gpu = @import("check.zig").Gpu;

const double_tail: c.Shape = .{ .rows = 129, .n = 35, .k = 384 };
const shapes = [_]c.Shape{
    .{ .rows = 5, .n = 9, .k = 384 },
    .{ .rows = 33, .n = 33, .k = 384 },
    .{ .rows = 31, .n = 9, .k = 128 },
    .{ .rows = 32, .n = 7, .k = 128 },
    .{ .rows = 33, .n = 8, .k = 128 },
    double_tail,
    .{ .rows = 512, .n = 32, .k = 2048 },
    .{ .rows = 1, .n = 4, .k = 8192 },
    .{ .rows = 1, .n = 8192, .k = 256 },
    .{ .rows = 8192, .n = 1, .k = 128 },
};

const Fault = enum { clean, omit_row, lane_order, split_group };
const controls = [_]struct { variant: fx.Variant, fault: Fault }{
    .{ .variant = .{ .format = .bf16 }, .fault = .omit_row },
    .{ .variant = .{ .format = .bf16 }, .fault = .lane_order },
    .{ .variant = .{ .format = .mlx4, .group = 128 }, .fault = .split_group },
};

pub const Suite = struct {
    mod: cuda.Module,
    dense: cuda.Function,
    baseline: *const api.Kernels,
    cases: [fx.variants.len + controls.len]Case,

    pub fn create(gpu: Gpu, stream: cuda.Stream, image: []const u8, baseline: *const api.Kernels, kernels: *std.ArrayList(g.Kernel)) !*Suite {
        const a = gpu.gpa;
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        self.mod = try cuda.Module.load(gpu.d, image);
        errdefer self.mod.unload();
        self.dense = try self.mod.function("tf_q4wide_dense");
        self.baseline = baseline;
        try kernels.ensureUnusedCapacity(a, self.cases.len);
        for (&self.cases, 0..) |*case, i| {
            const clean = i < fx.variants.len;
            case.* = .{
                .rig = .{ .gpu = gpu, .s = stream },
                .suite = self,
                .variant = if (clean) fx.variants[i] else controls[i - fx.variants.len].variant,
                .fault = if (clean) .clean else controls[i - fx.variants.len].fault,
            };
            kernels.appendAssumeCapacity(case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite) void {
        const a = self.cases[0].rig.gpu.gpa;
        self.cases[0].rig.s.synchronize() catch return;
        for (&self.cases) |*case| Case.release(case);
        self.mod.unload();
        a.destroy(self);
    }
};

fn step(v: fx.Variant) usize {
    return switch (v.format) {
        .mlx4, .mlx8 => @intCast(v.group),
        .nvfp4 => 16,
        else => 1,
    };
}

fn fixture(a: std.mem.Allocator, v: fx.Variant, s: c.Shape, fill: g.Fill, seed: u64) !fx.Fixture {
    // The shared layout validator sizes one baseline view. Only X grows across views.
    var f = try fx.Fixture.init(a, .{
        .rows = @intCast(@min(s.rows, wo.max_rows)),
        .n = @intCast(s.n),
        .k = @intCast(s.k),
        .format = v.format,
        .group = v.group,
        .scale_kind = v.scale_kind,
        .global_scale = if (fill == .random and (v.format == .fp8 or v.format == .nvfp4)) 0.0137 else 1,
    }, fill, seed);
    if (fill != .random) {
        if (s.rows > wo.max_rows) return error.DenseFixtureRows;
        return f;
    }
    f.p.rows = @intCast(s.rows);
    if (s.rows > wo.max_rows) f.x = try a.alloc(u16, s.rows * s.k);
    var prng = std.Random.DefaultPrng.init(seed ^ 0xaaf34211);
    const rng = prng.random();
    for (f.x) |*x| x.* = (rng.int(u16) & 0x83ff) | 0x3c00;
    switch (v.format) {
        .bf16, .f16 => for (0..f.weight.len / 2) |i| {
            const bits = (rng.int(u16) & 0x87ff) | 0x3800;
            std.mem.writeInt(u16, f.weight[2 * i ..][0..2], bits, .little);
        },
        .fp8 => for (f.weight) |*w| {
            w.* |= rng.int(u8) & 0x80;
        },
        .nvfp4 => for (f.scales) |*scale| {
            scale.* = rng.intRangeAtMost(u8, 1, 0x60);
        },
        .mlx4, .mlx8 => {
            const width: usize = if (v.scale_kind == .f32) 4 else 2;
            for (0..f.scales.len / width) |i| {
                f.scales[i * width] = rng.int(u8);
                f.biases[i * width] = rng.int(u8);
            }
        },
    }
    // With unit weights the low bit disappears inside lane zero before XOR or group addition.
    if (s.k == 384 and (v.format == .bf16 or (v.format == .mlx4 and v.group == 128 and v.scale_kind == .bf16))) {
        @memset(f.x[0..s.k], 0);
        f.x[0] = 0x4c00;
        f.x[1] = 0xcc00;
        f.x[if (v.format == .bf16) 32 else 64] = 0x3f80;
        if (v.format == .bf16) {
            for (0..s.k) |i| std.mem.writeInt(u16, f.weight[2 * i ..][0..2], 0x3f80, .little);
        } else {
            @memset(f.weight[0 .. s.k / 2], 0x11);
            for (0..s.k / 128) |i| std.mem.writeInt(u16, f.scales[2 * i ..][0..2], 0x3f80, .little);
            @memset(f.biases[0 .. 2 * (s.k / 128)], 0);
        }
    }
    return f;
}

const Case = struct {
    rig: Rig,
    suite: *Suite,
    variant: fx.Variant,
    fault: Fault,
    label: [96]u8 = undefined,
    arena: ?std.heap.ArenaAllocator = null,
    f: fx.Fixture = undefined,
    shape: c.Shape = undefined,
    stride: usize = undefined,
    inputs: [4]cuda.DeviceBuffer = undefined,
    out: u64 = undefined,
    base: cuda.DeviceBuffer = undefined,

    const vt = blk: {
        var hooks = g.hooks(Case);
        hooks.output = output;
        hooks.release = release;
        break :blk hooks;
    };

    fn depth(s: c.Shape) usize {
        return (s.k + 31) / 32 + 10;
    }

    fn served(self: *const Case) []const c.Shape {
        return switch (self.fault) {
            .clean => &shapes,
            .omit_row => &.{double_tail},
            .lane_order, .split_group => shapes[0..1],
        };
    }

    fn kernel(self: *Case) g.Kernel {
        const v = self.variant;
        const name = std.fmt.bufPrint(&self.label, "tf_q4wide_dense {t} g{d} {t} {t}", .{ v.format, v.group, v.scale_kind, self.fault }) catch unreachable;
        const k = step(v);
        const clean = self.fault == .clean;
        return .{
            .ctx = self,
            .vt = &vt,
            .control = if (clean) null else .shapes,
            .spec = .{
                .name = name,
                .replaces = "tf_qwen4_projection",
                .accum = .f32,
                .out = .bf16,
                .depth = depth,
                .tiles = if (!clean) @splat(.{}) else .{ .{ .size = 128 }, .{ .size = 32 }, .{ .size = @max(64, k), .step = k, .min = k } },
                .served = self.served(),
            },
        };
    }

    fn release(ctx: *anyopaque) void {
        const self: *Case = @ptrCast(@alignCast(ctx));
        self.rig.finishGates();
        if (self.arena) |*arena| arena.deinit();
        self.arena = null;
    }

    pub fn prepare(self: *Case, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (self.fault != .clean and !std.meta.eql(s, self.served()[0])) return false;
        const k = step(self.variant);
        if (s.rows == 0 or s.rows > 8192 or s.n == 0 or s.n > 8192 or s.k == 0 or s.k > 8192 or s.k % k != 0) return false;
        const r = &self.rig;
        r.reset();
        if (self.arena) |*arena| arena.deinit();
        self.arena = .init(r.gpu.gpa);
        self.f = try fixture(self.arena.?.allocator(), self.variant, s, fill, seed);
        self.shape = s;
        self.stride = s.n + @as(usize, if (s.rows == 512) 0 else 7);
        const f = self.f;
        for (&self.inputs, [_][]const u8{ std.mem.sliceAsBytes(f.x), f.weight, f.scales, f.biases }) |*buf, bytes|
            buf.* = .{ .d = r.gpu.d, .ptr = try r.input(bytes), .len = bytes.len };
        self.out = try r.output(2 * s.rows * self.stride);
        self.base = .{ .d = r.gpu.d, .ptr = try r.scratch(2 * self.count()), .len = 2 * self.count() };
        return true;
    }

    pub fn run(self: *Case) !void {
        const r = &self.rig;
        var p = self.f.p;
        var ptrs: [4]u64 = undefined;
        for (&ptrs, self.inputs) |*ptr, buf| ptr.* = buf.ptr;
        switch (self.fault) {
            .clean => {},
            .omit_row => p.rows -= 1,
            .lane_order => {
                const swapped = try self.arena.?.allocator().dupe(u16, self.f.x);
                std.mem.swap(u16, &swapped[1], &swapped[32]);
                ptrs[0] = try r.input(std.mem.sliceAsBytes(swapped));
            },
            .split_group => {
                p.group = 64;
                for ([_][]const u8{ self.f.scales, self.f.biases }, 2..) |table, index| {
                    const twice = try self.arena.?.allocator().alloc(u8, table.len * 2);
                    for (0..table.len / 2) |i| {
                        @memcpy(twice[4 * i ..][0..2], table[2 * i ..][0..2]);
                        @memcpy(twice[4 * i + 2 ..][0..2], table[2 * i ..][0..2]);
                    }
                    ptrs[index] = try r.input(twice);
                }
            },
        }
        var args: cuda.Args = .{};
        for (ptrs) |ptr| args.add(ptr);
        args.add(self.out);
        args.add(p);
        args.add(@as(c_int, @intCast(self.stride)));
        try cuda.launch.launch(self.suite.dense, .{
            .grid = .{ .x = @intCast((self.shape.n + 31) / 32), .y = @intCast((self.shape.rows + 127) / 128) },
            .block = .{ .x = 256 },
        }, r.s, &args);
        try r.s.synchronize();
    }

    fn output(ctx: *anyopaque) anyerror![]const u8 {
        const self: *Case = @ptrCast(@alignCast(ctx));
        _ = try self.rig.outputBytes();
        const bytes = try compact(self.rig.outs.items, self.shape, self.stride);
        switch (self.fault) {
            .clean => {},
            .omit_row => if (!std.mem.allEqual(u8, bytes[bytes.len - 2 * self.shape.n ..], 0xff)) return error.DenseTailControl,
            .lane_order, .split_group => if (c.read(.bf16, bytes, 0) != 1) return error.DenseOrderControl,
        }
        return bytes;
    }

    pub fn replaced(self: *Case) ![]const u8 {
        const s = self.shape;
        var row: usize = 0;
        while (row < s.rows) : (row += wo.max_rows) {
            var p = self.f.p;
            p.rows = @intCast(@min(s.rows - row, wo.max_rows));
            var views: [4]api.View = undefined;
            for (&views, &self.inputs) |*view, *buf| view.* = .{ .buffer = buf, .len = buf.len };
            views[0].offset = row * s.k * 2;
            views[0].len -= views[0].offset;
            const offset = row * s.n * 2;
            const dst: api.View = .{ .buffer = &self.base, .offset = offset, .len = self.base.len - offset };
            try self.suite.baseline.testEncode(self.rig.s, p, views[0], views[1], views[2], views[3], dst, .production, 0);
        }
        if (!try self.rig.intact()) return error.DenseGuard;
        const bytes = try self.rig.bytes(self.base.ptr, self.base.len);
        if (self.fault == .omit_row) {
            const end = bytes.len - 2 * s.n;
            if (!std.mem.eql(u8, self.rig.outs.items[0..end], bytes[0..end])) return error.DenseTailControl;
        } else if (self.fault != .clean and c.read(.bf16, bytes, 0) != 0) return error.DenseControlBaseline;
        return bytes;
    }

    pub fn count(self: *Case) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        self.f.reference(want, mag);
    }

    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const s = self.shape;
        const terms = try self.rig.gpu.gpa.alloc(f64, s.k);
        defer self.rig.gpu.gpa.free(terms);
        for (out, 0..) |*value, i| {
            for (terms, 0..) |*term, j|
                term.* = c.fromBf16(self.f.x[i / s.n * s.k + j]) * self.f.decoded(i % s.n, j).value;
            value.* = core.contract.rows.sumIn(acc, order, terms);
        }
    }
};

fn compact(bytes: []u8, s: c.Shape, stride: usize) ![]const u8 {
    if (stride == s.n) return bytes;
    const width = 2 * s.n;
    for (0..s.rows) |i| {
        const src = bytes[2 * stride * i ..][0 .. 2 * stride];
        if (!std.mem.allEqual(u8, src[width..], 0xff)) return error.DensePadding;
        if (i != 0) std.mem.copyForwards(u8, bytes[i * width ..][0..width], src[0..width]);
    }
    return bytes[0 .. s.rows * width];
}

test "q4wide dense registers each format with valid K edges and a byte oracle" {
    std.testing.refAllDecls(Suite);
    const a = std.testing.allocator;
    for (fx.variants) |v| {
        var case: Case = .{ .rig = undefined, .suite = undefined, .variant = v, .fault = .clean };
        const k = case.kernel();
        try std.testing.expectEqualStrings("tf_qwen4_projection", k.spec.replaces.?);
        try std.testing.expect(k.vt.replaced != null and k.vt.simulate != null);
        const list = try c.shapes(a, k.spec);
        defer a.free(list);
        for (list) |s| {
            try std.testing.expectEqual(0, s.k % step(v));
            try std.testing.expect(s.rows <= 8192 and s.n <= 8192 and s.k <= 8192);
        }
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const f = try fixture(arena.allocator(), v, double_tail, .random, 11);
        try std.testing.expectEqual(129 * 384, f.x.len);
        try std.testing.expect(!std.mem.eql(u16, f.x[0..384], f.x[128 * 384 ..]));
    }
}

test "q4wide dense rejects overwritten padding before compacting the next row" {
    const s: c.Shape = .{ .rows = 2, .n = 1, .k = 1 };
    var bytes = [_]u8{ 1, 2, 0xff, 0xff, 3, 4, 0xff, 0xff };
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, try compact(&bytes, s, 2));
    bytes = .{ 1, 2, 0xff, 0xff, 3, 4, 0xff, 0 };
    try std.testing.expectError(error.DensePadding, compact(&bytes, s, 2));
}

test "q4wide dense controls expose a missing row or a change from zero to one" {
    for (controls) |control| {
        var case: Case = .{ .rig = undefined, .suite = undefined, .variant = control.variant, .fault = control.fault };
        const k = case.kernel();
        try std.testing.expectEqual(g.Gate.shapes, k.control.?);
        if (control.fault == .omit_row) {
            try std.testing.expectEqual(129, k.spec.served[0].rows);
            continue;
        }
        var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
        defer arena.deinit();
        const f = try fixture(arena.allocator(), control.variant, k.spec.served[0], .random, 17);
        const j: usize = if (control.fault == .split_group) 64 else 32;
        const x = c.fromBf16(f.x[0]) * @as(f32, @floatCast(f.decoded(0, 0).value));
        const y = c.fromBf16(f.x[1]) * @as(f32, @floatCast(f.decoded(0, 1).value));
        const z = c.fromBf16(f.x[j]) * @as(f32, @floatCast(f.decoded(0, j).value));
        try std.testing.expectEqual(@as(f32, 0), (x + z) + y);
        try std.testing.expectEqual(@as(f32, 1), (x + y) + z);
    }
}

test "q4wide dense stress separates both low precision sums in each order" {
    const a = std.testing.allocator;
    for (fx.variants) |v| {
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const s: c.Shape = .{ .rows = 1, .n = 1, .k = 8192 };
        var case: Case = .{
            .rig = .{ .gpu = .{ .gpa = a, .d = undefined, .ctx = undefined, .io = undefined }, .s = undefined },
            .suite = undefined,
            .variant = v,
            .fault = .clean,
            .shape = s,
            .f = try fixture(arena.allocator(), v, s, .stress, 13),
        };
        var want: [1]f64 = undefined;
        var mag: [1]f64 = undefined;
        try case.reference(&want, &mag);
        try std.testing.expectEqual(@as(f64, 512), want[0]);
        for (std.enums.values(g.Order)) |order| {
            var got: [1]f64 = undefined;
            try case.simulate(.f32, order, &got);
            try std.testing.expectEqual(want[0], got[0]);
            for ([_]c.Accum{ .bf16, .f16 }) |low| {
                try case.simulate(low, order, &got);
                try std.testing.expect(!std.math.isFinite(got[0]) or @abs(want[0] - got[0]) >= 100 * c.boundExact(case.kernel().spec, want[0]));
            }
        }
    }
}
