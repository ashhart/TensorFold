//! Decode NVFP4 up/activation write-out: exact separate-launch bytes, row guards and planted controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const gpu_check = @import("check.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const nvfp4 = cuda.nvfp4;

fn noSums(_: c.Shape) usize {
    return 0;
}

const served = blk: {
    var shapes: [20]c.Shape = undefined;
    for (1..17) |m| shapes[m - 1] = .{ .rows = m, .n = 17408, .k = 5120 };
    for ([_][2]usize{ .{ 66, 64 }, .{ 126, 128 }, .{ 192, 320 }, .{ 448, 576 } }, 16..) |nk, i|
        shapes[i] = .{ .rows = 3, .n = nk[0], .k = nk[1] };
    break :blk shapes;
};
const rule = "every byte equals the separate QMMF up projection then tf_q35_mlp_act, including unwritten rows";
const Form = enum { served, device_rows, plain_up, full_rows };

/// One FP4 weight's host fixture: e2m1 codes, e4m3 block scales, packed as the loader packs them.
const Weight = struct {
    codes: []u8,
    scales: []u8,

    fn init(a: std.mem.Allocator, n: usize, k: usize) !Weight {
        return .{ .codes = try a.alloc(u8, n * k / 2), .scales = try a.alloc(u8, n * k / 16) };
    }

    fn deinit(w: Weight, a: std.mem.Allocator) void {
        a.free(w.codes);
        a.free(w.scales);
    }

    /// Random codes and scales: magnitudes 1/8 ... 4, all nibbles; `stress` every nibble -6 at the largest scale.
    fn fill(w: Weight, rng: std.Random, fill_: g.Fill) void {
        for (w.codes) |*q| q.* = if (fill_ == .stress) 0xEE else rng.int(u8);
        for (w.scales) |*s| s.* = if (fill_ == .stress) 0x7E else 0x20 + rng.uintLessThan(u8, 0x29);
        if (fill_ == .nonfinite) w.scales[w.scales.len / 3] = 0x7F; // a NaN block scale
    }

    fn upload(w: Weight, a: std.mem.Allocator, rig: *rig_.Rig, scale: f32, n: usize, k: usize) !cuda.qmmf.Weight {
        const words = try a.alloc(u32, nvfp4.padded(n) / 64 * (k / nvfp4.group) * 512);
        defer a.free(words);
        nvfp4.packWords(words, w.codes, n, k);
        const tiles = try a.alloc(u8, nvfp4.padded(n) * (k / 16));
        defer a.free(tiles);
        nvfp4.packScales(tiles, w.scales, n, k);
        return nvfp4.weight(try rig.input(std.mem.sliceAsBytes(words)), try rig.input(tiles), scale, n, k);
    }
};

/// Sums near 1 ... 10 at K 5120 for these codes and scales, so silu's every branch is reached.
const gate_scale: f32 = 0.0123;
const up_scale: f32 = 0.0071;

pub const Product = struct {
    rig: rig_.Rig,
    lane: cuda.qmmf.Lane,
    fused: cuda.Function,
    act: cuda.Function,
    form: Form = .served,
    gate: cuda.qmmf.Weight = undefined,
    up: cuda.qmmf.Weight = undefined,
    x: u64 = 0,
    rows_at: u64 = 0, // the device row count's table (P[2]), 0 for none
    rows: usize = 0,
    n: usize = 0,
    k: usize = 0,
    out: u64 = 0,
    base: [3]u64 = .{ 0, 0, 0 }, // the separate path's gate, up and act

    pub fn kernel(self: *Product) g.Kernel {
        const name = switch (self.form) {
            .served => "cuda qmmf FP4 decode up activation",
            .device_rows => "cuda qmmf FP4 decode up activation, device row count",
            .plain_up => "control: qmmf up without activation",
            .full_rows => "control: qmmf up activation ignoring device row count",
        };
        const control = self.form == .plain_up or self.form == .full_rows;
        return .{ .spec = .{
            .name = name,
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .replaces = if (control) null else "QMMF FP4 up product, then tf_q35_mlp_act",
            .nan = .{ .stated = rule },
            .served = &served,
        }, .ctx = self, .vt = &vt, .control = if (control) .shapes else null };
    }

    const vt = g.hooks(Product);

    pub fn deinit(self: *Product) void {
        self.rig.deinit();
    }

    pub fn prepare(self: *Product, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        if (shape.rows == 0 or shape.rows > 16 or shape.k % 64 != 0 or shape.n % 2 != 0) return false;
        const a = self.rig.gpu.gpa;
        self.rows = shape.rows;
        self.n = shape.n;
        self.k = shape.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try a.alloc(u16, shape.rows * shape.k);
        defer a.free(x);
        for (x, 0..) |*v, i| v.* = switch (fill) {
            .stress => c.toBf16(rng.float(f32) * 2.0e18 + 1.0e17),
            else => if (i % 29 == 0) 0 else c.toBf16(rng.float(f32) * 4 - 2),
        };
        if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, r| {
            if (r < shape.rows) x[r * shape.k + (r * 7 + 3) % shape.k] = c.toBf16(v);
        };
        const wg = try Weight.init(a, shape.n, shape.k);
        defer wg.deinit(a);
        const wu = try Weight.init(a, shape.n, shape.k);
        defer wu.deinit(a);
        wg.fill(rng, fill);
        wu.fill(rng, fill);
        self.x = try self.rig.input(std.mem.sliceAsBytes(x));
        self.gate = try cuda.qmmf.pinned(try wg.upload(a, &self.rig, gate_scale, shape.n, shape.k), 1);
        self.up = try cuda.qmmf.pinned(try wu.upload(a, &self.rig, up_scale, shape.n, shape.k), 1);
        if (!cuda.qmmf_act.eligible(self.lane, shape.rows, self.up)) return error.IneligibleFusedShape;
        self.rows_at = 0;
        if (self.form == .device_rows or self.form == .full_rows) {
            const table = [4]i32{ 0, 0, @intCast(shape.rows - 1), 0 }; // P[2]: fewer rows than the launch's
            self.rows_at = try self.rig.input(std.mem.sliceAsBytes(&table));
        }
        for (&self.base, [_]usize{ 2, 2, 2 }) |*b, size| b.* = try self.rig.scratch(shape.rows * shape.n * size);
        self.out = try self.rig.output(shape.rows * shape.n * 2);
        return true;
    }

    pub fn run(self: *Product) !void {
        try self.lane.matmulOut(self.rig.s, self.x, self.k, self.rows, self.gate, self.base[0], .bf16, 0);
        if (self.form == .plain_up) {
            try self.lane.matmulOut(self.rig.s, self.x, self.k, self.rows, self.up, self.out, .bf16, 0);
        } else try cuda.qmmf_act.launch(self.fused, self.lane, self.rig.s, self.x, self.k, self.rows, self.up, self.base[0], self.out, if (self.form == .full_rows) 0 else self.rows_at);
        try self.rig.s.synchronize();
    }

    /// The separate products and activation use the same inputs and output poison as the fused path.
    pub fn replaced(self: *Product) ![]const u8 {
        try self.separate();
        return self.rig.bytes(self.base[2], self.rows * self.n * 2);
    }

    fn separate(self: *Product) !void {
        const s = self.rig.s;
        try self.lane.matmulOut(s, self.x, self.k, self.rows, self.gate, self.base[0], .bf16, 0);
        try self.lane.matmulOut(s, self.x, self.k, self.rows, self.up, self.base[1], .bf16, 0);
        const act: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.base[2], .len = self.rows * self.n * 2 };
        try act.fill8(0xff, s.handle); // as rig.output() poisons: rows past a device count stay unwritten in both
        const total: c_longlong = @intCast(self.rows * self.n);
        var a: cuda.Args = .{};
        a.add(self.base[0]);
        a.add(self.base[1]);
        a.add(self.base[2]);
        a.add(total);
        a.add(self.rows_at);
        a.add(@as(c_int, @intCast(self.n)));
        a.add(@as(u64, 0));
        const blocks: u32 = @intCast((self.rows * self.n + 1023) / 1024);
        try cuda.launch.launch(self.act, .{ .grid = .{ .x = blocks, .y = 1, .z = 1 }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn check(self: *Product, _: g.Gate) !?[]const u8 {
        const got = try self.rig.gpu.gpa.dupe(u8, try self.rig.outputBytes());
        defer self.rig.gpu.gpa.free(got);
        const want = try self.replaced();
        return if (std.mem.eql(u8, got, want)) null else rule;
    }

    pub fn count(self: *Product) usize {
        return self.rows * self.n * 2;
    }

    pub fn reference(_: *Product, _: []f64, _: []f64) !void {}
};

/// The activation module and exact replacement/control registrations.
pub const Registrations = struct {
    mod: cuda.Module,
    items: [4]Product,

    pub fn init(gpu: gpu_check.Gpu, s: cuda.Stream, lane: cuda.qmmf.Lane) !Registrations {
        var mod = try cuda.Module.load(gpu.d, cuda.kernels.qwen35);
        errdefer mod.unload();
        const act = try mod.function("tf_q35_mlp_act");
        const fused = (try cuda.qmmf_act.load(lane.mod, true)) orelse return error.NoFusedUpKernel;
        var r: Registrations = .{ .mod = mod, .items = undefined };
        for (&r.items, std.enums.values(Form)) |*p, form| p.* = .{ .rig = .{ .gpu = gpu, .s = s }, .lane = lane, .fused = fused, .act = act, .form = form };
        return r;
    }

    pub fn deinit(self: *Registrations) void {
        for (&self.items) |*p| p.deinit();
        self.mod.unload();
    }

    pub fn append(self: *Registrations, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !void {
        for (&self.items) |*p| try kernels.append(a, p.kernel());
    }
};

/// The focused byte-equality contract also runs from the complete CUDA kernel contract.
pub fn run(gpu: gpu_check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    var registrations = try Registrations.init(gpu, s, lane);
    defer registrations.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(gpu.gpa);
    try registrations.append(gpu.gpa, &kernels);
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, kernels.items, 0x5719, &tally);
    std.debug.print("SUMMARY mlp_act_fused: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{
        tally.passed, tally.failed, tally.caught, tally.missed,
    });
    try gpu_check.expect(tally.problems() == 0, "mlp_act_fused contract: {d} failures", .{tally.problems()});
}

test "MLP activation contract: every decode row, tails and two planted controls are registered" {
    var product: Product = undefined;
    for (std.enums.values(Form)) |form| {
        product.form = form;
        const k = product.kernel();
        try std.testing.expectEqual(@as(usize, 20), k.spec.served.len);
        for (k.spec.served[0..16], 1..) |shape, m| try std.testing.expectEqual(m, shape.rows);
        try std.testing.expect(Product.vt.replaced != null and Product.vt.check != null);
        try std.testing.expectEqual(form == .plain_up or form == .full_rows, k.control != null);
    }
}
