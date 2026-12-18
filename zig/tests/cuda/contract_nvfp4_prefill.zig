//! Qwen sm_121 V2: production byte replacements, independent plain FP64 checks and real launch faults.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const c = core.contract.spec;
const g = core.contract.gates;
const Mm = @import("contract_mm.zig").Mm;
const OriginalPair = @import("contract_prompt_swiglu.zig").Product;
const Rig = @import("contract_rig.zig").Rig;
const v2 = cuda.nvfp4_prefill;
const Fault = enum { none, scale, tail };
const compact = [_]c.Shape{
    .{ .rows = 2048, .n = 192, .k = 256 }, .{ .rows = 2049, .n = 129, .k = 192 },
    .{ .rows = 129, .n = 257, .k = 576 },  .{ .rows = 257, .n = 128, .k = 1088 },
    .{ .rows = 129, .n = 64, .k = 5120 },  .{ .rows = 129, .n = 64, .k = 6144 },
    .{ .rows = 129, .n = 64, .k = 17408 },
};
const served = compact ++ [_]c.Shape{
    .{ .rows = 2048, .n = 1024, .k = 5120 },  .{ .rows = 2048, .n = 10240, .k = 5120 },
    .{ .rows = 2048, .n = 5120, .k = 6144 },  .{ .rows = 2048, .n = 17408, .k = 5120 },
    .{ .rows = 2048, .n = 5120, .k = 17408 },
};
const paired = [_]c.Shape{
    .{ .rows = 2048, .n = 17408, .k = 5120 }, .{ .rows = 129, .n = 384, .k = 576 },
    .{ .rows = 2049, .n = 256, .k = 192 },    .{ .rows = 257, .n = 128, .k = 1088 },
};
fn depth(s: c.Shape) usize {
    return s.k / 16 + 16;
}
fn noSums(_: c.Shape) usize {
    return 0;
}

pub const Product = struct {
    inner: Mm,
    rig: *Rig = undefined,
    set: v2.Set,
    fp64: bool = false,
    fault: Fault = .none,
    pub fn deinit(p: *Product) void {
        p.inner.deinit();
    }
    fn out(p: *const Product) cuda.qmmf.Out {
        return if (p.inner.kind == .prompt16_lean_f32) .f32 else .bf16;
    }
    pub fn kernel(p: *Product) g.Kernel {
        return .{ .spec = .{
            .name = if (p.fault == .scale) (if (p.out() == .f32) "control: NVFP4 prefill V2 FP32 scale" else "control: NVFP4 prefill V2 BF16 scale") else if (p.fault == .tail) (if (p.out() == .f32) "control: NVFP4 prefill V2 FP32 tail" else "control: NVFP4 prefill V2 BF16 tail") else if (p.fp64) (if (p.out() == .f32) "cuda NVFP4 prefill V2 FP32 FP64" else "cuda NVFP4 prefill V2 BF16 FP64") else if (p.out() == .f32) "cuda NVFP4 prefill V2 FP32 bytes" else "cuda NVFP4 prefill V2 BF16 bytes",
            .accum = .f32,
            .depth = depth,
            .ops = 2,
            .out = if (p.out() == .f32) .f32 else .bf16,
            .replaces = if (p.fp64) null else "production prompt_lean 128x256 ST3 on identical packed weights",
            .served = if (p.fp64 or p.fault != .none) &compact else &served,
            .tiles = .{ .{ .size = 64 }, .{ .size = 128 }, .{ .size = 128, .step = 64, .min = 64 } },
        }, .ctx = p, .vt = &vt, .control = if (p.fault == .none) null else .shapes };
    }
    const vt = g.hooks(Product);
    pub fn prepare(p: *Product, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig = &p.inner.rig;
        return p.inner.prepare(shape, fill, seed);
    }
    pub fn run(p: *Product) !void {
        const s = p.inner.d.?.shape;
        var w = p.inner.w4;
        if (p.fault == .scale) w.scale *= 2;
        const rows = if (p.fault == .tail) @max(s.rows - 1, 1) else s.rows;
        try v2.launch(p.set, p.rig.s, p.inner.x, s.k, rows, w, p.inner.out, p.out(), null);
        try p.rig.s.synchronize();
    }
    pub fn replaced(p: *Product) ![]const u8 {
        const s = p.inner.d.?.shape;
        try p.inner.prompt.?.matmulTile(p.rig.s, p.inner.x, s.k, s.rows, p.inner.w4, p.inner.base, p.out(), .lean);
        try p.rig.s.synchronize();
        return p.rig.bytes(p.inner.base, p.count() * c.size(p.kernel().spec.out));
    }
    pub fn count(p: *Product) usize {
        return p.inner.count();
    }
    pub fn reference(p: *Product, want: []f64, mag: []f64) !void {
        try p.inner.reference(want, mag);
    }
    pub fn simulate(p: *Product, acc: c.Accum, order: g.Order, result: []f64) !void {
        try p.inner.simulate(acc, order, result);
    }
    pub fn check(p: *Product, gate: g.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const bytes = try p.rig.gpu.gpa.dupe(u8, try p.rig.outputBytes());
        defer p.rig.gpu.gpa.free(bytes);
        if (!std.mem.eql(u8, bytes, try p.replaced())) return "nonfinite bytes differ from production prompt";
        return null;
    }
};

pub const Pair = struct {
    inner: OriginalPair,
    rig: *Rig = undefined,
    set: v2.Set,
    fault: Fault = .none,
    pub fn deinit(p: *Pair) void {
        p.inner.deinit();
    }
    pub fn kernel(p: *Pair) g.Kernel {
        return .{ .spec = .{
            .name = if (p.fault == .scale) "control: NVFP4 prefill V2 SwiGLU scale" else if (p.fault == .tail) "control: NVFP4 prefill V2 SwiGLU tail" else if (p.inner.form == .device_rows) "cuda NVFP4 prefill V2 SwiGLU device rows" else "cuda NVFP4 prefill V2 SwiGLU bytes",
            .accum = .none,
            .depth = noSums,
            .out = .raw,
            .replaces = "production paired prompt_lean 128x256 ST3",
            .nan = .{ .stated = "all bytes equal production pair, including NaN payloads and unwritten device-count rows" },
            .served = &paired,
        }, .ctx = p, .vt = &vt, .control = if (p.fault == .none) null else .shapes };
    }
    const vt = g.hooks(Pair);
    pub fn prepare(p: *Pair, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig = &p.inner.rig;
        const form = p.inner.form;
        p.inner.form = .served;
        defer p.inner.form = form;
        if (!try p.inner.prepare(shape, fill, seed)) return false;
        if (form == .device_rows) {
            const table = [4]i32{ 0, 0, @intCast(shape.rows - @min(shape.rows / 2, 37)), 0 };
            p.inner.rows_at = try p.rig.input(std.mem.sliceAsBytes(&table));
        }
        return true;
    }
    pub fn run(p: *Pair) !void {
        var gate = p.inner.gate;
        if (p.fault == .scale) gate.scale *= 2;
        const m = if (p.fault == .tail) @max(p.inner.rows - 1, 1) else p.inner.rows;
        try v2.launch(p.set, p.rig.s, p.inner.x, p.inner.k, m, gate, p.inner.out, .bf16, .{ .w = p.inner.up, .rows = p.inner.rows_at });
        try p.rig.s.synchronize();
    }
    pub fn replaced(p: *Pair) ![]const u8 {
        const buf: cuda.DeviceBuffer = .{ .d = p.rig.gpu.d, .ptr = p.inner.base[2], .len = p.count() };
        try buf.fill8(0xff, p.rig.s.handle);
        try p.inner.prompt.swiglu(p.rig.s, p.inner.x, p.inner.k, p.inner.rows, p.inner.gate, p.inner.up, buf.ptr, p.inner.rows_at);
        try p.rig.s.synchronize();
        return p.rig.bytes(buf.ptr, p.count());
    }
    pub fn check(p: *Pair, _: g.Gate) !?[]const u8 {
        const bytes = try p.rig.gpu.gpa.dupe(u8, try p.rig.outputBytes());
        defer p.rig.gpu.gpa.free(bytes);
        return if (std.mem.eql(u8, bytes, try p.replaced())) null else "paired bytes differ from production prompt";
    }
    pub fn count(p: *Pair) usize {
        return p.inner.count();
    }
    pub fn reference(_: *Pair, _: []f64, _: []f64) !void {}
};

pub const Registrations = struct {
    products: [8]Product = undefined,
    pairs: [4]Pair = undefined,
    active: bool = false,
    pub fn init(gpu: check.Gpu, stream: cuda.Stream, prompt: *const cuda.nvfp4.Prompt) !Registrations {
        var regs: Registrations = .{};
        const set = (try v2.loadOn(prompt, true, false)) orelse return regs;
        for (&regs.products, 0..) |*p, i| p.* = .{
            .inner = .{ .rig = .{ .gpu = gpu, .s = stream }, .kind = if (i % 2 == 0) .prompt16_lean else .prompt16_lean_f32, .sm = 121, .prompt = prompt },
            .set = set,
            .fp64 = i >= 2 and i < 4,
            .fault = if (i >= 6) .tail else if (i >= 4) .scale else .none,
        };
        for (&regs.pairs, 0..) |*p, i| p.* = .{
            .inner = .{ .rig = .{ .gpu = gpu, .s = stream }, .prompt = prompt, .act = undefined, .form = if (i == 1) .device_rows else .served },
            .set = set,
            .fault = if (i == 3) .tail else if (i == 2) .scale else .none,
        };
        regs.active = true;
        return regs;
    }
    pub fn deinit(r: *Registrations) void {
        if (!r.active) return;
        for (&r.products) |*p| p.deinit();
        for (&r.pairs) |*p| p.deinit();
    }
    pub fn append(r: *Registrations, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        if (!r.active) return;
        for (&r.products) |*p| try list.append(a, p.kernel());
        for (&r.pairs) |*p| try list.append(a, p.kernel());
    }
};

pub fn suite(gpu: check.Gpu) !void {
    if (try gpu.ctx.capability() == 121) try run(gpu);
}

pub fn run(gpu: check.Gpu) !void {
    try check.expect(try gpu.ctx.capability() == 121, "NVFP4 prefill V2 requires sm_121", .{});
    var stream = try cuda.Stream.init(gpu.d, false);
    defer stream.deinit();
    var prompt = try cuda.nvfp4.Prompt.load(gpu.d);
    defer prompt.unload();
    var regs = try Registrations.init(gpu, stream, &prompt);
    defer regs.deinit();
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(gpu.gpa);
    try regs.append(gpu.gpa, &list);
    var tally: g.Tally = .{};
    try g.runAll(gpu.gpa, list.items, 0x514e5632, &tally);
    std.debug.print("SUMMARY NVFP4 prefill V2 gates1-4: {d} pass, {d} fail; {d} controls red, {d} missed\n", .{ tally.passed, tally.failed, tally.caught, tally.missed });
    try check.expect(tally.problems() == 0, "NVFP4 prefill V2 gates failed", .{});
}

test "NVFP4 prefill: real gate hooks and asymmetric served/control coverage compile without a GPU" {
    _ = g.hooks(Product);
    _ = g.hooks(Pair);
    var p: Product = undefined;
    p.inner.kind = .prompt16_lean;
    p.fp64 = false;
    p.fault = .none;
    const s = p.kernel().spec;
    try std.testing.expect(s.replaces != null);
    try std.testing.expectEqual(@as(usize, 12), s.served.len);
    try std.testing.expectEqual(@as(usize, 2048), s.served[0].rows);
    try std.testing.expectEqual(@as(usize, 129), s.served[1].n);
    for ([_]Fault{ .scale, .tail }) |fault| {
        p.fault = fault;
        try std.testing.expectEqual(@as(?g.Gate, .shapes), p.kernel().control);
        try std.testing.expect(p.kernel().spec.replaces != null);
    }
}
