//! Hy4-flash lossless BF16 kernels (`bf16_ops.metal`) under the Metal contract + planted controls.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const h = @import("metal_hy4.zig");
const exp = @import("metal_hy4_bf16_experts.zig");

const c = contract.spec;
const g = contract.gates;

const EmbedArgs = extern struct { rows: u32, hidden: u32, vocab: u32 };
const GemmArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };

pub const Fault = struct { token: []const u8, drops: []const u8, gate: g.Gate, edit: h.fl.Edit };

const f_embed: Fault = .{
    .token = "bad-embed",
    .drops = "last vocab id zeroed",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_bf16_embed", .from = "(id < a.vocab)", .to = "(id + 1u < a.vocab)" },
};
const f_engram: Fault = .{
    .token = "bad-engram",
    .drops = "row offset drops column index",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_bf16_engram_gather", .from = "table[row * 96ul + i]", .to = "table[row * 96ul]" },
};
const f_swiglu: Fault = .{
    .token = "bad-swiglu",
    .drops = "SwiGLU clamp omitted",
    .gate = .shapes,
    .edit = .{ .kernel = "hy4_bf16_swiglu", .from = "if (limit > 0.0f)", .to = "if (false && limit > 0.0f)" },
};
const f_down_sums: Fault = .{
    .token = "bad-down-sums",
    .drops = "down dot summed in fp16",
    .gate = .sums,
    .edit = .{ .kernel = "tf_hy4_bf16_experts_down", .from = "acc[r] += dot(w0, x0) + dot(w1, x1);", .to = "acc[r] = float(half(acc[r] + dot(w0, x0) + dot(w1, x1)));" },
};
const f_nax_gemm: Fault = .{
    .token = "bad-nax-gemm",
    .drops = "last K tile skipped",
    .gate = .shapes,
    .edit = .{ .kernel = "hy4_bf16_nax_gemm_body", .from = "for (uint k0 = 0u; k0 < a.k; k0 += 64u)", .to = "for (uint k0 = 0u; k0 + 64u < a.k; k0 += 64u)" },
};
const f_nax_up: Fault = .{
    .token = "bad-nax-up",
    .drops = "NAX up SwiGLU clamp omitted",
    .gate = .shapes,
    .edit = .{ .kernel = "hy4_bf16_swiglu", .from = "if (limit > 0.0f)", .to = "if (false && limit > 0.0f)" },
};
const f_nax_down: Fault = .{
    .token = "bad-nax-down",
    .drops = "NAX down skips last K tile",
    .gate = .shapes,
    .edit = .{ .kernel = "tf_hy4_bf16_nax_experts_down", .from = "for (uint k0 = 0u; k0 < a.inner; k0 += 64u)", .to = "for (uint k0 = 0u; k0 + 64u < a.inner; k0 += 64u)" },
};

const all_faults = [_]Fault{ f_embed, f_engram, f_swiglu, f_down_sums, f_nax_gemm, f_nax_up, f_nax_down };

fn sourceOf(a: std.mem.Allocator, fault: ?Fault) ![]u8 {
    return h.fl.edited(a, sources.hy4_flash_bf16, if (fault) |f| f.edit else null);
}

pub fn pipeOf(device: mtl.Device, a: std.mem.Allocator, fault: ?Fault, fun: []const u8) !mtl.Pipeline {
    const text = try sourceOf(a, fault);
    defer a.free(text);
    const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, fun, false);
}

fn depthK(s: c.Shape) usize {
    return s.k + 32;
}

const embed_shapes = [_]c.Shape{ .{ .rows = 4, .n = h.hidden, .k = 1 }, .{ .rows = 24, .n = h.hidden, .k = 1 } };

const EmbedCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    fault: ?Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    vocab: u32 = 256,
    ids: []u32 = &.{},
    table: []u16 = &.{},
    in: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    const base = "metal hy4 bf16 tf_hy4_bf16_embed";
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?Fault) !EmbedCase {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try pipeOf(device, a, fault, "tf_hy4_bf16_embed"), .fault = fault };
    }
    pub fn deinit(t: *EmbedCase) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }
    fn free(t: *EmbedCase) void {
        t.a.free(t.ids);
        t.a.free(t.table);
        t.ids = &.{};
        t.table = &.{};
    }
    pub fn kernel(t: *EmbedCase) g.Kernel {
        t.name = h.fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{ .spec = .{ .name = t.name, .accum = .none, .depth = h.fl.noSums, .out = .bf16, .served = &embed_shapes }, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(EmbedCase);
    pub fn prepare(t: *EmbedCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k != 1) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        t.table = try t.a.alloc(u16, t.vocab * shape.n);
        for (t.table) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        t.ids = try t.a.alloc(u32, shape.rows);
        for (t.ids, 0..) |*id, r| id.* = switch (r) {
            0 => t.vocab - 1,
            1 => t.vocab + 3,
            else => rng.uintLessThan(u32, t.vocab),
        };
        if (fill == .nonfinite) {
            t.table[(@as(usize, t.vocab - 1)) * shape.n + 0] = c.toBf16(h.fl.planted[0]);
            t.table[(@as(usize, t.vocab - 1)) * shape.n + 1] = c.toBf16(h.fl.planted[1]);
            t.table[(@as(usize, t.vocab - 1)) * shape.n + 2] = c.toBf16(h.fl.planted[2]);
        }
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(t.ids));
        t.in[1] = try t.rig.input(std.mem.sliceAsBytes(t.table));
        t.out = try t.rig.output(shape.rows * shape.n * 2);
        return true;
    }
    pub fn run(t: *EmbedCase) !void {
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.in[0].buf, t.in[0].off, 0);
        p.e.setBuffer(t.in[1].buf, t.in[1].off, 1);
        p.e.setBuffer(t.out.buf, t.out.off, 2);
        p.e.setValue(EmbedArgs{ .rows = @intCast(t.shape.rows), .hidden = @intCast(t.shape.n), .vocab = t.vocab }, 3);
        p.e.dispatchThreads(mtl.Size.of(t.shape.n, t.shape.rows, 1), mtl.Size.of(128, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *EmbedCase) usize {
        return t.shape.rows * t.shape.n;
    }
    pub fn reference(t: *EmbedCase, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        for (0..t.shape.rows) |r| {
            const id = t.ids[r];
            for (0..t.shape.n) |j| {
                want[r * t.shape.n + j] = if (id < t.vocab) c.fromBf16(t.table[@as(usize, id) * t.shape.n + j]) else 0.0;
            }
        }
    }
    pub fn bounds(_: *EmbedCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};

const engram_shapes = [_]c.Shape{ .{ .rows = 1, .n = 1536, .k = 1 }, .{ .rows = 6, .n = 1536, .k = 1 } };

const EngramCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    fault: ?Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    table_rows: u32 = 128,
    table: []u16 = &.{},
    rows: []u32 = &.{},
    in: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    const base = "metal hy4 bf16 tf_hy4_bf16_engram_gather";
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, fault: ?Fault) !EngramCase {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try pipeOf(device, a, fault, "tf_hy4_bf16_engram_gather"), .fault = fault };
    }
    pub fn deinit(t: *EngramCase) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }
    fn free(t: *EngramCase) void {
        t.a.free(t.table);
        t.a.free(t.rows);
        t.table = &.{};
        t.rows = &.{};
    }
    pub fn kernel(t: *EngramCase) g.Kernel {
        t.name = h.fl.named(base, if (t.fault) |f| f.drops else null, &t.label);
        return .{ .spec = .{ .name = t.name, .accum = .none, .depth = h.fl.noSums, .out = .bf16, .served = &engram_shapes }, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(EngramCase);
    pub fn prepare(t: *EngramCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n % 96 != 0 or shape.k != 1) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xe94a);
        const rng = prng.random();
        const cells = shape.rows * shape.n;
        t.table = try t.a.alloc(u16, t.table_rows * 96);
        for (t.table) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        t.rows = try t.a.alloc(u32, cells / 96);
        for (t.rows, 0..) |*r, i| r.* = if (i == 1) t.table_rows + 5 else rng.uintLessThan(u32, t.table_rows);
        t.rows[0] = 0;
        if (fill == .nonfinite) {
            t.table[0] = c.toBf16(h.fl.planted[0]);
            t.table[1] = c.toBf16(h.fl.planted[1]);
            t.table[2] = c.toBf16(h.fl.planted[2]);
        }
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(t.table));
        t.in[1] = try t.rig.input(std.mem.sliceAsBytes(t.rows));
        t.out = try t.rig.output(cells * 2);
        return true;
    }
    pub fn run(t: *EngramCase) !void {
        const cells: u32 = @intCast(t.shape.rows * t.shape.n);
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.in[0].buf, t.in[0].off, 0);
        p.e.setBuffer(t.in[1].buf, t.in[1].off, 1);
        p.e.setBuffer(t.out.buf, t.out.off, 2);
        p.e.setValue([2]u32{ t.table_rows, cells }, 3);
        p.e.dispatchThreads(mtl.Size.of(cells, 1, 1), mtl.Size.of(256, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *EngramCase) usize {
        return t.shape.rows * t.shape.n;
    }
    pub fn reference(t: *EngramCase, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        for (want, 0..) |*w, i| {
            const row = t.rows[i / 96];
            w.* = if (row < t.table_rows) c.fromBf16(t.table[@as(usize, row) * 96 + (i % 96)]) else 0.0;
        }
    }
    pub fn bounds(_: *EngramCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};

const nax_wide_shapes = [_]c.Shape{ .{ .rows = 32, .n = 512, .k = 1024 }, .{ .rows = 65, .n = 640, .k = 256 } };
const nax_sn_shapes = [_]c.Shape{ .{ .rows = 32, .n = 128, .k = 1024 }, .{ .rows = 65, .n = 256, .k = 256 } };

const NaxGemmCase = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    wide: bool,
    fault: ?Fault,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    shape: c.Shape = undefined,
    x: []u16 = &.{},
    w: []u16 = &.{},
    in: [2]rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    fn base(wide: bool) []const u8 {
        return if (wide) "metal hy4 units bf16 tf_hy4_bf16_nax_gemm" else "metal hy4 units bf16 tf_hy4_bf16_nax_gemm_sn";
    }
    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, wide: bool, fault: ?Fault) !NaxGemmCase {
        const fun = if (wide) "tf_hy4_bf16_nax_gemm" else "tf_hy4_bf16_nax_gemm_sn";
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try pipeOf(device, a, fault, fun), .wide = wide, .fault = fault };
    }
    pub fn deinit(t: *NaxGemmCase) void {
        t.free();
        t.rig.deinit();
        t.pipe.deinit();
    }
    fn free(t: *NaxGemmCase) void {
        t.a.free(t.x);
        t.a.free(t.w);
        t.x = &.{};
        t.w = &.{};
    }
    pub fn kernel(t: *NaxGemmCase) g.Kernel {
        t.name = h.fl.named(base(t.wide), if (t.fault) |f| f.drops else null, &t.label);
        const s: c.Spec = .{
            .name = t.name,
            .accum = .f32,
            .depth = depthK,
            .out = .bf16,
            .served = if (t.wide) &nax_wide_shapes else &nax_sn_shapes,
        };
        return .{ .spec = s, .ctx = t, .vt = &vt, .control = if (t.fault) |f| f.gate else null };
    }
    const vt = g.hooks(NaxGemmCase);
    pub fn prepare(t: *NaxGemmCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 64 != 0) return false;
        t.rig.reset();
        t.free();
        t.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed ^ 0xbf16a);
        const rng = prng.random();
        t.x = try t.a.alloc(u16, shape.rows * shape.k);
        t.w = try t.a.alloc(u16, shape.n * shape.k);
        for (t.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (t.w) |*v| v.* = c.toBf16((rng.float(f32) - 0.5) * 0.5);
        if (fill == .stress) {
            const half = shape.k / 2;
            for (0..shape.n) |j| {
                t.w[j * shape.k] = c.toBf16(1.0);
                t.w[j * shape.k + half] = c.toBf16(1.0);
                for (1..half) |i| {
                    const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 2));
                    t.w[j * shape.k + i] = c.toBf16(v);
                    t.w[j * shape.k + half + i] = c.toBf16(v);
                }
            }
            for (0..shape.rows) |r| {
                t.x[r * shape.k] = c.toBf16(4.0);
                t.x[r * shape.k + half] = c.toBf16(0.0);
                for (1..half) |i| {
                    const v: f32 = @floatFromInt(128 * (1 + 2 * rng.uintLessThan(u32, 32)));
                    t.x[r * shape.k + i] = c.toBf16(v);
                    t.x[r * shape.k + half + i] = c.toBf16(-v);
                }
            }
        } else if (fill == .nonfinite and shape.rows >= 3) {
            t.x[0 * shape.k + 3] = c.toBf16(h.fl.planted[0]);
            t.x[1 * shape.k + 5] = c.toBf16(h.fl.planted[1]);
            t.x[2 * shape.k + 1] = c.toBf16(h.fl.planted[1]);
            t.x[2 * shape.k + shape.k - 1] = c.toBf16(h.fl.planted[2]);
        }
        t.in[0] = try t.rig.input(std.mem.sliceAsBytes(t.x));
        t.in[1] = try t.rig.input(std.mem.sliceAsBytes(t.w));
        t.out = try t.rig.output(shape.rows * shape.n * 2);
        return true;
    }
    pub fn run(t: *NaxGemmCase) !void {
        const bn: usize = if (t.wide) 128 else 64;
        const p = t.rig.begin();
        p.e.setPipeline(t.pipe);
        p.e.setBuffer(t.in[0].buf, t.in[0].off, 0);
        p.e.setBuffer(t.in[1].buf, t.in[1].off, 1);
        p.e.setBuffer(t.out.buf, t.out.off, 2);
        p.e.setValue(GemmArgs{ .rows = @intCast(t.shape.rows), .n = @intCast(t.shape.n), .k = @intCast(t.shape.k), .ldy = @intCast(t.shape.n) }, 3);
        p.e.dispatchGroups(mtl.Size.of((t.shape.n + bn - 1) / bn, (t.shape.rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        try t.rig.finish(p);
    }
    pub fn count(t: *NaxGemmCase) usize {
        return t.shape.rows * t.shape.n;
    }
    pub fn reference(t: *NaxGemmCase, want: []f64, mag: []f64) !void {
        const k = t.shape.k;
        for (0..t.shape.rows) |r| for (0..t.shape.n) |j| {
            var s: f64 = 0;
            var a: f64 = 0;
            for (0..k) |i| {
                const pr = c.fromBf16(t.x[r * k + i]) * c.fromBf16(t.w[j * k + i]);
                s += pr;
                a += @abs(pr);
            }
            want[r * t.shape.n + j] = s;
            mag[r * t.shape.n + j] = a;
        };
    }
    pub fn simulate(t: *NaxGemmCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        const k = t.shape.k;
        const terms = try t.a.alloc(f64, k);
        defer t.a.free(terms);
        for (0..t.shape.rows) |r| for (0..t.shape.n) |j| {
            for (0..k) |i| terms[i] = c.fromBf16(t.x[r * k + i]) * c.fromBf16(t.w[j * k + i]);
            out[r * t.shape.n + j] = contract.rows.sumIn(acc, order, terms);
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    embeds: h.fl.List(EmbedCase) = .{},
    engrams: h.fl.List(EngramCase) = .{},
    gemms: h.fl.List(NaxGemmCase) = .{},
    experts: h.fl.List(exp.ExpertCase) = .{},

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        if (h.fl.wanted(only, EmbedCase.base)) {
            try s.embeds.add(s.a, s.kernels, try EmbedCase.init(s.a, s.device, s.queue, null));
            try s.embeds.add(s.a, s.kernels, try EmbedCase.init(s.a, s.device, s.queue, f_embed));
        }
        if (h.fl.wanted(only, EngramCase.base)) {
            try s.engrams.add(s.a, s.kernels, try EngramCase.init(s.a, s.device, s.queue, null));
            try s.engrams.add(s.a, s.kernels, try EngramCase.init(s.a, s.device, s.queue, f_engram));
        }
        for ([_]exp.ExpKind{ .up, .down }) |k| if (h.fl.wanted(only, exp.ExpertCase.base(k))) {
            try s.experts.add(s.a, s.kernels, try exp.ExpertCase.init(s.a, s.device, s.queue, k, null));
            try s.experts.add(s.a, s.kernels, try exp.ExpertCase.init(s.a, s.device, s.queue, k, if (k == .up) f_swiglu else f_down_sums));
        };
        for ([_]bool{ true, false }) |wide| if (h.fl.wanted(only, NaxGemmCase.base(wide))) {
            if (!@import("metal_support.zig").tensor(s.device.tensorUnits(), NaxGemmCase.base(wide))) continue;
            try s.gemms.add(s.a, s.kernels, try NaxGemmCase.init(s.a, s.device, s.queue, wide, null));
            if (wide) try s.gemms.add(s.a, s.kernels, try NaxGemmCase.init(s.a, s.device, s.queue, wide, f_nax_gemm));
        };
        for ([_]exp.ExpKind{ .nax_up, .nax_down }) |k| if (h.fl.wanted(only, exp.ExpertCase.base(k))) {
            if (!@import("metal_support.zig").tensor(s.device.tensorUnits(), exp.ExpertCase.base(k))) continue;
            try s.experts.add(s.a, s.kernels, try exp.ExpertCase.init(s.a, s.device, s.queue, k, null));
            try s.experts.add(s.a, s.kernels, try exp.ExpertCase.init(s.a, s.device, s.queue, k, if (k == .nax_up) f_nax_up else f_nax_down));
        };
    }

    pub fn deinit(s: *Suite) void {
        s.experts.deinit(s.a);
        s.gemms.deinit(s.a);
        s.engrams.deinit(s.a);
        s.embeds.deinit(s.a);
    }
};

fn faultIn(name: []const u8) ?Fault {
    for (all_faults) |f| if (std.mem.indexOf(u8, name, f.token) != null) return f;
    return null;
}

/// Gate 5's texts for `hy4 bf16 ` and `hy4 units bf16 ` launches; null for any other name.
pub fn limitsText(a: std.mem.Allocator, _: mtl.Device, name: []const u8) !?h.fl.Texts {
    const portable = std.mem.startsWith(u8, name, "hy4 bf16 ");
    const units = std.mem.startsWith(u8, name, "hy4 units bf16 ");
    if (!portable and !units) return null;
    const text = try sourceOf(a, faultIn(name));
    return .{ .here = text, .pre_m5 = if (portable) text else "" };
}
