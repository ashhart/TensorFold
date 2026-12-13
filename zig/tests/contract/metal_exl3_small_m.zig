//! Shared EXL3 small-M tiles against independent solo M=1 launches.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const fmt = ex.format;
const base = "exl3 small-M ";
const control_name = base ++ "control: missing final row";

const rule = "every row has exactly the solo M=1 output bytes, including non-finite propagation";
const kept = "low[i] += (high[i] - (next - part)) + (product - part);";
const tail = "if (r0 + i < a.rows) sums";

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const served = [_]c.Shape{ sh(2, 128, 128), sh(3, 512, 5120), sh(8, 128, 256), sh(16, 1280, 5120), sh(17, 128, 128), sh(31, 128, 256), sh(32, 2304, 5120) };

pub const Variant = struct {
    halves: u16,
    book: fmt.Codebook,
    out: ex.Output = .bf16,
    ctl: bool = false,
    twosum: bool = false,
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = v.book, .out = v.out }, name);
    s.served = &served;
    s.replaces = "tf_exl3_matmul_row, a separate M=1 launch for each row";
    s.tiles[0] = .{ .size = 16, .step = 1, .min = 2 };
    s.nan = .{ .stated = rule };

    return s;
}

/// Reuse the independent row fixture and its FP64/lower-precision arithmetic oracles.
pub const Proj = struct {
    inner: *row.Proj,
    rig: *rig_.Rig,
    v: Variant,
    name: []const u8,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !Proj {
        const inner = try a.create(row.Proj);
        errdefer a.destroy(inner);
        inner.* = try row.Proj.init(a, device, queue, .{ .halves = v.halves, .book = v.book, .out = v.out }, name);
        errdefer inner.deinit();
        if (inner.pipes.small_rows == null) inner.pipes.small_rows = try ex.small_m.load(device);
        var p: Proj = .{ .inner = inner, .rig = &inner.rig, .v = v, .name = name };
        if (v.ctl or v.twosum) {
            const before = if (v.twosum) kept else tail;
            const after = if (v.twosum) "" else "if (r0 + i + 1 < a.rows) sums";
            if (std.mem.count(u8, sources.core_exl3_small_m, before) != 1) return error.ControlNotPlanted;
            const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_small_m, before, after);
            defer a.free(text);
            const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            // Every tile size is mutated: a control may not silently take an unmodified 2-16-row path.
            for (&p.inner.pipes.rows.?, ex.row_groups) |*pl, rg| {
                var buf: [32]u8 = undefined;
                const planted = try mtl.Pipeline.init(device, lib, rg.name(&buf), false);
                pl.deinit();
                pl.* = planted;
            }
            const planted = try mtl.Pipeline.init(device, lib, ex.small_m.name, false);
            p.inner.pipes.small_rows.?.deinit();
            p.inner.pipes.small_rows = planted;
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        const a = p.inner.a;
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows < 2 or shape.rows > 32) return false;
        return p.inner.prepare(shape, fill, seed);
    }

    fn view(r: rig_.Ref, extra: usize) ex.View {
        return .{ .buffer = r.buf, .offset = r.off + extra };
    }

    /// One shared decode launch across the whole logical window.
    pub fn run(p: *Proj) !void {
        const s = p.inner.shape;
        const pipes = p.inner.pipes;
        const pass = p.inner.rig.begin();
        try ex.encode(&pipes, pass.e, p.inner.m, view(p.inner.x, 0), view(p.inner.y, 0), view(p.inner.scratch, 0), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.inner.v.out,
        });
        try p.inner.rig.finish(pass);
    }

    /// Each row uses its own rotation, M=1 dot and output rotation, with split-K disabled.
    pub fn replaced(p: *Proj) ![]const u8 {
        var solo = p.inner.*;
        solo.y = p.inner.yb;
        solo.scratch = p.inner.scratch_b;
        solo.pipes.split_k = 0;
        try solo.run();
        const s = p.inner.shape;
        return p.inner.rig.bytes(p.inner.yb, s.rows * s.n * @as(usize, if (p.inner.v.out == .f32) 4 else 2));
    }

    pub fn check(p: *Proj, _: g.Gate) !?[]const u8 {
        const got = try p.inner.rig.outputBytes();
        const want = try p.replaced();
        const out = spec(p.v, p.name).out;
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} differs from solo M=1", .{ at, got.len });
        for (0..p.inner.count()) |i| if (c.classOf(c.read(out, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&p.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(p: *Proj) usize {
        return p.inner.count();
    }

    pub fn reference(p: *Proj, want: []f64, mag: []f64) !void {
        const prefill = p.inner.pipes.prefill;
        p.inner.pipes.prefill = null;
        defer p.inner.pipes.prefill = prefill;
        return p.inner.reference(want, mag);
    }

    pub fn simulate(p: *Proj, acc: c.Accum, order: g.Order, out: []f64) !void {
        const prefill = p.inner.pipes.prefill;
        p.inner.pipes.prefill = null;
        defer p.inner.pipes.prefill = prefill;
        return p.inner.simulate(acc, order, out);
    }

    pub fn kernel(p: *Proj) g.Kernel {
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl or p.v.twosum) .shapes else null };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 6, .book = .mul1 }, .name = base ++ "mul1 bf16" },
        .{ .v = .{ .halves = 5, .book = .mul1, .out = .f32 }, .name = base ++ "mul1 half-bit fp32" },
        .{ .v = .{ .halves = 8, .book = .mcg, .out = .f32 }, .name = base ++ "mcg fp32" },
        .{ .v = .{ .halves = 12, .book = .inst3 }, .name = base ++ "inst3 bf16" },
        .{ .v = .{ .halves = 6, .book = .mul1, .ctl = true, .out = .f32 }, .name = control_name },
        .{ .v = .{ .halves = 8, .book = .mcg, .twosum = true, .out = .f32 }, .name = base ++ "control: TwoSum term dropped" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Proj);
            errdefer a.destroy(p);
            p.* = try Proj.init(a, device, queue, entry.v, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};

export fn tf_exl3_small_m_contract_compile() void {
    compileFixture() catch {};
}
fn compileFixture() !void {
    const device = try mtl.Device.init();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    const allocator = std.heap.page_allocator;
    defer kernels.deinit(allocator);
    const suite = try Suite.create(allocator, device, queue, &kernels, base);
    defer suite.destroy();
    if (kernels.items.len != 6) return error.UnexpectedKernelCount;
}
