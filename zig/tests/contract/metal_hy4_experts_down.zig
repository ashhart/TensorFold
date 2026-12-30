//! The down projection's fp32 tiles against the bf16 ones they come from: the same value, before its rounding.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const row = @import("metal_dsv41_exl3_row.zig");
const h = @import("metal_hy4.zig");

const c = contract.spec;
const g = contract.gates;
const fl = h.fl;
const ours = h.hy.metal_exl3_experts;
const moe = tf.exl3_tensorops_moe;
const ex = tf.exl3_projection;
const stem = "hy4 units exl3 down ";
const rounded: fl.Edit = .{ .kernel = "tf_exl3_to_moe_gemm_impl", .from = "= Y(out);", .to = "= Y(bfloat(out));" };

fn functionOf(halves: u16) [:0]const u8 {
    return switch (halves) {
        5 => "tf_exl3_to_moe_h5_bm16_f32",
        8 => "tf_exl3_to_moe_h8_bm16_f32",
        else => "tf_exl3_to_moe_h6_bm16_f32",
    };
}

fn wideOf(halves: u16) usize {
    return switch (halves) {
        5 => 0,
        8 => 2,
        else => 1,
    };
}

pub const Down = struct {
    a: std.mem.Allocator,
    /// Its inputs, rows and bf16 output.
    inner: *row.Proj,
    rig: *rig_.Rig,
    tensors: ours.Tensors,
    halves: u16,
    control: bool,
    base: [96]u8 = undefined,
    label: [192]u8 = undefined,
    name: []const u8 = "",
    desc: rig_.Ref = undefined,
    ids: rig_.Ref = undefined,
    narrow: rig_.Ref = undefined,
    msg: [160]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, halves: u16, control: bool) !Down {
        const p = try a.create(row.Proj);
        errdefer a.destroy(p);
        p.* = try row.Proj.init(a, device, queue, .{ .halves = halves, .book = .mul1, .out = .f32 }, stem);
        errdefer p.deinit();
        var tensors = try ours.Tensors.load(device);
        errdefer tensors.deinit();
        if (control) {
            const text = try fl.edited(a, sources.core_exl3_tensorops_moe, rounded);
            defer a.free(text);
            const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const wide = wideOf(halves);
            tensors.down[wide].deinit();
            tensors.down[wide] = try mtl.Pipeline.init(device, lib, functionOf(halves), false);
        }
        return .{ .a = a, .inner = p, .rig = &p.rig, .tensors = tensors, .halves = halves, .control = control };
    }
    pub fn deinit(t: *Down) void {
        t.tensors.deinit();
        t.inner.deinit();
        t.a.destroy(t.inner);
    }
    pub fn kernel(t: *Down) g.Kernel {
        const base = std.fmt.bufPrint(&t.base, "metal " ++ stem ++ "{s}", .{functionOf(t.halves)}) catch unreachable;
        t.name = fl.named(base, if (t.control) "the output rounded to bf16" else null, &t.label);
        var s = row.spec(.{ .halves = t.halves, .book = .mul1, .out = .f32 }, t.name);
        s.replaces = null;
        s.nan = .{ .stated = "the bf16 tile's class at every output" };
        s.tiles[0] = .{ .size = 16, .step = 1, .min = 1 };
        // a token's lone row, a full tile, a prompt's rows of one expert, at the checkpoint's 1,536 square
        s.served = &.{ .{ .rows = 1, .n = 1536, .k = 1536 }, .{ .rows = 16, .n = 1536, .k = 1536 }, .{ .rows = 40, .n = 1536, .k = 1536 } };
        return .{ .spec = s, .ctx = t, .vt = &vt, .control = if (t.control) .shapes else null };
    }
    const vt = g.hooks(Down);

    pub fn prepare(t: *Down, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!try t.inner.prepare(shape, fill, seed)) return false;
        const d = try ex.descriptor(t.inner.m);
        t.desc = try t.rig.input(std.mem.asBytes(&d));
        const ids = try t.a.alloc(u32, shape.rows);
        defer t.a.free(ids);
        @memset(ids, 0);
        t.ids = try t.rig.input(std.mem.sliceAsBytes(ids));
        t.narrow = try t.rig.scratch(shape.rows * shape.n * 2);
        return true;
    }

    fn view(r: rig_.Ref) ex.View {
        return .{ .buffer = r.buf, .offset = r.off };
    }

    /// As metal_exl3_experts.zig's prompt: a plan, the rows rotated, the tiles; then the bf16 tiles over the same plan.
    pub fn run(t: *Down) !void {
        const s = t.inner.shape;
        const u = &t.tensors;
        const k: u32 = @intCast(s.k);
        const n: u32 = @intCast(s.n);
        const wide = wideOf(t.halves);
        const bucket = ours.Tensors.core_buckets[wide];
        const p = t.rig.begin();
        ex.useMatrix(p.e, t.inner.m);
        moe.encodePlan(&u.core, p.e, view(t.desc), view(t.ids), @intCast(s.rows), 1, k, n, 16);
        moe.encodeRot(&u.core, p.e, view(t.inner.x), view(t.desc), 1, k, k, 1, 16);
        p.e.barrier();
        const listed: ours.Listed = .{ .tiles = moe.bucketView(&u.core, 0, bucket), .order = moe.orderView(&u.core), .launches = .{ .buffer = u.core.plan_buf, .offset = moe.bucketIndOffset(0, bucket) } };
        var side: ours.Side = .{ .list = 6, .experts = view(t.desc), .x = view(t.inner.x), .y = view(t.inner.y), .k = k, .n = n, .down = true };
        u.product(p.e, side, wide, listed);
        side.down = false;
        side.y = view(t.narrow);
        u.product(p.e, side, wide, listed);
        try t.rig.finish(p);
    }

    pub fn count(t: *Down) usize {
        return t.inner.count();
    }
    pub fn reference(t: *Down, want: []f64, mag: []f64) !void {
        return t.inner.reference(want, mag);
    }
    pub fn simulate(t: *Down, acc: c.Accum, order: g.Order, out: []f64) !void {
        return t.inner.simulate(acc, order, out);
    }

    pub fn check(t: *Down, _: g.Gate) !?[]const u8 {
        const total = t.count();
        const wide = std.mem.bytesAsSlice(f32, t.rig.bytes(t.inner.y, total * 4));
        const narrow = std.mem.bytesAsSlice(u16, t.rig.bytes(t.narrow, total * 2));
        var finer = false;
        for (wide, narrow, 0..) |x, y, i| {
            const same = if (std.math.isNan(x)) std.math.isNan(c.fromBf16(y)) else c.toBf16(x) == y;
            if (!same) return try std.fmt.bufPrint(&t.msg, "output {d} is {d}, which rounds to another bf16 than {d}", .{ i, x, c.fromBf16(y) });
            finer = finer or (std.math.isFinite(x) and c.fromBf16(y) != x);
        }
        return if (finer) null else "no output holds more than bf16 does";
    }
};

pub fn collect(list: *fl.List(Down), a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
    if (!fl.wanted(only, "metal " ++ stem)) return;
    if (!@import("metal_support.zig").tensor(device.tensorUnits(), stem)) return;
    for ([_]u16{ 5, 6, 8 }) |halves| try list.add(a, kernels, try Down.init(a, device, queue, halves, false));
    try list.add(a, kernels, try Down.init(a, device, queue, 6, true));
}

/// Gate 5's text for these launches, or null for another's.
pub fn limitsText(a: std.mem.Allocator, name: []const u8) !?fl.Texts {
    if (!std.mem.startsWith(u8, name, stem)) return null;
    const control = std.mem.startsWith(u8, name, stem ++ "rounded ");
    return .{ .here = try fl.edited(a, sources.core_exl3_tensorops_moe, if (control) rounded else null), .pre_m5 = "" };
}
