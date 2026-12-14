//! DeepSeek V4.1's 32+ row EXL3 prefill under the contract: tf_exl3_matmul_prefill's bits are tf_exl3_matmul_hoisted's.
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
const base = "dsv41 exl3 prefill ";
const control_name = base ++ "control: prefill stores zero sums";

const rule = "tf_exl3_matmul_hoisted's bytes on the same rows: the exact K chain, no split and no reorder";
const why = "the K sums of decoded fp16 weights: no input makes them exact in fp32, so gate 4 proves fp16's miss (an overflow) alone";
const store_kept = "sums[ulong(row) * a.n + nb + at % 16] = high[i] + low[i];";
const store_zero = "sums[ulong(row) * a.n + nb + at % 16] = 0.0f;";

fn sh(rows: usize, n: usize, k: usize) c.Shape {
    return .{ .rows = rows, .n = n, .k = k };
}

const served = [_]c.Shape{
    sh(32, 1280, 5120),
    sh(33, 512, 5120),
    sh(64, 2304, 5120),
    sh(32, 5120, 2304),
};

pub const Variant = struct {
    halves: u16,
    book: fmt.Codebook,
    out: ex.Output = .bf16,
    ctl: bool = false,
};

pub fn spec(v: Variant, name: []const u8) c.Spec {
    var s = row.spec(.{ .halves = v.halves, .book = v.book, .out = v.out }, name);
    s.served = &served;
    s.replaces = "tf_exl3_matmul_hoisted (the same rows in one launch)";
    s.nan = .{ .stated = rule };
    s.sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why };
    return s;
}

/// row.Proj's inputs and buffers, but the launch is one 32+ row tf_exl3_matmul_prefill call.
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
        if (inner.pipes.prefill == null) return error.PrefillUnavailable;
        var p: Proj = .{ .inner = inner, .rig = &inner.rig, .v = v, .name = name };
        if (v.ctl) {
            if (std.mem.indexOf(u8, sources.core_exl3_projection, store_kept) == null) return error.ControlNotPlanted;
            const text = try std.mem.replaceOwned(u8, a, sources.core_exl3_projection, store_kept, store_zero);
            defer a.free(text);
            const planted = try rig_.pipeline(device, text, "tf_exl3_matmul_prefill");
            errdefer planted.deinit();
            if (p.inner.pipes.prefill) |old| old.deinit();
            p.inner.pipes.prefill = planted;
        }
        return p;
    }

    pub fn deinit(p: *Proj) void {
        const a = p.inner.a;
        p.inner.deinit();
        a.destroy(p.inner);
    }

    pub fn prepare(p: *Proj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        return p.inner.prepare(shape, fill, seed);
    }

    fn view(r: rig_.Ref, extra: usize) ex.View {
        return .{ .buffer = r.buf, .offset = r.off + extra };
    }

    /// One tf_exl3_matmul_prefill launch over every row, exactly as the 256-row lane calls it.
    pub fn run(p: *Proj) !void {
        const s = p.inner.shape;
        var pipes = p.inner.pipes;
        if (s.rows < 32) {
            // The gates also probe small shapes; those must match the same fallback tf_exl3_matmul_hoisted bytes.
            pipes.prefill = null;
            pipes.row = null;
            pipes.rows = null;
        }
        const pass = p.inner.rig.begin();
        try ex.encode(&pipes, pass.e, p.inner.m, view(p.inner.x, 0), view(p.inner.y, 0), view(p.inner.scratch, 0), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.inner.v.out,
        });
        try p.inner.rig.finish(pass);
    }

    /// The reference launch: every row through tf_exl3_matmul_hoisted, which the prefill must reproduce bit for bit.
    pub fn replaced(p: *Proj) ![]const u8 {
        const s = p.inner.shape;
        var main = p.inner.pipes;
        main.prefill = null;
        main.row = null;
        main.rows = null;
        main.split_k = 0;
        const pass = p.inner.rig.begin();
        try ex.encode(&main, pass.e, p.inner.m, view(p.inner.x, 0), view(p.inner.yb, 0), view(p.inner.scratch_b, 0), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = p.inner.v.out,
        });
        try p.inner.rig.finish(pass);
        return p.inner.rig.bytes(p.inner.yb, s.rows * s.n * @as(usize, if (p.inner.v.out == .f32) 4 else 2));
    }

    pub fn check(p: *Proj, _: g.Gate) !?[]const u8 {
        const got = try p.inner.rig.outputBytes();
        const want = try p.replaced();
        const out = spec(p.v, p.name).out;
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&p.msg, "byte {d} of {d} differs from the hoisted projection", .{ at, got.len });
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
        return .{ .spec = spec(p.v, p.name), .ctx = p, .vt = &vt, .control = if (p.v.ctl) .shapes else null };
    }

    const vt = g.hooks(Proj);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Proj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .halves = 6, .book = .mul1 }, .name = base ++ "tf_exl3_matmul_prefill mul1 3-bit" },
        .{ .v = .{ .halves = 6, .book = .mcg, .out = .f32 }, .name = base ++ "tf_exl3_matmul_prefill mcg 3-bit fp32" },
        .{ .v = .{ .halves = 6, .book = .mul1, .ctl = true }, .name = control_name },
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

test "dsv41 exl3 suite: the prefill pipeline is available for 32-row launches" {
    const device = try mtl.Device.init();
    defer device.deinit();
    var p = try ex.Pipelines.load(device);
    defer p.deinit();
    try std.testing.expect(p.prefill != null);
}
