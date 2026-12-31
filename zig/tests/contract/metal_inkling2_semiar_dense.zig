//! Semi-AR BF16 projections: FP64 dots on stored weights and mirrored cancellation to distinguish FP32 sums.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const c = ct.spec;
const g = ct.gates;
const rig = @import("rig.zig");
const sa = @import("tensorfold").inkling2_semiar_host;
const k = sa.kernels;

pub const Kind = enum { gemm, gemm_m16, gemm_f32 };

fn depth(s: c.Shape) usize {
    return s.k / 32 + 8;
}

fn ref(r: rig.Ref) k.Ref {
    return .{ .buf = r.buf, .off = r.off };
}

const shapes = [_]c.Shape{
    .{ .rows = 8, .n = 256, .k = 2304 },
    .{ .rows = 1, .n = 32, .k = 9216 },
    .{ .rows = 17, .n = 32, .k = 6912 },
};

pub const Probe = struct {
    rig: rig.Rig,
    pipes: *const k.Pipelines,
    kind: Kind,
    swapped: bool,
    model: ?ct.dense.Dense = null,
    x: k.Ref = undefined,
    w: k.Ref = undefined,
    y: k.Ref = undefined,

    const vt = g.hooks(Probe);

    pub fn kernel(p: *Probe, name: []const u8) g.Kernel {
        return .{ .ctx = p, .vt = &vt, .control = if (p.swapped) .shapes else null, .spec = .{
            .name = name,
            .accum = .f32,
            .out = if (p.kind == .gemm_f32) .f32 else .bf16,
            .depth = depth,
            .served = if (p.kind == .gemm_m16) &.{.{ .rows = 16, .n = 256, .k = 2304 }} else &shapes,
        } };
    }

    pub fn release(p: *Probe) void {
        if (p.model) |d| d.deinit();
        p.model = null;
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.release();
        p.rig.deinit();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.release();
        var s = shape;
        // The fixed sixteen-row kernel must run even when the harness asks for four stress rows.
        if (p.kind == .gemm_m16) s.rows = 16;
        const a = p.rig.a;
        const d = try ct.dense.Dense.init(a, s, 1);
        p.model = d;
        d.fillX(fill, seed, 1.0 / 16.0);
        const words = try a.alloc(u16, d.w.len);
        defer a.free(words);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x8263);
        const rng = prng.random();
        for (0..s.n) |j| for (0..s.k) |i| {
            const half = i % (s.k / 2);
            const v: f32 = switch (i % 64) {
                0 => 1,
                1 => 256,
                else => if (fill == .stress) @floatFromInt(1 + (half * 7 + j) % 31) else @floatFromInt(1 + rng.uintLessThan(u32, 127)),
            };
            const at = j * s.k + i;
            const value = if (i < s.k / 2 or fill != .stress) v else -v;
            d.w[at] = value;
            words[at] = c.toBf16(value);
        };
        p.x = ref(try p.rig.input(std.mem.sliceAsBytes(d.x)));
        if (p.swapped) std.mem.swap(u16, &words[0], &words[1]);
        p.w = ref(try p.rig.input(std.mem.sliceAsBytes(words)));
        const size: usize = if (p.kind == .gemm_f32) 4 else 2;
        p.y = ref(try p.rig.output(d.outputs() * size));
        return true;
    }

    pub fn run(p: *Probe) !void {
        const s = p.model.?.shape;
        const pass = p.rig.begin();
        const E = mtl.ComputeEncoder;
        switch (p.kind) {
            .gemm, .gemm_m16 => k.gemm(E, p.pipes, pass.e, @intCast(s.rows), @intCast(s.n), @intCast(s.k), p.x, p.w, p.y),
            .gemm_f32 => k.gemmF32(E, p.pipes, pass.e, @intCast(s.rows), @intCast(s.n), @intCast(s.k), p.x, p.w, p.y),
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.model.?.outputs();
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        try p.model.?.reference(want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.model.?.simulate(acc, order, out);
    }
};
