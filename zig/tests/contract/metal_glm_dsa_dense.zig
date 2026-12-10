//! GLM-5.3's M5 NAX dense projection (glm_dense_m5_1) over a BF16 job table under gates 1-4, through kernels.denseM5.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const Dense = contract.dense.Dense;
const Job = tf.exlr8.job.DenseJob;
const kn = tf.glm_dsa.kernels;

/// dense_m5.metal's GLM_D_BF16: the stored bf16 core weights of an EXL3 checkpoint.
const bf16_format: u32 = 6;

/// Each output's products enter fp32 tensor-op sums, then the eight split-K partials in order: at most k roundings.
fn depth(s: c.Shape) usize {
    return s.k;
}

/// q_a (6144 to 2048) at one row: 64 groups, past the 32 below which denseM5 takes the sk16 kernel instead.
const served = [_]c.Shape{
    .{ .rows = 1, .n = 2048, .k = 6144 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        // a row a launch; 32 outputs a group; 128 inputs a split-K step (16 a tensor op, 8 simdgroups)
        .tiles = .{ .{}, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 128, .step = 128, .min = 128 } },
        .served = &served,
    };
}

/// The fields kernels.denseM5 reads: GLM_DENSE_SK8's choice sends every one-row call to glm_dense_m5_1.
const Pipes = struct {
    dense_m5_1: ?mtl.Pipeline,
    dense_m5_8: ?mtl.Pipeline = null,
    dense_m5_16: ?mtl.Pipeline = null,
    dense_m5_1_sk16: ?mtl.Pipeline = null,
    dense_m5_8_sk16: ?mtl.Pipeline = null,
    dense_sk8: bool = true,
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipes: Pipes,
    control: ?g.Gate,
    d: ?Dense = null,
    runs: usize = 0,
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    jobs: rig_.Ref = undefined,
    groups: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    blocks: usize = 0,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: ?g.Gate) !Probe {
        const text = try tf.frags.source(device, a, sources.glm_dsa_dense_m5);
        defer a.free(text);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipes = .{ .dense_m5_1 = try rig_.pipeline(device, text, "glm_dense_m5_1") }, .control = control };
    }

    pub fn deinit(p: *Probe) void {
        if (p.d) |d| d.deinit();
        p.pipes.dense_m5_1.?.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe, name: []const u8) g.Kernel {
        return .{ .spec = spec(name), .ctx = p, .vt = &vt, .control = p.control };
    }

    const vt = g.hooks(Probe);

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0 or shape.k % 128 != 0) return false;
        if (p.d) |d| d.deinit();
        p.d = null;
        p.rig.reset();
        p.runs = 0;
        const d = try Dense.init(p.a, shape, 1);
        p.d = d;
        d.fillX(fill, seed, 2);
        const n = shape.n;
        const k = shape.k;
        const bits = try p.a.alloc(u16, n * k);
        defer p.a.free(bits);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x6d35);
        const rng = prng.random();
        for (bits) |*b| b.* = c.toBf16(rng.float(f32) * 2 - 1);
        // gate 4: mirrored integer halves cancel, so fp32 sums are exact in any order and narrower ones are not
        if (fill == .stress) for (0..n) |j| for (0..k / 2) |i| {
            const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 7));
            bits[j * k + i] = c.toBf16(v);
            bits[j * k + k / 2 + i] = c.toBf16(-v);
        };
        for (d.w, bits) |*wv, b| wv.* = c.fromBf16(b);
        const x = try p.a.alloc(f32, shape.rows * k);
        defer p.a.free(x);
        for (x, d.x) |*v, b| v.* = c.fromBf16(b);
        // planted: the device sees non-finite inputs as zero, or one stored weight one larger than the reference's
        if (p.control == .nonfinite) for (x) |*v| {
            if (!std.math.isFinite(v.*)) v.* = 0;
        };
        if (p.control == .sums) bits[0] = c.toBf16(c.fromBf16(bits[0]) + 1);
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        p.w = try p.rig.input(std.mem.sliceAsBytes(bits));
        // the tables index jobs and weights from the start of their buffers, as the loader's do
        var job = Job{ .format = bf16_format, .out0 = 0, .outs = @intCast(n), .in0 = 0, .ins = @intCast(k), .out_total = @intCast(n), .in_total = @intCast(k), .w = p.w.off };
        // planted: the job stops one split-K step short of its inputs
        if (p.control == .shapes) job.ins -= 128;
        p.jobs = try p.rig.input(std.mem.asBytes(&job));
        std.debug.assert(p.jobs.off % @sizeOf(Job) == 0);
        const first: u32 = @intCast(p.jobs.off / @sizeOf(Job));
        p.blocks = (n + 31) / 32;
        const groups = try p.a.alloc([2]u32, p.blocks);
        defer p.a.free(groups);
        for (groups, 0..) |*q, b| q.* = .{ first, @intCast(b) };
        p.groups = try p.rig.input(std.mem.sliceAsBytes(groups));
        p.y = try p.rig.output(d.outputs() * 4);
        return true;
    }

    pub fn run(p: *Probe) !void {
        defer p.runs += 1;
        const d = p.d.?;
        const n = d.shape.n;
        const k = d.shape.k;
        // planted: every other run reads its inputs four elements late
        const skew: usize = if (p.control == .repeat and p.runs % 2 == 1) 16 else 0;
        const tables: tf.exlr8_dense_gpu.Tables = .{ .weights = p.w.buf, .jobs = p.jobs.buf, .groups = p.groups.buf, .groups_off = p.groups.off, .count = p.blocks };
        const pass = p.rig.begin();
        // the engine projects a decode row a call; each row here is that call
        for (0..d.shape.rows) |r| {
            kn.denseM5(&p.pipes, pass.e, .{ .buf = p.x.buf, .off = p.x.off + r * k * 4 + skew }, tables, .{ .buf = p.y.buf, .off = p.y.off + r * n * 4 }, 1, k, n, true);
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.d.?.outputs();
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        return p.d.?.reference(want, mag);
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.d.?.simulate(acc, order, out);
    }
};

pub const list = [_]struct { control: ?g.Gate, name: []const u8 }{
    .{ .control = null, .name = "metal glm dsa m5 glm_dense_m5_1 bf16 one row" },
    .{ .control = .nonfinite, .name = "control: metal glm dsa m5 dense, non-finite inputs zeroed on the device" },
    .{ .control = .repeat, .name = "control: metal glm dsa m5 dense, every other run reading four elements late" },
    .{ .control = .shapes, .name = "control: metal glm dsa m5 dense, the job one split-K step short" },
    .{ .control = .sums, .name = "control: metal glm dsa m5 dense, one stored weight one larger" },
};
