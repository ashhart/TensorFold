//! GLM-5.3's M5 NAX EXL3 gate/up sums (glm_exl3_matmul_gu2_m5) under gates 1-4, through kernels.exl3MatmulGu2M5.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const fmt = tf.exl3_format;
const kn = tf.glm_dsa.kernels;
const Desc = tf.exl3_projection.ExpertDescriptor;

/// 4bpw mul1 trellis: 16x16 tiles of 64 int16 words (128 bytes).
const width = fmt.Width{ .halves = 8 };
const experts = 2;
const cap = 16;

/// Half products enter fp32 tensor-op sums, then the eight split-K partials in order: at most k roundings deep.
fn depth(s: c.Shape) usize {
    return s.k;
}

/// Routed pairs on two experts at GLM-5.3's 6144 hidden and 2048 expert width: one decode token's eight, and sixteen.
const served = [_]c.Shape{
    .{ .rows = 8, .n = 2048, .k = 6144 },
    .{ .rows = 16, .n = 2048, .k = 6144 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .out = .f32,
        // eight pairs an expert in one pass, nine to sixteen in two; 32 outputs a group; 128 inputs a split-K step
        .tiles = .{ .{ .size = 8, .step = 1, .min = 1 }, .{ .size = 32, .step = 32, .min = 32 }, .{ .size = 128, .step = 128, .min = 128 } },
        .served = &served,
    };
}

/// The fields kernels.exl3MatmulGu2M5 reads: the default eight-way split.
const Pipes = struct {
    exl3_sk: u32 = 8,
    exl3_gu2_m5: ?mtl.Pipeline,
    exl3_gu2_m5_sk4: ?mtl.Pipeline = null,
    exl3_gu2_m5_sk1: ?mtl.Pipeline = null,
};

/// Expert of routed pair p: three quarters to expert 0, so sixteen pairs reach its nine-to-sixteen branch.
fn expertOf(p: usize, pairs: usize) usize {
    return if (p < (3 * pairs + 3) / 4) 0 else 1;
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    device: mtl.Device,
    pipes: Pipes,
    control: ?g.Gate,
    shape: c.Shape = undefined,
    runs: usize = 0,
    active: u32 = 0,
    /// gate then up, per expert: decoded W_q [k][n] for the trellis held, and the key it was decoded for.
    w: [2 * experts][]f16 = @splat(&.{}),
    held: ?[3]usize = null,
    x: [2][]f16 = .{ &.{}, &.{} },
    meta: ?mtl.Buffer = null,
    trellis: rig_.Ref = undefined,
    rot: [2]rig_.Ref = undefined,
    desc: [2]rig_.Ref = undefined,
    counts: rig_.Ref = undefined,
    members: rig_.Ref = undefined,
    sums: [2]rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, control: ?g.Gate) !Probe {
        const text = try tf.frags.source(device, a, sources.glm_dsa_exl3_m5);
        defer a.free(text);
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .device = device, .pipes = .{ .exl3_gu2_m5 = try rig_.pipeline(device, text, "glm_exl3_matmul_gu2_m5") }, .control = control };
    }

    pub fn deinit(p: *Probe) void {
        for (p.w) |w| p.a.free(w);
        for (p.x) |x| p.a.free(x);
        if (p.meta) |m| m.deinit();
        p.pipes.exl3_gu2_m5.?.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe, name: []const u8) g.Kernel {
        return .{ .spec = spec(name), .ctx = p, .vt = &vt, .control = p.control };
    }

    const vt = g.hooks(Probe);

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > cap or shape.n % 32 != 0 or shape.k % 128 != 0 or shape.n == 0 or shape.k == 0) return false;
        p.rig.reset();
        if (p.meta) |m| m.deinit();
        p.meta = null;
        p.shape = shape;
        p.runs = 0;
        const k = shape.k;
        const n = shape.n;
        const pairs = shape.rows;
        // the trellis: fixed random words a shape, or all zero for gate 4 (every value the codebook's -221/64)
        const per = (k / 16) * (n / 16) * width.tileWords();
        const words = try p.a.alloc(i16, 2 * experts * per);
        defer p.a.free(words);
        var wrng = std.Random.DefaultPrng.init(0x6c33 ^ k ^ (n << 20));
        for (words) |*v| v.* = if (fill == .stress) 0 else wrng.random().int(i16);
        const key = [3]usize{ k, n, @intFromBool(fill == .stress) };
        if (p.held == null or !std.mem.eql(usize, &p.held.?, &key)) {
            p.held = null;
            for (&p.w, 0..) |*w, m| {
                p.a.free(w.*);
                w.* = &.{};
                w.* = try p.a.alloc(f16, k * n);
                fmt.unpack(width, .mul1, words[m * per ..][0..per], k / 16, n / 16, w.*);
            }
            p.held = key;
        }
        // planted: one stored word of expert 0's gate differs from the words the reference decoded
        if (p.control == .sums) words[0] = 0x7fff;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&p.x) |*x| {
            p.a.free(x.*);
            x.* = &.{};
            x.* = try p.a.alloc(f16, pairs * k);
            for (x.*) |*v| v.* = @floatCast(rng.float(f32) * 4 - 2);
            if (fill == .stress) for (0..pairs) |r| for (0..k / 2) |i| {
                const v: f16 = @floatFromInt(1 + rng.uintLessThan(u32, 16));
                x.*[r * k + i] = v;
                x.*[r * k + k / 2 + i] = if (i < 8) 1 - v else -v;
            };
            if (fill == .nonfinite) {
                const at = [_][2]usize{ .{ 0, k / 3 }, .{ 1, k / 2 }, .{ 2, k - 1 }, .{ 3, 0 }, .{ 3, k - 1 } };
                const put = [_]f16{ std.math.nan(f16), std.math.inf(f16), -std.math.inf(f16), std.math.inf(f16), -std.math.inf(f16) };
                for (at, put) |q, v| if (q[0] < pairs) {
                    x.*[q[0] * k + q[1]] = v;
                };
            }
        }
        p.trellis = try p.rig.input(std.mem.sliceAsBytes(words));
        for (p.x, &p.rot) |x, *r| {
            const device_x = try p.a.dupe(f16, x);
            defer p.a.free(device_x);
            // planted: the device sees non-finite inputs as zero
            if (p.control == .nonfinite) for (device_x) |*v| {
                if (!std.math.isFinite(v.*)) v.* = 0;
            };
            r.* = try p.rig.input(std.mem.sliceAsBytes(device_x));
        }
        const base: u64 = p.trellis.buf.gpuAddress() + @as(u64, p.trellis.off);
        for (&p.desc, 0..) |*d, m| {
            var table: [experts]Desc = undefined;
            for (&table, 0..) |*t, e| {
                const at = base + @as(u64, (e * 2 + m) * per * 2);
                t.* = .{ .trellis = at, .suh = at, .svh = at, .bias = 0, .tile_k_stride = (n / 16) * width.tileWords() * 2, .tile_n_stride = width.tileWords() * 2, .halves = width.halves, .codebook = 2, .suh_signs = 0, .svh_signs = 0, .has_bias = 0 };
            }
            d.* = try p.rig.input(std.mem.sliceAsBytes(&table));
        }
        // the group kernel's tables: pairs bucketed by expert, and the active experts after the dispatch arguments
        var counts: [experts]u32 = @splat(0);
        var members: [experts * cap]u32 = @splat(0);
        for (0..pairs) |q| {
            const e = expertOf(q, pairs);
            members[e * cap + counts[e]] = @intCast(q);
            counts[e] += 1;
        }
        p.counts = try p.rig.input(std.mem.asBytes(&counts));
        p.members = try p.rig.input(std.mem.asBytes(&members));
        const meta = try p.device.buffer(kn.exl3_meta_active_off + 4 * experts, mtl.ResourceOptions.shared);
        p.meta = meta;
        const mw = meta.slice(u32, kn.exl3_meta_active_off / 4 + experts);
        @memset(mw, 0);
        p.active = 0;
        for (counts, 0..) |count_e, e| if (count_e > 0) {
            mw[kn.exl3_meta_active_off / 4 + p.active] = @intCast(e);
            p.active += 1;
        };
        mw[0] = @intCast(n / 32);
        mw[1] = p.active;
        mw[2] = 2;
        for (&p.sums) |*s| s.* = try p.rig.output(pairs * n * 4);
        return true;
    }

    pub fn run(p: *Probe) !void {
        defer p.runs += 1;
        const s = p.shape;
        // planted: every other run feeds the up inputs to the gate; or the sums stop one split-K step short
        const swap = p.control == .repeat and p.runs % 2 == 1;
        const k: u32 = @intCast(if (p.control == .shapes) s.k - 128 else s.k);
        const ref = struct {
            fn of(r: rig_.Ref) kn.Ref {
                return .{ .buf = r.buf, .off = r.off };
            }
        }.of;
        const pass = p.rig.begin();
        pass.e.useResource(p.trellis.buf, mtl.ResourceUsage.read);
        kn.exl3MatmulGu2M5(&p.pipes, pass.e, ref(p.rot[if (swap) 1 else 0]), ref(p.rot[1]), ref(p.desc[0]), ref(p.desc[1]), ref(p.counts), ref(p.members), p.meta.?, ref(p.sums[0]), ref(p.sums[1]), .{ .k = k, .n = @intCast(s.n), .cap = cap, .experts = experts }, @intCast(s.rows));
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return 2 * p.shape.rows * p.shape.n;
    }

    fn terms(p: *Probe, m: usize, q: usize, j: usize, t: []f64) void {
        const k = p.shape.k;
        const w = p.w[expertOf(q, p.shape.rows) * 2 + m];
        for (t, 0..) |*v, i| v.* = @as(f64, p.x[m][q * k + i]) * @as(f64, w[i * p.shape.n + j]);
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const t = try p.a.alloc(f64, p.shape.k);
        defer p.a.free(t);
        for (0..2) |m| for (0..p.shape.rows) |q| for (0..p.shape.n) |j| {
            p.terms(m, q, j, t);
            var sum: f64 = 0;
            var abs: f64 = 0;
            for (t) |v| {
                sum += v;
                abs += @abs(v);
            }
            const o = (m * p.shape.rows + q) * p.shape.n + j;
            want[o] = sum;
            mag[o] = abs;
        };
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const t = try p.a.alloc(f64, p.shape.k);
        defer p.a.free(t);
        for (0..2) |m| for (0..p.shape.rows) |q| for (0..p.shape.n) |j| {
            p.terms(m, q, j, t);
            out[(m * p.shape.rows + q) * p.shape.n + j] = contract.rows.sumIn(acc, order, t);
        };
    }
};

pub const list = [_]struct { control: ?g.Gate, name: []const u8 }{
    .{ .control = null, .name = "metal glm dsa m5 glm_exl3_matmul_gu2_m5 mul1 4bpw gate and up" },
    .{ .control = .nonfinite, .name = "control: metal glm dsa m5 exl3 gate/up, non-finite inputs zeroed on the device" },
    .{ .control = .repeat, .name = "control: metal glm dsa m5 exl3 gate/up, every other run feeding the up inputs to the gate" },
    .{ .control = .shapes, .name = "control: metal glm dsa m5 exl3 gate/up, the sums one split-K step short" },
    .{ .control = .sums, .name = "control: metal glm dsa m5 exl3 gate/up, one stored trellis word changed" },
};
