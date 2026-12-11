//! Pure Metal 3.2 EXL3 fast indirect-bucketed MoE (`moe16` W=8 and `moe128` 128-col) under Gates 1-4 + controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_mod = contract.rows;
const ex = tf.exl3_projection;
const fast = tf.exl3_fast;
const fmt = ex.format;
const base = "dsv41 exl3 fast ";
const num_experts = 4;
const expert_halves = [num_experts]u16{ 6, 5, 8, 6 };

pub const Variant = struct { moe128: bool = false, ctl: u8 = 0 };

const why = "K sums of decoded fp16 trellis weights: gate 4 proves fp16 accumulator overflow via stress inputs";

fn depth(s: c.Shape) usize {
    return s.k + 32;
}

const served = [_]c.Shape{
    .{ .rows = 16, .n = 256, .k = 512 },
    .{ .rows = 1, .n = 256, .k = 512 },
    .{ .rows = 5, .n = 256, .k = 512 },
    .{ .rows = 18, .n = 256, .k = 512 },
    .{ .rows = 24, .n = 256, .k = 512 },
};

pub fn spec(name: []const u8) c.Spec {
    return .{
        .name = name,
        .accum = .f32,
        .depth = depth,
        .ops = 4,
        .out = .f32,
        .tiles = .{ .{}, .{ .size = 256, .step = 128, .min = 128 }, .{ .size = 256, .step = 128, .min = 128 } },
        .served = &served,
        .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = why },
    };
}

pub const MoeProj = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    name: []const u8,
    pipes: fast.Pipelines,
    shape: c.Shape = undefined,
    words: [num_experts][]i16 = @splat(&.{}),
    suh: [num_experts][]u16 = @splat(&.{}),
    svh: [num_experts][]u16 = @splat(&.{}),
    wq: [num_experts][]f16 = @splat(&.{}),
    xh: []u16 = &.{},
    route_h: []u32 = &.{},
    mats: [num_experts]ex.Matrix = undefined,
    descs: rig_.Ref = undefined,
    routes: rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, v: Variant, name: []const u8) !MoeProj {
        var p: MoeProj = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .v = v, .name = name, .pipes = undefined };
        if (v.ctl == 0) {
            p.pipes = try fast.Pipelines.loadWith(device, .{ .moe128 = v.moe128 });
        } else {
            const text = try std.fmt.allocPrint(a, "#define TF_FAST_CTL {d}\n{s}", .{ v.ctl, sources.core_exl3_fast });
            defer a.free(text);
            p.pipes = try fast.Pipelines.loadSource(device, text, .{ .moe128 = v.moe128 });
        }
        return p;
    }

    pub fn deinit(p: *MoeProj) void {
        p.drop();
        p.pipes.deinit();
        p.rig.deinit();
    }

    fn drop(p: *MoeProj) void {
        for (0..num_experts) |i| {
            p.a.free(p.words[i]);
            p.a.free(p.suh[i]);
            p.a.free(p.svh[i]);
            p.a.free(p.wq[i]);
            p.words[i] = &.{};
            p.suh[i] = &.{};
            p.svh[i] = &.{};
            p.wq[i] = &.{};
        }
        p.a.free(p.xh);
        p.a.free(p.route_h);
        p.xh = &.{};
        p.route_h = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *MoeProj) g.Kernel {
        const control: ?g.Gate = switch (p.v.ctl) {
            1, 2 => .shapes,
            3 => .sums,
            else => null,
        };
        return .{ .spec = spec(p.name), .ctx = p, .vt = &vt, .control = control };
    }

    const vt = g.hooks(MoeProj);

    fn view(r: rig_.Ref) ex.View {
        return .{ .buffer = r.buf, .offset = r.off };
    }

    pub fn prepare(p: *MoeProj, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k % 128 != 0 or shape.n % 128 != 0 or shape.rows == 0 or shape.rows > fast.moe_plan_max_rows) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        p.xh = try p.a.alloc(u16, shape.rows * shape.k);
        p.route_h = try p.a.alloc(u32, shape.rows);
        for (p.route_h, 0..) |*rt, i| rt.* = @intCast(i % num_experts);

        var desc_arr: [num_experts]ex.ExpertDescriptor = undefined;
        for (0..num_experts) |ei| {
            const width = fmt.Width{ .halves = expert_halves[ei] };
            p.words[ei] = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
            p.suh[ei] = try p.a.alloc(u16, shape.k);
            p.svh[ei] = try p.a.alloc(u16, shape.n);
            if (fill == .stress) {
                @memset(p.words[ei], -1);
                @memset(p.suh[ei], 0x3c00);
                @memset(p.svh[ei], 0x3c00);
            } else {
                for (p.words[ei]) |*w| w.* = rng.int(i16);
                for (p.suh[ei]) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
                for (p.svh[ei]) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
            }
            const tr = try p.rig.input(std.mem.sliceAsBytes(p.words[ei]));
            const su = try p.rig.input(std.mem.sliceAsBytes(p.suh[ei]));
            const sv = try p.rig.input(std.mem.sliceAsBytes(p.svh[ei]));
            p.mats[ei] = .{ .trellis = view(tr), .suh = view(su), .svh = view(sv), .k = shape.k, .n = shape.n, .width = width, .codebook = .mul1 };
            desc_arr[ei] = try ex.descriptor(p.mats[ei]);
        }

        if (fill == .stress) {
            @memset(p.xh, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                p.xh[r * shape.k + b * 128] = c.toBf16(46336);
            };
        } else {
            for (p.xh) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            if (fill == .nonfinite and shape.rows > 3) {
                p.xh[1 * shape.k + 3] = 0x7fc0; // NaN in row 1
                @memset(p.xh[2 * shape.k .. 3 * shape.k], 0);
                p.xh[2 * shape.k] = 0x7f80; // +Inf in row 2
                @memset(p.xh[3 * shape.k .. 4 * shape.k], 0);
                p.xh[3 * shape.k] = 0xff80; // -Inf in row 3
            }
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.xh));
        p.routes = try p.rig.input(std.mem.sliceAsBytes(p.route_h));
        p.descs = try p.rig.input(std.mem.sliceAsBytes(&desc_arr));
        p.y = try p.rig.output(shape.rows * shape.n * 4);
        p.scratch = try p.rig.scratch(try fast.scratchBytes(shape.k, shape.n, shape.rows, 1));
        return true;
    }

    pub fn run(p: *MoeProj) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        for (p.mats) |m| ex.useMatrix(pass.e, m);
        try fast.encode.encodeIndexed(&p.pipes, pass.e, .{
            .descriptors = view(p.descs),
            .count = num_experts,
            .k = s.k,
            .n = s.n,
        }, view(p.x), view(p.y), view(p.scratch), .{
            .count = s.rows,
            .x_stride = s.k,
            .y_stride = s.n,
            .output = .f32,
            .routes = .{ .ids = view(p.routes), .repeat = 1 },
        }, .{ .force_moe128 = p.v.moe128, .force_bucketed = true });
        try p.rig.finish(pass);
    }

    pub fn count(p: *MoeProj) usize {
        return p.shape.rows * p.shape.n;
    }

    fn outputs(p: *MoeProj, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const s = p.shape;
        for (0..num_experts) |ei| {
            if (p.wq[ei].len == 0) {
                p.wq[ei] = try p.a.alloc(f16, s.k * s.n);
                fmt.unpack(p.mats[ei].width, .mul1, p.words[ei], s.k / 16, s.n / 16, p.wq[ei]);
            }
        }
        const rot = try p.a.alloc(f16, s.k);
        defer p.a.free(rot);
        const t = try p.a.alloc(f64, s.k);
        defer p.a.free(t);
        const abs = try p.a.alloc(f64, s.n);
        defer p.a.free(abs);
        const sums = try p.a.alloc(f64, s.n);
        defer p.a.free(sums);
        for (0..s.rows) |r| {
            const ei = p.route_h[r];
            // Mirror rotate_in: bf16 x * f16 su -> 128-elem Hadamard -> f16
            var b: usize = 0;
            while (b < s.k) : (b += 128) {
                var blk: [128]f32 = undefined;
                for (0..128) |i| {
                    const sc: f32 = @floatCast(@as(f16, @bitCast(p.suh[ei][b + i])));
                    blk[i] = c.fromBf16(p.xh[r * s.k + b + i]) * sc;
                }
                ex.decoder.hadamard(&blk);
                for (0..128) |i| rot[b + i] = @floatCast(blk[i]);
            }
            for (0..s.n) |j| {
                var total: f64 = 0;
                var m: f64 = 0;
                for (0..s.k) |k| {
                    const prod: f64 = @as(f64, @floatCast(rot[k])) * @as(f64, @floatCast(p.wq[ei][k * s.n + j]));
                    t[k] = prod;
                    total += prod;
                    m += @abs(prod);
                }
                sums[j] = if (acc) |ac| rows_mod.sumIn(ac, order, t) else total;
                abs[j] = m;
            }
            // Output Hadamard + sv scale in f64
            var nb: usize = 0;
            while (nb < s.n) : (nb += 128) {
                var h: [128]f64 = sums[nb..][0..128].*;
                var step: usize = 1;
                while (step < 128) : (step *= 2) {
                    var base_i: usize = 0;
                    while (base_i < 128) : (base_i += 2 * step) {
                        for (0..step) |i| {
                            const u = h[base_i + i];
                            const v = h[base_i + i + step];
                            h[base_i + i] = u + v;
                            h[base_i + i + step] = u - v;
                        }
                    }
                }
                var blk_abs: f64 = 0;
                for (0..128) |i| blk_abs += abs[nb + i];
                for (0..128) |i| {
                    const sc: f64 = @floatCast(@as(f16, @bitCast(p.svh[ei][nb + i])));
                    want[r * s.n + nb + i] = (h[i] * 0.08838834764831845) * sc;
                    if (mag) |mg| mg[r * s.n + nb + i] = @abs(sc) * blk_abs * 0.08838834764831845;
                }
            }
        }
    }

    pub fn reference(p: *MoeProj, want: []f64, mag: []f64) !void {
        return p.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(p: *MoeProj, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.outputs(out, null, acc, order);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*MoeProj) = .empty,

    const list = [_]struct { v: Variant, name: []const u8 }{
        .{ .v = .{ .moe128 = false }, .name = base ++ "moe16 indirect-bucketed W=8" },
        .{ .v = .{ .moe128 = true }, .name = base ++ "moe128 indirect-bucketed 128-col" },
        .{ .v = .{ .moe128 = false, .ctl = 1 }, .name = base ++ "moe16 control: bad mul1 constant" },
        .{ .v = .{ .moe128 = false, .ctl = 2 }, .name = base ++ "moe16 control: dropped K warp" },
        .{ .v = .{ .moe128 = false, .ctl = 3 }, .name = base ++ "moe16 control: fp16 accumulator" },
        .{ .v = .{ .moe128 = true, .ctl = 2 }, .name = base ++ "moe128 control: dropped KW split" },
        .{ .v = .{ .moe128 = true, .ctl = 3 }, .name = base ++ "moe128 control: fp16 accumulator" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(MoeProj);
            errdefer a.destroy(p);
            p.* = try MoeProj.init(a, device, queue, entry.v, entry.name);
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
