//! GGUF row projection with FP32 metadata under the contract: synthetic weights, FP64 reference, planted controls.
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");
const ct = @import("contract");
const rig = @import("rig.zig");
const gout = @import("tensorfold").gguf_row_projection;
const Affine = ct.affine.Affine;
const c = ct.spec;
const g = ct.gates;

const served_g16 = [_]c.Shape{
    .{ .rows = 1, .n = 5120, .k = 6144 },
    .{ .rows = 3, .n = 256, .k = 5120 },
    .{ .rows = 4, .n = 64, .k = 768 },
};
const served_g32 = [_]c.Shape{
    .{ .rows = 1, .n = 5120, .k = 6144 },
    .{ .rows = 3, .n = 48, .k = 5120 },
    .{ .rows = 4, .n = 64, .k = 768 },
};

fn rowDepth(s: c.Shape) usize {
    return 16 + 3 * ((s.k + 511) / 512) + 8;
}

const Reg = struct { bits: u8, group: usize, name: []const u8, strided: bool = false, macro: ?[]const u8 = null };

const regs = [_]Reg{
    .{ .bits = 2, .group = 16, .name = "metal gguf row projection q2 g16" },
    .{ .bits = 3, .group = 16, .name = "metal gguf row projection q3 g16" },
    .{ .bits = 6, .group = 16, .name = "metal gguf row projection q6 g16" },
    .{ .bits = 4, .group = 32, .name = "metal gguf row projection q4 g32" },
    .{ .bits = 5, .group = 32, .name = "metal gguf row projection q5 g32" },
    .{ .bits = 8, .group = 32, .name = "metal gguf row projection q8 g32" },
    .{ .bits = 6, .group = 16, .name = "metal gguf row projection q6 g16 strided", .strided = true },
    .{ .bits = 6, .group = 16, .name = "control: metal gguf row projection q6 g16 bad group stride", .macro = "#define TF_GRP_BAD_GROUP 1\n" },
    .{ .bits = 4, .group = 32, .name = "control: metal gguf row projection q4 g32 bf16 narrowed meta", .macro = "#define TF_GRP_BAD_META 1\n" },
};

fn symbol(a: std.mem.Allocator, bits: u8, strided: bool) ![]u8 {
    return std.fmt.allocPrint(a, "tf_gguf_row_projection{s}_q{d}", .{ if (strided) "_strided" else "", bits });
}

const Probe = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    name: []const u8,
    bits: u8,
    group: usize,
    strided: bool,
    control: bool,
    pipes: *const gout.Pipelines,
    pipe: mtl.Pipeline,
    owns_pipe: bool = false,
    served: []const c.Shape,
    f: ?Affine = null,
    scales_f32: ?[]f32 = null,
    biases_f32: ?[]f32 = null,
    x: rig.Ref = undefined,
    w: rig.Ref = undefined,
    s: rig.Ref = undefined,
    b: rig.Ref = undefined,
    out: rig.Ref = undefined,
    packed_out: std.ArrayList(u8) = .empty,

    const vt = blk: {
        var v = g.hooks(Probe);
        v.output = packedOutputHook;
        break :blk v;
    };

    fn of(ctx: *anyopaque) *Probe {
        return @ptrCast(@alignCast(ctx));
    }

    fn packedOutputHook(ctx: *anyopaque) anyerror![]const u8 {
        const p = of(ctx);
        const f = p.f orelse return error.NotPrepared;
        const shape = f.shape;
        const ld = if (p.strided) shape.n + 16 else shape.n;
        const bytes = p.rig.bytes(p.out, shape.rows * ld * 2);
        p.packed_out.clearRetainingCapacity();
        for (0..shape.rows) |r| {
            try p.packed_out.appendSlice(p.a, bytes[r * ld * 2 ..][0 .. shape.n * 2]);
        }
        return p.packed_out.items;
    }

    fn kernel(p: *Probe) g.Kernel {
        const step = if (p.bits == 3 or p.bits == 5) 32 else p.group;
        return .{
            .spec = .{
                .name = p.name,
                .accum = .f32,
                .depth = rowDepth,
                .out = .bf16,
                .tiles = .{ .{ .size = 2 }, .{ .size = 8, .step = 8, .min = 8 }, .{ .size = 512, .step = step, .min = step } },
                .served = p.served,
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.control) .shapes else null,
        };
    }

    fn takes(p: *Probe, shape: c.Shape) !bool {
        if (shape.rows == 0) return false;
        const w = gout.Weights{ .w = undefined, .scales = undefined, .biases = undefined, .n = shape.n, .k = shape.k, .group = p.group, .bits = p.bits };
        w.validate() catch return false;
        return true;
    }

    fn fillMeta(p: *Probe, fill: g.Fill, seed: u64) !void {
        const scales = p.scales_f32.?;
        const biases = p.biases_f32.?;
        if (fill == .stress) {
            @memset(scales, 1.0);
            const half: f32 = @floatFromInt(@as(u64, 1) << @intCast(p.bits - 1));
            @memset(biases, -half);
            return;
        }
        var prng = std.Random.DefaultPrng.init(seed ^ 0x5a17c3d29e6b4f81);
        const rng = prng.random();
        const plant = fill == .random and p.bits == 4 and p.group == 32;
        for (scales, biases) |*s, *b| {
            if (plant) {
                const base: f32 = 1.0 + 3.0 / 1024.0;
                s.* = base;
                b.* = -8.0 * base + 0.0029296875;
            } else {
                s.* = rng.float(f32) * 0.02 + 0.001;
                b.* = -(rng.float(f32) * 0.15 + 0.001);
            }
        }
    }

    fn drop(p: *Probe) void {
        if (p.f) |f| {
            f.deinit();
            p.f = null;
        }
        if (p.scales_f32) |s| {
            p.a.free(s);
            p.scales_f32 = null;
        }
        if (p.biases_f32) |b| {
            p.a.free(b);
            p.biases_f32 = null;
        }
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        if (!try p.takes(shape)) return false;
        errdefer p.drop();
        p.f = try Affine.init(p.a, shape, p.bits, p.group);
        const ng = shape.n * (shape.k / p.group);
        p.scales_f32 = try p.a.alloc(f32, ng);
        p.biases_f32 = try p.a.alloc(f32, ng);
        try p.f.?.fill(fill, seed);
        try p.fillMeta(fill, seed);
        const words = try p.a.alloc(u32, shape.n * shape.k * p.bits / 32);
        defer p.a.free(words);
        p.f.?.words(words);
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.f.?.x));
        p.w = try p.rig.input(std.mem.sliceAsBytes(words));
        p.s = try p.rig.input(std.mem.sliceAsBytes(p.scales_f32.?));
        p.b = try p.rig.input(std.mem.sliceAsBytes(p.biases_f32.?));
        const ld = if (p.strided) shape.n + 16 else shape.n;
        const out_bytes = shape.rows * ld * 2;
        p.out = try p.rig.output(out_bytes);
        const host = p.rig.bytes(p.out, out_bytes);
        for (0..shape.rows * ld) |i| std.mem.writeInt(u16, host[i * 2 ..][0..2], 0xbeef, .little);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const f = p.f.?;
        const shape = f.shape;
        const w: gout.Weights = .{
            .w = p.w.buf,
            .w_off = p.w.off,
            .scales = p.s.buf,
            .s_off = p.s.off,
            .biases = p.b.buf,
            .b_off = p.b.off,
            .n = shape.n,
            .k = shape.k,
            .group = p.group,
            .bits = p.bits,
        };
        var call = if (p.strided) try gout.callStrided(p.pipes, w, shape.rows, shape.n + 16) else try gout.call(p.pipes, w, shape.rows);
        call.pipeline = p.pipe;
        const pass = p.rig.begin();
        gout.encode(pass.e, call, w, p.x.buf, p.x.off, p.out.buf, p.out.off);
        try p.rig.finish(pass);
        try p.verifyPadding();
    }

    fn verifyPadding(p: *Probe) !void {
        if (!p.strided) return;
        const f = p.f.?;
        const shape = f.shape;
        const ld = shape.n + 16;
        const bytes = p.rig.bytes(p.out, shape.rows * ld * 2);
        for (0..shape.rows) |r| for (shape.n..ld) |col| {
            const v = std.mem.readInt(u16, bytes[(r * ld + col) * 2 ..][0..2], .little);
            if (v != 0xbeef) return error.PaddingWritten;
        };
    }

    pub fn count(p: *Probe) usize {
        return p.f.?.outputs();
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const f = p.f.?;
        const shape = f.shape;
        const kg = shape.k / p.group;
        const scales = p.scales_f32.?;
        const biases = p.biases_f32.?;
        for (0..shape.rows) |r| for (0..shape.n) |j| {
            var total: f64 = 0;
            var terms: f64 = 0;
            for (0..kg) |gi| {
                var dot: f64 = 0;
                var xs: f64 = 0;
                var qa: f64 = 0;
                var xa: f64 = 0;
                for (gi * p.group..(gi + 1) * p.group) |i| {
                    const xv: f64 = c.fromBf16(f.x[r * shape.k + i]);
                    const q: f64 = @floatFromInt(f.codes[j * shape.k + i]);
                    dot += q * xv;
                    xs += xv;
                    qa += @abs(q * xv);
                    xa += @abs(xv);
                }
                const s: f64 = scales[j * kg + gi];
                const b: f64 = biases[j * kg + gi];
                total += s * dot + b * xs;
                terms += @abs(s) * qa + @abs(b) * xa;
            }
            want[r * shape.n + j] = total;
            mag[r * shape.n + j] = terms;
        };
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        try p.f.?.simulate(acc, order, out);
    }

    fn deinit(p: *Probe) void {
        if (p.owns_pipe) p.pipe.deinit();
        p.drop();
        p.rig.deinit();
        p.packed_out.deinit(p.a);
        p.a.free(p.name);
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    pipes: ?gout.Pipelines = null,
    libs: std.ArrayList(mtl.Library) = .empty,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for (regs) |reg| {
            if (only) |q| if (std.mem.indexOf(u8, reg.name, q) == null) continue;
            if (s.pipes == null) s.pipes = try gout.Pipelines.load(s.device);
            const fun = try symbol(s.a, reg.bits, reg.strided);
            defer s.a.free(fun);
            var pipeline: mtl.Pipeline = undefined;
            var owns = false;
            if (reg.macro) |head| {
                const text = try std.mem.concat(s.a, u8, &.{ head, sources.core_gguf_row_projection });
                defer s.a.free(text);
                const lib = try mtl.Library.fromSource(s.device, text, mtl.CompileOptions.mlx());
                errdefer lib.deinit();
                pipeline = try mtl.Pipeline.init(s.device, lib, fun, false);
                try s.libs.append(s.a, lib);
                owns = true;
            } else {
                const i = std.mem.indexOfScalar(u8, &gout.bit_widths, reg.bits).?;
                pipeline = if (reg.strided) s.pipes.?.strided[i] else s.pipes.?.plain[i];
            }
            const probe = blk: {
                errdefer if (owns) pipeline.deinit();
                const p = try s.a.create(Probe);
                errdefer s.a.destroy(p);
                const name = try s.a.dupe(u8, reg.name);
                errdefer s.a.free(name);
                p.* = .{
                    .a = s.a,
                    .rig = .{ .a = s.a, .device = s.device, .queue = s.queue },
                    .name = name,
                    .bits = reg.bits,
                    .group = reg.group,
                    .strided = reg.strided,
                    .control = reg.macro != null,
                    .pipes = &s.pipes.?,
                    .pipe = pipeline,
                    .owns_pipe = owns,
                    .served = if (reg.group == 16) &served_g16 else &served_g32,
                };
                try s.probes.append(s.a, p);
                break :blk p;
            };
            try s.kernels.append(s.a, probe.kernel());
        }
    }

    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        for (s.libs.items) |lib| lib.deinit();
        s.libs.deinit(s.a);
        if (s.pipes) |*pipes| pipes.deinit();
    }
};
