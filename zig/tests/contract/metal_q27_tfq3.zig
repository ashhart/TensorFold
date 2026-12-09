//! The 25 production TFQ3 pipelines enter the normal Metal numeric gates with guarded format fixtures.
const std = @import("std");
const mtl = @import("metal");
const family = @import("tensorfold").qwen27;
const dispatch = family.tfq3_dispatch;
const ref = family.tfq3_reference;
const contract = @import("contract");
const catalogue = contract.q27_tfq3;
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");

pub const Suite = struct {
    a: std.mem.Allocator = undefined,
    probes: std.ArrayList(*Probe) = .empty,
    pub fn create(a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        try s.collect(a, d, q, only, kernels);
        return s;
    }
    pub fn destroy(s: *Suite) void {
        const a = s.a;
        s.deinit(a);
        a.destroy(s);
    }
    pub fn collect(s: *Suite, a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        for (catalogue.names, 0..) |symbol, i| for ([_]bool{ false, true }) |bad| {
            const name = try std.fmt.allocPrint(a, "{s}qwen27 tfq3 {s}", .{ if (bad) "control: " else "", symbol });
            if (only) |filter| if (std.mem.indexOf(u8, name, filter) == null) {
                a.free(name);
                continue;
            };
            errdefer a.free(name);
            try s.probes.ensureUnusedCapacity(a, 1);
            try kernels.ensureUnusedCapacity(a, 1);
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = d, .queue = q }, .index = i, .bad = bad, .name = name };
            errdefer p.deinit();
            s.probes.appendAssumeCapacity(p);
            kernels.appendAssumeCapacity(p.kernel());
        };
    }
    pub fn deinit(s: *Suite, a: std.mem.Allocator) void {
        for (s.probes.items) |p| {
            a.free(p.name);
            p.deinit();
            a.destroy(p);
        }
        s.probes.deinit(a);
    }
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    index: usize,
    bad: bool,
    name: []const u8,
    pipes: ?dispatch.Pipes = null,
    shape: c.Shape = undefined,
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    scales: rig_.Ref = undefined,
    tables: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    x_stride: usize = 0,
    y_stride: usize = 0,
    joined: std.ArrayList(u8) = .empty,
    sr_split: u32 = 128,

    pub fn deinit(p: *Probe) void {
        if (p.pipes) |*pipes| pipes.deinit();
        p.joined.deinit(p.a);
        p.rig.deinit();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = catalogue.spec(p.index, p.name), .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null };
    }
    const vt = blk: {
        var v = g.hooks(Probe);
        v.output = output;
        v.intact = intact;
        break :blk v;
    };
    fn typed(p: *Probe, comptime T: type, b: rig_.Ref, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.rig.bytes(b, n * @sizeOf(T))));
    }
    fn input(p: *Probe, comptime T: type, n: usize) !rig_.Ref {
        const b = try p.a.alloc(T, n);
        defer p.a.free(b);
        @memset(b, 0);
        return p.rig.input(std.mem.sliceAsBytes(b));
    }
    fn ensurePipes(p: *Probe) !void {
        if (p.pipes != null) return;
        p.pipes = try dispatch.Pipes.init(p.a, p.rig.device);
        if (!p.bad) return;
        const source = try dispatch.buildSource(p.a, p.rig.device.tensorUnits());
        defer p.a.free(source);
        const from = if (p.index == 2 or p.index == 3) "= bfloat(acc" else "* pw_sgn(";
        const to = if (p.index == 2 or p.index == 3) "= bfloat(-acc" else "* -pw_sgn(";
        if (std.mem.count(u8, source, from) == 0) return error.MissingTfq3Control;
        const mutated = try std.mem.replaceOwned(u8, p.a, source, from, to);
        defer p.a.free(mutated);
        const lib = try mtl.Library.fromSource(p.rig.device, mutated, mtl.CompileOptions.mlx());
        defer lib.deinit();
        // Negating the input rotation alone changes the complete projection's sign.
        const selected = if (p.index >= 4) @as(usize, 0) else p.index;
        const pipe = try mtl.Pipeline.init(p.rig.device, lib, catalogue.names[selected], false);
        p.pipes.?.list[selected].deinit();
        p.pipes.?.list[selected] = pipe;
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.rig.reset();
        try p.ensurePipes();
        p.shape = s;
        p.x_stride = (if (p.index == 0) s.n else s.k) + 8;
        p.y_stride = s.n + 8;
        p.sr_split = if (seed & 1 == 0) 128 else 0;
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        if (p.index == 1) {
            p.x = try p.input(f32, s.rows * s.n * 8);
            for (p.typed(f32, p.x, s.rows * s.n * 8)) |*v| v.* = (random.float(f32) - 0.5) / 8;
            if (fill == .nonfinite) p.typed(f32, p.x, s.rows * s.n * 8)[0] = std.math.inf(f32);
        } else {
            p.x = try p.input(u16, s.rows * p.x_stride);
            for (p.typed(u16, p.x, s.rows * p.x_stride)) |*v| v.* = c.toBf16((random.float(f32) - 0.5) / 4);
            if (fill == .nonfinite) {
                const x = p.typed(u16, p.x, s.rows * p.x_stride);
                x[0] = c.toBf16(std.math.inf(f32));
                if (s.rows > 1) x[p.x_stride] = c.toBf16(std.math.nan(f32));
            }
        }
        if (p.index == 2 or p.index == 3) {
            p.w = try p.input(u16, s.n * s.k);
            for (p.typed(u16, p.w, s.n * s.k)) |*v| v.* = c.toBf16((random.float(f32) - 0.5) / 4);
        } else if (p.index >= 4) {
            const bits = catalogue.bits(p.index);
            const words = try family.tfq3_check.matWords(s.n, s.k, bits);
            const scale_count = try family.tfq3_check.matScales(s.n, s.k);
            p.w = try p.input(u32, words);
            for (p.typed(u32, p.w, words)) |*v| v.* = random.int(u32);
            p.scales = try p.input(u16, scale_count);
            @memset(p.typed(u16, p.scales, scale_count), ref.f32ToF16Bits(0.03125));
            const tables = ref.makeTables(random);
            p.tables = try p.rig.input(std.mem.asBytes(&tables));
        }
        p.y = try p.rig.output(s.rows * p.y_stride * 2);
        return true;
    }
    fn asRef(b: rig_.Ref) family.projection.Ref {
        return .{ .buffer = b.buf, .offset = b.off };
    }
    pub fn run(p: *Probe) !void {
        const s = p.shape;
        const pass = p.rig.begin();
        const pipes = &p.pipes.?;
        if (p.index <= 1) {
            pass.e.setPipeline(pipes.list[p.index]);
            pass.e.setBuffer(p.x.buf, p.x.off, 0);
            pass.e.setBuffer(p.y.buf, p.y.off, 1);
            pass.e.setValue(dispatch.DenseDims{ .rows = @intCast(s.rows), .n = @intCast(s.n), .k = @intCast(s.n), .ldx = @intCast(p.x_stride), .ldo = @intCast(p.y_stride), .sr_split = p.sr_split, .ksplit = 8 }, 2);
            pass.e.dispatchGroups(mtl.Size.of(s.n / 128, s.rows, 1), mtl.Size.of(32, 1, 1));
        } else if (p.index < 4) {
            try dispatch.encodeBf16(pipes, pass.e, asRef(p.w), @intCast(s.n), @intCast(s.k), asRef(p.x), @intCast(p.x_stride), asRef(p.y), @intCast(p.y_stride), @intCast(s.rows));
        } else {
            const handle: family.projection.Tfq3 = .{ .words = asRef(p.w), .scales = asRef(p.scales), .tables = asRef(p.tables), .sr_split = p.sr_split };
            try dispatch.encodeTfq3(pipes, pass.e, handle, catalogue.bits(p.index), @intCast(s.n), @intCast(s.k), asRef(p.x), @intCast(p.x_stride), asRef(p.y), @intCast(p.y_stride), @intCast(s.rows));
        }
        try p.rig.finish(pass);
    }
    fn output(ctx: *anyopaque) ![]const u8 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        p.joined.clearRetainingCapacity();
        const stride = if (p.index == 0) p.shape.n else p.y_stride;
        const bytes = p.rig.bytes(p.y, p.shape.rows * p.y_stride * 2);
        for (0..p.shape.rows) |r| try p.joined.appendSlice(p.a, bytes[r * stride * 2 ..][0 .. p.shape.n * 2]);
        return p.joined.items;
    }
    fn intact(ctx: *anyopaque) !bool {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        if (!try p.rig.intact()) return false;
        const y = p.typed(u16, p.y, p.shape.rows * p.y_stride);
        if (p.index == 0) {
            for (y[p.count()..]) |v| if (v != 0xffff) return false;
        } else for (0..p.shape.rows) |r| {
            for (y[r * p.y_stride + p.shape.n ..][0 .. p.y_stride - p.shape.n]) |v| if (v != 0xffff) return false;
        }
        return true;
    }
    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.shape.n;
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const s = p.shape;
        if (p.index >= 4) {
            const x = try p.a.alloc(u16, s.rows * s.k);
            defer p.a.free(x);
            for (0..s.rows) |r| @memcpy(x[r * s.k ..][0..s.k], p.typed(u16, p.x, s.rows * p.x_stride)[r * p.x_stride ..][0..s.k]);
            const tables: *const ref.Q27PwV3Tables = @ptrCast(@alignCast(p.rig.bytes(p.tables, @sizeOf(ref.Q27PwV3Tables))));
            const values = try ref.cpuTfq3Ref(p.a, catalogue.bits(p.index), s.n, s.k, p.sr_split, p.typed(u32, p.w, try family.tfq3_check.matWords(s.n, s.k, catalogue.bits(p.index))), p.typed(u16, p.scales, try family.tfq3_check.matScales(s.n, s.k)), tables, x, s.rows, mag);
            defer p.a.free(values);
            @memcpy(want, values);
        } else if (p.index >= 2) {
            const x = p.typed(u16, p.x, s.rows * p.x_stride);
            const w = p.typed(u16, p.w, s.n * s.k);
            for (want, mag, 0..) |*value, *magnitude, i| {
                value.* = 0;
                magnitude.* = 0;
                for (0..s.k) |k| {
                    const product = @as(f64, c.fromBf16(x[i / s.n * p.x_stride + k])) * c.fromBf16(w[i % s.n * s.k + k]);
                    value.* += product;
                    magnitude.* += @abs(product);
                }
            }
        } else {
            for (0..s.rows) |r| for (0..s.n / 128) |b| {
                var block: [128]f64 = undefined;
                var magnitude: f64 = 0;
                for (&block, 0..) |*v, i| {
                    const col = b * 128 + i;
                    v.* = if (p.index == 0) @as(f64, c.fromBf16(p.typed(u16, p.x, s.rows * p.x_stride)[r * p.x_stride + col])) * ref.pwSgn(0x12345678, @intCast(col)) else 0;
                    if (p.index == 1) for (0..8) |part| {
                        v.* += p.typed(f32, p.x, s.rows * s.n * 8)[(part * s.rows + r) * s.n + col];
                    };
                    magnitude += @abs(v.*);
                }
                ref.fwht128(&block);
                for (block, 0..) |v, i| {
                    const at = r * s.n + b * 128 + i;
                    want[at] = v * (if (p.index == 1) ref.pwSgn(0x9E3779B9, family.tfq3_plan.signRow(@intCast(b * 128), p.sr_split) + @as(u32, @intCast(i))) else 1);
                    mag[at] = magnitude / @sqrt(128.0);
                }
            };
        }
    }
    pub fn bounds(p: *Probe, want: []const f64, mag: []const f64, allow: []f64) !void {
        const half_dots = p.index >= 4 and p.index < 22;
        const half_error = if (p.index >= 4) c.unit(.f16) + (if (half_dots) c.gamma(16, c.unit(.f16)) else @as(f64, 0)) else 0;
        const float_error = c.gamma(2 * @as(f64, @floatFromInt(p.shape.k)) + 24, c.unit(.f32));
        const out_unit = if (p.index == 0) c.unit(.f16) else c.unit(.bf16);
        for (want, mag, allow) |value, magnitude, *a| {
            const work = (half_error + float_error) * magnitude;
            a.* = work + out_unit * (@abs(value) + work) + 0x1p-126;
        }
    }
    pub fn simulate(p: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try p.a.alloc(f64, out.len);
        defer p.a.free(mag);
        // No narrower-accumulator discrimination is claimed by these stored-format compositions.
        try p.reference(out, mag);
    }
};
