//! Explicit GLM DSA prompt precision: production BF16/INT8 compositions against their stated rounded formula.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const pp = tf.exlr8_prompt;
const dg = tf.exlr8_dense_gpu;
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const rig_ = @import("rig.zig");
const K = 512;
const N = 256;
const stride = N + 8;
const Mode = enum { bf16, int8, bf16_i8, fast, narrow, narrow_many, tile64, nax };
fn depth(_: c.Shape) usize {
    return K * 2;
}
pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    format: u32,
    mode: Mode,
    dp: ?dg.Pipelines = null,
    xb: rig_.Ref = undefined,
    ngroups: usize = 8,
    bad: bool,
    name: []const u8,
    pipes: ?pp.Pipelines = null,
    rows: usize = 0,
    x: rig_.Ref = undefined,
    w: rig_.Ref = undefined,
    jobs: rig_.Ref = undefined,
    groups: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    xq: rig_.Ref = undefined,
    wq: rig_.Ref = undefined,
    gathered: std.ArrayList(u8) = .empty,
    pub fn deinit(p: *Probe) void {
        if (p.dp) |*dp| dp.deinit();
        if (p.pipes) |*pipes| pipes.deinit();
        p.gathered.deinit(p.a);
        p.rig.deinit();
    }
    pub fn kernel(p: *Probe) g.Kernel {
        const rows = switch (p.mode) {
            .fast, .narrow, .narrow_many => &[_]c.Shape{ .{ .rows = 1, .n = N, .k = K }, .{ .rows = 2, .n = N, .k = K }, .{ .rows = 4, .n = N, .k = K }, .{ .rows = 5, .n = N, .k = K }, .{ .rows = 8, .n = N, .k = K }, .{ .rows = 16, .n = N, .k = K } },
            .int8, .bf16_i8 => &[_]c.Shape{ .{ .rows = 256, .n = N, .k = K }, .{ .rows = 257, .n = N, .k = K } },
            else => &[_]c.Shape{ .{ .rows = 127, .n = N, .k = K }, .{ .rows = 128, .n = N, .k = K }, .{ .rows = 129, .n = N, .k = K } },
        };
        return .{ .spec = .{ .name = p.name, .accum = .f32, .out = .f32, .depth = depth, .served = rows, .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "Explicit operand rounding is included in the independent formula; SIMD dots use full F32 operands" } }, .ctx = p, .vt = &vt, .control = if (p.bad) .shapes else null };
    }
    const vt = blk: {
        var v = g.hooks(Probe);
        v.output = output;
        v.intact = intact;
        break :blk v;
    };
    fn bytes(p: *Probe, b: rig_.Ref, n: usize) []u8 {
        return p.rig.bytes(b, n);
    }
    fn values(p: *Probe, comptime T: type, b: rig_.Ref, n: usize) []T {
        return @alignCast(std.mem.bytesAsSlice(T, p.bytes(b, n * @sizeOf(T))));
    }
    pub fn prepare(p: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.n != N or s.k != K) return false;
        p.rig.reset();
        p.rows = s.rows;
        if (p.pipes == null) p.pipes = try pp.Pipelines.load(p.a, p.rig.device);
        if (p.mode == .fast or p.mode == .narrow or p.mode == .narrow_many) {
            if (p.dp == null) p.dp = try dg.Pipelines.load(p.rig.device);
        }
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        const x = try p.a.alloc(f32, s.rows * (K + 8));
        defer p.a.free(x);
        for (x) |*v| v.* = @as(f32, @floatFromInt(random.intRangeAtMost(i16, -127, 127))) / 129;
        if (fill == .nonfinite) {
            x[0] = std.math.inf(f32);
            if (s.rows > 1) x[K + 8] = std.math.nan(f32);
        }
        if (p.mode == .bf16_i8) for (x) |*v| {
            v.* = c.fromBf16(c.toBf16(v.*));
        };
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const xb = try p.a.alloc(u16, x.len);
        defer p.a.free(xb);
        for (x, xb) |v, *b| b.* = c.toBf16(v);
        p.xb = try p.rig.input(std.mem.sliceAsBytes(xb));
        const element: usize = if (p.format == 4) 1 else if (p.format == 6) 2 else 4;
        const data = try p.a.alloc(u8, N * K * element + N / 128 * (K / 128) * 4);
        defer p.a.free(data);
        @memset(data, 0);
        for (0..N * K) |i| {
            const v: f32 = @as(f32, @floatFromInt(random.intRangeAtMost(i16, -127, 127))) / 129;
            if (p.format == 4) data[i] = @as(u8, @intCast(random.intRangeAtMost(u7, 0x20, 0x40))) | (if (v < 0) @as(u8, 128) else 0) else if (p.format == 6) std.mem.writeInt(u16, data[i * 2 ..][0..2], c.toBf16(v), .little) else std.mem.writeInt(u32, data[i * 4 ..][0..4], @bitCast(v), .little);
        }
        for (0..N / 128 * (K / 128)) |i| std.mem.writeInt(u32, data[N * K * element + i * 4 ..][0..4], @bitCast(@as(f32, 0.03125)), .little);
        p.w = try p.rig.input(data);
        const job: tf.exlr8.job.DenseJob = .{ .format = p.format, .out0 = 0, .outs = N, .in0 = 0, .ins = K, .out_total = N, .in_total = K, .w = p.w.off, .s = p.w.off + N * K * element };
        p.jobs = try p.rig.input(std.mem.asBytes(&job));
        p.ngroups = switch (p.mode) {
            .narrow => N / 8,
            .narrow_many => 96,
            else => N / 32,
        };
        const groups = try p.a.alloc([2]u32, p.ngroups);
        defer p.a.free(groups);
        for (groups, 0..) |*v, i| v.* = .{ @intCast(p.jobs.off / @sizeOf(tf.exlr8.job.DenseJob)), @intCast(i) };
        p.groups = try p.rig.input(std.mem.sliceAsBytes(groups));
        p.y = try p.rig.output(s.rows * stride * 4);
        p.xq = try p.rig.scratch(s.rows * K * 2 + s.rows * 4 + 256);
        p.wq = try p.rig.scratch(N * K * 2 + N * 4 + 256);
        return true;
    }
    fn tables(p: *Probe) dg.Tables {
        return .{ .weights = p.w.buf, .jobs = p.jobs.buf, .groups = p.groups.buf, .groups_off = p.groups.off, .count = p.ngroups, .fast = p.dp != null, .narrow = p.mode == .narrow or p.mode == .narrow_many, .groups128 = if (p.mode == .nax) p.groups.buf else null, .groups128_off = p.groups.off, .count128 = if (p.mode == .nax) N / 128 else 0, .m4_allowed = true, .m4_job = @intCast(p.jobs.off / @sizeOf(tf.exlr8.job.DenseJob)), .m4_njobs = 1, .m4_ins = K, .m4_outs = N, .m4_i8 = p.mode == .int8 or p.mode == .bf16_i8, .m4_sub_outs = .{ N, 0, 0, 0 }, .m4_sub_fmt = .{ @intCast(p.format), 0, 0, 0 } };
    }
    fn view(b: rig_.Ref) dg.Ref {
        return .{ .buf = b.buf, .off = b.off };
    }
    pub fn run(p: *Probe) !void {
        const pass = p.rig.begin();
        const rows = p.rows - @intFromBool(p.bad);
        if (p.dp) |*dp| {
            try dg.encodeProject(dp, pass.e, view(p.x), p.tables(), view(p.y), rows, K + 8, stride, true);
        } else if (p.mode == .bf16_i8) {
            pp.encodeDenseM4I8CastX(&p.pipes.?, pass.e, view(p.xb), p.tables(), view(p.xq), rows, K + 8, true);
            pp.encodeDenseM4I8Prep(&p.pipes.?, pass.e, view(p.x), p.tables(), view(p.xq), view(p.wq), rows, K + 8, false);
            pass.e.barrier();
            pp.encodeDenseM4I8Run(&p.pipes.?, pass.e, p.tables(), view(p.xq), view(p.wq), view(p.y), rows, stride, true);
        } else if (p.mode == .tile64 or p.mode == .nax) {
            var pipes = p.pipes.?;
            if (p.mode == .tile64) pipes.has_nax = false;
            try pp.encodeDense(&pipes, pass.e, view(p.x), p.tables(), view(p.y), rows, K + 8, stride, true);
        } else try pp.encodeDenseM4(&p.pipes.?, pass.e, view(p.x), p.tables(), view(p.y), view(p.xq), view(p.wq), rows, K + 8, stride, true);
        try p.rig.finish(pass);
    }
    fn output(ctx: *anyopaque) ![]const u8 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        p.gathered.clearRetainingCapacity();
        const bytes_ = p.bytes(p.y, p.rows * stride * 4);
        for (0..p.rows) |r| try p.gathered.appendSlice(p.a, bytes_[r * stride * 4 ..][0 .. N * 4]);
        return p.gathered.items;
    }
    fn intact(ctx: *anyopaque) !bool {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        if (!try p.rig.intact()) return false;
        const y = p.values(u32, p.y, p.rows * stride);
        for (0..p.rows) |r| for (y[r * stride + N ..][0 .. stride - N]) |v| if (v != 0xffffffff) return false;
        return true;
    }
    pub fn count(p: *Probe) usize {
        return p.rows * N;
    }
    fn weight(p: *Probe, row: usize, col: usize) f32 {
        const i = row * K + col;
        if (p.format == 6) return c.fromBf16(p.values(u16, p.w, N * K)[i]);
        if (p.format == 7) return p.values(f32, p.w, N * K)[i];
        const q = p.bytes(p.w, N * K)[i];
        const h: u16 = (@as(u16, q & 128) << 8) | (@as(u16, q & 127) << 7);
        return @as(f32, @floatCast(@as(f16, @bitCast(h)))) * 256 * 0.03125;
    }
    fn quant(v: f32, maximum: f32) f32 {
        if (maximum == 0) return 0;
        const scaled = v * (127 / maximum);
        if (!std.math.isFinite(scaled)) return std.math.nan(f32);
        const low = @floor(scaled);
        const fraction = scaled - low;
        const even = @mod(low, 2) == 0;
        const rounded = if (fraction < 0.5 or (fraction == 0.5 and even)) low else low + 1;
        return @min(@max(rounded, -127), 127);
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const x = p.values(f32, p.x, p.rows * (K + 8));
        for (0..p.rows) |r| {
            var xm: f32 = 0;
            for (x[r * (K + 8) ..][0..K]) |v| xm = @max(xm, @abs(v));
            for (0..N) |n| {
                var wm: f32 = if (p.format == 4) 448 * 0.03125 else 0;
                if (p.format != 4) for (0..K) |k| {
                    wm = @max(wm, @abs(p.weight(n, k)));
                };
                var value: f64 = 0;
                var magnitude: f64 = 0;
                for (0..K) |k| {
                    const xv = x[r * (K + 8) + k];
                    const wv = p.weight(n, k);
                    const product = if (p.mode == .int8 or p.mode == .bf16_i8) @as(f64, quant(xv, xm)) * quant(wv, wm) else if (p.dp != null) @as(f64, xv) * wv else @as(f64, c.fromBf16(c.toBf16(xv))) * c.fromBf16(c.toBf16(wv));
                    value += product;
                    magnitude += @abs(product);
                }
                const scale: f64 = if (p.mode == .int8 or p.mode == .bf16_i8) @as(f32, xm * (1.0 / 127.0)) * @as(f64, @as(f32, wm * (1.0 / 127.0))) else 1;
                want[r * N + n] = value * scale;
                mag[r * N + n] = magnitude * @abs(scale);
            }
        }
    }
    pub fn simulate(p: *Probe, _: c.Accum, _: g.Order, out: []f64) !void {
        const mag = try p.a.alloc(f64, out.len);
        defer p.a.free(mag);
        try p.reference(out, mag);
    }
};

pub const Suite = struct {
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, a: std.mem.Allocator, d: mtl.Device, q: mtl.Queue, only: ?[]const u8, kernels: *std.ArrayList(g.Kernel)) !void {
        for ([_]u32{ 4, 6, 7 }) |format| for (std.enums.values(Mode)) |mode| for ([_]bool{ false, true }) |bad| {
            if (!d.tensorUnits() and mode != .fast and mode != .narrow and mode != .narrow_many and mode != .tile64) continue;
            const name = try std.fmt.allocPrint(a, "{s}glm dsa dense format{d} {s}", .{ if (bad) "control: " else "", format, @tagName(mode) });
            if (only) |filter| if (std.mem.indexOf(u8, name, filter) == null) {
                a.free(name);
                continue;
            };
            try s.probes.ensureUnusedCapacity(a, 1);
            try kernels.ensureUnusedCapacity(a, 1);
            const p = try a.create(Probe);
            p.* = .{ .a = a, .rig = .{ .a = a, .device = d, .queue = q }, .format = format, .mode = mode, .bad = bad, .name = name };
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
