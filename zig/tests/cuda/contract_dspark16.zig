//! The DSpark-16 adapter's two local launches and replacement ring attention from the production cubin.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("contract");
const g = ct.gates;
const c = ct.spec;
const rec = ct.registry.dspark16;
const Rig = @import("contract_rig.zig").Rig;
const gpu_check = @import("check.zig");

fn limits(a: std.mem.Allocator, image: []const u8) !void {
    const kernels = try ct.cubin.kernels(a, image, 121);
    defer a.free(kernels);
    for (rec.cuda) |r| {
        for (kernels) |k| {
            if (!std.mem.eql(u8, k.name, r.launch.symbol)) continue;
            for (ct.limits.sms, r.usage) |target, want| {
                if (target.sm != 121) continue;
                std.debug.print("RECORD {s} threads={d} regs={d} static={d} bound={d}\n", .{
                    k.name, r.launch.threads, k.usage.regs, k.usage.static, k.usage.bound,
                });
                if (!std.meta.eql(k.usage, want)) return error.CompileReceiptChanged;
            }
            break;
        } else return error.MissingArchiveKernel;
    }
    if (try ct.registry.checkCuda(a, &rec.cuda, false) != 0) return error.InvalidLaunch;
    if (try ct.registry.checkCuda(a, &.{rec.control}, true) != 1) return error.MissedLimitControl;
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return error.ExpectedArchiveAndReferenceCubins;
    const a = init.gpa;
    const image = try std.Io.Dir.cwd().readFileAlloc(init.io, args[1], a, .limited(32 << 20));
    defer a.free(image);
    try limits(a, image);
    const base = try std.Io.Dir.cwd().readFileAlloc(init.io, args[2], a, .limited(32 << 20));
    defer a.free(base);
    var driver = try cuda.Driver.open();
    defer driver.close();
    var ctx = try cuda.Context.init(&driver, 0);
    defer ctx.deinit();
    if (try ctx.capability() != 121) return error.ExpectedGB10;
    var stream = try cuda.Stream.init(&driver, true);
    defer stream.deinit();
    var actual = try cuda.Module.load(&driver, image);
    defer actual.unload();
    var original = try cuda.Module.load(&driver, base);
    defer original.unload();
    const gpu: gpu_check.Gpu = .{ .d = &driver, .ctx = &ctx, .gpa = a, .io = init.io };
    const rig: Rig = .{ .gpu = gpu, .s = stream };
    var movement: Movement = .{ .rig = rig, .image = actual };
    var ring: Ring = .{ .rig = rig, .image = actual, .original = original };
    var tally: g.Tally = .{};
    for ([_]bool{ true, false }) |positions| {
        movement.position = positions;
        try g.runAll(a, &.{movement.entry(null)}, 411, &tally);
        try g.runAll(a, &.{movement.entry(.shapes)}, 411, &tally);
    }
    for ([_]?c.Gate{ .nonfinite, .repeat }) |at| try g.runAll(a, &.{movement.entry(at)}, 411, &tally);
    for ([_]?c.Gate{ null, .shapes, .sums }) |at| try g.runAll(a, &.{ring.entry(at)}, 416, &tally);
    std.debug.print("SUMMARY DSpark-16 CUDA sm_121: {d}/{d} kernels, {d}/{d} controls, {d} launch records, 1/1 limit control\n", .{
        tally.passed, tally.kernels, tally.caught, tally.controls, rec.cuda.len,
    });
    if (tally.problems() != 0 or tally.kernels != 3 or tally.controls != 6) return error.ContractFailed;
}

fn depth(_: c.Shape) usize {
    return 0;
}

const widths = blk: {
    var shapes: [15]c.Shape = undefined;
    for (&shapes, 2..) |*s, n| s.* = .{ .rows = n, .n = 2048, .k = 1 };
    break :blk shapes;
};

const Movement = struct {
    rig: Rig,
    image: cuda.Module,
    position: bool = false,
    fault: ?c.Gate = null,
    rows: u32 = 0,
    ids: [2]u32 = undefined,
    a: [2048]u16 = undefined,
    m: [2048]u16 = undefined,
    anchor: u64 = 0,
    mask: u64 = 0,
    dst: u64 = 0,
    const vt = g.hooks(Movement);

    fn entry(self: *Movement, fault: ?c.Gate) g.Kernel {
        self.fault = fault;
        const p = self.position;
        return .{ .ctx = self, .vt = &vt, .control = fault, .spec = .{
            .name = if (p) rec.position else rec.embedding,
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .served = if (p) &.{ .{ .rows = 1, .n = 2, .k = 0 }, .{ .rows = 1, .n = 2, .k = 1048574 } } else &widths,
            .nan = .{ .stated = if (p) "two integer position words" else "every BF16 bit including NaN payloads" },
        } };
    }

    pub fn prepare(self: *Movement, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.rows = @intCast(shape.rows);
        self.ids = .{ @intCast(shape.k), @intCast(shape.k -| 2047) };
        if (!self.position) {
            var rng = std.Random.DefaultPrng.init(seed);
            rng.random().bytes(std.mem.asBytes(&self.a));
            rng.random().bytes(std.mem.asBytes(&self.m));
            if (fill == .nonfinite) {
                self.a[0..3].* = .{ 0x7fc1, 0xff80, 0x7f80 };
                self.m[2045..2048].* = .{ 0x7fa7, 0x7f80, 0xff80 };
            }
            var anchor = self.a;
            if (self.fault == .nonfinite) anchor[0] = 0;
            self.anchor = try self.rig.input(std.mem.asBytes(&anchor));
            self.mask = try self.rig.input(std.mem.asBytes(&self.m));
        }
        self.dst = try self.rig.output(if (self.position) 8 else self.rows * 4096);
        return true;
    }
    pub fn run(self: *Movement) !void {
        var args: cuda.Args = .{};
        if (self.position) {
            args.add(self.dst);
            args.add(self.ids[0]);
            args.add(self.ids[1] + @as(u32, @intFromBool(self.fault == .shapes)));
        } else {
            args.add(if (self.fault == .shapes) self.mask else self.anchor);
            args.add(self.mask);
            args.add(self.dst + @as(u64, if (self.fault == .repeat) 16 else 0));
        }
        const f = try self.image.function(if (self.position) rec.position else rec.embedding);
        const rows = if (self.position) 1 else self.rows;
        try cuda.launch.launch(f, .{ .grid = .{ .x = rows }, .block = .{ .x = if (self.position) 1 else 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn check(self: *Movement, _: c.Gate) !?[]const u8 {
        const out = try self.rig.outputBytes();
        if (self.position) return if (std.mem.eql(u8, out, std.mem.asBytes(&self.ids))) null else "position words changed";
        for (0..self.rows) |r| {
            const want = if (r == 0) &self.a else &self.m;
            if (!std.mem.eql(u8, out[r * 4096 ..][0..4096], std.mem.asBytes(want))) return "row changed";
        }
        return null;
    }
    pub fn count(self: *Movement) usize {
        return if (self.position) 2 else self.rows * 2048;
    }
    pub fn reference(_: *Movement, _: []f64, _: []f64) !void {
        unreachable;
    }
};

const contexts = [_]usize{ 17, 1, 15, 16, 0, 255, 256, 257, 2046, 2047 };
const blocks = blk: {
    var shapes: [widths.len * contexts.len]c.Shape = undefined;
    for (widths, 0..) |s, i| for (contexts, 0..) |len, j| {
        shapes[i * contexts.len + j] = .{ .rows = s.rows, .n = if (j % 2 == 1) 1046437 else 2039, .k = len };
    };
    break :blk shapes;
};

const Ring = struct {
    rig: Rig,
    image: cuda.Module,
    original: cuda.Module,
    fault: ?c.Gate = null,
    n: u32 = 0,
    k: usize = 0,
    q: u64 = 0,
    keys: [2]u64 = undefined,
    values: [2]u64 = undefined,
    pos: [2]u64 = undefined,
    bk: u64 = 0,
    bv: u64 = 0,
    dst: [2]u64 = undefined,
    const vt = g.hooks(Ring);

    fn entry(self: *Ring, fault: ?c.Gate) g.Kernel {
        self.fault = fault;
        return .{ .ctx = self, .vt = &vt, .control = fault, .spec = .{
            .name = "DSpark-16 restored BF16 ring",
            .out = .f32,
            .accum = .f32,
            .depth = chain,
            .served = &blocks,
            .replaces = "ALDRISE on reindexed pre-rotated keys",
            .nan = .{ .stated = "same bytes as original including exceptional Q, K and V" },
        } };
    }
    fn chain(s: c.Shape) usize {
        return (s.k + 15) / 16 + s.rows;
    }
    fn slots(self: *Ring) usize {
        return self.n * 16 * 16;
    }
    pub fn count(self: *Ring) usize {
        return self.slots() * 130;
    }
    fn stress(t: usize) f64 {
        return if (t % 2 == 0) 32768 else 32;
    }

    fn data(self: *Ring, random: std.Random, fill: g.Fill, n: usize, offset: usize) !u64 {
        const a = self.rig.gpu.gpa;
        const data_in = try a.alloc(u16, n);
        defer a.free(data_in);
        if (fill == .stress) @memset(data_in, 0) else {
            for (data_in) |*x| x.* = c.toBf16(random.float(f32) - 0.5);
            if (fill == .nonfinite) data_in[offset..][0..3].* = .{ 0x7fc1, 0xff80, 0x7f80 };
        }
        return self.rig.input(std.mem.sliceAsBytes(data_in));
    }
    pub fn prepare(self: *Ring, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.n = @intCast(s.rows);
        self.k = s.k;
        const first = if (fill == .stress) 0 else s.n;
        var rng = std.Random.DefaultPrng.init(seed);
        const random = rng.random();
        const a = self.rig.gpu.gpa;
        self.q = try self.data(random, fill, self.n * 2048, 0);
        self.bk = try self.data(random, fill, self.n * 256, 0);
        self.bv = try self.data(random, fill, self.n * 256, 128);
        const tape = try a.alloc(u16, 2048 * 256);
        defer a.free(tape);
        const rotated = try a.alloc(u16, tape.len);
        defer a.free(rotated);
        for ([2]*[2]u64{ &self.keys, &self.values }, 0..) |buffer, v| {
            @memset(tape, 0x4444);
            for (tape[0 .. self.k * 256], 0..) |*x, i| {
                x.* = if (fill != .stress) c.toBf16(random.float(f32) - 0.5) else if (v == 0) 0 else c.toBf16(@floatCast(stress(i / 256)));
            }
            if (fill == .nonfinite) tape[0..3].* = .{ 0x7fc1, 0xff80, 0x7f80 };
            const shift = (first % 2048) * 256;
            @memcpy(rotated[shift..], tape[0 .. tape.len - shift]);
            @memcpy(rotated[0..shift], tape[tape.len - shift ..]);
            buffer.* = .{ try self.rig.input(std.mem.sliceAsBytes(rotated)), try self.rig.input(std.mem.sliceAsBytes(tape)) };
        }
        const p = [2]u32{ @intCast(first + self.k), if (self.fault == .shapes) 0 else @intCast(first) };
        const q = [2]u32{ @intCast(self.k), 0 };
        self.pos = .{ try self.rig.input(std.mem.asBytes(&p)), try self.rig.input(std.mem.asBytes(&q)) };
        self.dst = .{ try self.rig.output(self.count() * 4), try self.rig.scratch(self.count() * 4) };
        return true;
    }
    fn launch(self: *Ring, i: usize) !void {
        const f = if (i != 0) try self.original.function(rec.attention) else if (self.fault == .sums)
            try self.original.function("tf_ds16_half")
        else
            try self.image.function(rec.attention);
        const dst = self.dst[i];
        const maxima = dst + self.slots() * 128 * 4;
        var args: cuda.Args = .{};
        for ([_]u64{ self.q, self.keys[i], self.values[i], self.bk, self.bv, dst, maxima, maxima + self.slots() * 4, self.pos[i] }) |p| args.add(p);
        for ([_]u32{ self.n, 16, 2, 2048, 1, 16 }) |x| args.add(x);
        try cuda.launch.launch(f, .{ .grid = .{ .x = 16, .y = 2, .z = (self.n + 7) / 8 }, .block = .{ .x = 256 } }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }
    pub fn run(self: *Ring) !void {
        try self.launch(0);
    }
    pub fn replaced(self: *Ring) ![]const u8 {
        try self.launch(1);
        return self.rig.bytes(self.dst[1], self.count() * 4);
    }
    pub fn check(self: *Ring, _: c.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        return if (std.mem.eql(u8, got, try self.replaced())) null else "exceptional bytes differ";
    }

    // Zero Q, K and block values give unit probabilities and the same integer sum in each channel.
    fn sums(self: *Ring, acc: c.Accum, order: g.Order, out: []f64) void {
        const chunk = (self.k + 15) / 16;
        for (0..self.n) |r| for (0..16) |split| {
            const first = @max(r, split * chunk);
            const end = @min(self.k, (split + 1) * chunk);
            var terms: [128]f64 = undefined;
            const n = end -| first;
            for (terms[0..n], first..) |*x, t| x.* = stress(t);
            const sum = ct.rows.sumIn(acc, order, terms[0..n]);
            const live = n + if (split == 0) r + 1 else 0;
            for (0..16) |h| {
                const slot = (r * 16 + h) * 16 + split;
                @memset(out[slot * 128 ..][0..128], sum);
                out[self.slots() * 128 + slot] = if (live == 0) @as(f32, -1e30) else 0;
                out[self.slots() * 129 + slot] = @floatFromInt(live);
            }
        };
    }
    pub fn reference(self: *Ring, out: []f64, mag: []f64) !void {
        self.sums(.none, .sequential, out);
        for (mag, out) |*m, x| m.* = @abs(x);
    }
    pub fn simulate(self: *Ring, acc: c.Accum, order: g.Order, out: []f64) !void {
        self.sums(acc, order, out);
    }
};
