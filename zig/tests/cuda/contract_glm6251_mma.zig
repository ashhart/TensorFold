//! Direct launches of both #6251 latent MMA orientations must keep the existing SIMT predecessor's bytes.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const c = core.contract.spec;
const g = core.contract.gates;

pub const Kind = enum { kn, nk };

fn depth(s: c.Shape) usize {
    return s.k;
}

const kn_shapes = [_]c.Shape{
    .{ .rows = 64, .n = 2, .k = 256 },
    .{ .rows = 127, .n = 1, .k = 256 },
    .{ .rows = 128, .n = 32, .k = 256 },
    .{ .rows = 129, .n = 64, .k = 256 },
    .{ .rows = 2048, .n = 32, .k = 256 },
};
const nk_shapes = [_]c.Shape{
    .{ .rows = 64, .n = 2, .k = 512 },
    .{ .rows = 127, .n = 1, .k = 512 },
    .{ .rows = 128, .n = 32, .k = 512 },
    .{ .rows = 129, .n = 64, .k = 512 },
    .{ .rows = 2048, .n = 32, .k = 512 },
};

pub const Probe = struct {
    rig: rig_.Rig,
    kind: Kind,
    f: cuda.Function,
    old: cuda.Function,
    name: []const u8,
    wrong_stride: bool = false,
    arena: ?std.heap.ArenaAllocator = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{},
    w: []u16 = &.{},
    xd: u64 = 0,
    wd: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Probe) void {
        self.rig.deinit();
        if (self.arena) |*a| a.deinit();
    }

    pub fn kernel(self: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = self.name,
                .accum = .f32,
                .depth = depth,
                .out = .bf16,
                .replaces = if (self.kind == .kn) "tf_glm_absorb_q" else "tf_glm_expand_v",
                .nan = .{ .stated = "same exceptional bytes as SIMT, with independently checked FP64 classes" },
                .tiles = .{ .{ .size = 128 }, .{}, .{} },
                .served = if (self.kind == .kn) &kn_shapes else &nk_shapes,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.wrong_stride) .shapes else null,
        };
    }

    const vt = g.hooks(Probe);

    fn n(self: *const Probe) usize {
        return if (self.kind == .kn) 512 else 256;
    }

    fn k(self: *const Probe) usize {
        return if (self.kind == .kn) 256 else 512;
    }

    fn at(self: *const Probe, hd: usize, i: usize, col: usize) usize {
        return hd * self.k() * self.n() + (if (self.kind == .kn) i * self.n() + col else col * self.k() + i);
    }

    pub fn count(self: *const Probe) usize {
        return self.shape.rows * self.shape.n * self.n();
    }

    pub fn prepare(self: *Probe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n == 0 or s.n > 64 or s.k != self.k()) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.shape = s;
        self.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        self.x = try a.alloc(u16, s.rows * s.n * self.k());
        self.w = try a.alloc(u16, s.n * self.k() * self.n());
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        for (self.w) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * 0.125);
        if (fill == .stress) {
            @memset(self.w, c.toBf16(1));
            for (0..s.rows * s.n) |rh| {
                for (0..self.k()) |i| self.x[rh * self.k() + i] = c.toBf16(switch (i / (self.k() / 4)) {
                    0 => 4096,
                    1 => 1,
                    2 => -4096,
                    else => 0,
                });
            }
        } else {
            for (0..s.n) |hd| {
                for (0..self.k()) |i| self.w[self.at(hd, i, 0)] = 0;
                self.w[self.at(hd, 0, 0)] = c.toBf16(1);
            }
            for (0..s.rows) |r| for (0..s.n) |hd| {
                self.x[(r * s.n + hd) * self.k()] = c.toBf16(@floatFromInt(r + 1));
            };
        }
        if (fill == .nonfinite) {
            const values = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
            for (values, 0..) |v, r| if (r < s.rows) {
                self.x[r * s.n * self.k() + 3] = c.toBf16(v);
            };
            if (s.rows > 3) {
                self.x[3 * s.n * self.k() + 3] = c.toBf16(std.math.inf(f32));
                self.x[3 * s.n * self.k() + 4] = c.toBf16(-std.math.inf(f32));
                for (0..self.n()) |col| {
                    self.w[self.at(0, 3, col)] = c.toBf16(1);
                    self.w[self.at(0, 4, col)] = c.toBf16(1);
                }
            }
        }
        self.xd = try self.rig.input(std.mem.sliceAsBytes(self.x));
        self.wd = try self.rig.input(std.mem.sliceAsBytes(self.w));
        self.out = try self.rig.output(self.count() * 2);
        self.base = try self.rig.scratch(self.count() * 2);
        return true;
    }

    pub fn run(self: *Probe) !void {
        var args: cuda.Args = .{};
        const xr = if (self.wrong_stride) 0 else self.shape.n * self.k();
        inline for (.{ self.xd, @as(i64, @intCast(xr)), self.wd, self.out, @as(i64, @intCast(self.shape.n * self.n())), @as(i64, @intCast(self.shape.rows)), @as(c_int, @intCast(self.n())), @as(c_int, @intCast(self.k())) }) |v| args.add(v);
        try cuda.launch.launch(self.f, .{
            .grid = .{ .x = @intCast(self.n() / 128), .y = @intCast((self.shape.rows + 127) / 128), .z = @intCast(self.shape.n) },
            .block = .{ .x = 256 },
            .shared = if (self.kind == .kn) 56832 else 61440,
        }, self.rig.s, &args);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Probe) ![]const u8 {
        var args: cuda.Args = .{};
        const rb = @min(@as(usize, 64), self.shape.rows);
        inline for (.{ self.xd, self.wd, self.base, @as(i64, @intCast(self.shape.rows)), @as(i64, @intCast(self.shape.n)), @as(i64, @intCast(rb)) }) |v| args.add(v);
        try cuda.launch.launch(self.old, .{
            .grid = .{ .x = @intCast(self.shape.n), .y = @intCast(self.n() / (if (self.kind == .kn) @as(usize, 32) else 16)), .z = @intCast((self.shape.rows + rb - 1) / rb) },
            .block = .{ .x = 128 },
        }, self.rig.s, &args);
        return self.rig.bytes(self.base, self.count() * 2);
    }

    pub fn check(self: *Probe, _: g.Gate) !?[]const u8 {
        const got = try self.rig.outputBytes();
        if (std.mem.indexOfDiff(u8, got, try self.replaced())) |i|
            return try std.fmt.bufPrint(&self.msg, "SIMT predecessor differs at byte {d}", .{i});
        var exceptional: usize = 0;
        for (0..self.count()) |i| {
            const want = self.dot(i, .none, .sequential);
            if (c.classOf(want) != .finite) exceptional += 1;
            if (c.classOf(want) != c.classOf(c.read(.bf16, got, i)))
                return try std.fmt.bufPrint(&self.msg, "FP64 class differs at output {d}", .{i});
        }
        if (exceptional == 0 or exceptional == self.count()) return "nonfinite fixture did not prove mixed classes";
        return null;
    }

    fn dot(self: *const Probe, o: usize, acc: c.Accum, order: g.Order) f64 {
        const col = o % self.n();
        const rh = o / self.n();
        const hd = rh % self.shape.n;
        var terms: [512]f64 = undefined;
        for (terms[0..self.k()], 0..) |*v, i| {
            v.* = @as(f64, c.fromBf16(self.x[rh * self.k() + i])) * c.fromBf16(self.w[self.at(hd, i, col)]);
        }
        return core.contract.rows.sumIn(acc, order, terms[0..self.k()]);
    }

    pub fn reference(self: *Probe, want: []f64, mag: []f64) !void {
        for (want, mag, 0..) |*v, *m, i| {
            v.* = self.dot(i, .none, .sequential);
            if (self.fill == .stress) v.* = c.fromBf16(c.toBf16(@floatCast(v.*)));
            const col = i % self.n();
            const rh = i / self.n();
            const hd = rh % self.shape.n;
            m.* = 0;
            for (0..self.k()) |j| m.* += @abs(@as(f64, c.fromBf16(self.x[rh * self.k() + j])) * c.fromBf16(self.w[self.at(hd, j, col)]));
        }
    }

    pub fn simulate(self: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        for (out, 0..) |*v, i| v.* = c.fromBf16(c.toBf16(@floatCast(self.dot(i, acc, order))));
    }

    pub fn bounds(_: *Probe, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0);
    }
};
