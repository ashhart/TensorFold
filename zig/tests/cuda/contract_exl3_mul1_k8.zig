//! Contract gates for mul1 4-bit narrow grouped decode (k8_nt4, k8_nt2) bit-equal to tf_exl3_grouped_2.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_exl3_grouped_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const Kind = enum { nt4, nt2, ctl_nt4, ctl_nt2 };

const served = [_]c.Shape{
    .{ .rows = 1, .n = 512, .k = 2048 },
    .{ .rows = 4, .n = 2048, .k = 512 },
    .{ .rows = 8, .n = 512, .k = 2048 },
    .{ .rows = 17, .n = 128, .k = 256 },
};
const tiles = [3]c.Tile{ .{ .size = 16 }, .{ .size = 128, .step = 128, .min = 128 }, .{ .size = 256, .step = 64, .min = 64 } };

fn depth(s: c.Shape) usize {
    return s.k / ref.split(s) / 16 + 16 + 4;
}

pub const Entry = struct {
    rig: rig_.Rig,
    kind: Kind,
    f: cuda.Function,
    base_fn: cuda.Function,
    fix: ?ref.Fixture = null,
    in: [6]u64 = undefined,
    used: usize = 0,
    out: u64 = 0,
    base: u64 = 0,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Entry) void {
        self.drop();
        self.rig.deinit();
    }

    fn drop(self: *Entry) void {
        if (self.fix) |*f| f.deinit();
        self.fix = null;
        self.rig.reset();
    }

    pub fn kernel(self: *Entry) g.Kernel {
        const name = switch (self.kind) {
            .nt4 => "cuda exl3 mul1 k8 narrow grouped tf_exl3_grouped_mul1_k8_nt4 (64-col)",
            .nt2 => "cuda exl3 mul1 k8 narrow grouped tf_exl3_grouped_mul1_k8_nt2 (32-col)",
            .ctl_nt4 => "control: tf_exl3_grouped_mul1_k8_nt4 launched one N-tile short",
            .ctl_nt2 => "control: tf_exl3_grouped_mul1_k8_nt2 launched one N-tile short",
        };
        const is_ctl = self.kind == .ctl_nt4 or self.kind == .ctl_nt2;
        return .{
            .spec = .{
                .name = name,
                .accum = .f32,
                .depth = depth,
                .out = .f32,
                .replaces = "tf_exl3_grouped_2 (uniform k2=8 mul1)",
                .nan = .{ .stated = "as tf_exl3_grouped_2 gives them: NaN and infinite inputs" },
                .tiles = tiles,
                .served = &served,
                .sums = .{ .exact = false },
            },
            .ctx = self,
            .vt = &vt,
            .control = if (is_ctl) .shapes else null,
        };
    }

    const vt = g.hooks(Entry);

    pub fn prepare(self: *Entry, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (!ref.Fixture.valid(shape)) return false;
        self.drop();
        const a = self.rig.gpu.gpa;
        var fix = try ref.Fixture.init(a, .mul1, shape, fill, seed);
        errdefer fix.deinit();
        // Uniform k2=8 (4-bit) trellises for all 4 experts, pre-unpacked for Fixture.reference/simulate.
        var prng = std.Random.DefaultPrng.init(seed ^ 0x8888);
        const rng = prng.random();
        fix.w = try a.alloc(f16, ref.experts * shape.k * shape.n);
        for (&fix.trellis, 0..) |*t, e| {
            a.free(t.*);
            t.* = try a.alloc(i16, shape.k / 16 * (shape.n / 16) * 8 * 8);
            for (t.*) |*v| v.* = rng.int(i16);
            core.exl3_format.unpack(.{ .halves = 8 }, .mul1, t.*, shape.k / 16, shape.n / 16, fix.w[e * shape.k * shape.n ..][0 .. shape.k * shape.n]);
        }
        self.fix = fix;
        const f = &self.fix.?;
        var tp: [ref.experts]u64 = undefined;
        for (&tp, f.trellis) |*p, t| p.* = try self.rig.input(std.mem.sliceAsBytes(t));
        const k2 = [ref.experts]i32{ 8, 8, 8, 8 };
        var uids: [ref.experts]i32 = undefined;
        const members = try a.alloc(i32, ref.experts * shape.rows);
        defer a.free(members);
        @memset(members, -1);
        self.used = 0;
        for (0..ref.experts) |e| {
            var m: usize = 0;
            for (f.pick, 0..) |pe, p| if (pe == e) {
                members[self.used * shape.rows + m] = @intCast(p / ref.slots * 32 + p % ref.slots);
                m += 1;
            };
            if (m == 0) continue;
            uids[self.used] = @intCast(e);
            self.used += 1;
        }
        const ucount = [1]i32{@intCast(self.used)};
        self.in = .{
            try self.rig.input(std.mem.sliceAsBytes(f.x)),
            try self.rig.input(std.mem.sliceAsBytes(&tp)),
            try self.rig.input(std.mem.sliceAsBytes(&k2)),
            try self.rig.input(std.mem.sliceAsBytes(uids[0..self.used])),
            try self.rig.input(std.mem.sliceAsBytes(&ucount)),
            try self.rig.input(std.mem.sliceAsBytes(members)),
        };
        self.out = try self.rig.output(self.count() * 4);
        self.base = try self.rig.scratch(self.count() * 4);
        return true;
    }

    fn launch(self: *Entry, f: cuda.Function, tile_n: usize, short_y: bool, z: u64) !void {
        const sh = self.fix.?.shape;
        const sk = self.fix.?.sk;
        var a: cuda.Args = .{};
        for ([_]u64{ self.in[0], self.in[0], self.in[1], self.in[1], self.in[2], self.in[2], self.in[3], self.in[4], self.in[5], z }) |p| a.add(p);
        for ([_]usize{ sh.k, sh.n, sh.rows * ref.slots, sk, sh.rows, ref.slots, ref.experts, 1, 0, 0 }) |v| a.add(@as(i32, @intCast(v)));
        a.add(@as(i32, -1));
        const mt = (sh.rows + 15) / 16;
        const gy = sh.n / tile_n - @intFromBool(short_y);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(self.used), .y = @intCast(gy), .z = @intCast(sk * mt) }, .block = .{ .x = 128 } }, self.rig.s, &a);
    }

    pub fn run(self: *Entry) !void {
        const tile_n: usize = if (self.kind == .nt2 or self.kind == .ctl_nt2) 32 else 64;
        const short_y = self.kind == .ctl_nt4 or self.kind == .ctl_nt2;
        if (short_y) try self.rig.zero(self.out, self.count() * 4);
        try self.launch(self.f, tile_n, short_y, self.out);
        try self.rig.s.synchronize();
    }

    pub fn replaced(self: *Entry) ![]const u8 {
        try self.launch(self.base_fn, 128, false, self.base);
        return self.rig.bytes(self.base, self.count() * 4);
    }

    pub fn check(self: *Entry, _: g.Gate) !?[]const u8 {
        const a = self.rig.gpu.gpa;
        const got = try a.dupe(u8, try self.rig.outputBytes());
        defer a.free(got);
        const want = try self.replaced();
        if (std.mem.indexOfDiff(u8, got, want)) |at| return try std.fmt.bufPrint(&self.msg, "byte {d} of {d} differs from tf_exl3_grouped_2", .{ at, got.len });
        for (0..got.len / 4) |i| if (c.classOf(c.read(.f32, got, i)) != .finite) return null;
        return try std.fmt.bufPrint(&self.msg, "no output is non-finite: the planted values prove nothing", .{});
    }

    pub fn count(self: *Entry) usize {
        return self.fix.?.outputs();
    }

    pub fn reference(self: *Entry, want: []f64, mag: []f64) !void {
        return self.fix.?.reference(want, mag);
    }

    pub fn simulate(self: *Entry, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.fix.?.simulate(acc, order, out);
    }
};

pub const Set = struct {
    a: std.mem.Allocator,
    mod: cuda.Module,
    entries: [4]Entry,

    pub fn init(gpu: check.Gpu, s: cuda.Stream, a: std.mem.Allocator, kernels: *std.ArrayList(g.Kernel)) !*Set {
        const self = try a.create(Set);
        errdefer a.destroy(self);
        self.a = a;
        self.mod = try cuda.Module.load(gpu.d, cuda.kernels.exl3_experts);
        errdefer self.mod.unload();
        const nt4 = try self.mod.function("tf_exl3_grouped_mul1_k8_nt4");
        const nt2 = try self.mod.function("tf_exl3_grouped_mul1_k8_nt2");
        const base_fn = try self.mod.function("tf_exl3_grouped_2");
        const kinds = [_]Kind{ .nt4, .nt2, .ctl_nt4, .ctl_nt2 };
        for (&self.entries, kinds) |*e, k| {
            e.* = .{ .rig = .{ .gpu = gpu, .s = s }, .kind = k, .f = if (k == .nt2 or k == .ctl_nt2) nt2 else nt4, .base_fn = base_fn };
        }
        errdefer for (&self.entries) |*e| e.deinit();
        for (&self.entries) |*e| try kernels.append(a, e.kernel());
        return self;
    }

    pub fn deinit(self: *Set) void {
        for (&self.entries) |*e| e.deinit();
        self.mod.unload();
        self.a.destroy(self);
    }
};
