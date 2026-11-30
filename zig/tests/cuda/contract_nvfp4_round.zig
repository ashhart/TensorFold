//! nvfp4_round.cu under the contract on CUDA: K and V rows rounded to NVFP4 in place, and their cache rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const fr = core.nvfp4_round;

const slots = 2; // rows alternate between two streams' caches

fn noSums(_: c.Shape) usize {
    return 0;
}

const rule = "every K and V value and its cache copy bit-equal to core nvfp4_round's, infinities included; " ++
    "a group holding a NaN is all NaN (any payload)";

/// Shape: rows (n K and V rows), the row width (n: key heads x head dim, 16 a group); k unused.
pub fn spec(control: bool) c.Spec {
    // Kolibri 1.1's 4 key heads of 128: one decode row, eight streams, a prompt chunk's rows
    const served = &[_]c.Shape{ .{ .rows = 1, .n = 512, .k = 1 }, .{ .rows = 8, .n = 512, .k = 1 }, .{ .rows = 2048, .n = 512, .k = 1 }, .{ .rows = 65, .n = 512, .k = 1 } };
    return .{
        .name = if (control) "control: nvfp4_round told one row fewer" else "cuda nvfp4_round tf_nvfp4_round_kv (K and V in place, cache rows)",
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = rule },
        .tiles = .{ .{ .size = 4 }, .{ .size = 16 }, .{} },
        .served = served,
    };
}

pub const Round = struct {
    rig: rig_.Rig,
    x: *const cuda.nvfp4_round.Nvfp4Round,
    control: bool = false,
    shape: c.Shape = undefined,
    src: [2][]u16 = .{ &.{}, &.{} }, // K and V before the round: each run starts from them
    dev: [6]u64 = @splat(0), // k, v, kc, vc, slots, pos
    msg: [200]u8 = undefined,

    pub fn deinit(self: *Round) void {
        for (self.src) |s| self.rig.gpu.gpa.free(s);
        self.rig.deinit();
    }

    pub fn kernel(self: *Round) g.Kernel {
        return .{ .spec = spec(self.control), .ctx = self, .vt = &vt, .control = if (self.control) .shapes else null };
    }

    const vt = g.hooks(Round);

    fn ctx(self: *const Round) usize {
        return self.shape.rows; // row r sits at position r of stream r % 2
    }

    /// Spread magnitudes, exact e2m1 midpoints, an all-zero group; nonfinite plants NaN and both infinities.
    pub fn prepare(self: *Round, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.n % fr.group != 0) return false;
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const len = shape.rows * shape.n;
        for (&self.src) |*s| {
            a.free(s.*);
            s.* = &.{};
            s.* = try a.alloc(u16, len);
            for (s.*) |*v| {
                const spread = std.math.pow(f32, 2, @floatFromInt(rng.intRangeAtMost(i32, -12, 10)));
                v.* = c.toBf16(rng.floatNorm(f32) * spread);
            }
        }
        const mids = [_]f32{ 6, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, -0.25, -2.5, -5, 0, 0, 0, 0, 0 };
        if (len >= 2 * fr.group) for (mids, 0..) |m, i| {
            self.src[0][fr.group + i] = c.toBf16(m); // group 1: ties under a scale of 1
        };
        @memset(self.src[1][0..fr.group], 0);
        if (fill == .nonfinite) {
            self.src[0][3] = c.toBf16(std.math.nan(f32));
            self.src[1][len - 1] = c.toBf16(std.math.inf(f32));
            if (len >= 2 * fr.group) self.src[1][fr.group + 2] = c.toBf16(-std.math.inf(f32));
        }
        const sl = try a.alloc(i32, shape.rows);
        defer a.free(sl);
        const pos = try a.alloc(i32, shape.rows);
        defer a.free(pos);
        for (sl, pos, 0..) |*s, *p, r| {
            s.* = @intCast(r % slots);
            p.* = @intCast(r);
        }
        // the inputs as the gates see them; each run copies them into the rows it rounds in place
        _ = try self.rig.input(std.mem.sliceAsBytes(self.src[0]));
        _ = try self.rig.input(std.mem.sliceAsBytes(self.src[1]));
        self.dev[0] = try self.rig.output(len * 2);
        self.dev[1] = try self.rig.output(len * 2);
        self.dev[2] = try self.rig.output(slots * self.ctx() * shape.n * 2);
        self.dev[3] = try self.rig.output(slots * self.ctx() * shape.n * 2);
        self.dev[4] = try self.rig.input(std.mem.sliceAsBytes(sl));
        self.dev[5] = try self.rig.input(std.mem.sliceAsBytes(pos));
        return true;
    }

    pub fn run(self: *Round) !void {
        const x = self.shape;
        for (0..2) |w| {
            const b: cuda.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.dev[w], .len = x.rows * x.n * 2 };
            try b.upload(0, std.mem.sliceAsBytes(self.src[w]));
        }
        const told = if (self.control) x.rows - 1 else x.rows;
        try self.x.kv(self.rig.s, self.dev[0], self.dev[1], told, x.n, self.dev[2], self.dev[3], self.dev[4], self.dev[5], self.ctx());
        try self.rig.s.synchronize();
    }

    pub fn count(self: *Round) usize {
        return 2 * self.shape.rows * self.shape.n * 2;
    }

    pub fn reference(_: *Round, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    fn isNan(x: u16) bool {
        return x & 0x7f80 == 0x7f80 and x & 0x7f != 0;
    }

    /// core nvfp4_round on the host, row by row: every rounded value and its cache copy, NaN payloads aside.
    pub fn check(self: *Round, at: g.Gate) !?[]const u8 {
        const x = self.shape;
        const a = self.rig.gpu.gpa;
        const want = try a.alloc(f32, x.n);
        defer a.free(want);
        var nans: usize = 0;
        for (0..2) |w| {
            const rows = try a.dupe(u8, try self.rig.bytes(self.dev[w], x.rows * x.n * 2));
            defer a.free(rows);
            const cache = try self.rig.bytes(self.dev[2 + w], slots * self.ctx() * x.n * 2);
            const got: []align(1) const u16 = std.mem.bytesAsSlice(u16, rows);
            const held: []align(1) const u16 = std.mem.bytesAsSlice(u16, cache);
            for (0..x.rows) |r| {
                for (want, self.src[w][r * x.n ..][0..x.n]) |*v, s| v.* = c.fromBf16(s);
                fr.roundRow(want);
                const at_c = ((r % slots) * self.ctx() + r) * x.n;
                for (0..x.n) |e| {
                    const h = c.toBf16(want[e]);
                    const d = got[r * x.n + e];
                    const k = held[at_c + e];
                    if (isNan(h)) nans += @intFromBool(e % fr.group == 0);
                    const ok = (d == h or (isNan(d) and isNan(h))) and (k == h or (isNan(k) and isNan(h)));
                    if (!ok) return try std.fmt.bufPrint(&self.msg, "{s} row {d} value {d}: {x} (cache {x}), core gives {x}", .{ if (w == 0) "K" else "V", r, e, d, k, h });
                }
            }
        }
        if (at == .nonfinite and nans == 0) return try std.fmt.bufPrint(&self.msg, "no NaN group came out of the planted NaN: no proof", .{});
        return null;
    }
};

/// The kernel and its planted control on the heap: the gates hold pointers to them.
pub const Set = struct {
    gpa: std.mem.Allocator,
    x: cuda.nvfp4_round.Nvfp4Round,
    tests: [2]Round,

    pub fn init(gpu: tc.Gpu, s: cuda.Stream, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !*Set {
        const set = try gpu.gpa.create(Set);
        errdefer gpu.gpa.destroy(set);
        set.gpa = gpu.gpa;
        set.x = try cuda.nvfp4_round.Nvfp4Round.load(gpu.d);
        errdefer set.x.unload();
        for (&set.tests, [_]bool{ false, true }) |*t, ctl| t.* = .{ .rig = .{ .gpu = gpu, .s = s }, .x = &set.x, .control = ctl };
        for (&set.tests) |*t| try list.append(a, t.kernel());
        return set;
    }

    pub fn deinit(set: *Set) void {
        for (&set.tests) |*t| t.deinit();
        set.x.unload();
        set.gpa.destroy(set);
    }
};
