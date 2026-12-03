//! Inkling 2's HIP router (tf_ink2_route in zig/kernels/hip/inkling2/conv.hip) under the contract at both checkpoints.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const K = @import("inkling2_conv_hip");
const Rig = @import("contract_rig.zig").Rig;
const Profile = @import("contract_entry.zig").Profile;
const ref = @import("contract_inkling2_conv_ref.zig");

const c = core.contract.spec;
const g = core.contract.gates;

const rule = "HIP-ROUTE-ID: a NaN key first, then the larger key, then the lower id; picks in ascending id, NaN weights as a class";

const full_rows = [_]usize{ 1, 4, 16, 128, 2048 };
const smoke_rows = [_]usize{ 1, 16 };

fn routeShapes(comptime rows: []const usize) [ref.geometries.len][rows.len]c.Shape {
    var out: [ref.geometries.len][rows.len]c.Shape = undefined;
    for (ref.geometries, &out) |geo, *list| for (list, rows) |*x, n| {
        x.* = .{ .rows = n, .n = geo.experts, .k = geo.topk };
    };
    return out;
}

const route_full = routeShapes(&full_rows);
const route_smoke = routeShapes(&smoke_rows);

fn label(geo: usize, which: K.RoutePlant) []const u8 {
    const served = [2][]const u8{
        "inkling2_conv hip tf_ink2_route (Mini's router: HIP-SIGMOID-Z and HIP-ROUTE-ID, top 8 of 128)",
        "inkling2_conv hip tf_ink2_route (tiny-inkling2-mini's router: HIP-SIGMOID-Z and HIP-ROUTE-ID, top 4 of 16)",
    };
    const controls = [2][6][]const u8{
        .{
            "control: inkling2_conv hip route at Mini with ties going to the higher id",
            "control: inkling2_conv hip route at Mini comparing a NaN key as the hardware does",
            "control: inkling2_conv hip route at Mini summing the denominator in selection order",
            "control: inkling2_conv hip route at Mini starting the denominator at 1e-20",
            "control: inkling2_conv hip route at Mini storing the picks in selection order",
            "control: inkling2_conv hip route at Mini with the device's expf for zexp",
        },
        .{
            "control: inkling2_conv hip route at tiny-inkling2-mini with ties going to the higher id",
            "control: inkling2_conv hip route at tiny-inkling2-mini comparing a NaN key as the hardware does",
            "control: inkling2_conv hip route at tiny-inkling2-mini summing the denominator in selection order",
            "control: inkling2_conv hip route at tiny-inkling2-mini starting the denominator at 1e-20",
            "control: inkling2_conv hip route at tiny-inkling2-mini storing the picks in selection order",
            "control: inkling2_conv hip route at tiny-inkling2-mini with the device's expf for zexp",
        },
    };
    if (which == .served) return served[geo];
    return controls[geo][@backingInt(which) - 1];
}

fn none(_: c.Shape) usize {
    return 0;
}

/// One route registration: a geometry's experts and picks, rows 0 to 5 the cells, the rest dots of N(0, 2).
pub const Route = struct {
    rig: Rig,
    k: *const K.Kernels,
    geo: usize,
    which: K.RoutePlant = .served,
    profile: Profile = .full,
    shape: c.Shape = undefined,
    dots: []f32 = &.{},
    bias: []f32 = &.{},
    ids: []i32 = &.{},
    weights: []f32 = &.{},
    dev: struct { dots: u64 = 0, bias: u64 = 0, ids: u64 = 0, weights: u64 = 0 } = .{},
    msg: [220]u8 = undefined,

    pub fn deinit(self: *Route) void {
        self.free();
        self.rig.deinit();
    }

    fn free(self: *Route) void {
        const a = self.rig.a;
        a.free(self.dots);
        a.free(self.bias);
        a.free(self.ids);
        a.free(self.weights);
        self.dots = &.{};
        self.bias = &.{};
        self.ids = &.{};
        self.weights = &.{};
    }

    fn geometry(self: *const Route) K.Geometry {
        return ref.geometries[self.geo];
    }

    pub fn kernel(self: *Route) g.Kernel {
        const s: c.Spec = .{
            .name = label(self.geo, self.which),
            .accum = .none,
            .depth = none,
            .out = .raw,
            .served = if (self.profile == .full) &route_full[self.geo] else &route_smoke[self.geo],
            .nan = .{ .stated = rule },
            .tiles = .{ .{ .size = K.route_rows }, .{}, .{} },
        };
        return .{ .spec = s, .ctx = self, .vt = &vt, .control = if (self.which == .served) null else .shapes };
    }

    const vt = g.hooks(Route);

    pub fn count(self: *const Route) usize {
        return self.ids.len;
    }

    pub fn prepare(self: *Route, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const geo = self.geometry();
        if (shape.rows == 0 or shape.rows > K.max_rows or shape.n != geo.experts or shape.k != geo.topk) return false;
        self.free();
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.a;
        const E = shape.n;
        self.dots = try a.alloc(f32, shape.rows * E);
        self.bias = try a.alloc(f32, E);
        self.ids = try a.alloc(i32, shape.rows * shape.k);
        self.weights = try a.alloc(f32, shape.rows * shape.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        for (self.dots) |*v| v.* = r.floatNorm(f32) * 2;
        for (0..@min(shape.rows, ref.cell_rows)) |row| ref.cellRow(row, self.dots[row * E ..][0..E]);
        if (fill == .nonfinite and shape.rows > 3) {
            self.dots[3 * E] = std.math.inf(f32); // a score of 1 among the eps row's
            self.dots[3 * E + 1] = -std.math.inf(f32); // and one of 0
        }
        for (self.bias, 0..) |*v, e| v.* = ref.bias(e);
        ref.route(.served, .{ .dots = self.dots, .bias = self.bias, .rows = shape.rows, .experts = E, .topk = shape.k, .scale = geo.scale }, self.ids, self.weights);
        self.dev.dots = try self.rig.input(std.mem.sliceAsBytes(self.dots));
        self.dev.bias = try self.rig.input(std.mem.sliceAsBytes(self.bias));
        self.dev.ids = try self.rig.output(4 * self.ids.len);
        self.dev.weights = try self.rig.output(4 * self.weights.len);
        return true;
    }

    pub fn run(self: *Route) !void {
        const s = self.shape;
        const call: K.Route = .{ .scores = self.dev.dots, .bias = self.dev.bias, .ids = self.dev.ids, .weights = self.dev.weights, .rows = @intCast(s.rows), .experts = @intCast(s.n), .topk = @intCast(s.k), .scale = self.geometry().scale };
        try K.routeAs(self.k, self.rig.s, self.which, call);
        try self.rig.s.synchronize();
    }

    pub fn reference(_: *Route, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    /// Each row's ids exactly and its weights' bits, NaN as a class.
    pub fn check(self: *Route, at: g.Gate) !?[]const u8 {
        const k = self.shape.k;
        const got_ids = try self.rig.a.dupe(u8, try self.rig.bytes(self.dev.ids, 4 * self.ids.len));
        defer self.rig.a.free(got_ids);
        const got_w = try self.rig.bytes(self.dev.weights, 4 * self.weights.len);
        var nans: usize = 0;
        for (self.ids, self.weights, 0..) |want_id, want_w, e| {
            const id = std.mem.readInt(i32, got_ids[4 * e ..][0..4], .little);
            const w: f32 = @bitCast(std.mem.readInt(u32, got_w[4 * e ..][0..4], .little));
            const same = (std.math.isNan(w) and std.math.isNan(want_w)) or @as(u32, @bitCast(w)) == @as(u32, @bitCast(want_w));
            if (id != want_id or !same) {
                const fmt = "row {d} of {d}, pick {d} is expert {d} at {e} (0x{x:0>8}) where HIP-ROUTE-ID gives {d} at {e} (0x{x:0>8})";
                const args = .{ e / k, self.shape.rows, e % k, id, w, @as(u32, @bitCast(w)), want_id, want_w, @as(u32, @bitCast(want_w)) };
                return std.fmt.bufPrint(&self.msg, fmt, args) catch "a pick differs";
            }
            nans += @intFromBool(std.math.isNan(want_w));
        }
        if (at == .nonfinite and (nans == 0 or nans == self.weights.len)) return "the planted values give no mix of NaN and finite weights: no proof";
        return null;
    }
};

/// The router's registrations: both geometries' served kernel, then each control at both.
pub const Set = struct {
    served_at: [ref.geometries.len]Route = undefined,
    control_at: [ref.geometries.len][6]Route = undefined,
    made: bool = false,

    pub fn make(set: *Set, rig: Rig, k: *const K.Kernels, profile: Profile) void {
        for (&set.served_at, &set.control_at, 0..) |*x, *row, gi| {
            x.* = .{ .rig = rig, .k = k, .geo = gi, .profile = profile };
            for (row, 1..) |*y, p| y.* = .{ .rig = rig, .k = k, .geo = gi, .which = @fromBackingInt(@intCast(p)), .profile = profile };
        }
        set.made = true;
    }

    pub fn served(set: *Set, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        for (&set.served_at) |*x| try list.append(a, x.kernel());
    }

    pub fn controls(set: *Set, a: std.mem.Allocator, list: *std.ArrayList(g.Kernel)) !void {
        for (&set.control_at) |*row| for (row) |*x| try list.append(a, x.kernel());
    }

    pub fn deinit(set: *Set) void {
        if (!set.made) return;
        for (&set.served_at) |*x| x.deinit();
        for (&set.control_at) |*row| for (row) |*x| x.deinit();
        set.made = false;
    }
};
