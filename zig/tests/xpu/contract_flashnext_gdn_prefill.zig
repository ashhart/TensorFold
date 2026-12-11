//! Bit-exact value tiling for Qwen4's FP32 gated delta recurrence.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const rig_ = @import("contract_rig.zig");

const c = core.spec;
const g = core.gates;
const width = 128;
const stress_initial: f32 = 1 + 0x1p-12;
const served = blk: {
    const rows = [_]usize{ 1, 17, 64, 1024, 2048, 4096 };
    var cases: [rows.len * 2]c.Shape = undefined;
    for ([_]usize{ 8, 16 }, 0..) |heads, rank| {
        for (rows, 0..) |n, i| cases[rank * rows.len + i] = .{ .rows = n, .n = heads, .k = heads / 2 };
    }
    break :blk cases;
};

pub const Gdn = struct {
    const vt = g.hooks(Gdn);
    rig: rig_.Rig,
    tile: xpu.Kernel,
    base: xpu.Kernel,
    old_grid: bool,
    shape: c.Shape = undefined,
    inputs: [5]?*anyopaque = undefined,
    y: ?*anyopaque = null,
    state: ?*anyopaque = null,
    base_y: ?*anyopaque = null,
    base_state: ?*anyopaque = null,
    baseline: std.ArrayList(u8) = .empty,

    pub fn init(a: std.mem.Allocator, dev: *rig_.Dev, old_grid: bool) !Gdn {
        var tile = try dev.kernelFor(.flashnext_fp8, "fn_gdn_rows_prefill", a);
        errdefer tile.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .tile = tile, .base = try dev.kernel(.flashnext_fp8, "fn_gdn_rows", .{ 16, 1, 1 }), .old_grid = old_grid };
    }

    pub fn deinit(self: *Gdn) void {
        self.tile.deinit();
        self.base.deinit();
        self.baseline.deinit(self.rig.a);
        self.rig.deinit();
    }

    pub fn kernel(self: *Gdn) g.Kernel {
        return .{
            .spec = .{
                .name = if (self.old_grid) "Qwen4 prompt GDN with old value grid" else "Qwen4 prompt GDN two value channels",
                .accum = .f32,
                .out = .f32,
                .depth = depth,
                .nan = .{ .stated = "the recurrent state and output keep the old kernel's finite and non-finite values" },
                .served = &served,
                .replaces = "fn_gdn_rows",
                .in_place = true,
            },
            .ctx = self,
            .vt = &vt,
            .control = if (self.old_grid) .shapes else null,
        };
    }

    fn depth(_: c.Shape) usize {
        return width;
    }

    fn yCount(self: *const Gdn) usize {
        return self.shape.rows * self.shape.n * width;
    }

    fn stateCount(self: *const Gdn) usize {
        return self.shape.n * width * width;
    }

    pub fn count(self: *const Gdn) usize {
        return self.yCount() + self.stateCount();
    }

    pub fn prepare(self: *Gdn, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 4096 or shape.k * 2 != shape.n or (shape.n != 8 and shape.n != 16)) return false;
        self.rig.reset();
        self.shape = shape;
        const qn = shape.rows * shape.k * width;
        const sizes = [_]usize{ qn, qn, self.yCount(), shape.rows * shape.n * 2, self.stateCount() };
        const host = try self.rig.a.alloc(f32, @max(qn, self.yCount(), self.stateCount()));
        defer self.rig.a.free(host);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (&self.inputs, sizes, 0..) |*out, len, i| {
            const values = host[0..len];
            for (values, 0..) |*v, j| {
                const r = rng.float(f32);
                v.* = if (fill == .stress) switch (i) {
                    1 => @floatFromInt(@intFromBool(j < shape.k * width)),
                    3 => 1,
                    4 => stress_initial,
                    else => 0,
                } else switch (i) {
                    0, 1 => (r - 0.5) * 0.06,
                    3 => if (j % 2 == 0) 0.96 + r * 0.03 else 0.25 + r * 0.3,
                    else => r - 0.5,
                };
            }
            if (fill == .nonfinite and i == 4) {
                values[0] = std.math.nan(f32);
                values[width] = std.math.inf(f32);
                values[2 * width] = -std.math.inf(f32);
            }
            out.* = try self.rig.input(std.mem.sliceAsBytes(values));
        }
        self.y = try self.rig.output(self.yCount() * 4);
        self.state = try self.rig.output(self.stateCount() * 4);
        self.base_y = try self.rig.scratch(self.yCount() * 4);
        self.base_state = try self.rig.scratch(self.stateCount() * 4);
        return true;
    }

    fn launch(self: *Gdn, handle: xpu.Kernel, groups: u32, input: ?*anyopaque, y: ?*anyopaque, state: ?*anyopaque) !void {
        try self.rig.launch(handle, .{ groups, @intCast(self.shape.n), 1 }, .{
            self.inputs[0],                      self.inputs[1], self.inputs[2],                   self.inputs[3],                   input, state,
            @as(i32, @intCast(self.shape.rows)), y,              @as(i32, @intCast(self.shape.k)), @as(i32, @intCast(self.shape.n)),
        });
    }

    pub fn run(self: *Gdn) !void {
        try self.launch(self.tile, if (self.old_grid) 16 else 64, self.inputs[4], self.y, self.state);
    }

    pub fn replaced(self: *Gdn) ![]const u8 {
        const y_bytes = self.yCount() * 4;
        const st_bytes = self.stateCount() * 4;
        try self.baseline.resize(self.rig.a, y_bytes + st_bytes);
        try self.launch(self.base, 16, self.inputs[4], self.base_y, self.base_state);
        @memcpy(self.baseline.items[0..y_bytes], try self.rig.bytes(self.base_y, y_bytes));
        @memcpy(self.baseline.items[y_bytes..], try self.rig.bytes(self.base_state, st_bytes));
        if (!self.old_grid) {
            try self.checkAliased(self.base, 16);
            try self.checkAliased(self.tile, 64);
        }
        return self.baseline.items;
    }

    /// Compare an actual input/output alias with the separate-buffer reference for both kernels.
    fn checkAliased(self: *Gdn, handle: xpu.Kernel, groups: u32) !void {
        const y_bytes = self.yCount() * 4;
        const state_bytes = self.stateCount() * 4;
        try self.rig.dev.s.copy(self.base_state, self.inputs[4], state_bytes);
        try self.launch(handle, groups, self.base_state, self.base_y, self.base_state);
        if (!std.mem.eql(u8, self.baseline.items[0..y_bytes], try self.rig.bytes(self.base_y, y_bytes))) return error.AliasedGdnOutputDiffers;
        if (!std.mem.eql(u8, self.baseline.items[y_bytes..], try self.rig.bytes(self.base_state, state_bytes))) return error.AliasedGdnStateDiffers;
    }

    pub fn check(self: *Gdn, gate: c.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const got = try self.rig.outputBytes();
        const want = try self.replaced();
        var nonfinite: usize = 0;
        for (0..self.count()) |i| {
            const klass = c.classOf(c.read(.f32, want, i));
            nonfinite += @intFromBool(klass != .finite);
            if (c.classOf(c.read(.f32, got, i)) != klass) return "a non-finite output changed class";
        }
        if (nonfinite == 0 or nonfinite == self.count()) return "the fixture must exercise both finite and non-finite outputs";
        return null;
    }

    pub fn reference(self: *Gdn, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        @memset(want[0..self.yCount()], 0);
        @memset(want[self.yCount()..], stress_initial - width * @as(f64, stress_initial));
    }

    pub fn simulate(self: *Gdn, accum: c.Accum, _: g.Order, out: []f64) !void {
        // Every term in the stress dot product is identical, so each tested ordering is the same.
        const term: f64 = round(stress_initial, accum);
        var sum: f64 = 0;
        for (0..width) |_| sum = round(sum + term, accum);
        @memset(out[0..self.yCount()], 0);
        @memset(out[self.yCount()..], @as(f64, stress_initial) - sum);
    }

    fn round(v: f64, accum: c.Accum) f64 {
        return switch (accum) {
            .f16 => @as(f16, @floatCast(v)),
            .bf16 => c.fromBf16(c.toBf16(@floatCast(v))),
            else => @as(f32, @floatCast(v)),
        };
    }
};
