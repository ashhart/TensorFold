const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const rig_ = @import("contract_rig.zig");
const kit = @import("contract_kit.zig");
const embed = @import("contract_embed.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const FailureKind = embed.FailureKind;
const Validation = embed.Validation;
const PatternOutputs = embed.PatternOutputs;
const checkedHooks = embed.checkedHooks;
const failedAs = embed.failedAs;
const failure = embed.failure;
const fillWordPoison = embed.fillWordPoison;
const hasWordPoison = embed.hasWordPoison;

fn none(_: c.Shape) usize {
    return 0;
}

const head_small = [_]c.Shape{
    .{ .rows = 1, .n = 129, .k = 64 },
    .{ .rows = 1, .n = 4099, .k = 1024 },
    .{ .rows = 4, .n = 4099, .k = 1024 },
    .{ .rows = 16, .n = 4099, .k = 1024 },
};
const head_production = [_]c.Shape{
    head_small[0],                            head_small[1],                           head_small[2],                           head_small[3],
    .{ .rows = 1, .n = 151936, .k = 1024 },   .{ .rows = 4, .n = 151936, .k = 1024 },  .{ .rows = 8, .n = 151936, .k = 1024 },  .{ .rows = 16, .n = 151936, .k = 1024 },
    .{ .rows = 17, .n = 151936, .k = 1024 },  .{ .rows = 32, .n = 151936, .k = 1024 }, .{ .rows = 64, .n = 151936, .k = 1024 }, .{ .rows = 127, .n = 151936, .k = 1024 },
    .{ .rows = 128, .n = 151936, .k = 1024 },
};

const candidate_output_poison: u16 = 0x7f7f;
const resident_output_poison: u16 = 0xff7f;
const alternate_output_poison: u16 = resident_output_poison;

fn fillBf16Poison(bytes: []u8, bits: u16) void {
    fillWordPoison(bytes, bits);
}

fn hasBf16Poison(bytes: []const u8, bits: u16) bool {
    return hasWordPoison(bytes, bits);
}

fn headSpec(production: bool) c.Spec {
    return .{
        .name = "hip tf_dense_rows (mapped fp32 tied head)",
        .accum = .none,
        .depth = none,
        .out = .bf16,
        .nan = .{ .stated = "mapped and device projections match bit for bit" },
        .served = if (production) &head_production else &head_small,
    };
}

/// The tied output projection against the identical FP32 table on device, with BF16 inputs and outputs.
pub const Head = struct {
    rig: rig_.Rig,
    l: *const hip.Launcher,
    production: bool,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    weights: []f32 = &.{},
    x: []u16 = &.{},
    base_x: []u16 = &.{},
    fill: g.Fill = .random,
    device_weight: u64 = 0,
    mapped_weight: u64 = 0,
    dx: u64 = 0,
    out: u64 = 0,
    base_out: u64 = 0,
    candidate_poison: []u8 = &.{},
    resident_poison: []u8 = &.{},
    candidate_poison_bits: u16 = candidate_output_poison,
    resident_poison_bits: u16 = resident_output_poison,
    msg: [192]u8 = undefined,

    pub fn init(a: std.mem.Allocator, rt: *const hip.Runtime, s: hip.Stream, l: *const hip.Launcher, production: bool) Head {
        return .{ .rig = .{ .a = a, .r = rt, .s = s }, .l = l, .production = production, .arena = .init(a) };
    }

    pub fn deinit(self: *Head) void {
        self.rig.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn deinitChecked(self: *Head) hip.Error!void {
        try self.rig.deinitChecked();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn kernel(self: *Head) g.Kernel {
        return .{ .spec = headSpec(self.production), .ctx = self, .vt = &head_vt };
    }

    const head_vt = g.hooks(Head);
    const checked_vt = checkedHooks(Head);

    pub fn kernelCheckedCleanup(self: *Head) g.Kernel {
        return .{ .spec = headSpec(self.production), .ctx = self, .vt = &checked_vt };
    }

    pub fn prepare(self: *Head, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.n == 0 or shape.k == 0) return false;
        try self.rig.resetChecked();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.fill = fill;
        const a = self.arena.allocator();
        const weight_len = try std.math.mul(usize, shape.n, shape.k);
        const x_len = try std.math.mul(usize, shape.rows, shape.k);
        self.weights = try a.alloc(f32, weight_len);
        self.x = try a.alloc(u16, x_len);
        var prng = std.Random.DefaultPrng.init(seed ^ 0xD3E5E);
        const rng = prng.random();
        for (self.weights) |*v| v.* = rng.float(f32) * 2 - 1;
        for (self.x) |*v| v.* = c.toBf16(rng.float(f32) * 2 - 1);
        if (self.production and shape.rows == 128 and shape.n == 151936 and fill == .random) {
            @memset(self.weights[0..shape.k], 0);
            self.weights[0] = 1;
            @memset(self.x[0..shape.k], 0);
            self.x[0] = c.toBf16(1);
        }
        self.base_x = try a.dupe(u16, self.x);
        if (fill == .nonfinite) {
            self.x[0] = c.toBf16(1);
            self.weights[0] = std.math.nan(f32);
            self.weights[shape.k] = std.math.inf(f32);
            self.weights[2 * shape.k] = -std.math.inf(f32);
        }
        const bytes = std.mem.sliceAsBytes(self.weights);
        self.device_weight = try self.rig.input(bytes);
        self.mapped_weight = try self.rig.mappedInput(bytes);
        self.dx = try self.rig.input(std.mem.sliceAsBytes(self.x));
        const outputs = try std.math.mul(usize, shape.rows, shape.n);
        const output_bytes = try std.math.mul(usize, outputs, 2);
        self.out = try self.rig.output(output_bytes);
        self.base_out = try self.rig.scratch(output_bytes);
        self.candidate_poison = try a.alloc(u8, output_bytes);
        self.resident_poison = try a.alloc(u8, output_bytes);
        self.candidate_poison_bits = candidate_output_poison;
        self.resident_poison_bits = resident_output_poison;
        fillBf16Poison(self.candidate_poison, self.candidate_poison_bits);
        fillBf16Poison(self.resident_poison, self.resident_poison_bits);
        return true;
    }

    pub fn run(self: *Head) !void {
        if (self.production and self.shape.rows == 128 and self.shape.n == 151936 and self.fill == .random)
            return self.productionRepeat();
        try self.launchMapped();
        try self.rig.s.synchronize();
    }

    fn launchMapped(self: *Head) !void {
        const s = self.shape;
        try self.rig.put(self.out, self.candidate_poison);
        try self.l.tf_dense_rows(@ptrFromInt(self.dx), @backingInt(kit.Kind.bf16), @ptrFromInt(self.mapped_weight), @ptrFromInt(self.out), @intCast(s.rows), @intCast(s.n), @intCast(s.k), self.rig.s.handle);
    }

    pub fn replaced(self: *Head) ![]const u8 {
        const s = self.shape;
        try self.rig.put(self.base_out, self.resident_poison);
        try self.l.tf_dense_rows(@ptrFromInt(self.dx), @backingInt(kit.Kind.bf16), @ptrFromInt(self.device_weight), @ptrFromInt(self.base_out), @intCast(s.rows), @intCast(s.n), @intCast(s.k), self.rig.s.handle);
        return self.rig.bytes(self.base_out, try std.math.mul(usize, self.count(), 2));
    }

    fn productionRepeat(self: *Head) !void {
        const output_bytes = try std.math.mul(usize, self.count(), 2);
        var outputs = try PatternOutputs.init(self.rig.a, output_bytes);
        defer outputs.deinit(self.rig.a);
        for (0..5) |pass| {
            const pattern = pass % 2;
            self.candidate_poison_bits = if (pass % 2 == 0) candidate_output_poison else alternate_output_poison;
            self.resident_poison_bits = if (pass % 2 == 0) resident_output_poison else candidate_output_poison;
            fillBf16Poison(self.candidate_poison, self.candidate_poison_bits);
            fillBf16Poison(self.resident_poison, self.resident_poison_bits);
            for (self.x, self.base_x) |*x, base| x.* = if (pass % 2 == 0) base else base ^ 0x8000;
            try self.rig.put(self.dx, std.mem.sliceAsBytes(self.x));
            try self.launchMapped();
            const got = try self.rig.bytes(self.out, output_bytes);
            if (hasBf16Poison(got, self.candidate_poison_bits)) return error.ProductionHeadOutputUnwritten;
            if (!outputs.observe(pattern, got)) return error.ProductionHeadRepeatability;
            const want = try self.replaced();
            if (hasBf16Poison(want, self.resident_poison_bits) or !std.mem.eql(u8, outputs.snapshot(pattern), want))
                return error.ProductionHeadParity;
            if (!try self.rig.deviceInputIntact(self.dx, std.mem.sliceAsBytes(self.x))) return error.ProductionActivationsModified;
        }
        if (!self.rig.mappedInputIntact(0, std.mem.sliceAsBytes(self.weights))) return error.MappedHeadWeightsModified;
        if (!try self.rig.deviceInputIntact(self.device_weight, std.mem.sliceAsBytes(self.weights))) return error.DeviceHeadWeightsModified;
        if (!try self.rig.guardsIntact()) return error.ProductionHeadGuardCorrupt;
        try self.productionControls();
        try self.launchMapped();
        try self.rig.s.synchronize();
    }

    fn expectProductionCheckFailure(self: *Head, expected: FailureKind) !void {
        if (!failedAs(try self.validate(.shapes), expected)) return error.ProductionHeadNegativeControlMissed;
    }

    fn productionControls(self: *Head) !void {
        try self.rig.put(self.out, self.candidate_poison);
        try self.expectProductionCheckFailure(.candidate_output_poison);
        try self.launchMapped();

        const weight = self.rig.mapped.items[0].buf.bytes[rig_.guard..][0..4];
        const saved = [4]u8{ weight[0], weight[1], weight[2], weight[3] };
        try self.rig.s.synchronize();
        std.mem.writeInt(u32, weight, 0, .little);
        try self.launchMapped();
        try self.rig.s.synchronize();
        try self.expectProductionCheckFailure(.placement_parity);
        try self.rig.s.synchronize();
        @memcpy(weight, &saved);
        try self.launchMapped();

        try self.rig.s.synchronize();
        self.rig.mapped.items[0].buf.bytes[0] ^= 1;
        try self.launchMapped();
        try self.rig.s.synchronize();
        try self.expectProductionCheckFailure(.guard_corruption);
        try self.rig.s.synchronize();
        self.rig.mapped.items[0].buf.bytes[0] ^= 1;
    }

    pub fn count(self: *Head) usize {
        return self.shape.rows * self.shape.n;
    }

    pub fn reference(_: *Head, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn check(self: *Head, at: g.Gate) !?[]const u8 {
        return switch (try self.validate(at)) {
            .pass => null,
            .fail => |problem| problem.message,
        };
    }

    fn validate(self: *Head, at: g.Gate) !Validation {
        const got = try self.rig.a.dupe(u8, try self.rig.bytes(self.out, try std.math.mul(usize, self.count(), 2)));
        defer self.rig.a.free(got);
        const want = try self.replaced();
        if (self.fill == .random and hasBf16Poison(got, self.candidate_poison_bits)) {
            return try failure(&self.msg, .candidate_output_poison, "mapped output retained its poison value", .{});
        }
        if (self.fill == .random and hasBf16Poison(want, self.resident_poison_bits)) {
            return try failure(&self.msg, .baseline_output_poison, "device baseline retained its poison value", .{});
        }
        if (!std.mem.eql(u8, got, want)) return try failure(&self.msg, .placement_parity, "mapped output differs from device baseline at byte {d}", .{std.mem.indexOfDiff(u8, got, want).?});
        if (at == .nonfinite) {
            var nonfinite: usize = 0;
            for (0..self.count()) |i| if (!std.math.isFinite(kit.get(.bf16, got, i))) {
                nonfinite += 1;
            };
            if (nonfinite == 0 or nonfinite == self.count()) return try failure(&self.msg, .nonfinite, "nonfinite input planted {d} nonfinite outputs among {d}", .{ nonfinite, self.count() });
        } else if (at == .shapes) {
            for (0..self.count()) |i| if (!std.math.isFinite(kit.get(.bf16, got, i))) {
                return try failure(&self.msg, .nonfinite, "finite inputs produced a nonfinite output at element {d}", .{i});
            };
            if (self.shape.n == 151936 and self.shape.k == 1024 and
                !try self.rig.guardsIntact())
            {
                return try failure(&self.msg, .guard_corruption, "production tied-head invocation crossed a device or mapped guard region", .{});
            }
            if (self.shape.n == 151936 and self.shape.k == 1024 and
                !self.rig.mappedInputIntact(0, std.mem.sliceAsBytes(self.weights)))
            {
                return try failure(&self.msg, .input_mutation, "production mapped weights changed or crossed a guard region", .{});
            }
            if (self.production and self.shape.n == 151936 and self.shape.k == 1024 and
                !try self.rig.deviceInputIntact(self.dx, std.mem.sliceAsBytes(self.x)))
            {
                return try failure(&self.msg, .input_mutation, "production activation input changed during projection", .{});
            }
        }
        return .pass;
    }
};
