//! The core NVFP4 round trip (core/nvfp4_round.metal) under contract gates 1-4: bits equal to the host rule.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const fp4 = tf.nvfp4_round_metal;
const rule = contract.nvfp4_round;
const base = "core fp4 ";

/// Rows of k values: Kolibri 1.1's 4 key heads of 128, one group, row and group tails.
const shapes_ = [_]c.Shape{ .{ .rows = 16, .n = 1, .k = 512 }, .{ .rows = 1, .n = 1, .k = 512 }, .{ .rows = 3, .n = 1, .k = 16 }, .{ .rows = 13, .n = 1, .k = 48 }, .{ .rows = 65, .n = 1, .k = 512 } };

fn none(_: c.Shape) usize {
    return 0;
}

pub const Fp4 = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    name: []const u8,
    ctl: u8,
    pipe: fp4.Pipe,
    shape: c.Shape = undefined,
    host: []u16 = &.{},
    out: rig_.Ref = undefined,
    msg: [200]u8 = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, ctl: u8, name: []const u8) !Fp4 {
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .name = name, .ctl = ctl, .pipe = try fp4.Pipe.init(a, device, ctl) };
    }

    pub fn deinit(p: *Fp4) void {
        p.a.free(p.host);
        p.pipe.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Fp4) g.Kernel {
        const spec: c.Spec = .{ .name = p.name, .accum = .none, .depth = none, .out = .raw, .nan = .{ .stated = "bits equal the host rule's, signed zero too; a NaN group is NaN in every lane" }, .served = &shapes_ };
        return .{ .spec = spec, .ctx = p, .vt = &vt, .control = if (p.ctl != 0) .shapes else null };
    }

    const vt = g.hooks(Fp4);

    pub fn prepare(p: *Fp4, shape: c.Shape, _: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0 or shape.k % rule.group != 0) return false;
        p.a.free(p.host);
        p.host = &.{};
        p.rig.reset();
        p.shape = shape;
        p.host = try p.a.alloc(u16, shape.rows * shape.k);
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4e56);
        rule.hazards(prng.random(), p.host); // every fill: the hazards stand in each one
        _ = try p.rig.input(std.mem.sliceAsBytes(p.host)); // the bytes as given, for gate 2's unchanged-input check
        p.out = try p.rig.output(p.host.len * 2);
        return true;
    }

    /// The rows copied into the output, then rounded there in place, as the forward rounds its cache rows.
    pub fn run(p: *Fp4) !void {
        @memcpy(p.rig.bytes(p.out, p.host.len * 2), std.mem.sliceAsBytes(p.host));
        const pass = p.rig.begin();
        try p.pipe.rows(pass.e, .{ .buf = p.out.buf, .off = p.out.off }, p.host.len);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Fp4) usize {
        return p.host.len * 2;
    }

    pub fn reference(_: *Fp4, want: []f64, mag: []f64) !void {
        @memset(want, 0);
        @memset(mag, 0);
    }

    pub fn bounds(_: *Fp4, _: []const f64, _: []const f64, _: []f64) !void {}

    pub fn simulate(_: *Fp4, _: c.Accum, _: g.Order, _: []f64) !void {
        return error.NoSums;
    }

    pub fn check(p: *Fp4, _: g.Gate) !?[]const u8 {
        const got: []align(1) const u16 = std.mem.bytesAsSlice(u16, try p.rig.outputBytes());
        const want = try p.a.dupe(u16, p.host);
        defer p.a.free(want);
        rule.roundBf16(want);
        for (got, want, 0..) |x, w, i| if (!rule.same(x, w))
            return try std.fmt.bufPrint(&p.msg, "value {d} (group {d}): 0x{x} where the rule gives 0x{x}", .{ i, i / rule.group, x, w });
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    probes: std.ArrayList(*Fp4) = .empty,

    const list = [_]struct { ctl: u8, name: []const u8 }{
        .{ .ctl = 0, .name = base ++ "tf_nvfp4_round" },
        .{ .ctl = 1, .name = base ++ "control: e2m1 ties away from zero" },
        .{ .ctl = 2, .name = base ++ "control: x / y as a reciprocal multiply" },
        .{ .ctl = 3, .name = base ++ "control: no rounding" },
    };

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        for (list) |entry| {
            if (only) |text| if (std.mem.indexOf(u8, entry.name, text) == null) continue;
            const p = try a.create(Fp4);
            errdefer a.destroy(p);
            p.* = try Fp4.init(a, device, queue, entry.ctl, entry.name);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        s.a.destroy(s);
    }
};
