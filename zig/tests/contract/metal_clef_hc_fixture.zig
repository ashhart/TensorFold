//! Shared buffers and adversarial sums for the Clef HC and vision probes.
const std = @import("std");
const M = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const rig_ = @import("rig.zig");
const Ref = rig_.Ref;

// Keep a clean row after the three single-class rows and one with both signs of infinity.
pub const exceptional = [_]struct { row: usize, col: usize, value: f32 }{
    .{ .row = 0, .col = 1, .value = std.math.nan(f32) },
    .{ .row = 1, .col = 2, .value = std.math.inf(f32) },
    .{ .row = 2, .col = 3, .value = -std.math.inf(f32) },
    .{ .row = 3, .col = 4, .value = std.math.inf(f32) },
    .{ .row = 3, .col = 5, .value = -std.math.inf(f32) },
};
// Every gate-four order loses the unit beside 4096 in either narrow accumulator.
pub const cancellation = [_]f32{ 4096, 1, 0, -4096 };

pub fn bf(x: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub const Sum = struct {
    acc: c.Accum = .none,
    order: contract.gates.Order = .sequential,

    pub fn of(s: Sum, terms: []const f64) f64 {
        return contract.rows.sumIn(s.acc, s.order, terms);
    }
};

pub const Buffers = struct {
    slots: [7]Ref = undefined,
    len: usize = 0,
    original: ?Ref = null,
    inplace: usize = undefined,
    bytes: usize = undefined,

    pub fn bind(b: *const Buffers, e: M.ComputeEncoder) void {
        for (b.slots[0..b.len], 0..) |ref, i| e.setBuffer(ref.buf, ref.off, i);
    }

    pub fn restore(b: *const Buffers, rig: *rig_.Rig) void {
        if (b.original) |src| @memcpy(rig.bytes(b.slots[b.inplace], b.bytes), rig.bytes(src, b.bytes));
    }

    pub fn push(b: *Buffers, ref: Ref) void {
        b.slots[b.len] = ref;
        b.len += 1;
    }

    pub fn input(b: *Buffers, rig: *rig_.Rig, comptime T: type, n: usize, rng: std.Random) !void {
        const x = try rig.a.alloc(T, n);
        defer rig.a.free(x);
        for (x) |*v| {
            const f = @as(f32, @floatFromInt(rng.uintLessThan(u32, 129))) / 64 - 1;
            v.* = switch (T) {
                u16 => c.toBf16(f),
                f32 => f,
                u32 => 0,
                else => unreachable,
            };
        }
        b.push(try rig.input(std.mem.sliceAsBytes(x)));
    }

    pub fn inOut(b: *Buffers, rig: *rig_.Rig, i: usize, size: usize) !void {
        b.original = b.slots[i];
        b.inplace = i;
        b.bytes = size;
        b.slots[i] = try rig.output(size);
    }

    pub fn data(b: *const Buffers, comptime T: type, i: usize) [*]T {
        const r = if (b.original != null and b.inplace == i) b.original.? else b.slots[i];
        return @ptrCast(@alignCast(r.buf.contents() + r.off));
    }

    pub fn half(b: *const Buffers, slot: usize, i: usize) f64 {
        return c.fromBf16(b.data(u16, slot)[i]);
    }

    pub fn float(b: *const Buffers, slot: usize, i: usize) f64 {
        return b.data(f32, slot)[i];
    }
};
