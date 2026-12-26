//! One chunk's TP sum, folded in rank order 0, 1, ..., world-1 whatever order the ranks' chunks arrive in.
const std = @import("std");
const bf16_round = @import("bf16_round");
const Elem = @import("schedule.zig").Elem;

pub const Error = error{ InvalidRank, DuplicateRank, WrongLength, Incomplete, TooLong };

/// The NaN a sum of +Inf and -Inf gives, the same on every host (hardware default NaNs differ in sign).
pub const canonical_nan: u32 = 0x7fc0_0000;
/// The largest world an accumulator holds.
pub const max_world = 8;

/// acc + x in fp32 with fixed NaN rules: the first NaN in rank order wins, made quiet; Inf - Inf is canonical_nan.
pub fn add(acc: f32, x: f32) f32 {
    if (std.math.isNan(acc)) return quiet(acc);
    if (std.math.isNan(x)) return quiet(x);
    const s = acc + x;
    return if (std.math.isNan(s)) @bitCast(canonical_nan) else s;
}

fn quiet(v: f32) f32 {
    return @bitCast(@as(u32, @bitCast(v)) | 0x0040_0000);
}

pub fn load(elem: Elem, b: []const u8, i: usize) f32 {
    return switch (elem) {
        .f32 => @bitCast(std.mem.readInt(u32, b[4 * i ..][0..4], .little)),
        .bf16 => bf16_round.value(std.mem.readInt(u16, b[2 * i ..][0..2], .little)),
    };
}

/// fp32 out as is; bf16 out rounded to nearest even, NaN kept quiet (bf16_round.bits).
pub fn store(elem: Elem, b: []u8, i: usize, v: f32) void {
    switch (elem) {
        .f32 => std.mem.writeInt(u32, b[4 * i ..][0..4], @bitCast(v), .little),
        .bf16 => std.mem.writeInt(u16, b[2 * i ..][0..2], bf16_round.bits(v), .little),
    }
}

pub const Accumulator = struct {
    world: u8,
    elem: Elem,
    cap: usize, // the most elements a chunk holds
    elems: usize = 0, // the current chunk's elements
    arrived: u16 = 0, // bit r: rank r's chunk is here
    folded: u8 = 0, // ranks 0..folded-1 are summed into acc
    staged: []u8, // rank r's early chunk at r * cap * size, until every lower rank is folded
    acc: []f32,

    pub fn init(gpa: std.mem.Allocator, world: u8, elem: Elem, cap: usize) !Accumulator {
        std.debug.assert(world >= 2 and world <= max_world);
        const staged = try gpa.alloc(u8, @as(usize, world) * cap * elem.size());
        errdefer gpa.free(staged);
        return .{ .world = world, .elem = elem, .cap = cap, .staged = staged, .acc = try gpa.alloc(f32, cap) };
    }

    pub fn deinit(a: *Accumulator, gpa: std.mem.Allocator) void {
        gpa.free(a.staged);
        gpa.free(a.acc);
    }

    /// Starts a new chunk of `elems` elements; nothing of the last chunk is kept.
    pub fn reset(a: *Accumulator, elems: usize) Error!void {
        if (elems > a.cap) return error.TooLong;
        a.elems = elems;
        a.arrived = 0;
        a.folded = 0;
    }

    fn rankBytes(a: *const Accumulator, r: usize) []u8 {
        const n = a.cap * a.elem.size();
        return a.staged[r * n ..][0 .. a.elems * a.elem.size()];
    }

    fn fold(a: *Accumulator, bytes: []const u8) void {
        if (a.folded == 0) {
            for (a.acc[0..a.elems], 0..) |*x, i| x.* = load(a.elem, bytes, i); // rank 0 starts it: -0.0 stays
        } else {
            for (a.acc[0..a.elems], 0..) |*x, i| x.* = add(x.*, load(a.elem, bytes, i));
        }
        a.folded += 1;
    }

    /// Rank `rank`'s chunk arrives: folded now if every lower rank is, else held until they are.
    pub fn arrive(a: *Accumulator, rank: usize, bytes: []const u8) Error!void {
        if (rank >= a.world) return error.InvalidRank;
        const bit = @as(u16, 1) << @intCast(rank);
        if (a.arrived & bit != 0) return error.DuplicateRank;
        if (bytes.len != a.elems * a.elem.size()) return error.WrongLength;
        a.arrived |= bit;
        if (rank == a.folded) a.fold(bytes) else @memcpy(a.rankBytes(rank), bytes);
        while (a.folded < a.world and a.arrived & (@as(u16, 1) << @intCast(a.folded)) != 0)
            a.fold(a.rankBytes(a.folded));
    }

    /// Every rank's chunk is summed.
    pub fn complete(a: *const Accumulator) bool {
        return a.folded == a.world;
    }

    /// Writes the chunk's sum, ((r0 + r1) + r2) + ... in fp32, rounded once to the output type.
    pub fn commit(a: *const Accumulator, out: []u8) Error!void {
        if (!a.complete()) return error.Incomplete;
        if (out.len != a.elems * a.elem.size()) return error.WrongLength;
        for (a.acc[0..a.elems], 0..) |x, i| store(a.elem, out, i, x);
    }
};
