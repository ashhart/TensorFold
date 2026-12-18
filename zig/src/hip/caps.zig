//! What a HIP GPU can do, from its exact gfx name; kernels test these capabilities, never the name.
const std = @import("std");
pub const Target = @import("target.zig").Target;

pub const Matrix = enum { none, wmma11, wmma12 };
pub const Act = enum { f16, bf16 };
pub const Generation = enum { rdna2, rdna3, rdna3_5, rdna4, cdna3 };

pub const Caps = struct {
    wave: u8,
    dot2_f16: bool,
    dot2_bf16: bool,
    sdot4: bool,
    sdot8: bool,
    matrix: Matrix,
    act: Act,
    /// dot2 rounds a sum with a -0 lane apart from the same sum with +0, so masked lanes must enter as +0.
    dot2_signed_zero: bool,
    generation: Generation,

    /// The caps of `name` ("gfx1030", "gfx1151:xnack-" ...), or null for a GPU outside the table.
    pub fn of(name: []const u8) ?Caps {
        const target = Target.parse(name) orelse return null;
        for (table) |row| {
            for (row.names) |n| if (std.mem.eql(u8, n, target.base)) return row.caps;
        }
        return null;
    }

    /// The gfx names of `generation`, in table order.
    pub fn names(generation: Generation) []const []const u8 {
        for (table) |row| if (row.caps.generation == generation) return row.names;
        unreachable;
    }
};

const Row = struct { names: []const []const u8, caps: Caps };

/// One row a generation; every part of it shares the instructions the kernels use.
const table = [_]Row{
    .{ .names = &.{"gfx942"}, .caps = .{ .wave = 64, .dot2_f16 = true, .dot2_bf16 = false, .sdot4 = true, .sdot8 = true, .matrix = .none, .act = .bf16, .dot2_signed_zero = false, .generation = .cdna3 } },
    .{ .names = &.{ "gfx1030", "gfx1031", "gfx1032", "gfx1033", "gfx1034", "gfx1035", "gfx1036" }, .caps = .{ .wave = 32, .dot2_f16 = true, .dot2_bf16 = false, .sdot4 = true, .sdot8 = true, .matrix = .none, .act = .f16, .dot2_signed_zero = false, .generation = .rdna2 } },
    .{ .names = &.{ "gfx1100", "gfx1101", "gfx1102", "gfx1103" }, .caps = .{ .wave = 32, .dot2_f16 = true, .dot2_bf16 = true, .sdot4 = true, .sdot8 = true, .matrix = .wmma11, .act = .bf16, .dot2_signed_zero = false, .generation = .rdna3 } },
    .{ .names = &.{ "gfx1150", "gfx1151", "gfx1152", "gfx1153" }, .caps = .{ .wave = 32, .dot2_f16 = true, .dot2_bf16 = true, .sdot4 = true, .sdot8 = true, .matrix = .wmma11, .act = .bf16, .dot2_signed_zero = true, .generation = .rdna3_5 } },
    .{ .names = &.{ "gfx1200", "gfx1201" }, .caps = .{ .wave = 32, .dot2_f16 = true, .dot2_bf16 = true, .sdot4 = true, .sdot8 = true, .matrix = .wmma12, .act = .bf16, .dot2_signed_zero = false, .generation = .rdna4 } },
};

test "each generation gets its instructions" {
    const rdna2 = Caps.of("gfx1030").?;
    try std.testing.expect(rdna2.dot2_f16 and !rdna2.dot2_bf16 and rdna2.matrix == .none and rdna2.act == .f16);
    const rdna3 = Caps.of("gfx1100").?;
    try std.testing.expect(rdna3.dot2_bf16 and rdna3.matrix == .wmma11 and rdna3.act == .bf16);
    try std.testing.expectEqual(Generation.rdna3_5, Caps.of("gfx1151:xnack-").?.generation);
    try std.testing.expectEqual(Matrix.wmma12, Caps.of("gfx1201").?.matrix);
    try std.testing.expect(Caps.of("gfx1152").?.dot2_signed_zero and !Caps.of("gfx1201").?.dot2_signed_zero);
    try std.testing.expect(!rdna2.dot2_signed_zero and !rdna3.dot2_signed_zero);
    for (table) |row| try std.testing.expectEqual(@as(u8, if (row.caps.generation == .cdna3) 64 else 32), row.caps.wave);
}

test "names outside the table are refused" {
    for ([_][]const u8{ "gfx1010", "gfx1037", "gfx1104", "gfx1202", "gfx906", "gfx90a", "gfx", "", "sm_90", "gfx11000" }) |name|
        try std.testing.expect(Caps.of(name) == null);
}

test "every name is in exactly one generation" {
    var count: usize = 0;
    for (std.enums.values(Generation)) |g| {
        for (Caps.names(g)) |n| {
            try std.testing.expectEqual(g, Caps.of(n).?.generation);
            count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 18), count);
}

/// Match only supported base identities and every feature explicitly required by the compiled image.
pub fn compatible(image: []const u8, device: []const u8) bool {
    if (Caps.of(image) == null or Caps.of(device) == null) return false;
    return Target.parse(image).?.accepts(Target.parse(device).?);
}

/// Both independent runtime observations must agree with the selected native capability.
pub fn waveAgrees(c: Caps, probe: i32, driver: i32) bool {
    return probe == c.wave and driver == c.wave;
}

/// A known GPU without a measured resource row is unqualified, never an implicitly passing target.
pub fn resourceIndex(arch: []const u8, targets: anytype) error{ UnknownArchitecture, UnqualifiedArchitecture }!usize {
    if (Caps.of(arch) == null) return error.UnknownArchitecture;
    const base = Target.parse(arch).?.base;
    for (targets, 0..) |target, i| if (std.mem.eql(u8, base, target.name)) return i;
    return error.UnqualifiedArchitecture;
}
