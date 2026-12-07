//! Explicit reduced-precision mesh transport; raw FP32 keeps every payload bit by default.
const std = @import("std");
const environment = @import("sys").environment;
pub const Mode = enum(u32) { fp32, bf16, int8 };
const default_mode: u32 = 0;

pub fn parse(raw: ?[]const u8) environment.Error!Mode {
    return @fromBackingInt(@intCast(try environment.value(u32, "TF_PAIR_WIRE", raw, default_mode)));
}
pub fn read() environment.Error!Mode {
    return @fromBackingInt(@intCast(try environment.read(u32, "TF_PAIR_WIRE", default_mode)));
}

pub const Plan = struct { q8: bool, bf16: bool, bytes: usize };
pub fn plan(mode: Mode, rows: u32, width: u32, threshold: u32) Plan {
    const q8 = mode == .int8 and rows >= threshold and width % 64 == 0;
    const bf16 = mode == .bf16 and width % 4 == 0;
    const elems = @as(usize, rows) * width;
    return .{ .q8 = q8, .bf16 = bf16, .bytes = if (q8) (elems / 64) * 68 else if (bf16) elems * 2 else elems * 4 };
}

test "pair wire: default and explicit fp32 keep full payload widths at TP and PP shapes" {
    for ([_]?[]const u8{ null, "", "fp32" }) |raw| {
        const mode = try parse(raw);
        try std.testing.expectEqual(Mode.fp32, mode);
        for ([_]u32{ 1, 2, 8, 16, 32, 64, 4096 }) |rows| {
            for ([_]u32{ 63, 64, 6144 }) |width| {
                const p = plan(mode, rows, width, 0);
                try std.testing.expect(!p.q8 and !p.bf16);
                try std.testing.expectEqual(@as(usize, rows) * width * 4, p.bytes);
            }
        }
    }
    try std.testing.expect(plan(try parse("int8"), 32, 6144, 32).q8);
    try std.testing.expect(!plan(try parse("int8"), 31, 6144, 32).q8);
    try std.testing.expect(plan(try parse("bf16"), 1, 6144, 32).bf16);
    try std.testing.expectError(error.InvalidEnvironment, parse("1"));
}

pub fn readyToken(mode: Mode, threshold: u32) u64 {
    return 1 | (@as(u64, 1) << 48) | (@as(u64, @backingInt(mode)) << 56) |
        (if (mode == .int8) @as(u64, threshold) << 8 else 0);
}

pub fn checkReady(mine: u64, peer: u64) error{PairWireMismatch}!void {
    if (mine != peer) return error.PairWireMismatch;
}

test "pair wire: rank precision and effective INT8 thresholds must agree before serving" {
    const exact = readyToken(.fp32, 32);
    try checkReady(exact, readyToken(.fp32, 0));
    try std.testing.expectError(error.PairWireMismatch, checkReady(exact, readyToken(.bf16, 32)));
    try std.testing.expectError(error.PairWireMismatch, checkReady(exact, readyToken(.int8, 32)));
    try std.testing.expectError(error.PairWireMismatch, checkReady(readyToken(.int8, 32), readyToken(.int8, 64)));
    try std.testing.expectError(error.PairWireMismatch, checkReady(exact, 1));
}
