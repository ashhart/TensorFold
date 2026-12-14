//! TF_CUDA_GEMMA4_FUSED_PLE_GATHER: the fused Gemma 4 per-layer gather's switch; no serving path runs it yet.
const std = @import("std");

pub const name = "TF_CUDA_GEMMA4_FUSED_PLE_GATHER";

pub const malformed = name ++ ": expected 0 or 1 (unset: 0)";
pub const unwired = name ++ ": the fused Gemma 4 per-layer gather is a kernel contract only and no serving path runs it yet; unset it or set 0";

/// Unset or exactly 0 is off and 1 is on; anything else, blank included, is refused.
pub fn parse(raw: ?[]const u8) error{FusedPleGatherSetting}!bool {
    const text = raw orelse return false;
    if (std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.FusedPleGatherSetting;
}

/// A startup boundary's verdict: null when off; otherwise why it refuses, naming the setting.
pub fn refusal(raw: ?[]const u8) ?[]const u8 {
    const on = parse(raw) catch return malformed;
    return if (on) unwired else null;
}

/// Process-environment refusal for direct native openers without allocating.
pub fn processRefusal() ?[]const u8 {
    return refusal(@import("environment.zig").rawText(name));
}

/// Set `problem` and return true when the process environment enables or misconfigures this switch.
pub fn refuse(problem: *[]const u8) bool {
    if (processRefusal()) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

const t = std.testing;

test "fused PLE gather setting: unset and 0 are off, 1 is on, every other value is refused" {
    try t.expect(!try parse(null));
    try t.expect(!try parse("0"));
    try t.expect(try parse("1"));
    for ([_][]const u8{ "", " ", "true", "yes", "on", "2", "01", "10", "0 ", " 1", "1\n", "-1", "0x1" }) |bad| {
        try t.expectError(error.FusedPleGatherSetting, parse(bad));
    }
}

test "fused PLE gather setting: unset and 0 pass every startup boundary; 1 and malformed values are refused by name" {
    try t.expectEqual(@as(?[]const u8, null), refusal(null));
    try t.expectEqual(@as(?[]const u8, null), refusal("0"));
    try t.expectEqualStrings(unwired, refusal("1").?);
    for ([_][]const u8{ "", "true", "2" }) |bad| try t.expectEqualStrings(malformed, refusal(bad).?);
    for ([_][]const u8{ malformed, unwired }) |why| try t.expect(std.mem.startsWith(u8, why, name ++ ": "));
}
