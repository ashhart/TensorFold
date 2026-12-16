//! Strict opt-in switch parser and dormant refusal contract for Metal batched DFlash2 verify.
const std = @import("std");

pub const env_name = "TF_METAL_BATCHED_DFLASH2_VERIFY";

pub const refusal_message =
    "TF_METAL_BATCHED_DFLASH2_VERIFY=1: verified dormant opt-in Metal batched DFlash2 verify planner " ++
    "is not wired into live Metal serving yet; unset TF_METAL_BATCHED_DFLASH2_VERIFY or set it to 0";

pub const invalid_message =
    "TF_METAL_BATCHED_DFLASH2_VERIFY: expected 0 or 1 (unset or 0 disables; blank or invalid values are refused)";

pub const ParseError = error{InvalidSetting};

pub const Policy = struct {
    enabled: bool = false,

    pub fn fromRaw(raw: ?[]const u8) ParseError!Policy {
        return .{ .enabled = try parseRaw(raw) };
    }
};

/// Strict 0/1 parser matching docs/environment.md: unset or "0" is off, "1" is on, blank/other is invalid.
pub fn parseRaw(raw: ?[]const u8) ParseError!bool {
    const text = raw orelse return false;
    if (std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidSetting;
}

/// Returns null when unset or "0" (default-off zero-cost path), or a named refusal string otherwise.
pub fn refusalForRaw(raw: ?[]const u8) ?[]const u8 {
    const enabled = parseRaw(raw) catch return invalid_message;
    return if (enabled) refusal_message else null;
}

/// The process environment's switch through `refusalForRaw`: the standalone Qwen4 Metal entry refuses with this.
pub fn processRefusal() ?[]const u8 {
    return refusalForRaw(@import("sys").environment.rawText(env_name));
}
