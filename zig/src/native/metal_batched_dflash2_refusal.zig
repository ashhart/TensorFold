//! Pre-dispatch refusal guard for the dormant opt-in TF_METAL_BATCHED_DFLASH2_VERIFY switch.
const std = @import("std");

pub const env_name = "TF_METAL_BATCHED_DFLASH2_VERIFY";

pub const refusal_message =
    "TF_METAL_BATCHED_DFLASH2_VERIFY=1: verified dormant opt-in Metal batched DFlash2 verify planner " ++
    "is not wired into live Metal serving yet; unset TF_METAL_BATCHED_DFLASH2_VERIFY or set it to 0";

pub const invalid_message =
    "TF_METAL_BATCHED_DFLASH2_VERIFY: expected 0 or 1 (unset or 0 disables; blank or invalid values are refused)";

/// Evaluates raw switch text: null or "0" passes cleanly; "1" or invalid text refuses by name.
pub fn refusalForRaw(raw: ?[]const u8) ?[]const u8 {
    const text = raw orelse return null;
    if (std.mem.eql(u8, text, "0")) return null;
    if (std.mem.eql(u8, text, "1")) return refusal_message;
    return invalid_message;
}

/// Reads the process environment and returns a named refusal string when enabled or malformed.
pub fn processRefusal() ?[]const u8 {
    return refusalForRaw(@import("sys").environment.rawText("TF_METAL_BATCHED_DFLASH2_VERIFY"));
}

/// Refuses at native open boundaries before any early return, checkpoint access, or device work.
pub fn refuse(problem: *[]const u8) bool {
    if (processRefusal()) |why| {
        problem.* = why;
        return true;
    }
    return false;
}
