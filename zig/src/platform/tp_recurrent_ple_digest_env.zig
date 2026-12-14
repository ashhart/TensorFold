//! Strict TF_TP_RECURRENT_PLE_DIGEST environment switch and fail-closed live serving boundary refusal.
const environment = @import("environment.zig");

pub const env_name: [:0]const u8 = "TF_TP_RECURRENT_PLE_DIGEST";
pub const invalid_refusal: []const u8 = "TF_TP_RECURRENT_PLE_DIGEST: expected 0 or 1 (unset is 0)";
pub const live_refusal: []const u8 = "TF_TP_RECURRENT_PLE_DIGEST=1: TP recurrent-state and PLE digest verification is not wired into live serving; unset or set 0 for default serving";

/// Parses TF_TP_RECURRENT_PLE_DIGEST strictly (unset or "0" => false, "1" => true, else InvalidEnvironment).
pub fn parse(raw: ?[]const u8) environment.Error!bool {
    return environment.value(bool, env_name, raw, false);
}

/// Returns a named refusal for malformed or live-enabled TF_TP_RECURRENT_PLE_DIGEST, or null when unset/0.
pub fn liveRefusal(raw: ?[]const u8) ?[]const u8 {
    const enabled = parse(raw) catch return invalid_refusal;
    return if (enabled) live_refusal else null;
}

/// Reads the process environment and returns a named refusal when malformed or enabled at an unwired serving boundary.
pub fn liveRefusalProcess() ?[]const u8 {
    return liveRefusal(environment.rawText(env_name));
}
