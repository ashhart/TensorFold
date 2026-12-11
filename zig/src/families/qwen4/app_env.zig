//! The qwen4 app library's and qwen4-app-check's switches (zig/qwen4_app_lib.zig, zig/qwen4_app_check.zig).
const sys = @import("sys");

/// TF_QWEN4_CHECK_FIRST: the one-token prompt's id (a teacher-forced run starts where its reference did).
pub fn checkFirst() !u32 {
    return sys.environment.read(u32, "TF_QWEN4_CHECK_FIRST", 9419);
}
/// TF_QWEN4_CHECK_PRIME=1: each next turn's start is prefilled ahead of it.
pub fn checkPrime() bool {
    return sys.environment.read(bool, "TF_QWEN4_CHECK_PRIME", false) catch false;
}
/// TF_QWEN4_CHECK_TEMPERATURE: sampled turns (the session's fixed seed makes a run repeatable); unset: greedy.
pub fn checkTemperature() f32 {
    return sys.environment.read(f32, "TF_QWEN4_CHECK_TEMPERATURE", 0) catch 0;
}
/// TF_QWEN4_CHECK_STOP_AFTER: pieces after which a turn stops (0: off).
pub fn checkStopAfter() usize {
    return sys.environment.read(usize, "TF_QWEN4_CHECK_STOP_AFTER", 0) catch 0;
}
/// TF_QWEN4_FORCED_IDS: the token ids a greedy run is forced through (a quality comparison's two files).
pub fn forcedIds() !?[]const u8 {
    return sys.environment.path("TF_QWEN4_FORCED_IDS", sys.environment.rawText("TF_QWEN4_FORCED_IDS"));
}
/// TF_QWEN4_LOGITS_OUT: where a greedy run writes each step's logits.
pub fn logitsOut() !?[]const u8 {
    return sys.environment.path("TF_QWEN4_LOGITS_OUT", sys.environment.rawText("TF_QWEN4_LOGITS_OUT"));
}
/// TF_QWEN4_SEED: a fixed seed for the sampler (a repeatable sampled run); unset: seeded by the clock.
pub fn seed() !?u64 {
    return sys.environment.read(?u64, "TF_QWEN4_SEED", null);
}
/// TF_QWEN4_SYSTEM: the chat sessions' system prompt.
pub fn system() !?[]const u8 {
    return sys.environment.path("TF_QWEN4_SYSTEM", sys.environment.rawText("TF_QWEN4_SYSTEM"));
}
