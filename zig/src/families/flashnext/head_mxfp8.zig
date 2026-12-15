//! TF_FLASHNEXT_HEAD_MXFP8=1: CUDA re-codes a BF16 lm_head to MXFP8 at load; any other stored head loads as stored.
const std = @import("std");
const environment = @import("sys").environment;
const DType = @import("core").safetensors.DType;

const name = "TF_FLASHNEXT_HEAD_MXFP8";

/// The setting's text as its reader takes it: unset, blank or 0 is off, 1 is on, anything else is refused by name.
pub fn setting(raw: ?[]const u8) !bool {
    return environment.value(bool, name, raw, false);
}

pub fn enabled() !bool {
    return environment.read(bool, name, false);
}

/// Whether the head is re-coded: only when opted in and stored as BF16 (NVFP4, MXFP8 and MLX heads load as stored).
pub fn recodes(on: bool, dtype: DType) bool {
    return on and dtype == .bf16;
}

/// What a backend with no MXFP8 head says when the setting is on.
pub fn unavailable(comptime backend: []const u8) []const u8 {
    return name ++ "=1: Flash Next on " ++ backend ++ " has no MXFP8 head; unset it or set 0";
}

/// A backend with no MXFP8 head stops the start when the setting is on rather than loading the stored head.
pub fn refuse(comptime backend: []const u8, on: bool) !void {
    if (!on) return;
    if (!@import("builtin").is_test) std.log.err("{s}", .{unavailable(backend)});
    return error.InvalidEnvironment;
}

/// A family flag refusal for a backend with no MXFP8 head: null keeps the stored head, else why the start stops.
pub fn refusal(comptime backend: []const u8, on: anyerror!bool) ?[]const u8 {
    const set = on catch return name ++ ": expected 0 or 1 (unset or blank keeps the head as stored)";
    return if (set) unavailable(backend) else null;
}

const testing = std.testing;

test "head mxfp8: unset, blank and 0 keep the stored head, 1 opts in, and other text is refused by name" {
    for ([_]?[]const u8{ null, "", " ", "\t", "0" }) |raw| try testing.expect(!try setting(raw));
    try testing.expect(try setting("1"));
    for ([_][]const u8{ "2", "on", "true", "mxfp8", "1 ", "01" }) |raw| try testing.expectError(error.InvalidEnvironment, setting(raw));
    const env = @import("sys").env;
    defer _ = env.unsetenv(name);
    _ = env.unsetenv(name);
    try testing.expect(!try enabled());
    _ = env.setenv(name, "1", 1);
    try testing.expect(try enabled());
    _ = env.setenv(name, "yes", 1);
    try testing.expectError(error.InvalidEnvironment, enabled());
}

test "head mxfp8: only an opted-in BF16 head is re-coded; NVFP4, MXFP8 and MLX heads and the default pass through" {
    try testing.expect(recodes(true, .bf16));
    for ([_]DType{ .u8, .f8_e4m3, .u32, .f16, .f32 }) |stored| try testing.expect(!recodes(true, stored));
    for ([_]DType{ .bf16, .u8, .f8_e4m3, .u32 }) |stored| try testing.expect(!recodes(false, stored));
}

test "head mxfp8: the re-coded head holds a byte per weight and one per 32, under 52% of the BF16 head" {
    const vocab = 151936;
    const dims = 2048;
    const bf16_bytes = vocab * dims * 2;
    const mxfp8_bytes = vocab * dims + vocab * dims / 32;
    try testing.expect(mxfp8_bytes * 100 < bf16_bytes * 52);
}

test "head mxfp8: Metal, HIP and XPU stop the start when it is on, ask before any checkpoint read, and keep it off" {
    try testing.expectError(error.InvalidEnvironment, refuse("Metal", true));
    try refuse("Metal", false);
    try testing.expectEqualStrings(unavailable("HIP"), refusal("HIP", true).?);
    try testing.expect(refusal("XPU", false) == null);
    try testing.expect(std.mem.startsWith(u8, refusal("HIP", error.InvalidEnvironment).?, name));
    const metal = "try @import(\"head_mxfp8.zig\").refuse(\"Metal\", try @import(\"head_mxfp8.zig\").enabled());";
    const load = @embedFile("engine_load.zig");
    const at = std.mem.indexOf(u8, load, metal) orelse return error.TestUnexpectedResult;
    try testing.expect(at < std.mem.indexOf(u8, load, "load_admission.checkAdmitted(").?);
    const hip = "if (@import(\"../head_mxfp8.zig\").refusal(\"HIP\", @import(\"../head_mxfp8.zig\").enabled())) |why| return why;";
    try testing.expectEqual(1, std.mem.count(u8, @embedFile("hip/native.zig"), hip));
    // CUDA reads it once at the head's load, beside TF_FLASHNEXT_SHARD_HEAD, and re-codes through recodes() only
    const prompt = @embedFile("cuda_prompt.zig");
    try testing.expectEqual(1, std.mem.count(u8, prompt, "@import(\"head_mxfp8.zig\").enabled()"));
    try testing.expectEqual(1, std.mem.count(u8, prompt, "@import(\"head_mxfp8.zig\").recodes("));
}
