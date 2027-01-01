//! TF_FLASHNEXT_HEAD_MXFP8 host contract: reader, zero-lossy refusal, byte plan, and start-up refusals.
const std = @import("std");
const cuda = @import("cuda");
const environment = @import("sys").environment;
const head = @import("head_mxfp8.zig");
const shape = @import("flashnext_memory").shape;
const t = std.testing;

test "Flash Next MXFP8 head: unset and 0 are off, 1 is on, and blank or any other text is refused by name" {
    try t.expect(!try head.parse(null));
    try t.expect(!try head.parse("0"));
    try t.expect(try head.parse("1"));
    for ([_][]const u8{ "", " ", "\t", " 1", "1 ", "2", "01", "true", "on", "mxfp8" }) |raw|
        try t.expectError(error.InvalidEnvironment, head.parse(raw));
    const rule = environment.rule(head.name);
    try t.expect(rule.scope == .flashnext and rule.kind == .flag and !rule.blank_default);
}

fn model(s: shape.Shape) head.Model {
    return .{ .qwen4_35b = s.id == .qwen4_35b, .vocab = s.vocab, .hidden = s.hidden };
}

test "Flash Next MXFP8 head: off and stored heads keep exact load; runtime BF16 re-coding is always refused" {
    const q = model(shape.qwen4_35b);
    const big = model(shape.flashnext_125b);
    for ([_]bool{ false, true }) |on| for ([_]head.Stored{ .mxfp8, .nvfp4 }) |stored| {
        try t.expectEqual(head.Plan.as_stored, try head.plan(on, q, stored, q.vocab, q.hidden));
        try t.expectEqual(head.Plan.as_stored, try head.plan(on, big, stored, big.vocab, big.hidden));
    };
    try t.expectEqual(head.Plan.bf16, try head.plan(false, q, .bf16, q.vocab, q.hidden));
    try t.expectEqual(head.Plan.bf16, try head.plan(false, big, .bf16, 1, 1));
    try t.expectError(error.HeadMxfp8Refused, head.plan(true, q, .bf16, q.vocab, q.hidden));
    try t.expectError(error.HeadMxfp8Refused, head.plan(true, big, .bf16, big.vocab, big.hidden));
    try t.expect(std.mem.startsWith(u8, head.why(error.HeadMxfp8Refused), head.name ++ "=1: "));
    try t.expect(std.mem.startsWith(u8, head.why(error.HeadMxfp8Shape), head.name ++ "=1: "));
    try t.expect(std.mem.startsWith(u8, head.why(error.HeadMxfp8Geometry), head.name ++ "=1: "));
}

test "Flash Next MXFP8 head: the byte plan is the projection's own allocation, about half the BF16 head" {
    try t.expectEqual(@as(u64, 1_017_118_720), try head.bf16Bytes(248320, 2048));
    try t.expectEqual(@as(u64, 248320 * 2048 + 248320 * 64), try head.mxfp8Bytes(248320, 2048));
    for ([_]usize{ 1, 127, 128, 129, 130, 248320 }) |n| {
        const p = cuda.mxfp8.padded(n);
        try t.expectEqual(@as(u64, p * 256 + p * (256 / cuda.mxfp8.group)), try head.mxfp8Bytes(n, 256));
    }
    try t.expectError(error.Overflow, head.mxfp8Bytes(std.math.maxInt(u64), 64));
    try t.expectEqual(@as(usize, head.group), cuda.mxfp8.group);
}

/// Whether `call` sits once in `src`, inside the function `entry` opens, before that function's `first` work.
fn before(src: []const u8, entry: []const u8, call: []const u8, first: []const u8) bool {
    const at = std.mem.indexOf(u8, src, entry) orelse return false;
    const c = std.mem.indexOfPos(u8, src, at, call) orelse return false;
    const f = std.mem.indexOfPos(u8, src, at, first) orelse return false;
    return c < f and std.mem.count(u8, src, call) == 1;
}

test "Flash Next MXFP8 head: every start refuses 1 by name before checkpoint or device work, and 0 passes" {
    try t.expectEqualStrings(head.unwired, head.refusal(true).?);
    try t.expect(head.refusal(false) == null);
    try t.expect(std.mem.startsWith(u8, head.refusal(error.InvalidEnvironment).?, head.name ++ ": "));
    // the expression HIP and XPU ask, and the CUDA and Metal start-up check: the runner leaves the flag unset
    try t.expect(head.refusal(head.enabled()) == null);
    try head.startup();
    // CUDA and Metal open through env_validate.startup first; HIP and XPU ask in their flag refusals
    const startup = "try @import(\"head_mxfp8.zig\").startup();";
    try t.expect(before(@embedFile("env_validate.zig"), "pub fn startup() !void {", startup, "\n}\n"));
    const hip_head = "@import(\"../head_mxfp8.zig\")";
    const hip = "if (" ++ hip_head ++ ".refusal(" ++ hip_head ++ ".enabled())) |why| return why;";
    const hip_entry = "pub fn refusal(o: anytype) ?[]const u8 {";
    try t.expect(before(@embedFile("hip/native.zig"), hip_entry, hip, "mtp_weights.zig"));
    const xpu = "pub const head_mxfp8 = @import(\"head_mxfp8.zig\");";
    try t.expect(std.mem.indexOf(u8, @embedFile("xpu_engine.zig"), xpu) != null);
    const env = "try @import(\"env_validate.zig\").startup();";
    try t.expect(std.mem.indexOf(u8, @embedFile("cuda_lanes_load.zig"), env) != null);
    const metal = @embedFile("engine_load.zig");
    try t.expect(before(metal, "pub fn loadConfigured(", env, "load_admission.checkAdmitted("));
}

test {
    _ = @import("cuda_head_mxfp8_load_test.zig");
}
