//! TF_METAL_IDLE_RESIDENCY_HOLD's reading and the fail-closed refusals at the server and both CUDA starts.
const std = @import("std");
const sys = @import("sys");
const gate = sys.metal_idle_hold;
const t = std.testing;

test "metal idle hold startup: unset and 0 are off; whole milliseconds from 1 to 600000 are the window" {
    comptime sys.environment.registered(gate.name);
    try t.expectEqual(@as(?u32, null), try gate.window(null));
    try t.expectEqual(@as(?u32, null), try gate.window("0"));
    try t.expectEqual(@as(?u32, 1), try gate.window("1"));
    try t.expectEqual(@as(?u32, 1500), try gate.window("1500"));
    try t.expectEqual(@as(?u32, 600_000), try gate.window("600000"));
    for ([_][]const u8{ "", " ", "600001", "4294967296", "-1", "1.5", "1e3", "0x10", "on", "true", "1500ms" }) |raw| {
        try t.expectError(error.InvalidEnvironment, gate.window(raw));
        try t.expectError(error.InvalidEnvironment, sys.environment.parse(gate.name, raw));
    }
}

test "metal idle hold startup: off passes every boundary; malformed and unwired values are refused by name" {
    for ([_]gate.Boundary{ .metal_serving, .non_metal }) |at| {
        try t.expect(gate.refusal(null, at) == null);
        try t.expect(gate.refusal("0", at) == null);
        for ([_][]const u8{ "", "600001", "yes" }) |raw| try t.expectEqualStrings(gate.malformed, gate.refusal(raw, at).?);
        for ([_][]const u8{ "1", "1500", "600000" }) |raw| {
            const why = gate.refusal(raw, at).?;
            try t.expectStringStartsWith(why, gate.name ++ ": ");
            try t.expectEqualStrings(if (at == .metal_serving) gate.unwired else gate.non_metal, why);
        }
    }
}

/// `needle` appears inside the body of the function opened by `open`, after `after` and before `before` (if any).
fn placed(src: []const u8, open: []const u8, after: []const u8, needle: []const u8, before: []const u8) !void {
    const fn_at = std.mem.indexOf(u8, src, open) orelse return error.FunctionMissing;
    const end = std.mem.indexOfPos(u8, src, fn_at, "\n}\n") orelse return error.FunctionMissing;
    const body = src[fn_at..end];
    const a = std.mem.indexOf(u8, body, after) orelse return error.AnchorMissing;
    const n = std.mem.indexOfPos(u8, body, a, needle) orelse return error.RefusalMissing;
    try t.expect(a < n);
    if (before.len != 0) _ = std.mem.indexOfPos(u8, body, n, before) orelse return error.RefusalTooLate;
}

test "metal idle hold startup: the server, the native CUDA start and the direct CUDA CLI refuse before any work" {
    const engines = @embedFile("server/engines.zig");
    try placed(engines, "pub fn environment(", "|why| return why;", "return @import(\"sys\").metal_idle_hold.refusal(settings.rawText(\"TF_METAL_IDLE_RESIDENCY_HOLD\"), at);", "");
    try placed(engines, "pub fn environment(", "if (flags.metal) .metal_serving else .non_metal", "metal_idle_hold.refusal(", "");
    const cuda = @embedFile("native/cuda_refusal.zig");
    try placed(cuda, "pub fn startup(", "return startupWith(", "@import(\"sys\").environment.Process{}", "");
    try placed(cuda, "fn startupWith(", "verify_sink.startup(a, env, startupFlags(o))", "metal_idle_hold.refusal(env.get(\"TF_METAL_IDLE_RESIDENCY_HOLD\"), .non_metal)", "o.fsrRefusal(\"cuda\")");
    try placed(@embedFile("cli/cuda_main.zig"), "pub fn main(", "startRefusal(init.arena.allocator(), init.environ_map", "metal_idle_hold.refusal(init.environ_map.get(\"TF_METAL_IDLE_RESIDENCY_HOLD\"), .non_metal)", "cuda.Driver.open()");
}
