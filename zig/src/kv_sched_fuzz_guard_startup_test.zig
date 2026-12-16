//! TF_KV_SCHED_FUZZ_GUARD's reading and the fail-closed refusals at the server and both CUDA starts.
const std = @import("std");
const sys = @import("sys");
const gate = sys.kv_sched_guard;
const t = std.testing;

test "kv sched guard startup: unset and 0 are off, 1 is on; anything else is malformed" {
    comptime sys.environment.registered(gate.name);
    try t.expect(!try gate.enabled(null));
    try t.expect(!try gate.enabled("0"));
    try t.expect(try gate.enabled("1"));
    for ([_][]const u8{ "", " ", "2", "-1", "01x", "on", "true", "yes", "1.0", "0x1" }) |raw| {
        try t.expectError(error.InvalidEnvironment, gate.enabled(raw));
        try t.expectError(error.InvalidEnvironment, sys.environment.parse(gate.name, raw));
    }
}

test "kv sched guard startup: off passes; malformed and unwired values are refused by name" {
    try t.expect(gate.refusal(null) == null);
    try t.expect(gate.refusal("0") == null);
    for ([_][]const u8{ "", "2", "yes" }) |raw| try t.expectEqualStrings(gate.malformed, gate.refusal(raw).?);
    const why = gate.refusal("1").?;
    try t.expectStringStartsWith(why, gate.name ++ ": ");
    try t.expectEqualStrings(gate.unwired, why);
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

test "kv sched guard startup: fsr_options direct Metal boundary refuses enabled and malformed values" {
    const fsr = @import("native/fsr_options.zig");
    const StubOpen = struct {
        pub fn fsrRefusal(_: @This(), _: []const u8) ?[]const u8 {
            return null;
        }
    };
    const saved = if (sys.environment.rawText(gate.name)) |v| try t.allocator.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(gate.name, v.ptr, 1);
            t.allocator.free(v);
        } else {
            _ = sys.env.unsetenv(gate.name);
        }
    }
    var why: []const u8 = "";
    _ = sys.env.unsetenv(gate.name);
    try t.expect(!fsr.refuse(StubOpen{}, &why));
    _ = sys.env.setenv(gate.name, "0", 1);
    try t.expect(!fsr.refuse(StubOpen{}, &why));
    _ = sys.env.setenv(gate.name, "1", 1);
    try t.expect(fsr.refuse(StubOpen{}, &why));
    try t.expectEqualStrings(gate.unwired, why);
    for ([_][:0]const u8{ "", " ", "2", "yes" }) |bad| {
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect(fsr.refuse(StubOpen{}, &why));
        try t.expectEqualStrings(gate.malformed, why);
    }
}

test "kv sched guard startup: server, CUDA CLI, and every direct native opener refuse before work" {
    const engines = @embedFile("server/engines.zig");
    try placed(engines, "pub fn environment(", "pub fn environment(", "kv_sched_guard.refusal(settings.rawText(\"TF_KV_SCHED_FUZZ_GUARD\"))", "return @import(\"sys\").verify_sink.startup(a, settings.Process{}, flags);");
    try placed(@embedFile("native/cuda_refusal.zig"), "fn startupWith(", "verify_sink.startup(a, env, startupFlags(o))", "kv_sched_guard.refusal(env.get(\"TF_KV_SCHED_FUZZ_GUARD\"))", "o.fsrRefusal(\"cuda\")");
    try placed(@embedFile("cli/cuda_main.zig"), "pub fn main(", "startRefusal(init.arena.allocator(), init.environ_map", "kv_sched_guard.refusal(init.environ_map.get(\"TF_KV_SCHED_FUZZ_GUARD\"))", "cuda.Driver.open()");
    try placed(@embedFile("native/cpu.zig"), "pub fn refusal(", "pub fn refusal(", "kv_sched_guard.processRefusal()", "o.slideRefusal(");
    try placed(@embedFile("native/fsr_options.zig"), "pub fn refuse(", "pub fn refuse(", "kv_sched_guard.refuse(problem)", "o.fsrRefusal(\"metal\")");
    try placed(@embedFile("native/metal.zig"), "pub fn open(", "defer report.deinit();", "fsr_options.refuse(o, problem)", "o.remote_prefill.on()");
    try placed(@embedFile("native/metal.zig"), "pub fn openFlashNext(", "pub fn openFlashNext(", "fsr_options.refuse(o, problem)", "TF_FLASHNEXT_DUMP");
    try placed(@embedFile("native/hip.zig"), "pub fn open(", "defer report.deinit();", "kv_sched_guard.refuse(problem)", "o.slideRefusal(a, \"HIP\")");
    try placed(@embedFile("native/hip.zig"), "pub fn follow(", "defer report.deinit();", "kv_sched_guard.refuse(problem)", "o.slideRefusal(a, \"HIP\")");
    try placed(@embedFile("native/xpu.zig"), "pub fn open(", "verify_sink.startup(a, @import(\"sys\").environment.Process{}, .{ .xpu = true })", "kv_sched_guard.refuse(problem)", "o.slideRefusal(a, \"XPU\")");
    try placed(@embedFile("native/vulkan.zig"), "pub fn open(", "pub fn open(", "kv_sched_guard.refuse(problem)", "refused(o)");
}
