//! TF_INK2_CUDA_KV through the production CUDA opener: fp8 and mixed refused by name before any checkpoint is read.
const std = @import("std");
const cuda = @import("cuda.zig");
const kv = @import("cuda_inkling2_kv_refusal.zig");
const settings = @import("sys").environment;
const env = @import("sys").env;
const t = std.testing;

fn refusedBy(a: std.mem.Allocator, model_type: []const u8) ![]const u8 {
    var problem: []const u8 = "";
    const opened = cuda.open(a, t.allocator, t.io, .{ .dir = "/missing-inkling2-kv-checkpoint", .model_type = model_type }, &problem) catch return "";
    try t.expect(opened == null);
    return problem;
}

test "Inkling 2 CUDA KV: the switch's words follow the contract's modes and refuse blank or other text" {
    const modes = std.meta.fieldNames(@import("inkling2").cuda_kv_contract.Mode);
    const r = settings.rule(kv.name);
    try t.expect(!r.blank_default and r.scope == .cuda and r.kind == .word);
    try t.expectEqual(modes.len, r.words.len);
    for (modes, r.words, 0..) |mode, word, i| {
        try t.expectEqualStrings(mode, word);
        try t.expectEqual(@as(?u64, i), try settings.parse(kv.name, word));
    }
    try t.expectEqual(@as(?u64, null), try settings.parse(kv.name, null));
    for ([_][]const u8{ "", " ", "FP8", "1", " fp8", "bf16 ", "fp8,mixed" }) |raw| try t.expectError(error.InvalidEnvironment, settings.parse(kv.name, raw));
}

test "Inkling 2 CUDA KV: cuda.open refuses fp8 and mixed by name for Inkling 2 Mini and every other type" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    defer _ = env.unsetenv(kv.name);
    for ([_][2][:0]const u8{ .{ "fp8", kv.refused_fp8 }, .{ "mixed", kv.refused_mixed } }) |ask| {
        _ = env.setenv(kv.name, ask[0], 1);
        for ([_][]const u8{ "inkling2_loop", "inkling2", "qwen4", "unknown" }) |model_type| try t.expectEqualStrings(ask[1], try refusedBy(a, model_type));
    }
    for ([_][:0]const u8{ "FP8", "on", " " }) |raw| {
        _ = env.setenv(kv.name, raw, 1);
        const want = try std.fmt.allocPrint(a, "TF_INK2_CUDA_KV=\"{s}\":", .{raw});
        try t.expect(std.mem.startsWith(u8, try refusedBy(a, "inkling2_loop"), want));
    }
    for ([_]?[:0]const u8{ null, "bf16" }) |raw| {
        if (raw) |text| _ = env.setenv(kv.name, text, 1) else _ = env.unsetenv(kv.name);
        const why = try refusedBy(a, "inkling2_loop");
        try t.expect(std.mem.indexOf(u8, why, kv.name) == null);
    }
}

test "Inkling 2 CUDA KV: the refusal runs inside the optional-library boundary, after settings, before any admission" {
    const opener = @embedFile("cuda.zig");
    const open = std.mem.indexOf(u8, opener, "pub fn open(").?;
    const boundary = std.mem.indexOfPos(u8, opener, open, "platform.optional_libraries.atBoundary();").?;
    const startup = std.mem.indexOfPos(u8, opener, open, "if (try refusals.startup(a, o, problem)) return null;").?;
    try t.expect(boundary < startup and startup < std.mem.indexOfPos(u8, opener, open, "save_admission.zig").?);
    const refusals = @embedFile("cuda_refusal.zig");
    const begin = std.mem.indexOf(u8, refusals, "pub fn startup(").?;
    const parsed = std.mem.indexOfPos(u8, refusals, begin, "verify_sink.startup(a, env, startupFlags(o))").?;
    const mine = std.mem.indexOfPos(u8, refusals, begin, "@import(\"cuda_inkling2_kv_refusal.zig\").refusal()").?;
    try t.expect(parsed < mine and mine < std.mem.indexOfPos(u8, refusals, begin, "return false;").?);
}
