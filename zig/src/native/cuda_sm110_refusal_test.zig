//! Host regressions for Thor (sm_110) product admission and refusals without device work.
const std = @import("std");
const gate = @import("cuda_refusal.zig");

const cfg_35b =
    \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512}}
;
const cfg_125b =
    \\{"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2560,"num_experts":512,"num_experts_per_tok":10,"moe_intermediate_size":640}}
;

fn cap110(_: std.mem.Allocator, _: ?u32, _: *[]const u8) !?u32 {
    return 110;
}

fn cap121(_: std.mem.Allocator, _: ?u32, _: *[]const u8) !?u32 {
    return 121;
}

fn noProbe(_: std.mem.Allocator, _: ?u32, _: *[]const u8) !?u32 {
    return error.UnexpectedCapabilityProbe;
}

test "SM110 product: admits single-GPU exact 35B Qwen4-35B-A3B across plain, MTP and DFlash2" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_35b });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var problem: []const u8 = "";
    const single: gate.Targets = .{ .built_sm = 110, .sms = &.{110} };
    const release: gate.Targets = .{ .built_sm = null, .sms = &.{ 80, 110, 120, 121 } };
    for ([_][]const u8{ "qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text" }) |mt| {
        try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = dir, .model_type = mt }, false, single, noProbe, &problem));
        try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = dir, .model_type = mt, .drafts = false }, false, single, noProbe, &problem));
        try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = dir, .model_type = mt, .drafter = "dflash2" }, false, release, cap110, &problem));
        try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = dir, .model_type = mt, .drafter = "dflash2", .drafter_bits = 0 }, false, release, cap110, &problem));
    }
}

test "SM110 product: refuses unqualified Qwen4-35B-A3B flags and non-35B geometry by name" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .tp = 2 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp and --rank") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .rank = 1 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp and --rank") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .vision = .{} }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--vision") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .precision = .checkpoint }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--precision checkpoint") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .kv8 = true }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--kv-cache fp8") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .prompt_int8 = true }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--prompt-precision int8") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .slide = true }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--slide") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .drafter = "df", .drafter_bits = 8 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter-bits") != null);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_125b });
    const dir125 = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir125);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = dir125, .model_type = "qwen4_exp" }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "35B Qwen4-35B-A3B") != null);
}

test "SM110 product: sm_120 and sm_121 targets bypass sm_110 gating untouched" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    const release: gate.Targets = .{ .built_sm = null, .sms = &.{ 80, 110, 120, 121 } };
    for ([_]u32{ 120, 121 }) |sm| {
        const single: gate.Targets = .{ .built_sm = sm, .sms = &.{sm} };
        try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .tp = 2, .kv8 = true }, false, single, noProbe, &problem));
    }
    try std.testing.expect(!try gate.sm110Startup(a, io, .{ .dir = "d", .model_type = "qwen4_exp", .tp = 2, .kv8 = true }, false, release, cap121, &problem));
    try std.testing.expectEqualStrings("", problem);
}

test "SM110 product: Qwen3.8-27B text still enforces single-GPU DFlash2 qualification rules" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var problem: []const u8 = "";
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .drafts = false }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--drafter") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .mtp_drafts = 2 }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--mtp-drafts") != null);
    try std.testing.expect(try gate.sm110Product(a, io, .{ .dir = "d", .model_type = "qwen3_5", .tp = 2, .drafter = "df" }, false, &problem));
    try std.testing.expect(std.mem.indexOf(u8, problem, "--tp and --rank") != null);
}
