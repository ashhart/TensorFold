//! TF_CUDA_PREFILL_D512_OSPLIT at startup: unset or 0 off; 1 only where the CUDA MLA prompt chunks run on sm_120/121.
const std = @import("std");
const environment = @import("environment.zig");

pub const name: [:0]const u8 = "TF_CUDA_PREFILL_D512_OSPLIT";

/// The refusal for exact `1` at an opener that never launches the CUDA MLA chunk tiles.
pub fn unwired(comptime backend: []const u8) []const u8 {
    return name ++ "=1: the 32-head D=512 MLA prompt tiles run only in the CUDA engine on sm_120 or sm_121, and this " ++
        backend ++ " open has none; unset it or set 0";
}

/// Null when unset or 0, the registry's refusal naming the setting for other text; 1 reads as true.
fn on(a: std.mem.Allocator, env: anytype, why: *?[]const u8) !bool {
    const raw = env.get(name) orelse return false;
    const n = environment.parse(name, raw) catch {
        why.* = try environment.describe(a, name, raw);
        return false;
    };
    return (n orelse 0) == 1;
}

/// Null when unset or 0, `unwired(backend)` when 1, the registry's refusal naming the setting for any other text.
pub fn refusal(a: std.mem.Allocator, env: anytype, comptime backend: []const u8) !?[]const u8 {
    var why: ?[]const u8 = null;
    return if (try on(a, env, &why)) unwired(backend) else why;
}

/// A non-CUDA opener's check of the process environment: true, with `problem` set, when it must not open.
pub fn refused(a: std.mem.Allocator, comptime backend: []const u8, problem: *[]const u8) !bool {
    problem.* = (try refusal(a, environment.Process{}, backend)) orelse return false;
    return true;
}

/// Whether a CUDA model type's attention goes through the MLA image's 576-wide chunk tiles (ERNIE 5.5, full GLM-5.3).
pub fn matches(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "ernie5_5_moe") or std.mem.eql(u8, model_type, "glm_moe_dsa");
}

/// The CUDA refusal: other text by name; 1 for a model type without the tiles, or, once known, a device off sm_120/121.
pub fn cudaRefusal(a: std.mem.Allocator, env: anytype, model_type: []const u8, capability: ?u32) !?[]const u8 {
    var why: ?[]const u8 = null;
    if (!try on(a, env, &why)) return why;
    if (!matches(model_type)) return try std.fmt.allocPrint(a, name ++ "=1: {s} checkpoints have no 576-wide MLA prompt chunk tiles on CUDA (ERNIE 5.5 and full GLM-5.3 have); unset it or set 0", .{model_type});
    const sm = capability orelse return null;
    if (sm == 120 or sm == 121) return null;
    return try std.fmt.allocPrint(a, name ++ "=1: the 32-head D=512 MLA prompt tiles are qualified on sm_120 and sm_121, and this device is sm_{d}; unset it or set 0", .{sm});
}

/// The CUDA open's check of the process environment: before device work (capability null), then on the device.
pub fn cudaRefused(a: std.mem.Allocator, model_type: []const u8, capability: ?u32, problem: *[]const u8) !bool {
    problem.* = (try cudaRefusal(a, environment.Process{}, model_type, capability)) orelse return false;
    return true;
}

const Map = struct {
    raw: ?[]const u8,
    reads: *usize,
    pub fn get(m: Map, key: []const u8) ?[]const u8 {
        m.reads.* += 1;
        return if (std.mem.eql(u8, key, name)) m.raw else null;
    }
};

const malformed = [_][]const u8{ "", " ", "2", "01", "1 ", "true", "on", "yes", "-1", "0x1" };

test "d512 osplit startup: unset and 0 pass after one read and no allocation; 1 and other text are refused by name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reads: usize = 0;
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(std.testing.failing_allocator, Map{ .raw = null, .reads = &reads }, "CPU"));
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(std.testing.failing_allocator, Map{ .raw = "0", .reads = &reads }, "CPU"));
    try std.testing.expectEqual(@as(usize, 2), reads);
    try std.testing.expectEqualStrings(unwired("Metal"), (try refusal(a, Map{ .raw = "1", .reads = &reads }, "Metal")) orelse return error.TestUnexpectedResult);
    try std.testing.expectStringStartsWith(unwired("Metal"), name ++ "=1: ");
    for (malformed) |raw| {
        const why = (try refusal(a, Map{ .raw = raw, .reads = &reads }, "CPU")) orelse return error.TestUnexpectedResult;
        try std.testing.expectStringStartsWith(why, name ++ "=\"");
        try std.testing.expect(std.mem.indexOf(u8, why, "expected 0 or 1") != null);
    }
}

test "d512 osplit startup: CUDA takes 1 for ERNIE 5.5 and full GLM-5.3 on sm_120 and sm_121 only, refusing the rest by name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var reads: usize = 0;
    const one: Map = .{ .raw = "1", .reads = &reads };
    const ernie = "ernie5_5_moe";
    for ([_][]const u8{ ernie, "glm_moe_dsa" }) |c| {
        try std.testing.expect(try cudaRefusal(a, one, c, null) == null);
        for ([_]u32{ 120, 121 }) |sm| try std.testing.expect(try cudaRefusal(a, one, c, sm) == null);
        for ([_]u32{ 80, 89, 90, 100, 103, 110, 122, 130 }) |sm| {
            const why = (try cudaRefusal(a, one, c, sm)) orelse return error.TestUnexpectedResult;
            try std.testing.expectStringStartsWith(why, name ++ "=1: ");
            try std.testing.expect(std.mem.indexOf(u8, why, try std.fmt.allocPrint(a, "sm_{d}", .{sm})) != null);
        }
    }
    for ([_][]const u8{ "glm5_next", "qwen3_5", "qwen4", "deepseek_v41", "minimax_m3" }) |c| {
        const why = (try cudaRefusal(a, one, c, 121)) orelse return error.TestUnexpectedResult;
        try std.testing.expectStringStartsWith(why, name ++ "=1: ");
        try std.testing.expect(std.mem.indexOf(u8, why, c) != null);
    }
    for ([_]?[]const u8{ null, "0" }) |raw| try std.testing.expect(try cudaRefusal(std.testing.failing_allocator, Map{ .raw = raw, .reads = &reads }, "qwen3_5", 80) == null);
    for (malformed) |raw| try std.testing.expectStringStartsWith((try cudaRefusal(a, Map{ .raw = raw, .reads = &reads }, ernie, 121)).?, name ++ "=\"");
}
