//! Strict 0/1 opt-in gate and fail-closed startup refusals for DeepSeek-V4.1 CUDA Blackwell MXFP8 TC weights.
const std = @import("std");
const environment = @import("environment.zig");

pub const switch_name = "TF_DSV41_MXFP8_TC";

/// Strictly parse TF_DSV41_MXFP8_TC: unset or "0" is false, "1" is true, any other text is invalid.
pub fn parseRaw(raw: ?[]const u8) environment.Error!bool {
    const parsed = try environment.parse("TF_DSV41_MXFP8_TC", raw);
    return (parsed orelse 0) == 1;
}

/// Read TF_DSV41_MXFP8_TC from the process environment with strict 0/1 validation.
pub fn enabled() environment.Error!bool {
    return parseRaw(environment.rawText("TF_DSV41_MXFP8_TC"));
}

/// True only for NVIDIA Blackwell compute capabilities supporting native MXFP8+UE8M0 block-scaled MMA.
pub fn isBlackwellSm(sm: u32) bool {
    return sm == 100 or sm == 120 or sm == 121;
}

/// Architecture refusal naming TF_DSV41_MXFP8_TC when the CUDA SM is not Blackwell (sm_100, sm_120, sm_121).
pub fn archRefusal(a: std.mem.Allocator, sm: u32) std.mem.Allocator.Error!?[]const u8 {
    if (isBlackwellSm(sm)) return null;
    return try std.fmt.allocPrint(
        a,
        "TF_DSV41_MXFP8_TC=1 requires a Blackwell CUDA GPU (sm_100, sm_120, or sm_121), got sm_{d}; unset or set TF_DSV41_MXFP8_TC=0",
        .{sm},
    );
}

const SingleEnv = struct {
    raw: ?[]const u8,
    pub fn get(self: SingleEnv, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, "TF_DSV41_MXFP8_TC")) self.raw else null;
    }
};

/// Return a named refusal for malformed or unsupported TF_DSV41_MXFP8_TC settings; null when unset or "0".
pub fn refusalForRaw(a: std.mem.Allocator, raw: ?[]const u8, backend: []const u8, sm: ?u32) std.mem.Allocator.Error!?[]const u8 {
    const on = parseRaw(raw) catch {
        return (try environment.refusal(a, SingleEnv{ .raw = raw }, .{ .dsv41 = true })) orelse
            try a.dupe(u8, "TF_DSV41_MXFP8_TC: invalid value; expected 0 or 1");
    };
    if (!on) return null;
    if (std.mem.eql(u8, backend, "dsv41_cuda")) {
        if (sm) |cap| if (try archRefusal(a, cap)) |why| return why;
        return try a.dupe(
            u8,
            "TF_DSV41_MXFP8_TC=1: Blackwell native MXFP8 TC weight path is a host-verified contract not yet wired into live DeepSeek-V4.1 CUDA serving; unset or set TF_DSV41_MXFP8_TC=0",
        );
    }
    return try std.fmt.allocPrint(
        a,
        "TF_DSV41_MXFP8_TC=1 targets DeepSeek-V4.1 CUDA on Blackwell (sm_100/sm_120/sm_121), not {s}; unset or set TF_DSV41_MXFP8_TC=0",
        .{backend},
    );
}

/// Fail-closed boundary check for direct native openers before checkpoint or device access.
pub fn refused(a: std.mem.Allocator, backend: []const u8, problem: *[]const u8) std.mem.Allocator.Error!bool {
    if (try refusalForRaw(a, environment.rawText("TF_DSV41_MXFP8_TC"), backend, null)) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

const t = std.testing;

test "TF_DSV41_MXFP8_TC: strict 0/1 parsing, Blackwell SM admission, and named backend refusals" {
    try t.expect(!(try parseRaw(null)));
    try t.expect(!(try parseRaw("0")));
    try t.expect(try parseRaw("1"));
    for ([_][]const u8{ "", " ", "\t", "true", "false", "on", "off", "2", "-1", "01", " 1", "1 " }) |bad| {
        try t.expectError(error.InvalidEnvironment, parseRaw(bad));
        const why = (try refusalForRaw(t.allocator, bad, "cpu", null)).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_DSV41_MXFP8_TC") != null);
    }

    for ([_]u32{ 100, 120, 121 }) |sm| {
        try t.expect(isBlackwellSm(sm));
        try t.expect((try archRefusal(t.allocator, sm)) == null);
    }
    for ([_]u32{ 70, 75, 80, 86, 89, 90, 110, 130 }) |sm| {
        try t.expect(!isBlackwellSm(sm));
        const why = (try archRefusal(t.allocator, sm)).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_DSV41_MXFP8_TC") != null);
        try t.expect(std.mem.indexOf(u8, why, "Blackwell") != null);
    }

    for ([_][]const u8{ "cpu", "metal", "hip", "xpu", "vulkan", "cuda", "dsv41_cuda" }) |be| {
        try t.expect((try refusalForRaw(t.allocator, null, be, null)) == null);
        try t.expect((try refusalForRaw(t.allocator, "0", be, null)) == null);
        const why = (try refusalForRaw(t.allocator, "1", be, null)).?;
        defer t.allocator.free(why);
        try t.expect(std.mem.indexOf(u8, why, "TF_DSV41_MXFP8_TC") != null);
    }

    const sm90 = (try refusalForRaw(t.allocator, "1", "dsv41_cuda", 90)).?;
    defer t.allocator.free(sm90);
    try t.expect(std.mem.indexOf(u8, sm90, "sm_90") != null);
}
