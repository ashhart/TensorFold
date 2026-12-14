//! CLI flags and environment resolution for standalone HC-Cascade v4.0 Qwen4-MoE adapters.
const std = @import("std");
const api = @import("engine_api");
const Flag = @import("cli_flag.zig").Flag;

pub const flags = [_]Flag{
    .{ .name = "--hc-cascade", .path = true, .native = true },
    .{ .name = "--hc-cascade-mode", .choices = &.{ "phase-gated", "uniform", "off" }, .native = true },
};

pub fn apply(a: std.mem.Allocator, out: anytype, name: []const u8, v: []const u8, u: anytype) error{ Usage, OutOfMemory }!bool {
    if (std.mem.eql(u8, name, "--hc-cascade")) {
        if (std.mem.trim(u8, v, " \t").len == 0) {
            u.message = try std.fmt.allocPrint(a, "argument --hc-cascade: path must not be empty", .{});
            return error.Usage;
        }
        out.hc_cascade = v;
        return true;
    }
    if (std.mem.eql(u8, name, "--hc-cascade-mode")) {
        if (std.mem.eql(u8, v, "phase-gated")) {
            out.hc_cascade_phase_gated = true;
        } else if (std.mem.eql(u8, v, "uniform")) {
            out.hc_cascade_phase_gated = false;
        } else if (std.mem.eql(u8, v, "off")) {
            out.hc_cascade = "off";
            out.hc_cascade_phase_gated = null;
        }
        return true;
    }
    return false;
}

/// Resolve HC-Cascade options onto `api.Open` with CLI flags taking precedence over environment variables.
pub fn withCascade(args: anytype, request: api.Open) !api.Open {
    const env = @import("sys").environment;
    var out = request;
    out.hc_cascade = args.hc_cascade orelse try env.path("TF_HC_CASCADE_ADAPTER", env.rawText("TF_HC_CASCADE_ADAPTER"));
    out.hc_cascade_phase_gated = if (args.hc_cascade_phase_gated) |v|
        v
    else
        try env.value(?bool, "TF_HC_CASCADE_PHASE_GATED", env.rawText("TF_HC_CASCADE_PHASE_GATED"), null);
    return out;
}

test "HC-Cascade CLI: adapter path, mode overrides, and capabilities table" {
    const cli = @import("cli.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};

    const plain = try cli.parse(a, &.{"m"}, &u);
    try std.testing.expect(plain.hc_cascade == null and plain.hc_cascade_phase_gated == null);

    const explicit = try cli.parse(a, &.{ "m", "--hc-cascade", "adapters/v40", "--hc-cascade-mode=uniform" }, &u);
    try std.testing.expectEqualStrings("adapters/v40", explicit.hc_cascade.?);
    try std.testing.expectEqual(@as(?bool, false), explicit.hc_cascade_phase_gated);
    const req = try cli.request(a, "d", "qwen4_moe", explicit);
    try std.testing.expectEqualStrings("adapters/v40", req.hc_cascade.?);
    try std.testing.expectEqual(@as(?bool, false), req.hc_cascade_phase_gated);

    const pg = try cli.parse(a, &.{ "m", "--hc-cascade-mode", "phase-gated" }, &u);
    try std.testing.expectEqual(@as(?bool, true), pg.hc_cascade_phase_gated);

    const off = try cli.parse(a, &.{ "m", "--hc-cascade-mode=off" }, &u);
    try std.testing.expectEqualStrings("off", off.hc_cascade.?);

    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--hc-cascade=" }, &u));
    try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--hc-cascade-mode=bad" }, &u));
}
