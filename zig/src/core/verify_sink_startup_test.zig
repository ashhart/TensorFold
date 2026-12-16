//! TF_VERIFY_SINK_AUDIT at startup: exact 0 or 1, off when unset, and 1 refused by name where no engine runs the audit.
const std = @import("std");
const sys = @import("sys");
const audit = @import("verify_sink_audit.zig");
const t = std.testing;
const a = t.allocator;

const One = struct {
    raw: ?[]const u8,
    pub fn get(v: One, key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, key, audit.name)) v.raw else null;
    }
};

/// The direct CUDA CLI's start (cli/cuda_main.zig), a Metal start and a CPU start.
const starts = [_]sys.environment.Flags{ .{ .cuda = true, .device = 0, .segments = 1 }, .{ .metal = true }, .{ .cpu = true } };

test "verify sink startup: the registry row is common, strict and off when unset or 0" {
    try t.expectEqualStrings(audit.name, sys.verify_sink.name);
    try t.expectEqual(sys.environment.Scope.common, sys.environment.rule(audit.name).scope);
    try t.expect(!sys.environment.rule(audit.name).blank_default);
    for (starts) |flags| for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        try t.expect(try sys.environment.refusal(a, One{ .raw = raw }, flags) == null);
    };
    for ([_]?[]const u8{ null, "0" }) |raw| try t.expect(try sys.verify_sink.unwired(a, One{ .raw = raw }, false) == null);
}

test "verify sink startup: blank and malformed text is refused by name at every start" {
    for ([_][]const u8{ "", " ", "\t", " 1", "0 ", "00", "01", "2", "-1", "true", "on", "yes", "off", "no" }) |raw| {
        try t.expectError(error.InvalidEnvironment, sys.environment.checkScope(.common, One{ .raw = raw }));
        for (starts) |flags| {
            const why = (try sys.environment.refusal(a, One{ .raw = raw }, flags)).?;
            defer a.free(why);
            try t.expect(std.mem.startsWith(u8, why, audit.name));
        }
    }
}

test "verify sink startup: 1 is refused by name where the engine does not run the audit, and kept where it does" {
    const why = (try sys.verify_sink.unwired(a, One{ .raw = "1" }, false)).?;
    defer a.free(why);
    try t.expectEqualStrings("TF_VERIFY_SINK_AUDIT=1: this engine's verify rounds do not run the sink audit; unset it or set 0", why);
    try t.expect(try sys.verify_sink.unwired(a, One{ .raw = "1" }, true) == null);
}

/// Each engine start's flags: the server (every backend), native CUDA, the direct CUDA CLI and the direct XPU open.
const openers = [_]struct { what: []const u8, flags: sys.environment.Flags }{
    .{ .what = "server", .flags = .{ .cuda = true, .hip = true, .metal = true, .xpu = true, .cpu = true } },
    .{ .what = "native CUDA", .flags = .{ .cuda = true, .device = 0, .segments = 1 } },
    .{ .what = "direct CUDA CLI", .flags = .{ .cuda = true, .device = 0, .segments = 1, .carveout = false } },
    .{ .what = "direct XPU", .flags = .{ .xpu = true } },
};

test "verify sink startup: every opener's shared admission is off when unset or 0, names malformed text and refuses 1" {
    for (openers) |o| {
        for ([_]?[]const u8{ null, "0" }) |raw| try t.expect(try sys.verify_sink.startup(a, One{ .raw = raw }, o.flags) == null);
        const one = (try sys.verify_sink.startup(a, One{ .raw = "1" }, o.flags)) orelse return error.TestUnexpectedResult;
        defer a.free(one);
        try t.expectEqualStrings("TF_VERIFY_SINK_AUDIT=1: this engine's verify rounds do not run the sink audit; unset it or set 0", one);
        for ([_][]const u8{ "", " ", "2", "01", "true", "off" }) |raw| {
            const why = (try sys.verify_sink.startup(a, One{ .raw = raw }, o.flags)) orelse {
                std.debug.print("{s} admitted {s}=\"{s}\"\n", .{ o.what, audit.name, raw });
                return error.TestUnexpectedResult;
            };
            defer a.free(why);
            const registry = (try sys.environment.refusal(a, One{ .raw = raw }, o.flags)).?;
            defer a.free(registry);
            try t.expectEqualStrings(registry, why);
        }
    }
}

/// The one offset of `needle` in `src`, or a test failure when it is missing or repeated.
fn once(src: []const u8, needle: []const u8) !usize {
    const i = std.mem.indexOf(u8, src, needle) orelse return error.TestUnexpectedResult;
    if (std.mem.indexOfPos(u8, src, i + 1, needle) != null) return error.TestUnexpectedResult;
    return i;
}

test "verify sink startup: every opener calls the shared admission before checkpoint, runner or device work" {
    const xpu = @embedFile("../native/xpu.zig");
    const xpu_open = try once(xpu, "pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8)");
    const xpu_gate = try once(xpu, "verify_sink.startup(a, @import(\"sys\").environment.Process{}, .{ .xpu = true })");
    try t.expect(xpu_open < xpu_gate);
    for ([_][]const u8{ "o.slideRefusal(a, \"XPU\")", "return nem.open(a, gpa, io, o, problem);", "return openQwen27(a, gpa, io, o, problem);", "@import(\"xpu_flashnext.zig\").open(a, gpa, io, o, problem)", "xq.Runner.initTp(" }) |later| {
        try t.expect(xpu_gate < try once(xpu, later));
    }
    try t.expect(std.mem.indexOf(u8, xpu, "settings.refusal(a, settings.Process{}, .{ .xpu = true })") == null);
    const refusal = @embedFile("../native/cuda_refusal.zig");
    try t.expect(try once(refusal, "return startupWith(a, @import(\"sys\").environment.Process{}, o, problem);") < try once(refusal, "if (try @import(\"sys\").verify_sink.startup(a, env, startupFlags(o))) |why| {"));
    const cuda = @embedFile("../native/cuda.zig");
    try t.expect(try once(cuda, "if (try refusals.startup(a, o, problem)) return null;") < try once(cuda, "@import(\"moss_image_host.zig\").open("));
    const cli = @embedFile("../cli/cuda_main.zig");
    const cli_gate = try once(cli, "if (try startRefusal(init.arena.allocator(), init.environ_map, .{ .cuda = true,");
    const cli_start = try once(cli, "fn startRefusal(");
    const cli_sink = try once(cli, "if (try @import(\"sys\").verify_sink.startup(a, environment, flags)) |why| return why;");
    const cli_feedback = try once(cli, "if (try @import(\"native_engines\").decode_feedback.refusal()) |why| return why;");
    try t.expect(cli_start < cli_sink and cli_sink < cli_feedback);
    try t.expect(cli_feedback < try once(cli, "return @import(\"native_engines\").flashnext_kv_fp8.cliRefusal();"));
    try t.expect(cli_gate < try once(cli, "var driver = try cuda.Driver.open();"));
    try t.expect(std.mem.indexOf(u8, cli, "settings.refusal(init.arena.allocator()") == null);
    const engines = @embedFile("../server/engines.zig");
    try t.expect(try once(engines, "pub fn environment(a: Allocator, args: cli.Args)") < try once(engines, "return @import(\"sys\").verify_sink.startup(a, settings.Process{}, flags);"));
    for ([_][]const u8{ xpu, refusal, cli, engines }) |src| try t.expect(std.mem.indexOf(u8, src, "verify_sink.unwired(") == null);
}
