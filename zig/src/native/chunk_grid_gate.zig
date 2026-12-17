//! Refuse TF_QWEN4_METAL_CHUNK_INVARIANT_PREFILL by name before probes outside Qwen4 on Metal.
const std = @import("std");

pub const name = "TF_QWEN4_METAL_CHUNK_INVARIANT_PREFILL";
pub const unwired = name ++ "=1 is wired only for Qwen4 on Metal: unset it or set it to 0 to serve this model here";
pub const malformed = name ++ " must be exactly 0 or 1";

/// Whether an opener that does not serve the chunk grid refuses; `problem` then names the switch.
pub fn refuse(problem: *[]const u8) bool {
    return refuseRaw(@import("sys").environment.read(bool, name, false), problem);
}

/// The refusal for an already parsed switch: on, or malformed, refuses; off (unset or 0) admits.
pub fn refuseRaw(parsed: anyerror!bool, problem: *[]const u8) bool {
    const on = parsed catch {
        problem.* = malformed;
        return true;
    };
    if (on) problem.* = unwired;
    return on;
}

/// The Metal boundary parses before route selection; a shared tag needs an explicit Qwen4 identity when enabled.
pub fn metalRefuse(model_type: []const u8, problem: *[]const u8) bool {
    return metalRaw(@import("sys").environment.read(bool, name, false), model_type, problem);
}

fn metalRaw(parsed: anyerror!bool, model_type: []const u8, problem: *[]const u8) bool {
    const on = parsed catch {
        problem.* = malformed;
        return true;
    };
    if (!on) return false;
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_moe_text" }) |known|
        if (std.mem.eql(u8, model_type, known)) return false;
    problem.* = unwired;
    return true;
}

/// A native opener against the switch: `1` refuses by name first; unset and `0` reach the opener's own refusal.
pub fn expectOpener(comptime open: anytype, o: anytype, own: []const u8) !void {
    const t = std.testing;
    const env = @import("sys").env;
    defer _ = env.unsetenv(name);
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]?[*:0]const u8{ "1", null, "0", "1" }) |raw| {
        try t.expectEqual(@as(c_int, 0), if (raw) |v| env.setenv(name, v, 1) else env.unsetenv(name));
        var problem: []const u8 = "";
        try t.expect(try open(a, a, t.io, o, &problem) == null);
        if (raw != null and raw.?[0] == '1') {
            try t.expectEqualStrings(unwired, problem);
        } else {
            try t.expect(!std.mem.eql(u8, problem, unwired) and !std.mem.eql(u8, problem, malformed));
            try t.expectStringStartsWith(problem, own);
        }
    }
}

/// The statements of `source`'s `header` body, from its first line on.
fn body(source: []const u8, header: []const u8) ![]const u8 {
    const at = std.mem.indexOf(u8, source, header) orelse return error.OpenerMissing;
    const rest = source[at + header.len ..];
    return rest[(std.mem.indexOfScalar(u8, rest, '\n') orelse return error.OpenerMissing) + 1 ..];
}

/// `statements` past a leading optional-libraries boundary, which only defers catalog warnings to the refusal.
fn afterBoundary(statements: []const u8) []const u8 {
    var lines = std.mem.splitScalar(u8, statements, '\n');
    const first = std.mem.trim(u8, lines.next() orelse return statements, " ");
    const second = std.mem.trim(u8, lines.next() orelse return statements, " ");
    const boundary = std.mem.startsWith(u8, first, "const report = ") and std.mem.endsWith(u8, first, "optional_libraries.atBoundary();");
    if (!boundary or !std.mem.eql(u8, second, "defer report.deinit();")) return statements;
    return lines.rest();
}

/// The opener's first statement, past the optional-libraries boundary, must be `gate`.
fn expectFirst(source: []const u8, header: []const u8, gate: []const u8) !void {
    if (!std.mem.startsWith(u8, std.mem.trimStart(u8, afterBoundary(try body(source, header)), " "), gate)) return error.GateNotFirst;
}

const opener = "pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {";
const plain = "if (@import(\"chunk_grid_gate.zig\").refuse(problem)) return null;";
/// Metal's first statements: the gate, which Qwen4's own route alone passes when the switch is on.
const metal_gate = [_][]const u8{
    "if (@import(\"chunk_grid_gate.zig\").metalRefuse(o.model_type, problem)) return null;",
};
/// The openers that serve no chunk grid at all, by name and source.
pub const sources = .{
    .{ "cpu", @embedFile("cpu.zig") },       .{ "cuda", @embedFile("cuda.zig") },
    .{ "hip", @embedFile("hip.zig") },       .{ "xpu", @embedFile("xpu.zig") },
    .{ "vulkan", @embedFile("vulkan.zig") },
};

/// Every unwired opener asks the gate before anything else; Metal asks it before anything but Qwen4's own route.
pub fn checkSources(comptime list: anytype, metal: []const u8, qwen4_metal: []const u8) !void {
    inline for (list) |entry| expectFirst(entry[1], opener, plain) catch |err| {
        std.log.err("{s}.open: {s}", .{ entry[0], @errorName(err) });
        return err;
    };
    var lines = std.mem.tokenizeScalar(u8, afterBoundary(try body(metal, opener)), '\n');
    for (metal_gate) |want| if (!std.mem.eql(u8, std.mem.trim(u8, lines.next() orelse "", " "), want)) return error.GateNotFirst;
    try expectFirst(metal, "pub fn openFlashNext(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {", plain);
    if (std.mem.indexOf(u8, qwen4_metal, "chunk_grid_gate") != null) return error.Qwen4MetalRefuses;
}

test "Qwen4 chunk grid gate: every unwired opener asks the gate before any other work" {
    try checkSources(sources, @embedFile("metal.zig"), @embedFile("qwen4_metal.zig"));
}

test "Qwen4 chunk grid gate: the source check fails an opener that asks late, or a Qwen4 route that refuses" {
    const late = opener ++ "\n    const report = 1;\n    " ++ plain ++ "\n";
    try std.testing.expectError(error.GateNotFirst, expectFirst(late, opener, plain));
    const fenced = opener ++ "\n    const report = platform.optional_libraries.atBoundary();\n    defer report.deinit();\n    ";
    try expectFirst(fenced ++ plain ++ "\n", opener, plain);
    try std.testing.expectError(error.GateNotFirst, expectFirst(fenced ++ "o.check();\n    " ++ plain ++ "\n", opener, plain));
    const unfenced = opener ++ "\n    const report = platform.optional_libraries.atBoundary();\n    " ++ plain ++ "\n";
    try std.testing.expectError(error.GateNotFirst, expectFirst(unfenced, opener, plain));
    try std.testing.expectError(error.OpenerMissing, expectFirst("fn other() {}\n", opener, plain));
    const metal = @embedFile("metal.zig");
    try std.testing.expectError(error.Qwen4MetalRefuses, checkSources(.{}, metal, "_ = @import(\"chunk_grid_gate.zig\");"));
}

test "Qwen4 chunk grid gate: on and malformed refuse by name, unset and 0 admit" {
    const t = std.testing;
    const e = @import("sys").environment;
    var problem: []const u8 = "";
    try t.expect(!refuseRaw(e.value(bool, name, null, false), &problem));
    try t.expect(!refuseRaw(e.value(bool, name, "0", false), &problem));
    try t.expectEqualStrings("", problem);
    try t.expect(refuseRaw(e.value(bool, name, "1", false), &problem));
    try t.expectEqualStrings(unwired, problem);
    for ([_][]const u8{ "", "2", "true", " 1" }) |raw| {
        problem = "";
        try t.expect(refuseRaw(e.value(bool, name, raw, false), &problem));
        try t.expectEqualStrings(malformed, problem);
    }
    try t.expect(std.mem.indexOf(u8, unwired, name) != null and std.mem.indexOf(u8, malformed, name) != null);
}

test "Qwen4 chunk grid gate: malformed known owners and enabled shared tags refuse before probing" {
    const env = @import("sys").environment;
    for ([_][]const u8{ "qwen4", "qwen4_text", "qwen4_moe", "qwen4_exp", "other" }) |model_type| {
        var problem: []const u8 = "";
        try std.testing.expect(metalRaw(env.value(bool, name, "typo", false), model_type, &problem));
        try std.testing.expectEqualStrings(malformed, problem);
        try std.testing.expect(!metalRaw(false, model_type, &problem));
    }
    var problem: []const u8 = "";
    try std.testing.expect(metalRaw(true, "qwen4_exp", &problem));
    try std.testing.expectEqualStrings(unwired, problem);
    try std.testing.expect(!metalRaw(true, "qwen4", &problem));
}
