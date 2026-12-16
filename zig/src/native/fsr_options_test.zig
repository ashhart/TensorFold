//! TF_METAL_ASYNC_PLE_STAGE at the Metal boundary: the registry's strict reading and both open paths' refusal.
const std = @import("std");
const sys = @import("sys");
const fsr_options = @import("fsr_options.zig");
const gate = sys.metal_ple_stage;
const t = std.testing;
const name = "TF_METAL_ASYNC_PLE_STAGE";

const Open = struct {
    fsr: ?[]const u8 = null,
    pub fn fsrRefusal(o: Open, _: []const u8) ?[]const u8 {
        return o.fsr;
    }
};

fn set(value: ?[:0]const u8) void {
    if (value) |v| _ = sys.env.setenv(name, v, 1) else _ = sys.env.unsetenv(name);
}

test "Metal async PLE stage gate: the registry and the gate agree, 1 refused while unwired, others by name" {
    const env = sys.environment;
    try t.expectEqual(false, try env.value(bool, name, null, false));
    try t.expectEqual(false, try env.value(bool, name, "0", false));
    try t.expectEqual(true, try env.value(bool, name, "1", false));
    try t.expect(gate.refusal(null) == null and gate.refusal("0") == null);
    try t.expectEqualStrings(gate.unwired, gate.refusal("1").?);
    for ([_][]const u8{ "", "2", "yes", "true", " 1", "1 ", "on", "01" }) |raw| {
        try t.expectError(error.InvalidEnvironment, env.value(bool, name, raw, false));
        try t.expectEqualStrings(gate.malformed, gate.refusal(raw).?);
    }
    try t.expect(std.mem.startsWith(u8, gate.unwired, name) and std.mem.startsWith(u8, gate.malformed, name));
    try t.expectEqualStrings(name, gate.name);
}

test "Metal async PLE stage gate: the FSR boundary refuses 1 and malformed text, and leaves 0 and unset alone" {
    defer set(null);
    var problem: []const u8 = "";
    for ([_]?[:0]const u8{ null, "0" }) |v| {
        set(v);
        problem = "";
        try t.expect(!fsr_options.refuse(Open{}, &problem));
        try t.expectEqualStrings("", problem);
    }
    set("1");
    try t.expect(fsr_options.refuse(Open{}, &problem));
    try t.expectEqualStrings(gate.unwired, problem);
    set("yes");
    try t.expect(fsr_options.refuse(Open{}, &problem));
    try t.expectEqualStrings(gate.malformed, problem);
    set("1");
    try t.expect(fsr_options.refuse(Open{ .fsr = "an FSR option refusal" }, &problem));
    try t.expectEqualStrings("an FSR option refusal", problem); // the existing refusal still speaks first
}

test "Metal async PLE stage gate: both Metal open paths ask the FSR boundary before any checkpoint work" {
    const src = @embedFile("metal.zig");
    const call = "    if (fsr_options.refuse(o, problem)) return null;\n";
    for ([_][2][]const u8{
        .{ "pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {", "@import(\"save_admission.zig\").refused(" },
        .{ "pub fn openFlashNext(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {", "tf.flashnext_engine.checkAdmitted(" },
    }) |entry| {
        const begin = std.mem.indexOf(u8, src, entry[0]).?;
        const asked = std.mem.indexOfPos(u8, src, begin, call).?;
        const work = std.mem.indexOfPos(u8, src, begin, entry[1]).?;
        try t.expect(asked < work);
        try t.expect(std.mem.indexOf(u8, src[begin..asked], "pub fn ") == std.mem.indexOf(u8, src[begin..asked], entry[0][0..7]));
    }
    const options = @embedFile("fsr_options.zig");
    try t.expect(std.mem.indexOf(u8, options, "sys.metal_ple_stage.refusal(sys.environment.rawText(\"" ++ name ++ "\"))") != null);
}
