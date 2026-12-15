//! Native Flash Next residency options and startup gates at the Metal admission boundary.
pub fn refuse(o: anytype, problem: *[]const u8) bool {
    if (@import("sys").gemma4_ple_gather.refuse(problem)) return true;
    if (o.fsrRefusal("metal")) |why| {
        problem.* = why;
        return true;
    }
    return false;
}

pub fn apply(o: anytype, value: anytype) @TypeOf(value) {
    var choice = value;
    choice.settings.ssd_experts = if (o.ssd_experts_gib) |g| @as(u64, @intFromFloat(g * (1 << 30))) else null;
    choice.settings.ple_on_ssd = o.ple_on_ssd;
    choice.settings.fsr_trace = o.fsr_trace;
    return choice;
}

test "fused PLE gather: direct Metal fsr_options boundary refuses enabled and malformed values" {
    const std = @import("std");
    const sys = @import("sys");
    const gate = sys.gemma4_ple_gather;
    const t = std.testing;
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
    try t.expect(!refuse(StubOpen{}, &why));
    _ = sys.env.setenv(gate.name, "0", 1);
    try t.expect(!refuse(StubOpen{}, &why));
    _ = sys.env.setenv(gate.name, "1", 1);
    try t.expect(refuse(StubOpen{}, &why));
    try t.expectEqualStrings(gate.unwired, why);
    for ([_][:0]const u8{ "", "true", "2", " ", "01" }) |bad| {
        // Windows' CRT removes a variable set to empty, so blank reads as unset there (parse covers it)
        if (sys.windows and bad.len == 0) continue;
        _ = sys.env.setenv(gate.name, bad, 1);
        why = "";
        try t.expect(refuse(StubOpen{}, &why));
        try t.expectEqualStrings(gate.malformed, why);
    }
}
