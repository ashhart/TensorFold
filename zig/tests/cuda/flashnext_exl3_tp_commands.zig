//! The runner's two EXL3 expert-parallel diagnostics, selected by name beside main.zig's other Flash Next EXL3 entries.
const std = @import("std");

pub const Command = enum { @"flashnext-exl3-tp", @"flashnext-exl3-tpe" };

/// Runs `cmd` when it is one of these commands; false leaves it to the runner's others (and its usage).
pub fn run(gpu: anytype, cmd: []const u8, rest: []const [:0]const u8) !bool {
    switch (std.meta.stringToEnum(Command, cmd) orelse return false) {
        .@"flashnext-exl3-tp" => try @import("flashnext_exl3/tp/flashnext_exl3_tp_tests.zig").run(gpu, rest),
        .@"flashnext-exl3-tpe" => try @import("flashnext_exl3/tp/flashnext_exl3_tp_engine_tests.zig").run(gpu, rest),
    }
    return true;
}

test "flashnext exl3 tp commands: each is advertised, selected by its exact name, and dispatched by the runner" {
    const usage = @import("runner_usage.zig").text;
    inline for (@typeInfo(Command).@"enum".field_names) |name| {
        try std.testing.expect(std.mem.indexOf(u8, usage, "\n  " ++ name ++ " ") != null);
        try std.testing.expect(std.meta.stringToEnum(Command, name) != null);
    }
    for ([_][]const u8{ "flashnext-exl3", "flashnext-exl3-engine", "flashnext-exl3-tp2", "exl3-tp2", "" }) |other|
        try std.testing.expect(std.meta.stringToEnum(Command, other) == null);
    try std.testing.expect(std.mem.indexOf(u8, @embedFile("main.zig"), "@import(\"flashnext_exl3_tp_commands.zig\").run(gpu, cmd, rest)") != null);
}

test {
    _ = @import("flashnext_exl3/tp/flashnext_exl3_tpe_gate.zig");
}
