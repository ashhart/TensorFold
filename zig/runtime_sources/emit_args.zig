//! Unambiguous device-free source emission: DIR UNITS [gen=N] [os=N].
const std = @import("std");
pub const Options = struct { directory: []const u8, units: bool, generation: u32, os_major: ?u32 = null };

pub fn parse(args: []const []const u8) !Options {
    if (args.len < 2 or args.len > 4 or args[0].len == 0) return error.ExpectedDirectoryUnitsAndNamedOptions;
    const units = if (std.mem.eql(u8, args[1], "0")) false else if (std.mem.eql(u8, args[1], "1")) true else return error.InvalidTensorUnits;
    var result = Options{ .directory = args[0], .units = units, .generation = if (units) 17 else 15 };
    var generation = false;
    for (args[2..]) |arg| {
        if (std.mem.startsWith(u8, arg, "gen=")) {
            if (generation) return error.DuplicateGeneration;
            generation = true;
            result.generation = try std.fmt.parseUnsigned(u32, arg[4..], 10);
        } else if (std.mem.startsWith(u8, arg, "os=")) {
            if (result.os_major != null) return error.DuplicateOsMajor;
            result.os_major = try std.fmt.parseUnsigned(u32, arg[3..], 10);
        } else return error.ExpectedGenOrOsNamedOption;
    }
    return result;
}

test "Metal runtime source emitter arguments: legacy defaults, explicit generation and independent OS" {
    const a = try parse(&.{ "output", "0" });
    try std.testing.expectEqual(@as(u32, 15), a.generation);
    try std.testing.expectEqual(@as(?u32, null), a.os_major);
    const b = try parse(&.{ "output", "1", "gen=13", "os=27" });
    try std.testing.expect(b.units);
    try std.testing.expectEqual(@as(u32, 13), b.generation);
    try std.testing.expectEqual(@as(?u32, 27), b.os_major);
    const c = try parse(&.{ "output", "1", "os=26", "gen=17" });
    try std.testing.expectEqual(@as(u32, 17), c.generation);
    try std.testing.expectEqual(@as(?u32, 26), c.os_major);
    try std.testing.expectEqual(@as(u32, 17), (try parse(&.{ "output", "1", "os=27" })).generation);
}

test "Metal runtime source emitter arguments: ambiguous, duplicate and invalid options refuse" {
    try std.testing.expectError(error.ExpectedGenOrOsNamedOption, parse(&.{ "output", "1", "27" }));
    try std.testing.expectError(error.DuplicateGeneration, parse(&.{ "output", "0", "gen=13", "gen=17" }));
    try std.testing.expectError(error.DuplicateOsMajor, parse(&.{ "output", "1", "os=26", "os=27" }));
    try std.testing.expectError(error.InvalidTensorUnits, parse(&.{ "output", "2" }));
    try std.testing.expectError(error.InvalidCharacter, parse(&.{ "output", "1", "os=x" }));
    try std.testing.expectError(error.ExpectedDirectoryUnitsAndNamedOptions, parse(&.{}));
}
