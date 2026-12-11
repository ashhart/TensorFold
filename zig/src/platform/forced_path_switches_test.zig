const std = @import("std");
const environment = @import("sys").environment;
const table = @import("forced_path_switches.zig");

fn parseLiteral(name: []const u8, raw: []const u8) !void {
    const parsed = environment.parse(name, raw) catch |err| {
        std.debug.print("generated forced-path literal rejected: {s}={s}: {s}\n", .{ name, raw, @errorName(err) });
        return err;
    };
    if (parsed == null) {
        std.debug.print("generated forced-path literal parses as missing: {s}={s}\n", .{ name, raw });
        return error.InvalidGeneratedLiteral;
    }
}

test "generated strict environment defaults and alternatives parse" {
    for (table.switches) |row| {
        if (row.kind != .environment) continue;
        if (row.default) |raw| try parseLiteral(row.name, raw);
        for (row.alternatives) |alternative| {
            if (alternative.value) |raw| try parseLiteral(row.name, raw);
        }
    }
}
