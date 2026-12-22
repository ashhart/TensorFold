//! Command-line options for tf-kernel-contract.
const std = @import("std");
pub const usage = "usage: tf-kernel-contract [--only TEXT] [--no-gates] [--no-limits] [--offline DIR] [--seed N] [--repro] [--rotary-long] [--rotary-accuracy FILE]";
pub const Opts = struct { only: ?[]const u8 = null, gates: bool = true, limits: bool = true, offline: ?[]const u8 = null, seed: u64 = 0x6b63, repro: bool = false, rotary_long: bool = false, rotary_accuracy: ?[]const u8 = null };
pub fn parse(args: []const [:0]const u8) !Opts {
    var o = Opts{};
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--rotary-long")) o.rotary_long = true else if (std.mem.eql(u8, a, "--repro")) o.repro = true else if (std.mem.eql(u8, a, "--no-gates")) o.gates = false else if (std.mem.eql(u8, a, "--no-limits")) o.limits = false else if (i + 1 < args.len and std.mem.eql(u8, a, "--only")) {
            i += 1;
            o.only = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--offline")) {
            i += 1;
            o.offline = args[i];
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--seed")) {
            i += 1;
            o.seed = try std.fmt.parseInt(u64, args[i], 0);
        } else if (i + 1 < args.len and std.mem.eql(u8, a, "--rotary-accuracy")) {
            i += 1;
            o.rotary_accuracy = args[i];
        } else {
            std.debug.print("{s}\n", .{usage});
            return error.Usage;
        }
    }
    return o;
}

pub fn wanted(o: Opts, name: []const u8) bool {
    const only = o.only orelse return true;
    return std.mem.indexOf(u8, name, only) != null;
}
