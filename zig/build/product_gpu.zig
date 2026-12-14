//! Parse `-Dgpu=<name>` into a CUDA SM target or HIP architecture.
const std = @import("std");
const caps = @import("../src/hip/caps.zig");
const gpu_builds = @import("../src/cuda/gpu_builds.zig");

/// A CUDA SM as `-Dsm` spells it, or an exact HIP architecture.
pub const Gpu = union(enum) { cuda: []const u8, hip: []const u8 };

/// The backend and architecture `name` means, or null.
pub fn parse(name: []const u8) ?Gpu {
    if (std.mem.eql(u8, name, "thor")) return .{ .cuda = "110" };
    if (std.mem.eql(u8, name, "spark")) return .{ .cuda = "121" };
    if (std.mem.startsWith(u8, name, "sm_")) {
        inline for (gpu_builds.sms) |sm| if (std.mem.eql(u8, name[3..], std.fmt.comptimePrint("{d}", .{sm}))) return .{ .cuda = name[3..] };
        return null;
    }
    if (std.mem.indexOfScalar(u8, name, ':') == null and caps.Caps.of(name) != null) return .{ .hip = name };
    return null;
}
