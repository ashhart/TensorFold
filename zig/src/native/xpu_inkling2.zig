//! The Inkling 2 Mini entry of the Intel GPU lane host: a table row that refuses to open until the engine exists.
const std = @import("std");
const api = @import("engine_api");
const inkling2 = @import("inkling2_xpu");
const Allocator = std.mem.Allocator;

pub const model_type = inkling2.model_type;

/// The refusal from config.json; never null, so an allocation failure still stops the open before the driver.
pub fn refuse(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    const path = std.fs.path.join(a, &.{ o.dir, "config.json" }) catch return inkling2.unavailable;
    const json = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20)) catch
        return std.fmt.allocPrint(a, "{s}: cannot read {s}", .{ model_type, path }) catch inkling2.unavailable;
    return inkling2.refusal(a, json) catch inkling2.unavailable;
}
