//! Compile only. No Metal device or checkpoint is required.
const std = @import("std");
const api = @import("engine_api");
pub const myelin_contributions = if (@import("myelin_build_options").has_hive_v1) @import("tf_myelin_hive_v1") else void;

export fn checkMuseMyelin(a: *const std.mem.Allocator, io: *const std.Io, options: *const api.Open) bool {
    var why: []const u8 = "";
    const opened = (@import("native").open(a.*, a.*, io.*, options.*, &why) catch return false) orelse return false;
    defer opened.close(opened.ctx);
    return opened.engine.myelinApi() != null;
}
