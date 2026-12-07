//! Force analysis of the production opener without linking or running it.
const std = @import("std");
const api = @import("engine_api");
export fn mistralContrastiveCompile(request: *const api.Open, io: *const std.Io) void {
    var problem: []const u8 = "";
    _ = @import("src/native/mistral_contrastive_metal.zig").open(std.heap.page_allocator, std.heap.page_allocator, io.*, request.*, &problem) catch null;
}
