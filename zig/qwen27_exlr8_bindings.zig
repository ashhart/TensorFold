//! Compile the actual Metal EXLR8 loading and execution bindings without linking a Metal runtime.
const std = @import("std");
const core = @import("core");
const mtl = @import("metal");
const q = core.qwen27;
export fn exlr8_load(a: *std.mem.Allocator, device: *mtl.Device, reader: *q.exlr8_weights.Reader) void {
    var w = q.exlr8_weights.load(a.*, device.*, reader) catch return;
    w.deinit();
}
export fn exlr8_encode(r: *q.exlr8_gpu.Runtime, e: *mtl.ComputeEncoder, w: *q.exlr8_gpu.Weight, buf: *mtl.Buffer) void {
    r.encode(e.*, w.*, .{ .buf = buf.* }, .{ .buf = buf.* }, 17, 5120) catch {};
}
export fn exlr8_model(a: *std.mem.Allocator, io: *std.Io) void {
    const m = q.model.Model.loadDeferred(a.*, io.*, ".", 128) catch return;
    m.deinit();
}

export fn exlr8_native(a: *std.mem.Allocator, io: *std.Io) void {
    if (comptime @import("builtin").os.tag != .macos) return;
    const native = @import("src/native/qwen27_served.zig");
    var arena = std.heap.ArenaAllocator.init(a.*);
    defer arena.deinit();
    var why: []const u8 = "";
    const h = native.open(a.*, io.*, ".", .{ .context = 8192, .streams = 1, .mtp_drafts = 3 }, arena.allocator(), &why) catch return;
    native.close(h);
}

export fn exlr8_dflash(a: *std.mem.Allocator, m: *q.model.Model, c: *q.dflash.config.Config) void {
    var backend = q.dflash.runtime_backend.Backend.init(a.*, m, &m.checkpoint, c.*) catch return;
    backend.deinit();
}
