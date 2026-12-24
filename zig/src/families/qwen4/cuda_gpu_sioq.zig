//! Small CUDA SiOQ helper wrappers extracted from cuda_gpu.zig to keep file sizes bounded.
const std = @import("std");
const cfg = @import("config.zig");

pub fn usesSioq(comptime Sioq: type, io: std.Io, dir: []const u8) bool {
    return Sioq != void and @import("sioq_reader.zig").hasPureSioq(io, dir);
}

pub fn sioqBytes(comptime Sioq: type, b: anytype, store: *const @import("sioq_reader.zig").Store, p: *cfg.Problem) !usize {
    if (Sioq == void) return error.Qwen4RoutedLayer;
    const ctx = b.context orelse return error.Qwen4ContextMissing;
    const sm: u32 = @intCast(try ctx.attribute(.compute_capability_major) * 10 + try ctx.attribute(.compute_capability_minor));
    return Sioq.planBytes(store, sm, p);
}

pub fn loadSioq(comptime Sioq: type, g: anytype, a: std.mem.Allocator, store: *const @import("sioq_reader.zig").Store, rows: usize, p: *cfg.Problem) !void {
    if (Sioq == void) return error.Qwen4RoutedLayer;
    try g.backend.enter();
    const ctx = g.backend.context orelse return error.Qwen4ContextMissing;
    const sm: u32 = @intCast(try ctx.attribute(.compute_capability_major) * 10 + try ctx.attribute(.compute_capability_minor));
    const sms: usize = @max(1, @as(usize, @intCast(try ctx.attribute(.multiprocessor_count))));
    g.sioq = try Sioq.load(a, g, sm, sms, store, rows, p);
}

pub fn copyPacked(comptime C: type, g: anytype, out: anytype, col: usize, y: anytype) !void {
    const b = g.backend;
    try b.enter();
    if (out.buffer.d != b.driver or y.buffer.d != b.driver) return error.Qwen4DeviceContext;
    const copy = try @import("cuda_packed_copy.zig").packedCopy(C.abi.Memcpy2D, out, col, y);
    if (g.copy_cols != null) return g.copyCols(out, col, y);
    try b.driver.check(b.driver.api.cuMemcpy2DAsync_v2(&copy, b.stream.handle), "qwen4 projection pack");
}

pub fn packColumns(comptime C: type, g: anytype, y: anytype, out: anytype, col: usize) !bool {
    if (!g.projection.?.fast_enabled) return false;
    const f = g.pack_columns orelse return false;
    if (y.kind != .bf16 or out.kind != .bf16 or y.rows == 0 or y.rows != out.rows or y.width == 0 or col > out.width or y.width > out.width - col) return error.Qwen4ProjectionShape;
    const from = try g.range(y.buffer, y.offset, try y.bytes());
    const to = try g.range(out.buffer, out.offset, try out.bytes());
    var args: C.Args = .{};
    args.add(@as(u64, @intCast(from.address)));
    args.add(@as(u64, @intCast(to.address)));
    args.add(@as(c_int, @intCast(y.width)));
    args.add(@as(c_int, @intCast(out.width)));
    args.add(@as(c_int, @intCast(col)));
    try C.launch.launch(f, .{ .grid = .{ .x = @intCast((y.width + 255) / 256), .y = @intCast(y.rows) }, .block = .{ .x = 256 } }, g.backend.stream, &args);
    return true;
}

pub fn profileNow() f64 {
    const c = @import("sys").c;
    var ts: c.timespec = undefined;
    if (c.clock_gettime(c.CLOCK.MONOTONIC, &ts) != 0) return 0;
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

pub fn profileStart(comptime C: type, g: anytype) !void {
    if (g.marks == null) {
        var start = try C.Event.init(g.backend.driver, true);
        errdefer start.deinit();
        g.marks = .{ start, try C.Event.init(g.backend.driver, true) };
    }
    try g.marks.?[0].record(g.backend.stream);
}

pub fn profileCut(comptime C: type, g: anytype) !f64 {
    const m = g.marks orelse return error.Qwen4ProfileStart;
    try m[1].record(g.backend.stream);
    try m[1].synchronize();
    return @as(f64, try C.Event.elapsedMs(m[0], m[1])) * 1e-3;
}
