//! GLM's bounded shared residency set, with real keepalive work and later arena ownership.
const std = @import("std");
const mtl = @import("metal");
const platform = @import("sys");
const Engine = @import("engine.zig").Engine;
pub const policy = mtl.residency_policy;
pub const Resident = mtl.resident.Resident;

pub fn wire(e: *Engine, io: std.Io) void {
    e.keepalive_target = .{ .queue = e.queue };
    if (e.boundary_trace) |t| e.keepalive_target.observer = .{ .ctx = t, .before = idleTrace };
    if (!e.residency_enabled) {
        std.log.info("glm: residency skipped by GLM_RESIDENCY=0", .{});
        return;
    }
    var list: std.ArrayList(mtl.Buffer) = .empty;
    defer list.deinit(e.gpa);
    append(e, &list) catch |err| return skipped(err);
    e.residency = Resident.holdUnder(e.gpa, io, e.device, e.queue, list.items, "glm", if (e.limit.asked) e.limit.bytes else null) catch |err| {
        skipped(err);
        return;
    };
    if (e.residency) |*r| {
        const mode = platform.getenv("GLM_RESIDENCY_REQUEST_ONLY") orelse "";
        const serial = std.mem.eql(u8, mode, "2");
        if (serial or std.mem.eql(u8, mode, "1")) r.detachFromSubmissions();
        e.arena.follow = r.follow();
        r.held.trace = e.boundary_trace;
        e.keepalive_target = r.target();
        if (e.boundary_trace) |t| e.keepalive_target.observer = .{ .ctx = t, .before = idleTrace };
        if (serial) e.keepalive_target.serial_sets = r.sets();
    }
}

pub fn append(e: anytype, list: *std.ArrayList(mtl.Buffer)) !void {
    try list.appendSlice(e.gpa, e.w.buffers.items);
    try list.appendSlice(e.gpa, e.arena.buffers.items);
    if (e.vision) |v| try list.appendSlice(e.gpa, &v.buffers());
}

fn skipped(err: anyerror) void {
    std.log.warn("glm: residency skipped ({s}); buffers can be unwired during idle", .{@errorName(err)});
}

pub fn drop(e: *Engine) void {
    e.arena.follow = null;
    if (e.dflash) |d| d.model.backend.frame.residency = null;
    if (e.residency) |*r| r.deinit();
    e.residency = null;
    if (e.boundary_trace) |t| t.release();
    e.boundary_trace = null;
    e.keepalive_target = .{ .queue = e.queue };
}

/// Add `d`'s weights and model scratch buffers into `e`'s active residency set (`e.residency`).
pub fn joinDrafter(e: *Engine, list: []const mtl.Buffer) void {
    if (e.residency) |*r| _ = r.tryAddNow(list);
}

fn idleTrace(ctx: *anyopaque, cb: mtl.CommandBuffer) void {
    const t: *mtl.resident.trace.Trace = @ptrCast(@alignCast(ctx));
    t.idle(cb.id, t.now());
}

pub fn boundaryTrace() !?*mtl.resident.trace.Trace {
    if (!try platform.environment.read(bool, "GLM_BOUNDARY_TRACE", false)) return null;
    return mtl.resident.trace.Trace.create(std.heap.c_allocator, mtl.clock.seconds) catch {
        std.log.warn("glm: boundary trace allocation failed; tracing off", .{});
        return null;
    };
}
