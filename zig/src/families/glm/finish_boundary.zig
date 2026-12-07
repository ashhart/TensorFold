//! Engine.finishBoundary's body: commit, wait or spin, record GPU times, optional boundary trace, failure recovery.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const Engine = @import("engine.zig").Engine;

pub fn finish(e: *Engine, cb: mtl.CommandBuffer, enc: mtl.ComputeEncoder, spin: bool, kind: ?mtl.resident.trace.Kind) !void {
    const boundary = if (kind != null) e.boundary_trace else null;
    enc.end();
    e.ev += 1;
    cb.signal(e.event, e.ev);
    const committed = if (boundary) |t| t.now() else 0;
    cb.commit();
    if (e.ep) |ep| ep.submit();
    e.committed = platform.c.mach_absolute_time();
    const waiting = if (boundary) |t| t.now() else 0;
    if (spin) {
        while (@backingInt(cb.status()) < @backingInt(mtl.types.CommandBufferStatus.completed)) std.atomic.spinLoopHint();
    } else cb.wait();
    const returned = if (boundary) |t| t.now() else 0;
    e.gpu = .{ cb.gpuStart(), cb.gpuEnd() };
    if (boundary) |t| t.emit(kind.?, committed, e.gpu, returned - waiting);
    if (cb.failure()) |msg| {
        e.event.set(e.ev); // a failed buffer may never signal: the next one must not wait on it
        std.log.err("glm: command buffer failed: {s}", .{msg});
        if (e.ep) |ep| ep.gpuFailed();
        return error.GpuFailed;
    }
    try e.checkPair();
}
