//! Pre-reserved ownership records keep transfer operands alive until confirmed completion.
const std = @import("std");
const gpu = @import("gpu.zig");
pub const Retained = struct { buffer: gpu.Buffer, until: u64, release: bool = false };

pub fn reserve(ctx: *gpu.Context, buffers: []const gpu.Buffer) gpu.Error!void {
    for (buffers) |b| for (ctx.dma_buffers.items) |held| {
        if (held.buffer.handle == b.handle and held.release) return error.SubmitFailed;
    };
    ctx.dma_buffers.ensureUnusedCapacity(ctx.a, buffers.len) catch return error.AllocFailed;
}

/// Record successful or uncertain submissions using capacity reserved before the queue call.
pub fn submitted(ctx: *gpu.Context, buffers: []const gpu.Buffer) void {
    for (buffers) |b| {
        var found = false;
        for (ctx.dma_buffers.items) |*held| if (held.buffer.handle == b.handle) {
            held.until = @max(held.until, ctx.tick);
            found = true;
            break;
        };
        if (!found) ctx.dma_buffers.appendAssumeCapacity(.{ .buffer = b, .until = ctx.tick });
    }
}

/// A free during an outstanding transfer marks existing ownership; this error path never allocates.
pub fn deferFree(ctx: *gpu.Context, buffer: gpu.Buffer) bool {
    for (ctx.dma_buffers.items) |*held| if (held.buffer.handle == buffer.handle) {
        held.release = true;
        return true;
    };
    return false;
}

pub fn collect(ctx: *gpu.Context) void {
    var i: usize = 0;
    while (i < ctx.dma_buffers.items.len) {
        if (ctx.dma_buffers.items[i].until > ctx.waited_tick) {
            i += 1;
            continue;
        }
        const held = ctx.dma_buffers.swapRemove(i);
        if (held.release) ctx.freeBuffer(held.buffer);
    }
}
