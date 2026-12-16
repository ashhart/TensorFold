//! Pre-reserved ownership records keep transfer operands alive until confirmed completion.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
pub const Retained = struct { buffer: gpu.Buffer, until: u64, release: bool = false };
const Keep = fn (gpu.Buffer) bool;

pub fn reserve(ctx: *gpu.Context, buffers: []const gpu.Buffer) gpu.Error!void {
    return reserveWhere(ctx, buffers, every);
}

/// Before any queue work: refuse an operand whose release is pending, and reserve its record without allocating later.
pub fn reserveWhere(ctx: *gpu.Context, buffers: []const gpu.Buffer, comptime keep: Keep) gpu.Error!void {
    var n: usize = 0;
    for (buffers) |b| {
        if (b.handle == vk.VK_NULL_HANDLE or !keep(b)) continue;
        n += 1;
        for (ctx.dma_buffers.items) |held| {
            if (held.buffer.handle == b.handle and held.release) return error.SubmitFailed;
        }
    }
    ctx.dma_buffers.ensureUnusedCapacity(ctx.a, n) catch return error.AllocFailed;
}

/// Record successful or uncertain submissions using capacity reserved before the queue call.
pub fn submitted(ctx: *gpu.Context, buffers: []const gpu.Buffer) void {
    submittedWhere(ctx, buffers, every);
}

pub fn submittedWhere(ctx: *gpu.Context, buffers: []const gpu.Buffer, comptime keep: Keep) void {
    for (buffers) |b| {
        if (b.handle == vk.VK_NULL_HANDLE or !keep(b)) continue;
        var found = false;
        for (ctx.dma_buffers.items) |*held| if (held.buffer.handle == b.handle) {
            held.until = @max(held.until, ctx.tick);
            found = true;
            break;
        };
        if (!found) ctx.dma_buffers.appendAssumeCapacity(.{ .buffer = b, .until = ctx.tick });
    }
}

fn every(_: gpu.Buffer) bool {
    return true;
}

/// A free during an outstanding transfer marks existing ownership; this error path never allocates.
pub fn deferFree(ctx: *gpu.Context, buffer: gpu.Buffer) bool {
    if (buffer.handle == vk.VK_NULL_HANDLE) return false;
    for (ctx.dma_buffers.items) |*held| if (held.buffer.handle == buffer.handle) {
        if (!held.release) {
            held.buffer = buffer;
            held.release = true;
        }
        return true;
    };
    return false;
}

pub fn collect(ctx: *gpu.Context) void {
    if (ctx.uncertain_submission) return;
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
