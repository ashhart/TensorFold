//! Small model helpers: the vision-embedding splice kernel, a transfer barrier and buffer zeroing.
const model = @import("model.zig");
const gpu = @import("gpu.zig");
const dma = @import("gpu_dma_lifetime.zig");
const spv = @import("spv.zig");
const std = @import("std");
const vk = @import("vk.zig");
const Buffer = model.Buffer;

pub fn buildSpliceEmbeddingsF32(a: std.mem.Allocator) ![]u32 {
    var b = spv.Builder.init(a, 256, 1, 1);
    defer b.deinit();

    const h_addr = b.loadSlot(0);
    const vis_addr = b.loadSlot(1);
    const idx_addr = b.loadSlot(2);
    const hidden = b.loadSlotU32Lo(3);
    const rows = b.loadSlotU32Hi(3);

    const d = b.globalIdX();
    const r = b.workgroupIdY();
    const oob = b.ifBegin(b.logicalOr(b.uGe(d, hidden), b.uGe(r, rows)));
    b.ret();
    b.ifEnd(oob);

    const vidx = b.loadU32(b.addrU32(idx_addr, r));
    const is_vis = b.ifBegin(b.uLt(vidx, b.constU32(0x80000000)));
    const val = b.loadF32(b.addr2D(vis_addr, vidx, hidden, d, 2));
    b.storeF32(b.addr2D(h_addr, r, hidden, d, 2), val);
    b.ifEnd(is_vis);

    return try b.finish();
}

pub fn transferToComputeBarrier(ctx: *gpu.Context, cmd: vk.VkCommandBuffer) void {
    if (ctx.has_sync2) {
        const mb = vk.VkMemoryBarrier2{
            .srcStageMask = vk.VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            .srcAccessMask = vk.VK_ACCESS_2_TRANSFER_READ_BIT | vk.VK_ACCESS_2_TRANSFER_WRITE_BIT,
            .dstStageMask = vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            .dstAccessMask = vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        const dep = vk.VkDependencyInfo{
            .memoryBarrierCount = 1,
            .pMemoryBarriers = @ptrCast(&mb),
        };
        ctx.dev.cmdPipelineBarrier2.?(cmd, &dep);
    } else {
        const mb = vk.VkMemoryBarrier{
            .srcAccessMask = vk.VK_ACCESS_TRANSFER_READ_BIT | vk.VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT,
        };
        ctx.dev.cmdPipelineBarrier(
            cmd,
            vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
            vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            @ptrCast(&mb),
            0,
            null,
            0,
            null,
        );
    }
}

pub fn zeroBuffers(a: std.mem.Allocator, ctx: *gpu.Context, bufs: []const Buffer) !void {
    for (bufs) |buf| if (buf.len > 0) {
        try ctx.waitIdle();
        break;
    };
    var need_gpu_fill = false;
    var need_fallback = false;
    for (bufs) |buf| {
        if (buf.len == 0) continue;
        if (buf.ptr) |p| {
            if (buf.coherent) {
                @memset(p[0..buf.len], 0);
                continue;
            }
        }
        if (ctx.dev.cmdFillBuffer != null and (buf.len & 3) == 0) {
            need_gpu_fill = true;
        } else {
            need_fallback = true;
        }
    }

    if (need_gpu_fill) {
        try dma.reserveWhere(ctx, bufs, gpuFilled);
        const cb = ctx.beginCommandBuffer();
        if (cb.failed) return error.SubmitFailed;
        var recorded = false;
        for (bufs) |buf| {
            if (buf.len == 0) continue;
            if (buf.ptr != null and buf.coherent) continue;
            if ((buf.len & 3) == 0) {
                if (!cb.fillBuffer(buf, 0, buf.len, 0)) return error.SubmitFailed;
                recorded = true;
            } else need_fallback = true;
        }
        if (recorded) {
            cb.commit() catch |err| {
                if (ctx.uncertain_submission) dma.submittedWhere(ctx, bufs, gpuFilled);
                return err;
            };
            dma.submittedWhere(ctx, bufs, gpuFilled);
            try ctx.waitIdle();
        }
    }

    if (need_fallback) {
        var max_len: usize = 0;
        for (bufs) |buf| {
            if (buf.len == 0) continue;
            if (buf.ptr != null and buf.coherent) continue;
            if (ctx.dev.cmdFillBuffer != null and (buf.len & 3) == 0) continue;
            max_len = @max(max_len, buf.len);
        }
        if (max_len > 0) {
            const chunk_len = @min(max_len, 1024 * 1024);
            const zeros = try a.alloc(u8, chunk_len);
            defer a.free(zeros);
            @memset(zeros, 0);
            for (bufs) |buf| {
                if (buf.len == 0) continue;
                if (buf.ptr != null and buf.coherent) continue;
                if (ctx.dev.cmdFillBuffer != null and (buf.len & 3) == 0) continue;
                var off: usize = 0;
                while (off < buf.len) {
                    const n = @min(buf.len - off, chunk_len);
                    try ctx.upload(buf, off, zeros[0..n]);
                    off += n;
                }
            }
        }
    }
}

/// The reset buffers the batch fills on the device; these stay owned until their fill is confirmed complete.
fn gpuFilled(buf: Buffer) bool {
    return buf.len > 0 and !(buf.ptr != null and buf.coherent) and (buf.len & 3) == 0;
}

pub fn zeroBuffer(a: std.mem.Allocator, ctx: *gpu.Context, buf: Buffer) !void {
    return zeroBuffers(a, ctx, &.{buf});
}
