//! Live Vulkan probe for .shared (DEVICE_LOCAL | HOST_VISIBLE) buffers and Pipeline.bind refusal of .staging.
const std = @import("std");
const vk = @import("vulkan");

const timeout = 15 * std.time.ns_per_s;
const count: u32 = 262_144; // 1 MiB of u32 words
const Params = extern struct { count: u32, salt: u32 };

pub fn main(init: std.process.Init) !u8 {
    const a = init.arena.allocator();
    const args = try init.minimal.args.toSlice(a);
    if (args.len != 2) {
        std.debug.print("usage: tf-vulkan-shared-buffer-probe SHARED_PROBE_SPV\n", .{});
        return 2;
    }
    const spv = try loadShader(a, init.io, args[1]);

    var rt = try vk.Runtime.open();
    defer rt.close();
    var d = try vk.Device.open(&rt, .{});
    defer d.close();

    const name = std.mem.sliceTo(&d.properties.deviceName, 0);
    std.debug.print("GPU={s} vendor=0x{x} memTypes={d}\n", .{ name, d.properties.vendorID, d.memory.memoryTypeCount });
    for (0..d.memory.memoryTypeCount) |i| {
        const mt = d.memory.memoryTypes[i];
        const heap_mb = d.memory.memoryHeaps[mt.heapIndex].size >> 20;
        std.debug.print("  type[{d}]: flags=0x{x} heap={d} ({d} MiB)\n", .{ i, mt.propertyFlags, mt.heapIndex, heap_mb });
    }

    var cmd = try vk.Commands.init(&d);
    defer cmd.deinit();
    var pipe = try vk.dispatch.Pipeline.init(&d, spv, .{
        .bindings = 2,
        .push_bytes = @sizeOf(Params),
        .writes = 1 << 1,
    });
    defer pipe.deinit();

    var src = try vk.Buffer.init(&d, .shared, @as(u64, count) * 4);
    defer src.deinit();
    var dst = try vk.Buffer.init(&d, .shared, @as(u64, count) * 4);
    defer dst.deinit();
    var staging = try vk.Buffer.init(&d, .staging, 256);
    defer staging.deinit();

    // Staging buffers must still be refused by Pipeline.bind.
    if (pipe.bind(&.{
        .{ .buffer = &staging, .len = 256 },
        .{ .buffer = &dst, .len = 256 },
    })) |_| return error.StagingBufferAccepted else |e| {
        if (e != error.BadBindings) return e;
    }

    const src_u32 = std.mem.bytesAsSlice(u32, try src.bytes());
    const dst_u32 = std.mem.bytesAsSlice(u32, try dst.bytes());
    try pipe.bind(&.{
        .{ .buffer = &src, .len = src.len },
        .{ .buffer = &dst, .len = dst.len },
    });

    const salts = [_]u32{ 0xa55a_3c91, 0x5c3a_91f7 };
    for (salts, 0..) |salt, round| {
        for (src_u32, 0..) |*v, i| v.* = @as(u32, @intCast(i)) *% 2654435761 +% @as(u32, @intCast(round)) *% 97;
        @memset(dst_u32, 0xdead_beef);
        try src.flush();
        try dst.flush();

        const push: Params = .{ .count = count, .salt = salt };
        try vk.orExit(pipe.run(&cmd, std.mem.asBytes(&push), .{ (count + 63) / 64, 1, 1 }, timeout));
        // Make compute shader writes available to host reads before submitting and waiting on the fence.
        const cb = try cmd.begin();
        vk.barrier(&d, cb, vk.c.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, vk.c.VK_ACCESS_SHADER_WRITE_BIT, vk.c.VK_PIPELINE_STAGE_HOST_BIT, vk.c.VK_ACCESS_HOST_READ_BIT);
        try vk.orExit(cmd.submit(timeout));
        try dst.invalidate();

        var mismatches: usize = 0;
        for (dst_u32, 0..) |got, i| {
            const idx: u32 = @intCast(i);
            const want = (src_u32[i] ^ salt) +% idx *% 17 +% 1;
            if (got != want) mismatches += 1;
        }
        std.debug.print("round {d} (coherent={} bytes={d}): mismatches={d}\n", .{ round, src.coherent, src.len, mismatches });
        if (mismatches != 0) return error.SharedBufferMismatch;
    }

    std.debug.print("PASS Vulkan .shared buffer direct write-dispatch-read ({d} rounds, {d} words, coherent={})\n", .{
        salts.len, count, src.coherent,
    });
    return 0;
}

fn loadShader(a: std.mem.Allocator, io: std.Io, path: []const u8) ![]align(4) const u8 {
    const file = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 20));
    const aligned = try a.alignedAlloc(u8, .@"4", file.len);
    @memcpy(aligned, file);
    return aligned;
}
