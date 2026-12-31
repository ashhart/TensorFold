//! Qwen4's shared reader, owning weights and recurrent buffers over the native Vulkan command stream.
const std = @import("std");
const vk = @import("vulkan");

pub const Backend = struct {
    pub const Buffer = vk.Buffer;
    dev: *const vk.Device,
    commands: *vk.Commands,
    staging: vk.Buffer,
    timeout_ns: u64,

    /// Word padding also allows a BF16 scalar to back a storage descriptor.
    pub fn allocationBytes(n: usize) !u64 {
        if (n == 0 or n > std.math.maxInt(u64) - 3) return error.Qwen4StateRange;
        return std.mem.alignForward(u64, n, 4);
    }

    /// Largest single storage buffer this Vulkan device can allocate and bind.
    pub fn longestBuffer(b: *const Backend) u64 {
        return @min(b.dev.v13.maxBufferSize, @min(b.dev.v11.maxMemoryAllocationSize, @as(u64, b.dev.properties.limits.maxStorageBufferRange)));
    }

    /// Each writable scratch view must begin in its own descriptor-aligned window.
    pub fn scratchAlignment(b: *const Backend) !usize {
        return @max(16, std.math.cast(usize, b.dev.properties.limits.minStorageBufferOffsetAlignment) orelse
            return error.Qwen4ScratchAlignment);
    }

    fn check(b: *const Backend) !void {
        if (b.commands.dev != b.dev or b.staging.dev != b.dev or b.staging.kind != .staging or b.timeout_ns == 0)
            return error.Qwen4DeviceContext;
    }

    fn span(b: *const Backend, buf: Buffer, offset: usize, n: usize) !void {
        try b.check();
        if (buf.dev != b.dev or buf.kind != .device) return error.Qwen4DeviceContext;
        if (offset > buf.len or n > buf.len - offset) return error.Qwen4StateRange;
    }

    pub fn allocate(b: *Backend, n: usize) !Buffer {
        try b.check();
        return Buffer.init(b.dev, .device, try allocationBytes(n));
    }

    pub fn zero(b: *Backend, buf: Buffer, offset: usize, n: usize) !void {
        try b.span(buf, offset, n);
        if (n == 0) return;
        try vk.orExit(vk.commands.fillInBatch(b.commands, buf, offset, n, 0));
    }

    pub fn copy(b: *Backend, dst: Buffer, dst_offset: usize, src: Buffer, src_offset: usize, n: usize) !void {
        try b.span(dst, dst_offset, n);
        try b.span(src, src_offset, n);
        if (n == 0 or (dst.handle == src.handle and dst_offset == src_offset)) return;
        try vk.orExit(vk.commands.copyInBatch(b.commands, dst, dst_offset, src, src_offset, n));
    }

    pub fn upload(b: *Backend, bytes: []const u8) !Buffer {
        var dst = try b.allocate(bytes.len);
        errdefer dst.deinit();
        try vk.orExit(vk.upload(b.commands, dst, 0, b.staging, bytes, b.timeout_ns));
        return dst;
    }

    pub fn write(b: *Backend, dst: Buffer, offset: usize, bytes: []const u8) !void {
        try b.span(dst, offset, bytes.len);
        if (bytes.len == 0) return;
        if (offset % 4 == 0 and bytes.len % 4 == 0 and bytes.len <= vk.commands.max_inline_update)
            return vk.orExit(vk.commands.updateInBatch(b.commands, dst, offset, bytes));
        try vk.orExit(vk.upload(b.commands, dst, offset, b.staging, bytes, b.timeout_ns));
    }

    pub fn release(_: *Backend, buffer: Buffer) void {
        var owned = buffer;
        owned.deinit();
    }

    pub fn drain(b: *Backend) !void {
        try b.check();
        try vk.orExit(b.commands.submit(b.timeout_ns));
    }
};

test "storage accounts for BF16 tails without reinterpreting logical lengths" {
    try std.testing.expectEqual(@as(u64, 4), try Backend.allocationBytes(2));
    try std.testing.expectEqual(@as(u64, 32768), try Backend.allocationBytes(32768));
    try std.testing.expectError(error.Qwen4StateRange, Backend.allocationBytes(0));
}
