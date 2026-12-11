//! Weight placement over one Metal device and its inference command queue, with tracked immutable buffers.
pub fn Backend(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Metal = metal;
        pub const Buffer = metal.Buffer;
        device: metal.Device,
        queue: metal.Queue,
        commands: ?*metal.CommandSession = null,
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        fn check(self: *Self) !void {
            if (self.commands) |commands| if (commands.queue.id != self.queue.id) return error.Qwen4DeviceContext;
            if (metal.objc.msg(metal.objc.Id, self.queue.id, "device", .{}) != self.device.id)
                return error.Qwen4DeviceContext;
        }
        pub fn allocate(self: *Self, n: usize) !Buffer {
            try self.check();
            return self.device.buffer(n, metal.ResourceOptions.shared);
        }
        fn span(self: *Self, b: Buffer, offset: usize, n: usize) !void {
            try self.check();
            if (b.deviceId() != self.device.id) return error.Qwen4DeviceContext;
            if (offset > b.length() or n > b.length() - offset) return error.Qwen4StateRange;
        }
        pub fn zero(self: *Self, b: Buffer, offset: usize, n: usize) !void {
            try self.span(b, offset, n);
            if (n == 0) return;
            if (self.commands) |commands| return commands.zero(b, offset, n);
            const pool = metal.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const e = cb.blit();
            e.fill(b, offset, n, 0);
            e.end();
            cb.commit();
        }
        pub fn copy(self: *Self, to: Buffer, to_offset: usize, from: Buffer, from_offset: usize, n: usize) !void {
            try self.span(to, to_offset, n);
            try self.span(from, from_offset, n);
            if (n == 0) return;
            if (self.commands) |commands| return commands.copy(to, to_offset, from, from_offset, n);
            const pool = metal.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            const e = cb.blit();
            e.copy(from, from_offset, to, to_offset, n);
            e.end();
            cb.commit();
        }
        pub fn upload(self: *Self, bytes: []const u8) !Buffer {
            try self.check();
            const buffer = try self.device.buffer(bytes.len, metal.ResourceOptions.shared);
            @memcpy(buffer.contents()[0..bytes.len], bytes);
            return buffer;
        }
        /// A buffer over caller memory (whole pages of a mapped file) with no copy; the memory outlives the buffer.
        pub fn wrap(self: *Self, bytes: []u8) !Buffer {
            try self.check();
            return self.device.bufferNoCopy(bytes.ptr, bytes.len, metal.ResourceOptions.shared);
        }
        /// Load-time placement straight into a shared buffer that no queued work reads yet.
        pub fn fill(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.span(to, offset, bytes.len);
            @memcpy(to.contents()[offset..][0..bytes.len], bytes);
        }
        /// A retained command buffer owns the immutable staging buffer after its blit has been encoded.
        pub fn write(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.span(to, offset, bytes.len);
            const commands = self.commands orelse return error.Qwen4CommandSessionMissing;
            if (bytes.len == 0) return;
            const staging = try self.upload(bytes);
            defer self.release(staging);
            try commands.copy(to, offset, staging, 0, bytes.len);
        }
        pub fn beginStage(self: *Self, n: usize) !Buffer {
            try self.check();
            return self.device.buffer(@max(n, 1), metal.ResourceOptions.shared);
        }
        pub fn commitStage(self: *Self, to: Buffer, offset: usize, staging: Buffer, n: usize) !void {
            defer self.release(staging);
            try self.span(to, offset, n);
            const commands = self.commands orelse return error.Qwen4CommandSessionMissing;
            if (n == 0) return;
            try commands.copy(to, offset, staging, 0, n);
        }
        /// Waits for every queued command, then copies device bytes to the host (shared storage).
        pub fn read(self: *Self, from: Buffer, offset: usize, out: []u8) !void {
            try self.span(from, offset, out.len);
            try self.drain();
            @memcpy(out, from.contents()[offset..][0..out.len]);
        }
        pub fn release(_: *Self, buffer: Buffer) void {
            buffer.deinit();
        }
        pub fn drain(self: *Self) !void {
            try self.check();
            if (self.commands) |commands| {
                try commands.drain();
                // The GPU has nothing to do until the host commits again (TF_QWEN4_GPU_WARM fills that gap).
                return @import("gpu_warm.zig").begin(.idle, 0);
            }
            const pool = metal.objc.Pool.push();
            defer pool.pop();
            const cb = self.queue.commandBuffer();
            cb.commit();
            cb.wait();
            if (cb.failure() != null) return error.Qwen4DeviceFailed;
        }
    };
}
