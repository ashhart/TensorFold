//! Weight placement over one Metal device and its inference command queue, with tracked immutable buffers.
pub fn Backend(comptime metal: type) type {
    return struct {
        const Self = @This();
        pub const Metal = metal;
        pub const Buffer = metal.Buffer;
        pub const supports_fitq = true;
        pub const supports_utq = @hasDecl(metal, "Pipeline") and @hasDecl(@import("core"), "utq_metal");
        device: metal.Device,
        queue: metal.Queue,
        commands: ?*metal.CommandSession = null,
        stopped: bool = false,
        /// Qwen4's Metal 4 kernel set, never selected (metal4_kernels.zig): Metal 3's kernels run on either queue.
        metal4_kernels: bool = false,
        /// Staging for host uploads, reused once each stage's blit completed (metal_stages.zig).
        stages: @import("metal_stages.zig").Stages(metal) = .{},
        pub fn allocationBytes(n: usize) !u64 {
            return n;
        }
        fn check(self: *Self) !void {
            if (self.stopped) return error.Qwen4StorageStopped;
            try self.checkContext();
        }
        fn checkContext(self: *Self) !void {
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
        pub fn uploadPrivate(self: *Self, bytes: []const u8) !Buffer {
            try self.check();
            return metal.turbo_arena.stagePrivateBuffer(self.device, self.queue, bytes);
        }
        pub fn privateScratchOptions(self: *const Self) usize {
            const has_m4 = comptime @hasDecl(metal, "Queue") and @hasDecl(metal.Queue, "isMetal4");
            return if (has_m4 and self.queue.isMetal4()) metal.ResourceOptions.private_untracked else metal.ResourceOptions.private;
        }
        /// The bytes go through a stage that is reused only after this blit's command buffer completed.
        pub fn write(self: *Self, to: Buffer, offset: usize, bytes: []const u8) !void {
            try self.span(to, offset, bytes.len);
            if (self.commands == null) return error.Qwen4CommandSessionMissing;
            if (bytes.len == 0) return;
            const staging = try self.beginStage(bytes.len);
            errdefer self.release(staging);
            @memcpy(staging.contents()[0..bytes.len], bytes);
            return self.commitStage(to, offset, staging, bytes.len);
        }
        /// A shared stage whose first `n` bytes are zero, for the caller to fill and pass to commitStage.
        pub fn beginStage(self: *Self, n: usize) !Buffer {
            try self.check();
            return self.stages.take(self.device, n);
        }
        /// On success the backend owns the stage. On error the caller still owns it.
        pub fn commitStage(self: *Self, to: Buffer, offset: usize, staging: Buffer, n: usize) !void {
            try self.span(to, offset, n);
            const commands = self.commands orelse return error.Qwen4CommandSessionMissing;
            if (n == 0) return self.stages.put(staging, null);
            try commands.copy(to, offset, staging, 0, n);
            // the stage waits on the buffer its blit went into; with none known it is released as before
            if (commands.lastBuffer()) |reader| self.stages.put(staging, reader) else self.release(staging);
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
        /// After the command session finished: the held stages go.
        pub fn enableNaxKernels(self: *Self) void {
            const has_tu = comptime @hasDecl(metal, "Device") and @hasDecl(metal.Device, "tensorUnits");
            if (comptime has_tu) {
                if (self.device.tensorUnits()) self.metal4_kernels = true;
            }
        }
        pub fn isMetal4Queue(self: *const Self) bool {
            const has_m4 = comptime @hasDecl(metal, "Queue") and @hasDecl(metal.Queue, "isMetal4");
            return has_m4 and self.queue.isMetal4();
        }
        pub fn deinit(self: *Self) void {
            self.stages.deinit();
        }
        /// The host has drained this queue before dropping completed upload stages at idle.
        pub fn releaseIdleStagesDrained(self: *Self) void {
            self.stages.deinit();
        }
        /// The joined owner cannot encode again. Nested snapshot and engine closes need the same retirement proof.
        pub fn drainForTeardown(self: *Self) !void {
            self.stopped = true;
            return self.drain();
        }
        pub fn drain(self: *Self) !void {
            try self.checkContext();
            if (self.commands) |commands| {
                if (@hasDecl(metal.CommandSession, "drainForTeardown") and self.stopped)
                    return commands.drainForTeardown();
                return commands.drain();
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
