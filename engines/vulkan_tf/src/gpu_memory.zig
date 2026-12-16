//! gpu: findMemoryType, allocBufferWithMem, allocBufferWithMemMask, allocHostBuffer, allocSparseBuffer, allocSparseBacking, bindSparseBuffers, allocDeviceBuffer, allocBuffer, flushMapped, invalidateMapped, upload, copyFromHostStaging, download, freeBuffer in their own module.
const owner_mod = @import("gpu.zig");
const device_memory = @import("device_memory.zig");
const Buffer = owner_mod.Buffer;
const Context = owner_mod.Context;
const Error = owner_mod.Error;
const SparseBuffer = owner_mod.SparseBuffer;
const std = owner_mod.std;
const vk = owner_mod.vk;
const beginCommandBuffer = owner_mod.Context.beginCommandBuffer;
const default_buffer_usage = owner_mod.Context.default_buffer_usage;
const waitIdle = owner_mod.Context.waitIdle;
const dma = @import("gpu_dma_lifetime.zig");

pub const Methods = struct {
    pub fn findMemoryType(self: *const Context, type_bits: u32, required: u32, preferred: u32, forbidden: u32) ?u32 {
        const count = @min(@as(usize, self.mem_props.memoryTypeCount), self.mem_props.memoryTypes.len);
        for (0..count) |i| {
            const bit: u32 = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) == 0) continue;
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((flags & required) == required and (flags & preferred) == preferred and (flags & forbidden) == 0) {
                return @intCast(i);
            }
        }
        for (0..count) |i| {
            const bit: u32 = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) == 0) continue;
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((flags & required) == required and (flags & forbidden) == 0) {
                return @intCast(i);
            }
        }
        for (0..count) |i| {
            const bit: u32 = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) == 0) continue;
            const flags = self.mem_props.memoryTypes[i].propertyFlags;
            if ((flags & required) == required) {
                return @intCast(i);
            }
        }
        return null;
    }

    pub fn allocBufferWithMem(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32) Error!Buffer {
        return self.allocBufferWithMemMask(byte_len, required, preferred, forbidden, std.math.maxInt(u32));
    }

    pub fn allocBufferWithMemMask(self: *Context, byte_len: usize, required: u32, preferred: u32, forbidden: u32, memory_types: u32) Error!Buffer {
        return device_memory.allocBufferWithMemMask(self, byte_len, required, preferred, forbidden, memory_types, default_buffer_usage, findMemoryType);
    }

    pub fn allocHostBuffer(self: *Context, byte_len: usize) Error!Buffer {
        const req = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        return self.allocBufferWithMem(byte_len, req, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0) catch
            self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0);
    }

    pub fn allocSparseBuffer(self: *Context, byte_len: usize) Error!SparseBuffer {
        if (!self.caps.has_sparse_buffers or self.dev.queueBindSparse == null) return error.Unsupported;
        const info: vk.VkBufferCreateInfo = .{
            .flags = vk.VK_BUFFER_CREATE_SPARSE_BINDING_BIT | vk.VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT | vk.VK_BUFFER_CREATE_SPARSE_ALIASED_BIT,
            .size = byte_len,
            .usage = default_buffer_usage,
        };
        var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
        if (self.dev.createBuffer(self.device, &info, null, &handle) != vk.VK_SUCCESS) return error.AllocFailed;
        errdefer self.dev.destroyBuffer(self.device, handle, null);
        var req: vk.VkMemoryRequirements = .{};
        self.dev.getBufferMemoryRequirements(self.device, handle, &req);
        const addr = self.dev.getBufferDeviceAddress(self.device, &.{ .buffer = handle });
        if (addr == 0) return error.AllocFailed;
        return .{
            .buffer = .{ .handle = handle, .gpu_addr = addr, .len = byte_len, .device_local = true },
            .alignment = req.alignment,
            .memory_types = req.memoryTypeBits,
        };
    }

    pub fn allocSparseBacking(self: *Context, byte_len: usize, memory_types: u32) Error!Buffer {
        const local = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const preferred = if (self.caps.is_uma) vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT else 0;
        return self.allocBufferWithMemMask(byte_len, local, preferred, 0, memory_types);
    }

    pub fn bindSparseBuffers(self: *Context, bindings: []const vk.VkSparseBufferMemoryBindInfo) Error!void {
        if (bindings.len == 0) return;
        const bind = self.dev.queueBindSparse orelse return error.Unsupported;
        const next_tick = self.tick + 1;
        const sems = [_]vk.VkSemaphore{self.timeline_sem};
        const wait_vals = [_]u64{self.tick};
        const signal_vals = [_]u64{next_tick};
        const timeline: vk.VkTimelineSemaphoreSubmitInfo = .{
            .waitSemaphoreValueCount = 1,
            .pWaitSemaphoreValues = &wait_vals,
            .signalSemaphoreValueCount = 1,
            .pSignalSemaphoreValues = &signal_vals,
        };
        const infos = [_]vk.VkBindSparseInfo{.{
            .pNext = &timeline,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &sems,
            .bufferBindCount = @intCast(bindings.len),
            .pBufferBinds = bindings.ptr,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &sems,
        }};
        if (bind(self.compute_queue, 1, &infos, vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
        self.tick = next_tick;
        self.sparse_tick = next_tick;
    }

    pub fn allocDeviceBuffer(self: *Context, byte_len: usize) Error!Buffer {
        return device_memory.allocDeviceBuffer(self, byte_len, allocDeviceBufferImpl);
    }

    fn allocDeviceBufferImpl(self: *Context, byte_len: usize) Error!Buffer {
        if (self.caps.is_uma) {
            const req = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            return self.allocBufferWithMem(byte_len, req, vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, 0) catch
                self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0);
        }
        return self.allocBufferWithMem(
            byte_len,
            vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            0,
            vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
        ) catch self.allocBufferWithMem(byte_len, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0);
    }

    pub fn allocBuffer(self: *Context, byte_len: usize) Error!Buffer {
        if (self.caps.is_uma or self.caps.has_rebar) {
            const req = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            const pref = if (self.caps.is_uma) vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT else 0;
            if (self.allocBufferWithMem(byte_len, req, pref, 0)) |buf| {
                return buf;
            } else |_| {}
        }
        return self.allocDeviceBuffer(byte_len) catch self.allocHostBuffer(byte_len);
    }

    fn mappedMemoryRange(self: *const Context, buf: Buffer, offset: usize, len: usize) ?vk.VkMappedMemoryRange {
        if (buf.coherent or len == 0 or offset >= buf.len) return null;
        const atom_raw = std.math.cast(usize, self.non_coherent_atom_size) orelse 0;
        const atom: usize = if (atom_raw > 1 and std.math.isPowerOfTwo(atom_raw)) atom_raw else 1;
        const mask = atom - 1;
        const start = offset & ~mask;
        const raw_end = std.math.add(usize, offset, len) catch buf.len;
        const aligned_end = if (std.math.add(usize, raw_end, mask)) |sum| sum & ~mask else |_| buf.len;
        const end = @min(aligned_end, buf.len);
        return .{
            .memory = buf.memory,
            .offset = start,
            .size = if (end >= buf.len) vk.VK_WHOLE_SIZE else (end - start),
        };
    }

    pub fn flushMapped(self: *Context, buf: Buffer, offset: usize, len: usize) void {
        const range = mappedMemoryRange(self, buf, offset, len) orelse return;
        _ = self.dev.flushMappedMemoryRanges(self.device, 1, @ptrCast(&range));
    }

    pub fn invalidateMapped(self: *Context, buf: Buffer, offset: usize, len: usize) void {
        const range = mappedMemoryRange(self, buf, offset, len) orelse return;
        _ = self.dev.invalidateMappedMemoryRanges(self.device, 1, @ptrCast(&range));
    }

    pub fn upload(self: *Context, dst: Buffer, dst_offset: usize, data: []const u8) Error!void {
        if (data.len == 0) return;
        try self.waitIdle();
        if (dst_offset > dst.len or data.len > dst.len - dst_offset) return error.AllocFailed;

        if (dst.ptr) |p| {
            @memcpy(p[dst_offset..][0..data.len], data);
            self.flushMapped(dst, dst_offset, data.len);
            return;
        }

        var temp_staging: ?Buffer = null;
        defer if (temp_staging) |tb| self.freeBuffer(tb);
        const staging = self.staging_buf orelse blk: {
            const tb = try self.allocHostBuffer(@min(data.len, 8 * 1024 * 1024));
            temp_staging = tb;
            break :blk tb;
        };

        const half = (staging.len / 2) & ~@as(usize, 4095);
        if (data.len > staging.len and half >= 4096) {
            var slot_tick = [2]u64{ 0, 0 };
            var slot: usize = 0;
            var off: usize = 0;
            while (off < data.len) {
                if (slot_tick[slot] != 0) try self.waitTick(slot_tick[slot]);
                const chunk = @min(data.len - off, half);
                const stg_off = slot * half;
                @memcpy(staging.ptr.?[stg_off..][0..chunk], data[off..][0..chunk]);
                slot_tick[slot] = try self.copyFromHostStagingAsync(dst, dst_offset + off, staging, stg_off, chunk);
                slot ^= 1;
                off += chunk;
            }
            try self.waitIdle();
            return;
        }

        var off: usize = 0;
        while (off < data.len) {
            const chunk = @min(data.len - off, staging.len);
            @memcpy(staging.ptr.?[0..chunk], data[off..][0..chunk]);
            try self.copyFromHostStaging(dst, dst_offset + off, staging, chunk);
            off += chunk;
        }
    }

    pub fn copyFromHostStagingAsync(
        self: *Context,
        dst: Buffer,
        dst_offset: usize,
        staging: Buffer,
        staging_offset: usize,
        len: usize,
    ) Error!u64 {
        if (len == 0) return self.tick;
        if (dst_offset > dst.len or len > dst.len - dst_offset or staging_offset > staging.len or len > staging.len - staging_offset) {
            return error.AllocFailed;
        }
        try dma.reserve(self, &.{ dst, staging });
        self.flushMapped(staging, staging_offset, len);
        const cb = self.beginCommandBuffer();
        cb.copyBuffer(dst, dst_offset, staging, staging_offset, len);
        cb.commit() catch |err| {
            if (self.uncertain_submission) dma.submitted(self, &.{ dst, staging });
            return err;
        };
        dma.submitted(self, &.{ dst, staging });
        return self.tick;
    }

    pub fn copyFromHostStaging(self: *Context, dst: Buffer, dst_offset: usize, staging: Buffer, len: usize) Error!void {
        if (len == 0) return;
        _ = try self.copyFromHostStagingAsync(dst, dst_offset, staging, 0, len);
        try self.waitIdle();
    }

    pub fn download(self: *Context, src: Buffer, src_offset: usize, out: []u8) Error!void {
        if (out.len == 0) return;
        try self.waitIdle();
        if (src_offset > src.len or out.len > src.len - src_offset) return error.AllocFailed;

        if (src.ptr) |p| {
            if (src.host_cached or out.len <= 4096) {
                self.invalidateMapped(src, src_offset, out.len);
                @memcpy(out, p[src_offset..][0..out.len]);
                return;
            }
        }

        var temp_staging: ?Buffer = null;
        defer if (temp_staging) |tb| self.freeBuffer(tb);
        const staging = self.staging_buf orelse blk: {
            const tb = try self.allocHostBuffer(@min(out.len, 8 * 1024 * 1024));
            temp_staging = tb;
            break :blk tb;
        };

        const half = (staging.len / 2) & ~@as(usize, 4095);
        if (out.len > staging.len and half >= 4096) {
            var pend_tick = [2]u64{ 0, 0 };
            var pend_off = [2]usize{ 0, 0 };
            var pend_len = [2]usize{ 0, 0 };
            var slot: usize = 0;
            var off: usize = 0;
            while (off < out.len) {
                if (pend_len[slot] > 0) {
                    try self.waitTick(pend_tick[slot]);
                    const stg_off = slot * half;
                    self.invalidateMapped(staging, stg_off, pend_len[slot]);
                    @memcpy(out[pend_off[slot]..][0..pend_len[slot]], staging.ptr.?[stg_off..][0..pend_len[slot]]);
                    pend_len[slot] = 0;
                }
                const chunk = @min(out.len - off, half);
                const stg_off = slot * half;
                try dma.reserve(self, &.{ src, staging });
                const cb = self.beginCommandBuffer();
                cb.copyBuffer(staging, stg_off, src, src_offset + off, chunk);
                cb.commit() catch |err| {
                    if (self.uncertain_submission) dma.submitted(self, &.{ src, staging });
                    return err;
                };
                dma.submitted(self, &.{ src, staging });
                pend_tick[slot] = self.tick;
                pend_off[slot] = off;
                pend_len[slot] = chunk;
                slot ^= 1;
                off += chunk;
            }
            for (0..2) |_| {
                if (pend_len[slot] > 0) {
                    try self.waitTick(pend_tick[slot]);
                    const stg_off = slot * half;
                    self.invalidateMapped(staging, stg_off, pend_len[slot]);
                    @memcpy(out[pend_off[slot]..][0..pend_len[slot]], staging.ptr.?[stg_off..][0..pend_len[slot]]);
                    pend_len[slot] = 0;
                }
                slot ^= 1;
            }
            return;
        }

        var off: usize = 0;
        while (off < out.len) {
            const chunk = @min(out.len - off, staging.len);
            try dma.reserve(self, &.{ src, staging });
            const cb = self.beginCommandBuffer();
            cb.copyBuffer(staging, 0, src, src_offset + off, chunk);
            cb.commit() catch |err| {
                if (self.uncertain_submission) dma.submitted(self, &.{ src, staging });
                return err;
            };
            dma.submitted(self, &.{ src, staging });
            try self.waitIdle();
            self.invalidateMapped(staging, 0, chunk);
            @memcpy(out[off..][0..chunk], staging.ptr.?[0..chunk]);
            off += chunk;
        }
    }

    pub fn freeBuffer(self: *Context, buf: Buffer) void {
        if (buf.handle != vk.VK_NULL_HANDLE and dma.deferFree(self, buf)) return;
        if (buf.handle != vk.VK_NULL_HANDLE) {
            self.dev.destroyBuffer(self.device, buf.handle, null);
        }
        if (buf.memory != vk.VK_NULL_HANDLE) {
            if (buf.ptr != null and !buf.external_host) {
                self.dev.unmapMemory(self.device, buf.memory);
            }
            self.dev.freeMemory(self.device, buf.memory, null);
        }
        if (buf.alloc_bytes != 0) self.device_bytes_allocated -|= buf.alloc_bytes;
    }
};

test "gpu_memory rejects overflowing offsets, OOB memoryTypeCount, and bad flush ranges" {
    const Mock = struct {
        var last_offset: vk.VkDeviceSize = 0;
        var last_size: vk.VkDeviceSize = 0;
        var flush_calls: usize = 0;

        fn flushRanges(_: vk.VkDevice, _: u32, p_ranges: [*]const vk.VkMappedMemoryRange) callconv(vk.VKAPI_CALL) vk.VkResult {
            flush_calls += 1;
            last_offset = p_ranges[0].offset;
            last_size = p_ranges[0].size;
            return vk.VK_SUCCESS;
        }
    };

    var ctx: Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.device = @ptrFromInt(1);
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.uncertain_submission = false;
    ctx.non_coherent_atom_size = 0;
    ctx.mem_props = std.mem.zeroes(vk.VkPhysicalDeviceMemoryProperties);
    ctx.mem_props.memoryTypeCount = 33;
    ctx.dev.flushMappedMemoryRanges = Mock.flushRanges;
    ctx.dev.invalidateMappedMemoryRanges = Mock.flushRanges;

    try std.testing.expectEqual(@as(?u32, null), Methods.findMemoryType(&ctx, 0, 0, 0, 0));

    var backing: [128]u8 = @splat(0);
    const buf = Buffer{ .memory = 7, .ptr = &backing, .len = backing.len, .coherent = false };
    var payload = [_]u8{ 1, 2, 3, 4 };
    try std.testing.expectError(error.AllocFailed, Methods.upload(&ctx, buf, std.math.maxInt(usize), &payload));
    try std.testing.expectError(error.AllocFailed, Methods.download(&ctx, buf, std.math.maxInt(usize), &payload));
    try std.testing.expectError(
        error.AllocFailed,
        Methods.copyFromHostStagingAsync(&ctx, buf, std.math.maxInt(usize), buf, 0, 4),
    );
    try std.testing.expectError(
        error.AllocFailed,
        Methods.copyFromHostStagingAsync(&ctx, buf, 0, buf, std.math.maxInt(usize), 4),
    );

    Mock.flush_calls = 0;
    Methods.flushMapped(&ctx, buf, 16, 32);
    try std.testing.expectEqual(@as(usize, 1), Mock.flush_calls);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 16), Mock.last_offset);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 32), Mock.last_size);

    ctx.non_coherent_atom_size = 64;
    Methods.invalidateMapped(&ctx, buf, 64, std.math.maxInt(usize) - 16);
    try std.testing.expectEqual(@as(usize, 2), Mock.flush_calls);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 64), Mock.last_offset);
    try std.testing.expectEqual(vk.VK_WHOLE_SIZE, Mock.last_size);
}
