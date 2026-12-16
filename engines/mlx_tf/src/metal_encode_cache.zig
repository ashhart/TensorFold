//! Per-encoder dedup of pipeline, slot and constant binds, and constant pages no queued reader can see rewritten.
const std = @import("std");

pub const max_cached_slots: usize = 32;
pub const const_cache_cap: usize = 16;
pub const max_const_pages: usize = 16;

pub const SlotState = union(enum) {
    none,
    addr: u64,
    buf: struct {
        id: usize,
        offset: usize,
    },
};

const ConstEntry = struct {
    ptr: [*]const u8,
    addr: u64,
    len: u16,
    hash: u64,
};

/// Constants in pages of the first page's size, never rewritten before `recycle`, which only an idle GPU allows.
pub fn ConstPages(comptime Buffer: type) type {
    return struct {
        const Self = @This();
        pub const Slot = struct { ptr: [*]u8, addr: u64 };

        pages: [max_const_pages]?Buffer = @splat(null),
        page: usize = 0,
        bump: usize = 0,
        generation: u64 = 0,

        /// Every committed reader completed and none is being encoded: all pages are writable from their start.
        pub fn recycle(self: *Self) void {
            self.page = 0;
            self.bump = 0;
            self.generation +%= 1;
        }

        /// `len` fresh bytes, moving to the next page instead of wrapping; null when all pages hold live bytes.
        pub fn reserve(self: *Self, len: usize, owner: anytype) ?Slot {
            const first = self.pages[0] orelse return null;
            if (len == 0 or len > first.len or self.page >= max_const_pages) return null;
            const aligned = (std.math.add(usize, len, 63) catch return null) & ~@as(usize, 63);
            while (true) {
                const p = self.pages[self.page] orelse blk: {
                    const made = owner.allocBuffer(first.len) catch return null;
                    // the new page joins the residency set before any command buffer that reads it commits
                    owner.commitResidency();
                    self.pages[self.page] = made;
                    break :blk made;
                };
                if (self.bump <= p.len and len <= p.len - self.bump) {
                    const off = self.bump;
                    const off_u64 = std.math.cast(u64, off) orelse return null;
                    const addr = std.math.add(u64, p.gpu_addr, off_u64) catch return null;
                    if (len > std.math.maxInt(u64) - addr) return null;
                    const rem = p.len - self.bump;
                    self.bump = if (aligned <= rem) self.bump + aligned else p.len;
                    return .{ .ptr = p.ptr + off, .addr = addr };
                }
                if (self.bump == 0 or self.page + 1 >= max_const_pages) return null;
                self.page += 1;
                self.bump = 0;
            }
        }

        pub fn deinit(self: *Self) void {
            for (&self.pages) |*p| if (p.*) |b| {
                b.deinit();
                p.* = null;
            };
            self.page = 0;
            self.bump = 0;
            self.generation +%= 1;
        }
    };
}

pub const EncoderCache = struct {
    bound_pipeline: ?usize = null,
    slots: [max_cached_slots]SlotState = @splat(.none),
    const_entries: [const_cache_cap]ConstEntry = undefined,
    const_len: usize = 0,
    const_next: usize = 0,
    const_pages_id: usize = 0,
    const_generation: u64 = 0,

    pub fn shouldBindPipeline(self: *EncoderCache, pipeline_id: usize) bool {
        if (self.bound_pipeline) |cur| {
            if (cur == pipeline_id) return false;
        }
        self.bound_pipeline = pipeline_id;
        return true;
    }

    pub fn shouldBindAddr(self: *EncoderCache, index: usize, gpu_addr: u64) bool {
        if (index < max_cached_slots) {
            switch (self.slots[index]) {
                .addr => |cur| if (cur == gpu_addr) return false,
                else => {},
            }
            self.slots[index] = .{ .addr = gpu_addr };
        }
        return true;
    }

    pub fn shouldBindBuffer(self: *EncoderCache, index: usize, buf_id: usize, offset: usize) bool {
        if (index < max_cached_slots) {
            switch (self.slots[index]) {
                .buf => |cur| if (cur.id == buf_id and cur.offset == offset) return false,
                else => {},
            }
            self.slots[index] = .{ .buf = .{ .id = buf_id, .offset = offset } };
        }
        return true;
    }

    pub fn invalidateSlot(self: *EncoderCache, index: usize) void {
        if (index < max_cached_slots) {
            self.slots[index] = .none;
        }
    }

    pub const StageError = error{ConstantPagesExhausted};
    pub const StagedConstant = struct { addr: u64, hit: bool };

    pub fn invalidateConstants(self: *EncoderCache) void {
        self.const_len = 0;
        self.const_next = 0;
        self.const_pages_id = 0;
    }

    /// The GPU address holding `bytes`: an identical payload this encoder staged, byte-checked, or fresh page bytes.
    pub fn stageConstant(self: *EncoderCache, pages: anytype, owner: anytype, bytes: []const u8) StageError!StagedConstant {
        const pages_id = @intFromPtr(pages);
        if (self.const_pages_id != pages_id or self.const_generation != pages.generation) {
            self.const_len = 0;
            self.const_next = 0;
            self.const_pages_id = pages_id;
            self.const_generation = pages.generation;
        }
        const can_cache = bytes.len <= std.math.maxInt(u16);
        const h = if (can_cache) hashBytes(bytes) else 0;
        if (can_cache) {
            for (self.const_entries[0..self.const_len]) |e| {
                if (e.len == bytes.len and e.hash == h and std.mem.eql(u8, e.ptr[0..bytes.len], bytes)) {
                    return .{ .addr = e.addr, .hit = true };
                }
            }
        }
        // Fail closed when all constant pages hold live bytes instead of overwriting or panicking.
        const slot = pages.reserve(bytes.len, owner) orelse return error.ConstantPagesExhausted;
        @memcpy(slot.ptr[0..bytes.len], bytes);
        if (can_cache) {
            const entry: ConstEntry = .{ .ptr = slot.ptr, .addr = slot.addr, .len = @intCast(bytes.len), .hash = h };
            self.const_entries[self.const_next] = entry;
            self.const_next = (self.const_next + 1) % const_cache_cap;
            if (self.const_len < const_cache_cap) self.const_len += 1;
        }
        return .{ .addr = slot.addr, .hit = false };
    }
};

pub fn hashBytes(bytes: []const u8) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

test "ConstPages.reserve rejects zero-length requests and GPU address overflow" {
    const FakeBuf = struct {
        ptr: [*]u8,
        gpu_addr: u64,
        len: usize,
        pub fn deinit(_: @This()) void {}
    };
    const NoAllocOwner = struct {
        pub fn allocBuffer(_: *@This(), _: usize) !FakeBuf {
            return error.OutOfMemory;
        }
        pub fn commitResidency(_: *@This()) void {}
    };

    var storage: [128]u8 = @splat(0);
    var owner = NoAllocOwner{};

    var full = ConstPages(FakeBuf){};
    full.pages[0] = .{ .ptr = &storage, .gpu_addr = 0x1000, .len = 64 };
    try std.testing.expect(full.reserve(64, &owner) != null);
    try std.testing.expectEqual(@as(?ConstPages(FakeBuf).Slot, null), full.reserve(0, &owner));

    var enc = EncoderCache{};
    try std.testing.expectError(error.ConstantPagesExhausted, enc.stageConstant(&full, &owner, &.{}));

    var high = ConstPages(FakeBuf){};
    high.pages[0] = .{ .ptr = &storage, .gpu_addr = std.math.maxInt(u64) - 32, .len = 128 };
    try std.testing.expectEqual(@as(?ConstPages(FakeBuf).Slot, null), high.reserve(64, &owner));
    try std.testing.expectEqual(@as(usize, 0), high.bump);
    const ok = high.reserve(32, &owner) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(std.math.maxInt(u64) - 32, ok.addr);
    try std.testing.expectEqual(@as(?ConstPages(FakeBuf).Slot, null), high.reserve(16, &owner));
    try std.testing.expectEqual(@as(usize, 64), high.bump);
}
