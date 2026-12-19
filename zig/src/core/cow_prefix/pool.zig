const std = @import("std");

pub const Key = [32]u8;
pub const PageId = struct { index: u32, generation: u64 };
pub const CopyOp = struct { src_page: PageId, dst_page: PageId, copy_tokens: usize };
pub const MemoryStats = struct {
    logical_pages: usize = 0,
    physical_pages: usize = 0,
    cached_pages: usize = 0,
    copy_pins: usize = 0,
    evictions: usize = 0,

    pub fn dedupRatio(self: MemoryStats) f64 {
        if (self.physical_pages == 0) return 1;
        return @as(f64, @floatFromInt(self.logical_pages)) / @as(f64, @floatFromInt(self.physical_pages));
    }
};

pub const Error = error{
    InvalidGeometry,
    InvalidPage,
    InvalidState,
    InvalidOffset,
    NeedsZero,
    CopyPending,
    OutOfPages,
    RefcountOverflow,
};

pub const Info = struct {
    generation: u64 = 0,
    occupied: bool = false,
    active_refs: u32 = 0,
    copy_refs: u32 = 0,
    needs_zero: bool = true,
    token_count: usize = 0,
    key: ?Key = null,
    pending_copy: ?CopyOp = null,
    lru: u128 = 0,
};

pub fn chainKey(parent: Key, revision: Key, tokens: []const u32) Key {
    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    hash.update(&parent);
    hash.update(&revision);
    for (tokens) |token| {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, token, .little);
        hash.update(&bytes);
    }
    return hash.finalResult();
}

pub const Pool = struct {
    allocator: std.mem.Allocator,
    page_tokens: usize,
    pages: []Info,
    token_storage: []u32,
    clock: u128 = 0,
    evictions: usize = 0,

    pub fn init(allocator: std.mem.Allocator, capacity: usize, page_tokens: usize) !Pool {
        if (capacity == 0 or capacity > std.math.maxInt(u32) or page_tokens == 0)
            return error.InvalidGeometry;
        const count = std.math.mul(usize, capacity, page_tokens) catch return error.InvalidGeometry;
        const pages = try allocator.alloc(Info, capacity);
        errdefer allocator.free(pages);
        const storage_words = try allocator.alloc(u32, count);
        @memset(pages, .{});
        return .{ .allocator = allocator, .page_tokens = page_tokens, .pages = pages, .token_storage = storage_words };
    }

    pub fn deinit(self: *Pool) void {
        self.allocator.free(self.token_storage);
        self.allocator.free(self.pages);
        self.* = undefined;
    }

    fn get(self: *Pool, id: PageId) Error!*Info {
        if (id.index >= self.pages.len) return error.InvalidPage;
        const page = &self.pages[id.index];
        if (!page.occupied or page.generation != id.generation) return error.InvalidPage;
        return page;
    }

    pub fn info(self: *Pool, id: PageId) Error!Info {
        return (try self.get(id)).*;
    }

    fn storage(self: *Pool, index: usize) []u32 {
        const start = index * self.page_tokens;
        return self.token_storage[start..][0..self.page_tokens];
    }

    fn tick(self: *Pool) u128 {
        self.clock += 1;
        return self.clock;
    }

    pub fn allocate(self: *Pool, input_tokens: []const u32, key: ?Key) Error!PageId {
        if (input_tokens.len > self.page_tokens or (key != null and input_tokens.len != self.page_tokens))
            return error.InvalidGeometry;
        var slot: ?usize = null;
        var oldest: u128 = std.math.maxInt(u128);
        for (self.pages, 0..) |page, i| {
            if (page.generation == std.math.maxInt(u64)) continue;
            if (!page.occupied) {
                slot = i;
                break;
            }
            if (page.active_refs == 0 and page.copy_refs == 0 and page.lru < oldest) {
                oldest = page.lru;
                slot = i;
            }
        }
        const index = slot orelse return error.OutOfPages;
        const page = &self.pages[index];
        const generation = page.generation + 1;
        if (page.occupied) self.evictions += 1;
        page.* = .{ .generation = generation, .occupied = true, .active_refs = 1, .needs_zero = true, .token_count = input_tokens.len, .key = key };
        @memcpy(self.storage(index)[0..input_tokens.len], input_tokens);
        return .{ .index = @intCast(index), .generation = generation };
    }

    pub fn ready(self: *Pool, id: PageId) Error!void {
        const page = try self.get(id);
        if (page.needs_zero) return error.NeedsZero;
        if (page.pending_copy != null) return error.CopyPending;
    }

    /// Acknowledge backend zeroing or complete overwrite of the entire physical page before any use.
    pub fn confirmInitialized(self: *Pool, id: PageId) Error!void {
        const page = try self.get(id);
        if (page.active_refs == 0 or !page.needs_zero) return error.InvalidState;
        page.needs_zero = false;
    }

    pub fn tokens(self: *Pool, id: PageId) Error![]const u32 {
        try self.ready(id);
        return self.storage(id.index)[0..(try self.get(id)).token_count];
    }

    pub fn retain(self: *Pool, id: PageId) Error!void {
        try self.ready(id);
        const page = try self.get(id);
        if (page.active_refs == std.math.maxInt(u32)) return error.RefcountOverflow;
        page.active_refs += 1;
    }

    pub fn find(self: *Pool, key: Key) ?PageId {
        for (self.pages, 0..) |page, i| {
            if (!page.occupied or page.needs_zero or page.pending_copy != null) continue;
            if (page.key) |existing| {
                if (std.mem.eql(u8, &existing, &key))
                    return .{ .index = @intCast(i), .generation = page.generation };
            }
        }
        return null;
    }

    fn collect(self: *Pool, id: PageId) void {
        const page = self.get(id) catch unreachable;
        if (page.active_refs != 0 or page.copy_refs != 0) return;
        if (page.key != null and !page.needs_zero) {
            page.lru = self.tick();
        } else {
            page.occupied = false;
            page.needs_zero = true;
        }
    }

    pub fn release(self: *Pool, id: PageId) Error!void {
        const page = try self.get(id);
        if (page.active_refs == 0) return error.InvalidState;
        page.active_refs -= 1;
        if (page.active_refs == 0) {
            if (page.pending_copy) |op| {
                page.pending_copy = null;
                const source = self.get(op.src_page) catch unreachable;
                source.copy_refs -= 1;
                self.collect(op.src_page);
            }
            self.collect(id);
        }
    }

    pub const Write = struct { page: PageId, copy: ?CopyOp = null };

    pub fn forkForWrite(self: *Pool, id: PageId, offset: usize) Error!Write {
        try self.ready(id);
        const page = try self.get(id);
        if (page.active_refs == 0 or page.key != null) return error.InvalidState;
        if (offset > page.token_count) return error.InvalidOffset;
        if (page.active_refs == 1 and page.copy_refs == 0) {
            page.token_count = offset;
            return .{ .page = id };
        }
        if (page.copy_refs == std.math.maxInt(u32)) return error.RefcountOverflow;
        const destination = try self.allocate(self.storage(id.index)[0..offset], null);
        const op: CopyOp = .{ .src_page = id, .dst_page = destination, .copy_tokens = offset };
        (try self.get(destination)).pending_copy = op;
        page.copy_refs += 1;
        page.active_refs -= 1;
        return .{ .page = destination, .copy = op };
    }

    /// Call only after the backend copy has completed; the source stays pinned until this acknowledgement.
    pub fn completeCopy(self: *Pool, op: CopyOp) Error!void {
        const page = try self.get(op.dst_page);
        if (page.needs_zero) return error.NeedsZero;
        const expected = page.pending_copy orelse return error.InvalidState;
        if (!std.meta.eql(op, expected)) return error.InvalidState;
        page.pending_copy = null;
        const source = self.get(op.src_page) catch unreachable;
        source.copy_refs -= 1;
        self.collect(op.src_page);
    }

    /// Backend KV writes must complete before callers expose these newly appended token positions.
    pub fn extendTail(self: *Pool, id: PageId, extra: []const u32) Error!void {
        try self.ready(id);
        const page = try self.get(id);
        if (page.active_refs != 1 or page.copy_refs != 0 or page.key != null) return error.InvalidState;
        if (extra.len > self.page_tokens - page.token_count) return error.InvalidGeometry;
        @memcpy(self.storage(id.index)[page.token_count..][0..extra.len], extra);
        page.token_count += extra.len;
    }

    pub fn seal(self: *Pool, id: PageId, key: Key) Error!void {
        try self.ready(id);
        const page = try self.get(id);
        if (page.active_refs != 1 or page.copy_refs != 0 or page.key != null) return error.InvalidState;
        if (page.token_count != self.page_tokens) return error.InvalidGeometry;
        page.key = key;
    }

    pub fn stats(self: *const Pool) MemoryStats {
        var result: MemoryStats = .{ .evictions = self.evictions };
        for (self.pages) |page| {
            if (!page.occupied) continue;
            result.physical_pages += 1;
            result.logical_pages += page.active_refs;
            result.copy_pins += page.copy_refs;
            if (page.active_refs == 0 and page.copy_refs == 0) result.cached_pages += 1;
        }
        return result;
    }

    pub fn dedupRatio(self: *const Pool) f64 {
        return self.stats().dedupRatio();
    }
};
