//! Multi-stream paged KV slot table and universal speculative verify hook for Day-0 Myelin.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const paged_kv_max_streams: u32 = 16;
pub const paged_kv_page_tokens: u32 = 16;
pub const max_verify_rows: u32 = 16;

/// Physical page coordinates for a `(stream_slot, logical_pos)` token in a paged KV pool.
pub const PageLoc = struct {
    phys_page: u32,
    page_offset: u32,
};

/// Live occupancy counters for the multi-stream paged KV pool.
pub const PoolInfo = struct {
    active_streams: u32,
    used_pages: u32,
    free_pages: u32,
    total_pages: u32,
};

const StreamSlot = struct {
    active: bool = false,
    stream_id: u64 = 0,
    tokens: u32 = 0,
    pages: std.ArrayList(u32) = .empty,
};

/// Multi-stream paged KV slot table supporting up to 16 concurrent streams with fail-closed OOM handling.
pub const PagedKvTable = struct {
    gpa: Allocator,
    total_pages: u32,
    free_stack: []u32,
    free_count: u32,
    slots: [paged_kv_max_streams]StreamSlot = @splat(.{}),

    pub fn init(gpa: Allocator, total_pages: u32) !PagedKvTable {
        if (total_pages == 0) return error.InvalidPagePool;
        const stack = try gpa.alloc(u32, total_pages);
        for (0..total_pages) |i| stack[i] = @intCast(total_pages - 1 - i);
        return .{ .gpa = gpa, .total_pages = total_pages, .free_stack = stack, .free_count = total_pages };
    }

    pub fn deinit(self: *PagedKvTable) void {
        for (&self.slots) |*sl| sl.pages.deinit(self.gpa);
        self.gpa.free(self.free_stack);
    }

    fn pagesForTokens(tokens: u32) u32 {
        if (tokens == 0) return 0;
        return (tokens - 1) / paged_kv_page_tokens + 1;
    }

    pub fn allocStream(self: *PagedKvTable, stream_id: u64, initial_tokens: u32) !u32 {
        var free_slot: ?u32 = null;
        for (self.slots, 0..) |sl, i| {
            if (sl.active and sl.stream_id == stream_id) return error.DuplicateStream;
            if (!sl.active and free_slot == null) free_slot = @intCast(i);
        }
        const slot = free_slot orelse return error.MaxStreamsReached;
        const need_pages = pagesForTokens(initial_tokens);
        if (need_pages > self.free_count) return error.OutOfPages;

        var sl = &self.slots[slot];
        sl.pages.clearRetainingCapacity();
        try sl.pages.ensureTotalCapacity(self.gpa, need_pages);
        for (0..need_pages) |_| {
            self.free_count -= 1;
            sl.pages.appendAssumeCapacity(self.free_stack[self.free_count]);
        }
        sl.active = true;
        sl.stream_id = stream_id;
        sl.tokens = initial_tokens;
        return slot;
    }

    pub fn growStream(self: *PagedKvTable, slot: u32, new_tokens: u32) !void {
        if (slot >= paged_kv_max_streams or !self.slots[slot].active) return error.InvalidStreamSlot;
        var sl = &self.slots[slot];
        if (new_tokens <= sl.tokens) return;
        const need_pages = pagesForTokens(new_tokens);
        const have_pages: u32 = @intCast(sl.pages.items.len);
        if (need_pages > have_pages) {
            const extra = need_pages - have_pages;
            if (extra > self.free_count) return error.OutOfPages;
            try sl.pages.ensureTotalCapacity(self.gpa, need_pages);
            for (0..extra) |_| {
                self.free_count -= 1;
                sl.pages.appendAssumeCapacity(self.free_stack[self.free_count]);
            }
        }
        sl.tokens = new_tokens;
    }

    pub fn truncateStream(self: *PagedKvTable, slot: u32, new_tokens: u32) void {
        if (slot >= paged_kv_max_streams or !self.slots[slot].active) return;
        var sl = &self.slots[slot];
        if (new_tokens >= sl.tokens) return;
        const keep_pages = pagesForTokens(new_tokens);
        while (sl.pages.items.len > keep_pages) {
            const p = sl.pages.pop().?;
            self.free_stack[self.free_count] = p;
            self.free_count += 1;
        }
        sl.tokens = new_tokens;
    }

    pub fn releaseStream(self: *PagedKvTable, slot: u32) void {
        if (slot >= paged_kv_max_streams or !self.slots[slot].active) return;
        var sl = &self.slots[slot];
        while (sl.pages.items.len > 0) {
            const p = sl.pages.pop().?;
            self.free_stack[self.free_count] = p;
            self.free_count += 1;
        }
        sl.active = false;
        sl.stream_id = 0;
        sl.tokens = 0;
    }

    pub fn streamPageCount(self: *const PagedKvTable, slot: u32) u32 {
        if (slot >= paged_kv_max_streams or !self.slots[slot].active) return 0;
        return @intCast(self.slots[slot].pages.items.len);
    }

    pub fn resolve(self: *const PagedKvTable, slot: u32, pos: u32) ?PageLoc {
        if (slot >= paged_kv_max_streams or !self.slots[slot].active) return null;
        const sl = &self.slots[slot];
        if (pos >= sl.tokens) return null;
        const p_idx = pos / paged_kv_page_tokens;
        if (p_idx >= sl.pages.items.len) return null;
        return .{ .phys_page = sl.pages.items[p_idx], .page_offset = pos % paged_kv_page_tokens };
    }

    pub fn stats(self: *const PagedKvTable) PoolInfo {
        var active: u32 = 0;
        for (self.slots) |sl| if (sl.active) {
            active += 1;
        };
        return .{
            .active_streams = active,
            .used_pages = self.total_pages - self.free_count,
            .free_pages = self.free_count,
            .total_pages = self.total_pages,
        };
    }
};

/// Universal speculative verify plan validating `1 <= rows <= 16` and exact prefix rollback.
pub const SpecVerifyPlan = struct {
    pub fn validateRows(rows: usize) !u32 {
        if (rows == 0 or rows > max_verify_rows) return error.InvalidVerifyWindow;
        return @intCast(rows);
    }

    pub fn rollbackPrefix(kept_rows: usize, window_rows: usize, cache_len: *u32) !u32 {
        _ = try validateRows(window_rows);
        if (kept_rows > window_rows) return error.InvalidKeepPath;
        const drop: u32 = @intCast(window_rows - kept_rows);
        if (drop > cache_len.*) return error.InvalidKeepPath;
        cache_len.* -= drop;
        return drop;
    }
};

/// Host-visible BF16 hidden-state descriptor exported to `lanes.backend.Features`.
pub const FeatureView = struct {
    buffer: u64,
    offset: u64,
    rows: u32,
    row_bytes: u32,
};

/// Host-exported BF16 hidden-state tap (`[rows <= 16, hidden]`) for MTP, DFlash-2, and Edit-Copy drafters.
pub const HiddenTap = struct {
    hidden: u32,
    start_pos: u64 = 0,
    rows: u32 = 0,
    buf: []u16,

    pub fn init(gpa: Allocator, hidden: u32) !HiddenTap {
        const b = try gpa.alloc(u16, @as(usize, max_verify_rows) * hidden);
        @memset(b, 0);
        return .{ .hidden = hidden, .buf = b };
    }

    pub fn deinit(self: *HiddenTap, gpa: Allocator) void {
        gpa.free(self.buf);
    }

    pub fn reset(self: *HiddenTap, start_pos: u64) void {
        self.start_pos = start_pos;
        self.rows = 0;
    }

    pub fn captureRow(self: *HiddenTap, row_idx: u32, src_bf16: []const u16) !void {
        if (row_idx >= max_verify_rows or src_bf16.len < self.hidden) return error.InvalidHiddenTap;
        const off = @as(usize, row_idx) * self.hidden;
        @memcpy(self.buf[off .. off + self.hidden], src_bf16[0..self.hidden]);
        if (row_idx + 1 > self.rows) self.rows = row_idx + 1;
    }

    pub fn rowSlice(self: *const HiddenTap, row_idx: u32) ?[]const u16 {
        if (row_idx >= self.rows) return null;
        const off = @as(usize, row_idx) * self.hidden;
        return self.buf[off .. off + self.hidden];
    }

    pub fn featureView(self: *const HiddenTap, start: u64, count: u32) !FeatureView {
        if (count == 0 or start < self.start_pos) return error.HiddenTapOutOfRange;
        const rel = start - self.start_pos;
        const end = std.math.add(u64, rel, count) catch return error.HiddenTapOutOfRange;
        if (end > self.rows) return error.HiddenTapOutOfRange;
        const row_bytes = std.math.mul(u32, self.hidden, 2) catch return error.HiddenTapOutOfRange;
        const offset = std.math.mul(u64, rel, row_bytes) catch return error.HiddenTapOutOfRange;
        return .{
            .buffer = @intFromPtr(self.buf.ptr),
            .offset = offset,
            .rows = count,
            .row_bytes = row_bytes,
        };
    }
};
