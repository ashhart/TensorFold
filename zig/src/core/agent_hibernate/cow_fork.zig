//! O(1) Copy-on-Write KV page-table fork for agent branches and backend `LaneHibernateVTable` swap contract.
const std = @import("std");
const format = @import("format.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const PageId = u32;

/// Immutable content-addressed KV page shared across forked sessions via reference counting.
pub const Page = struct {
    data: []u8,
    sha256: [32]u8,
    refcount: u32,
};

/// Reference-counted KV page pool backing O(1) prefix sharing across independent agent branches.
pub const CowPagePool = struct {
    gpa: Allocator,
    page_bytes: usize,
    pages: std.ArrayList(?Page) = .empty,
    live_pages: usize = 0,
    total_allocations: u64 = 0,
    cow_copies: u64 = 0,

    pub fn init(gpa: Allocator, page_bytes: usize) CowPagePool {
        return .{ .gpa = gpa, .page_bytes = page_bytes };
    }

    pub fn deinit(self: *CowPagePool) void {
        for (self.pages.items) |*slot| {
            if (slot.*) |p| {
                self.gpa.free(p.data);
                slot.* = null;
            }
        }
        self.pages.deinit(self.gpa);
        self.* = undefined;
    }

    /// Inserts a fresh owned page with refcount 1 and returns its PageId.
    pub fn allocPage(self: *CowPagePool, raw: []const u8) Allocator.Error!PageId {
        const copy = try self.gpa.dupe(u8, raw);
        errdefer self.gpa.free(copy);
        var digest: [32]u8 = undefined;
        Sha256.hash(copy, &digest, .{});
        const id: PageId = @intCast(self.pages.items.len);
        try self.pages.append(self.gpa, .{ .data = copy, .sha256 = digest, .refcount = 1 });
        self.live_pages += 1;
        self.total_allocations += 1;
        return id;
    }

    /// Increments refcount in O(1) without copying page bytes.
    pub fn retain(self: *CowPagePool, id: PageId) void {
        if (id < self.pages.items.len) {
            if (self.pages.items[id]) |*p| p.refcount += 1;
        }
    }

    /// Decrements refcount and frees backing storage when the last branch releases the page.
    pub fn release(self: *CowPagePool, id: PageId) void {
        if (id < self.pages.items.len) {
            if (self.pages.items[id]) |*p| {
                p.refcount -= 1;
                if (p.refcount == 0) {
                    self.gpa.free(p.data);
                    self.pages.items[id] = null;
                    self.live_pages -= 1;
                }
            }
        }
    }

    pub fn get(self: *const CowPagePool, id: PageId) ?[]const u8 {
        if (id >= self.pages.items.len) return null;
        const p = self.pages.items[id] orelse return null;
        return p.data;
    }

    pub fn refcount(self: *const CowPagePool, id: PageId) u32 {
        if (id >= self.pages.items.len) return 0;
        const p = self.pages.items[id] orelse return 0;
        return p.refcount;
    }
};

/// Branchable agent session whose prefix KV bytes live in shared COW pages until mutated.
pub const CowSession = struct {
    gpa: Allocator,
    pool: *CowPagePool,
    header: format.Header,
    branch_id: u32,
    parent_state_sha256: [32]u8,
    kv_pages: std.ArrayList(PageId) = .empty,
    kv_byte_len: usize,
    tokens: std.ArrayList(u32) = .empty,
    tool_state_json: []u8,
    recurrent_bytes: []u8,
    logits_bytes: []u8,

    /// Loads a thawed `.tfsnap` root into the COW page pool once so N branches fork in O(1).
    pub fn initFromThawed(gpa: Allocator, pool: *CowPagePool, thawed: *const format.ThawedSession) Allocator.Error!CowSession {
        var s: CowSession = .{
            .gpa = gpa,
            .pool = pool,
            .header = thawed.header,
            .branch_id = thawed.header.branch_id,
            .parent_state_sha256 = thawed.header.parent_state_sha256,
            .kv_byte_len = thawed.kv_bytes.len,
            .tool_state_json = &.{},
            .recurrent_bytes = &.{},
            .logits_bytes = &.{},
        };
        errdefer s.deinit();
        s.tool_state_json = try gpa.dupe(u8, thawed.tool_state_json);
        s.recurrent_bytes = try gpa.dupe(u8, thawed.recurrent_bytes);
        s.logits_bytes = try gpa.dupe(u8, thawed.logits_bytes);
        try s.tokens.appendSlice(gpa, thawed.tokens);
        var pos: usize = 0;
        while (pos < thawed.kv_bytes.len) {
            const take = @min(thawed.kv_bytes.len - pos, pool.page_bytes);
            const pid = try pool.allocPage(thawed.kv_bytes[pos .. pos + take]);
            try s.kv_pages.append(gpa, pid);
            pos += take;
        }
        return s;
    }

    pub fn deinit(self: *CowSession) void {
        for (self.kv_pages.items) |pid| self.pool.release(pid);
        self.kv_pages.deinit(self.gpa);
        self.tokens.deinit(self.gpa);
        self.gpa.free(self.tool_state_json);
        self.gpa.free(self.recurrent_bytes);
        self.gpa.free(self.logits_bytes);
        self.* = undefined;
    }

    /// Forks a new independent branch in O(1) KV tensor copies by retaining every prefix page.
    pub fn fork(self: *const CowSession, branch_id: u32) Allocator.Error!CowSession {
        var child: CowSession = .{
            .gpa = self.gpa,
            .pool = self.pool,
            .header = self.header,
            .branch_id = branch_id,
            .parent_state_sha256 = self.header.state_sha256,
            .kv_byte_len = self.kv_byte_len,
            .tool_state_json = &.{},
            .recurrent_bytes = &.{},
            .logits_bytes = &.{},
        };
        errdefer child.deinit();
        child.tool_state_json = try self.gpa.dupe(u8, self.tool_state_json);
        child.recurrent_bytes = try self.gpa.dupe(u8, self.recurrent_bytes);
        child.logits_bytes = try self.gpa.dupe(u8, self.logits_bytes);
        try child.tokens.appendSlice(self.gpa, self.tokens.items);
        try child.kv_pages.ensureTotalCapacity(self.gpa, self.kv_pages.items.len);
        for (self.kv_pages.items) |pid| {
            self.pool.retain(pid);
            child.kv_pages.appendAssumeCapacity(pid);
        }
        child.header.branch_id = branch_id;
        child.header.parent_state_sha256 = self.header.state_sha256;
        return child;
    }

    /// Appends private branch KV bytes with copy-on-write isolation, leaving all sibling branches untouched.
    pub fn appendKvBytes(self: *CowSession, extra_kv: []const u8, extra_tokens: []const u32) Allocator.Error!void {
        try self.tokens.appendSlice(self.gpa, extra_tokens);
        var pos: usize = 0;
        if (self.kv_pages.items.len > 0 and extra_kv.len > 0) {
            const last_idx = self.kv_pages.items.len - 1;
            const last_pid = self.kv_pages.items[last_idx];
            const existing = self.pool.get(last_pid).?;
            if (existing.len < self.pool.page_bytes) {
                const room = self.pool.page_bytes - existing.len;
                const take = @min(extra_kv.len, room);
                const merged = try self.gpa.alloc(u8, existing.len + take);
                defer self.gpa.free(merged);
                @memcpy(merged[0..existing.len], existing);
                @memcpy(merged[existing.len..], extra_kv[0..take]);
                const new_pid = try self.pool.allocPage(merged);
                self.pool.cow_copies += 1;
                self.pool.release(last_pid);
                self.kv_pages.items[last_idx] = new_pid;
                pos += take;
            }
        }
        while (pos < extra_kv.len) {
            const take = @min(extra_kv.len - pos, self.pool.page_bytes);
            const pid = try self.pool.allocPage(extra_kv[pos .. pos + take]);
            try self.kv_pages.append(self.gpa, pid);
            pos += take;
        }
        self.kv_byte_len += extra_kv.len;
        self.header.seq_len = @intCast(self.tokens.items.len);
        self.header.token_count = @intCast(self.tokens.items.len);
    }

    /// Materializes the branch KV byte stream contiguously for forward stepping or `.tfsnap` serialization.
    pub fn materializeKv(self: *const CowSession, a: Allocator) Allocator.Error![]u8 {
        const out = try a.alloc(u8, self.kv_byte_len);
        var off: usize = 0;
        for (self.kv_pages.items) |pid| {
            const chunk = self.pool.get(pid).?;
            @memcpy(out[off .. off + chunk.len], chunk);
            off += chunk.len;
        }
        return out;
    }

    /// Counts how many KV PageIds two branches still share zero-copy.
    pub fn sharedPagesWith(self: *const CowSession, other: *const CowSession) usize {
        const n = @min(self.kv_pages.items.len, other.kv_pages.items.len);
        var shared: usize = 0;
        for (0..n) |i| {
            if (self.kv_pages.items[i] == other.kv_pages.items[i]) shared += 1;
        }
        return shared;
    }
};

/// Backend swap vtable implemented live on CPU GGUF and targeted by Metal/CUDA lane hibernation.
pub const LaneHibernateVTable = struct {
    ctx: *anyopaque,
    backend_kind: format.BackendKind,
    kv_layout: format.KvLayout,
    evict_lane: *const fn (ctx: *anyopaque, lane_id: u32, a: Allocator) anyerror!format.SessionState,
    restore_lane: *const fn (ctx: *anyopaque, lane_id: u32, state: *const format.SessionState) anyerror!void,
    fork_lane: *const fn (ctx: *anyopaque, src_lane_id: u32, dst_lane_id: u32) anyerror!void,
    contract_digest: *const fn (ctx: *anyopaque) [32]u8,

    /// Evicts a live lane straight into a compressed, SHA-256-verified `.tfsnap` container.
    pub fn freezeLane(self: LaneHibernateVTable, gpa: Allocator, lane_id: u32) !format.FreezeResult {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const state = try self.evict_lane(self.ctx, lane_id, arena.allocator());
        return format.freeze(gpa, state);
    }

    /// Restores a `.tfsnap` container into a live lane, refusing digest or contract mismatches fail-closed.
    pub fn thawLane(
        self: LaneHibernateVTable,
        gpa: Allocator,
        lane_id: u32,
        tfsnap_bytes: []const u8,
        expected_model: ?[32]u8,
    ) !format.ThawedSession {
        var thawed = try format.thaw(gpa, tfsnap_bytes, expected_model, self.contract_digest(self.ctx));
        errdefer thawed.deinit();
        const view = thawed.view();
        try self.restore_lane(self.ctx, lane_id, &view);
        return thawed;
    }
};
