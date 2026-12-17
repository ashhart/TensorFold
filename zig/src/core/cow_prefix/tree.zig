const std = @import("std");
const pool = @import("pool.zig");

/// Sessions are owning handles: move them or use forkSession, never duplicate them by assignment.
pub const Session = struct {
    owner: ?*Tree,
    revision: pool.Key,
    pages: std.ArrayList(pool.PageId) = .empty,
};

pub const Tree = struct {
    allocator: std.mem.Allocator,
    pool: pool.Pool,

    pub fn init(allocator: std.mem.Allocator, capacity: usize, page_tokens: usize) !Tree {
        return .{ .allocator = allocator, .pool = try pool.Pool.init(allocator, capacity, page_tokens) };
    }

    /// Release every session before destroying its tree; the tree address must stay stable while sessions exist.
    pub fn deinit(self: *Tree) void {
        std.debug.assert(self.pool.stats().logical_pages == 0);
        self.pool.deinit();
        self.* = undefined;
    }

    pub fn newSession(self: *Tree, revision: pool.Key) Session {
        return .{ .owner = self, .revision = revision };
    }

    fn validate(self: *Tree, session: *const Session) !void {
        if (session.owner != self) return error.InvalidSession;
    }

    fn parent(self: *Tree, session: *const Session) !pool.Key {
        try self.validate(session);
        if (session.pages.items.len == 0) return @splat(0);
        const id = session.pages.items[session.pages.items.len - 1];
        try self.pool.ready(id);
        return (try self.pool.info(id)).key orelse error.PartialTail;
    }

    pub const Attachment = struct { page: pool.PageId, reused: bool, needs_zero: bool };

    pub fn appendPage(self: *Tree, session: *Session, tokens: []const u32) !Attachment {
        const previous = try self.parent(session);
        if (tokens.len != self.pool.page_tokens) return error.InvalidGeometry;
        const key = pool.chainKey(previous, session.revision, tokens);
        try session.pages.ensureUnusedCapacity(self.allocator, 1);
        const existing = self.pool.find(key);
        const id = if (existing) |id| blk: {
            try self.pool.retain(id);
            break :blk id;
        } else try self.pool.allocate(tokens, key);
        session.pages.appendAssumeCapacity(id);
        return .{ .page = id, .reused = existing != null, .needs_zero = existing == null };
    }

    pub fn appendTail(self: *Tree, session: *Session, tokens: []const u32) !pool.PageId {
        _ = try self.parent(session);
        if (tokens.len == 0 or tokens.len >= self.pool.page_tokens) return error.InvalidGeometry;
        try session.pages.ensureUnusedCapacity(self.allocator, 1);
        const id = try self.pool.allocate(tokens, null);
        session.pages.appendAssumeCapacity(id);
        return id;
    }

    pub fn forkSession(self: *Tree, source: *const Session) !Session {
        try self.validate(source);
        var result = self.newSession(source.revision);
        errdefer result.pages.deinit(self.allocator);
        try result.pages.ensureTotalCapacity(self.allocator, source.pages.items.len);
        for (source.pages.items) |id| {
            try self.pool.ready(id);
            if ((try self.pool.info(id)).active_refs == std.math.maxInt(u32)) return error.RefcountOverflow;
        }
        for (source.pages.items) |id| {
            self.pool.retain(id) catch unreachable;
            result.pages.appendAssumeCapacity(id);
        }
        return result;
    }

    pub fn forkForWrite(self: *Tree, session: *Session, diverge_offset: usize) !pool.Pool.Write {
        try self.validate(session);
        if (session.pages.items.len == 0) return error.PartialTail;
        const tail = &session.pages.items[session.pages.items.len - 1];
        const result = try self.pool.forkForWrite(tail.*, diverge_offset);
        tail.* = result.page;
        return result;
    }

    pub fn extendTail(self: *Tree, session: *Session, tokens: []const u32) !void {
        try self.validate(session);
        if (session.pages.items.len == 0) return error.PartialTail;
        try self.pool.extendTail(session.pages.items[session.pages.items.len - 1], tokens);
    }

    pub fn sealTail(self: *Tree, session: *Session) !Attachment {
        try self.validate(session);
        const items = session.pages.items;
        if (items.len == 0) return error.PartialTail;
        const id = items[items.len - 1];
        const info = try self.pool.info(id);
        if (info.key != null or info.active_refs != 1 or info.copy_refs != 0) return error.InvalidState;
        const tokens = try self.pool.tokens(id);
        if (tokens.len != self.pool.page_tokens) return error.InvalidGeometry;
        const previous: pool.Key = if (items.len == 1) @splat(0) else (try self.pool.info(items[items.len - 2])).key orelse return error.PartialTail;
        const key = pool.chainKey(previous, session.revision, tokens);
        if (self.pool.find(key)) |existing| {
            try self.pool.retain(existing);
            self.pool.release(id) catch unreachable;
            items[items.len - 1] = existing;
            return .{ .page = existing, .reused = true, .needs_zero = false };
        }
        try self.pool.seal(id, key);
        return .{ .page = id, .reused = false, .needs_zero = false };
    }

    /// Cancel unsubmitted copy plans on release; submitted backend work must finish before releasing a session.
    pub fn releaseSession(self: *Tree, session: *Session) void {
        if (session.owner == null) return;
        std.debug.assert(session.owner == self);
        for (session.pages.items) |id| self.pool.release(id) catch unreachable;
        session.pages.deinit(self.allocator);
        session.* = .{ .owner = null, .revision = session.revision };
    }

    pub fn memoryStats(self: *const Tree) pool.MemoryStats {
        return self.pool.stats();
    }

    pub fn dedupRatio(self: *const Tree) f64 {
        return self.pool.dedupRatio();
    }
};
