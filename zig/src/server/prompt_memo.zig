//! Complete prepared text prompts by their exact request key: a hit is the full preparation's own result, copied.
const std = @import("std");
const json = @import("json");
const Allocator = std.mem.Allocator;

/// What `prompt.prepare` returns for a text-only prompt, every field a hit must give back.
pub const Result = struct {
    ids: []const u32,
    history_len: usize = 0,
    rewind_len: usize = 0,
    user_end: usize = 0,
    message_starts: []const u32 = &.{},
    reasoning_open_at: u32 = 0,
};

/// Retained bytes across every entry; a result larger than a quarter of it is never kept.
pub const default_budget: usize = 64 << 20;
pub const default_entries: usize = 64;

const Entry = struct {
    hash: u64,
    key: []u8,
    ids: []u32,
    starts: []u32,
    history_len: usize,
    rewind_len: usize,
    user_end: usize,
    reasoning_open_at: u32 = 0,
    used: u64,

    fn bytes(e: Entry) usize {
        return e.key.len + (e.ids.len + e.starts.len) * 4;
    }
};

fn wyhash(key: []const u8) u64 {
    return std.hash.Wyhash.hash(0x70_6d_65_6d, key);
}

pub const Memo = struct {
    gpa: Allocator,
    mutex: std.Io.Mutex = .init,
    entries: std.ArrayList(Entry) = .empty,
    held: usize = 0,
    budget: usize = default_budget,
    most: usize = default_entries,
    tick: u64 = 0,
    enabled: bool = true,
    /// The key's hash: entries whose hashes match still compare every key byte.
    hash: *const fn ([]const u8) u64 = wyhash,
    hits: usize = 0,
    stores: usize = 0,
    /// Every template the text renders with, length-prefixed, kept once per model (`describe`); null: none is cached.
    template: ?[]const u8 = null,
    /// The text whose templates `template` describes: a key from any other text is not cached.
    owner: ?*anyopaque = null,

    /// Keeps `owner`'s complete template set; one that can't be told, can't be copied or reads the clock caches none.
    pub fn describe(m: *Memo, owner: *anyopaque, parts: ?[2][]const u8) void {
        const all = parts orelse return;
        for (all) |part| if (std.mem.indexOf(u8, part, "strftime_now") != null) return;
        var k: Key = .{ .a = m.gpa };
        for (all) |part| k.bytes('t', part) catch {
            k.out.deinit(m.gpa);
            return;
        };
        m.template = k.out.toOwnedSlice(m.gpa) catch {
            k.out.deinit(m.gpa);
            return;
        };
        m.owner = owner;
    }

    pub fn deinit(m: *Memo) void {
        if (m.template) |t| m.gpa.free(t);
        if (m.entries.capacity == 0) return; // never kept anything (a disabled memo has no allocator)
        for (m.entries.items) |e| free(m.gpa, e);
        m.entries.deinit(m.gpa);
        m.* = undefined;
    }

    fn copy(gpa: Allocator, hash: u64, key: []const u8, r: Result) Allocator.Error!Entry {
        const k = try gpa.dupe(u8, key);
        errdefer gpa.free(k);
        const ids = try gpa.dupe(u32, r.ids);
        errdefer gpa.free(ids);
        const starts = try gpa.dupe(u32, r.message_starts);
        return .{ .hash = hash, .key = k, .ids = ids, .starts = starts, .history_len = r.history_len, .rewind_len = r.rewind_len, .user_end = r.user_end, .reasoning_open_at = r.reasoning_open_at, .used = 0 };
    }

    fn free(gpa: Allocator, e: Entry) void {
        gpa.free(e.key);
        gpa.free(e.ids);
        gpa.free(e.starts);
    }

    /// The result kept under exactly `key`, copied into `a` (the request's memory); null when none is kept.
    pub fn get(m: *Memo, io: std.Io, a: Allocator, key: []const u8) Allocator.Error!?Result {
        const h = m.hash(key);
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        for (m.entries.items) |*e| {
            if (e.hash != h or !std.mem.eql(u8, e.key, key)) continue;
            m.tick += 1;
            e.used = m.tick;
            m.hits += 1;
            const ids = try a.dupe(u32, e.ids);
            errdefer a.free(ids);
            const starts = try a.dupe(u32, e.starts);
            return .{ .ids = ids, .history_len = e.history_len, .rewind_len = e.rewind_len, .user_end = e.user_end, .message_starts = starts, .reasoning_open_at = e.reasoning_open_at };
        }
        return null;
    }

    /// Keeps a copy of `r` under `key` within the bounds (oldest use leaves first); a failed allocation keeps nothing.
    pub fn put(m: *Memo, io: std.Io, key: []const u8, r: Result) void {
        const size = key.len + (r.ids.len + r.message_starts.len) * 4;
        if (!m.enabled or size > m.budget / 4 or m.most == 0) return;
        const e = copy(m.gpa, m.hash(key), key, r) catch return;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        for (m.entries.items) |old| if (old.hash == e.hash and std.mem.eql(u8, old.key, e.key)) {
            free(m.gpa, e); // a concurrent request kept the same result first
            return;
        };
        m.entries.ensureUnusedCapacity(m.gpa, 1) catch {
            free(m.gpa, e);
            return;
        };
        while (m.entries.items.len > 0 and (m.held + size > m.budget or m.entries.items.len >= m.most)) {
            var oldest: usize = 0;
            for (m.entries.items, 0..) |x, i| if (x.used < m.entries.items[oldest].used) {
                oldest = i;
            };
            const gone = m.entries.swapRemove(oldest);
            m.held -= gone.bytes();
            free(m.gpa, gone);
        }
        m.tick += 1;
        var kept = e;
        kept.used = m.tick;
        m.entries.appendAssumeCapacity(kept);
        m.held += size;
        m.stores += 1;
    }

    /// Snapshot bytes: magic, version, entry count, then each entry's header, key, ids and message starts.
    const snap_magic: [4]u8 = .{ 'T', 'F', 'P', 'V' };
    /// The unversioned ``TFPM`` layout before it lacked the reasoning boundary: its entries import as misses.
    const snap_version: u32 = 2;
    /// Key, ids and starts lengths (u32), history, rewind and user end (u64), the reasoning boundary (u32).
    const snap_header = 3 * 4 + 3 * 8 + 4;

    comptime {
        // every field a hit gives back is in the snapshot: a new one must be written and read here first
        const want = [_][]const u8{ "ids", "history_len", "rewind_len", "user_end", "message_starts", "reasoning_open_at" };
        const names = @typeInfo(Result).@"struct".field_names;
        if (names.len != want.len) @compileError("prompt memo snapshot: Result fields changed");
        for (names, want) |n, w| if (!std.mem.eql(u8, n, w)) @compileError("prompt memo snapshot: Result field mismatch");
    }

    fn word(out: *std.ArrayList(u8), a: Allocator, comptime T: type, v: T) Allocator.Error!void {
        var buf: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &buf, v, .little);
        try out.appendSlice(a, &buf);
    }

    /// Serializes all kept prompt entries into a caller-owned buffer under the memo mutex.
    pub fn exportSnapshot(m: *Memo, io: std.Io, a: Allocator) Allocator.Error![]u8 {
        if (!m.enabled) return a.alloc(u8, 0);
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        if (m.entries.items.len == 0) return a.alloc(u8, 0);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        try out.appendSlice(a, &snap_magic);
        try word(&out, a, u32, snap_version);
        try word(&out, a, u32, @intCast(m.entries.items.len));
        for (m.entries.items) |e| {
            try word(&out, a, u32, @intCast(e.key.len));
            try word(&out, a, u32, @intCast(e.ids.len));
            try word(&out, a, u32, @intCast(e.starts.len));
            try word(&out, a, u64, @intCast(e.history_len));
            try word(&out, a, u64, @intCast(e.rewind_len));
            try word(&out, a, u64, @intCast(e.user_end));
            try word(&out, a, u32, e.reasoning_open_at);
            try out.appendSlice(a, e.key);
            for (e.ids) |tok| try word(&out, a, u32, tok);
            for (e.starts) |st| try word(&out, a, u32, st);
        }
        return out.toOwnedSlice(a);
    }

    /// Restores entries from a verified snapshot buffer, returning how many entries were imported.
    pub fn importSnapshot(m: *Memo, io: std.Io, data: []const u8) Allocator.Error!usize {
        if (!m.enabled or data.len < 12 or !std.mem.eql(u8, data[0..4], &snap_magic)) return 0;
        // an older snapshot cannot give back each entry's reasoning boundary: every entry is a miss
        if (std.mem.readInt(u32, data[4..8], .little) != snap_version) return 0;
        const count = std.mem.readInt(u32, data[8..12], .little);
        var pos: usize = 12;
        var imported: usize = 0;
        var ids_buf: std.ArrayList(u32) = .empty;
        defer ids_buf.deinit(m.gpa);
        var starts_buf: std.ArrayList(u32) = .empty;
        defer starts_buf.deinit(m.gpa);
        for (0..count) |_| {
            if (data.len - pos < snap_header) break;
            const head = data[pos..][0..snap_header];
            const klen: usize = std.mem.readInt(u32, head[0..4], .little);
            const ilen: usize = std.mem.readInt(u32, head[4..8], .little);
            const slen: usize = std.mem.readInt(u32, head[8..12], .little);
            const history_len = std.math.cast(usize, std.mem.readInt(u64, head[12..20], .little)) orelse break;
            const rewind_len = std.math.cast(usize, std.mem.readInt(u64, head[20..28], .little)) orelse break;
            const user_end = std.math.cast(usize, std.mem.readInt(u64, head[28..36], .little)) orelse break;
            const reasoning_open_at = std.mem.readInt(u32, head[36..40], .little);
            pos += snap_header;
            const payload = std.math.add(usize, klen, std.math.mul(usize, ilen + slen, 4) catch break) catch break;
            if (data.len - pos < payload) break;
            const key = data[pos .. pos + klen];
            pos += klen;
            ids_buf.clearRetainingCapacity();
            try ids_buf.ensureTotalCapacity(m.gpa, ilen);
            for (0..ilen) |_| {
                ids_buf.appendAssumeCapacity(std.mem.readInt(u32, data[pos..][0..4], .little));
                pos += 4;
            }
            starts_buf.clearRetainingCapacity();
            try starts_buf.ensureTotalCapacity(m.gpa, slen);
            for (0..slen) |_| {
                starts_buf.appendAssumeCapacity(std.mem.readInt(u32, data[pos..][0..4], .little));
                pos += 4;
            }
            // a boundary past its own prompt was never one the preparation gave: that entry stays a miss
            if (reasoning_open_at >= ilen and reasoning_open_at != 0) continue;
            m.put(io, key, .{
                .ids = ids_buf.items,
                .history_len = history_len,
                .rewind_len = rewind_len,
                .user_end = user_end,
                .message_starts = starts_buf.items,
                .reasoning_open_at = reasoning_open_at,
            });
            imported += 1;
        }
        return imported;
    }

    /// Drops all kept prompt entries under the memo mutex to reclaim host RAM while parked.
    pub fn clear(m: *Memo, io: std.Io) void {
        if (!m.enabled) return;
        m.mutex.lockUncancelable(io);
        defer m.mutex.unlock(io);
        for (m.entries.items) |e| free(m.gpa, e);
        m.entries.clearRetainingCapacity();
        m.held = 0;
    }
};

/// A key's bytes: each part tagged and length-prefixed, so two different inputs never give the same bytes.
pub const Key = struct {
    a: Allocator,
    out: std.ArrayList(u8) = .empty,

    pub fn bytes(k: *Key, tag: u8, data: []const u8) Allocator.Error!void {
        try k.out.append(k.a, tag);
        try k.int(data.len);
        try k.out.appendSlice(k.a, data);
    }

    pub fn int(k: *Key, n: u64) Allocator.Error!void {
        const little = std.mem.nativeToLittle(u64, n);
        try k.out.appendSlice(k.a, std.mem.asBytes(&little));
    }

    pub fn flag(k: *Key, tag: u8, on: ?bool) Allocator.Error!void {
        try k.out.appendSlice(k.a, &.{ tag, if (on) |b| @as(u8, @intFromBool(b)) else 2 });
    }

    pub fn optional(k: *Key, tag: u8, s: ?[]const u8) Allocator.Error!void {
        if (s) |text| try k.bytes(tag, text) else try k.out.appendSlice(k.a, &.{ tag, 0xff });
    }

    /// A JSON value as it was parsed: every string's raw bytes, ints' text, floats' bits, objects in their order.
    pub fn value(k: *Key, v: json.Value) Allocator.Error!void {
        switch (v) {
            .null => try k.out.append(k.a, 'n'),
            .bool => |b| try k.flag('b', b),
            .int => |t| try k.bytes('i', t),
            .float => |f| {
                try k.out.append(k.a, 'f');
                try k.int(@bitCast(f));
            },
            .string => |s| try k.bytes('s', s),
            .array => |items| {
                try k.out.append(k.a, 'a');
                try k.int(items.len);
                for (items) |item| try k.value(item);
            },
            .object => |o| {
                try k.out.append(k.a, 'o');
                try k.int(o.count());
                for (o.keys(), o.values()) |name, item| {
                    try k.bytes('k', name);
                    try k.value(item);
                }
            },
        }
    }
};
