//! Prompt-cache states on disk (Imprint): a learned harness state outlives the server and serves later fresh sessions.
const std = @import("std");
const platform = @import("sys");
const retry = @import("prompt_imprint_retry.zig");
const Allocator = std.mem.Allocator;

/// One state on disk: the tokens it read (position plus lookahead), the chunk starts below it, and its bytes.
pub const Meta = struct { key: u64, at: u32, tokens: []u32, starts: []u32, bytes: u64, used: u64 = 0 };

const MAGIC: u32 = 0x494d5052; // "IMPR"
const VERSION: u32 = 2;
const HEAD = 9; // a record's words before its tokens: magic, version, key (2), at, token and start counts, bytes (2)

var staging_serial: std.atomic.Value(u64) = .init(0);

/// Open a unique private sibling for an atomic rename; a planted link is only a collision.
fn stage(destination: []const u8, buf: *[1200]u8) !struct { fd: c_int, path: [:0]const u8 } {
    for (0..32) |_| {
        const tmp = std.fmt.bufPrintSentinel(buf, "{s}.tmp.{d}.{d}", .{ destination, platform.c.getpid(), staging_serial.fetchAdd(1, .monotonic) }, 0) catch return error.ImprintWrite;
        const fd = platform.c.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0o600));
        if (fd >= 0) return .{ .fd = fd, .path = tmp };
        if (platform.c.errno(fd) == .EXIST) continue;
        return error.ImprintWrite;
    }
    return error.ImprintWrite;
}
pub const Imprint = struct {
    gpa: Allocator,
    root: []u8,
    dir: [:0]u8, // root/<identity>: the index, the last-open stamp and each state's files (the family's)
    cap: u64, // bytes of learned states this identity's directory keeps (reclaim_others: the root's, every identity together)
    admission: @import("lanes").learned_disk.Admission = .{},
    reclaim_others: bool = false, // TENSORFOLD_LEARN_RECLAIM_OTHERS: sibling identities count against cap and are swept for room
    others: u64 = 0, // bytes other identities under `root` still hold (reclaim_others only)
    metas: std.ArrayList(Meta) = .empty,
    keys: std.AutoHashMapUnmanaged(u64, usize) = .empty, // each meta's key to its place in `metas`, kept in step
    clock: u64 = 0, // a meta's `used`: the clock at its last write or read
    index_end: u64 = 0,
    lease: ?platform.folder_lock.Lease = null, // this identity's lock while this server learns, indexes or sweeps it

    /// The states learned under `identity` in `root` (made when missing).
    pub fn open(gpa: Allocator, root: []const u8, identity: u64, cap: u64) !Imprint {
        return openReclaiming(gpa, root, identity, cap, false);
    }

    /// As `open`, with `reclaim` choosing whether sibling identities count against `cap` and are swept for room.
    pub fn openReclaiming(gpa: Allocator, root: []const u8, identity: u64, cap: u64, reclaim: bool) !Imprint {
        return openWithin(gpa, root, identity, cap, @import("lanes").learned_dirs.open_wait_ms, reclaim);
    }

    /// As `open`, waiting at most `wait_ms` for another server's learn on this identity (LearnedBusy past it).
    pub fn openWithin(gpa: Allocator, root: []const u8, identity: u64, cap: u64, wait_ms: u64, reclaim: bool) !Imprint {
        var dir_buf: [1100]u8 = undefined;
        const where = std.fmt.bufPrint(&dir_buf, "{s}/{x:0>16}", .{ root, identity }) catch root;
        return openLocked(gpa, root, identity, cap, wait_ms, reclaim) catch |err| {
            if (!@import("builtin").is_test) std.log.err("--learn: the learned prompt states in {s} cannot be opened ({s}); its files are kept: move that directory away, or serve without --learn", .{ where, refusal(err) });
            return err;
        };
    }

    fn openLocked(gpa: Allocator, root: []const u8, identity: u64, cap: u64, wait_ms: u64, reclaim: bool) !Imprint {
        var m: Imprint = paths: {
            const r = try gpa.dupe(u8, root);
            errdefer gpa.free(r);
            const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/{x:0>16}", .{ root, identity }, 0);
            errdefer gpa.free(dir);
            try makePath(gpa, dir);
            break :paths .{ .gpa = gpa, .root = r, .dir = dir, .cap = cap, .reclaim_others = reclaim };
        };
        errdefer m.deinit();
        m.lease = @import("lanes").learned_dirs.lockForOpen(m.dir, wait_ms) catch |err| return if (err == error.LearnedBusy) error.LearnedBusy else error.ImprintRead;
        const lease = platform.folder_lock.hold(gpa, root, true) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.ImprintRead,
        };
        defer lease.release();
        @import("lanes").learned_dirs.cleanupParts(root, m.dir) catch return error.ImprintRead;
        try m.load();
        try @import("lanes").learned_dirs.removeUnindexed(gpa, m.dir, m.metas.items);
        m.stamp();
        m.others = if (reclaim) @import("lanes").learned_dirs.totalOthers(root, m.dir) catch return error.ImprintRead else 0;
        m.unlock(); // before the copy returns: an error before here unlocks through deinit
        return m;
    }

    /// Holds this identity's lock, waiting for another server's learn; false when this Imprint already held it.
    pub fn hold(m: *Imprint) !bool {
        if (m.lease != null) return false;
        m.lease = (try @import("lanes").learned_dirs.lockIdentity(m.dir, true)).?;
        return true;
    }

    /// The lock without waiting, for the engine thread: `busy` while another server learns (this learn is skipped).
    pub fn tryHold(m: *Imprint) enum { busy, took, held } {
        if (m.lease != null) return .held;
        m.lease = (@import("lanes").learned_dirs.lockIdentity(m.dir, false) catch return .busy) orelse return .busy;
        return .took;
    }

    pub fn unlock(m: *Imprint) void {
        if (m.lease) |l| l.release();
        m.lease = null;
    }

    pub fn deinit(m: *Imprint) void {
        m.unlock();
        for (m.metas.items) |x| free(m.gpa, x);
        m.metas.deinit(m.gpa);
        m.keys.deinit(m.gpa);
        m.gpa.free(m.dir);
        m.gpa.free(m.root);
    }

    fn free(gpa: Allocator, x: Meta) void {
        gpa.free(x.tokens);
        gpa.free(x.starts);
    }

    pub fn keyOf(tokens: []const u32) u64 {
        return std.hash.Wyhash.hash(0x1e47, std.mem.sliceAsBytes(tokens));
    }

    fn find(m: *const Imprint, key: u64) ?usize {
        return m.keys.get(key);
    }

    pub fn has(m: *const Imprint, key: u64) bool {
        return m.find(key) != null;
    }

    /// The bytes of every state learned under this identity.
    pub fn total(m: *const Imprint) u64 {
        var n: u64 = 0;
        for (m.metas.items) |x| n += x.bytes;
        return n;
    }

    /// Reserve the current index's size too: LRU eviction rewrites it through a temporary file.
    pub fn indexScratchBytes(m: *const Imprint) !u64 {
        var path: [1100]u8 = undefined;
        const fd = platform.c.open(try std.fmt.bufPrintSentinel(&path, "{s}/index", .{m.dir}, 0), .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
        if (fd < 0) return if (platform.c.errno(fd) == .NOENT) 0 else error.ImprintRead;
        defer _ = platform.c.close(fd);
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        if (end < 0) return error.ImprintRead;
        return @intCast(end);
    }

    /// Whether `bytes` more fit under the cap; reclaim_others frees other identities first, least recently opened.
    pub fn fits(m: *Imprint, bytes: u64) bool {
        if (!m.reclaim_others) return m.total() + bytes <= m.cap;
        if (m.others + m.total() + bytes > m.cap) m.others = sweep(m.gpa, m.root, m.dir, m.cap -| (m.total() + bytes));
        return m.others + m.total() + bytes <= m.cap;
    }

    /// The least recently used state learned here: the next to go when the cap needs room.
    pub fn victim(m: *const Imprint) ?u64 {
        var out: ?*const Meta = null;
        for (m.metas.items) |*x| if (out == null or x.used < out.?.used) {
            out = x;
        };
        return if (out) |x| x.key else null;
    }

    /// The longest learned state `prompt` resumes: its tokens a prefix, a row left, `starts` below it the prompt's own.
    pub fn best(m: *const Imprint, prompt: []const u32, starts: []const u32, planned: bool, longer_than: u32) ?*const Meta {
        var out: ?*const Meta = null;
        for (m.metas.items) |*x| {
            if (x.at <= longer_than or x.tokens.len > prompt.len or x.at >= prompt.len) continue;
            if (out != null and x.at <= out.?.at) continue;
            if (!std.mem.eql(u32, prompt[0..x.tokens.len], x.tokens)) continue;
            if (planned and !sameBelow(starts, x.starts, x.at)) continue;
            out = x;
        }
        return out;
    }

    /// State `key` was read: the most recently used now.
    pub fn touch(m: *Imprint, key: u64) void {
        const i = m.find(key) orelse return;
        m.clock += 1;
        m.metas.items[i].used = m.clock;
    }

    pub fn pendingWrite(m: *const Imprint) !?u64 {
        var buf: [1100]u8 = undefined;
        const fd = platform.c.open(try std.fmt.bufPrintSentinel(&buf, "{s}/pending", .{m.dir}, 0), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) return if (platform.c.errno(fd) == .NOENT) null else error.ImprintRead;
        defer _ = platform.c.close(fd);
        if (platform.c.lseek(fd, 0, platform.c.SEEK.END) != 48) return error.ImprintRead;
        var data: [48]u8 = undefined;
        if (!readAt(fd, &data, 0)) return error.ImprintRead;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(data[0..16], &digest, .{});
        if (!std.mem.eql(u8, &digest, data[16..]) or std.mem.readInt(u64, data[0..8], .little) != 0x494d5052494e5431) return error.ImprintRead;
        return std.mem.readInt(u64, data[8..16], .little);
    }
    pub fn beginWrite(m: *const Imprint, key: u64) !void {
        if (try m.pendingWrite() != null) return error.ImprintPending;
        var buf: [1200]u8 = undefined;
        var dest: [1100]u8 = undefined;
        const final = try std.fmt.bufPrintSentinel(&dest, "{s}/pending", .{m.dir}, 0);
        const staged = try stage(final, &buf);
        const fd = staged.fd;
        const tmp = staged.path;
        errdefer _ = platform.c.unlink(tmp);
        {
            defer _ = platform.c.close(fd);
            var data: [48]u8 = undefined;
            std.mem.writeInt(u64, data[0..8], 0x494d5052494e5431, .little);
            std.mem.writeInt(u64, data[8..16], key, .little);
            std.crypto.hash.sha2.Sha256.hash(data[0..16], data[16..48], .{});
            try writeAll(fd, &data);
            if (platform.c.fsync(fd) != 0) return error.ImprintWrite;
        }
        if (platform.c.rename(tmp, final) != 0) return error.ImprintWrite;
        platform.atomic_file.syncParent(final) catch return error.ImprintWrite;
    }
    pub fn clearPending(m: *const Imprint) !void {
        var buf: [1100]u8 = undefined;
        try @import("lanes").learned_dirs.unlink(try std.fmt.bufPrintSentinel(&buf, "{s}/pending", .{m.dir}, 0));
    }
    /// Record a state its family has written (`bytes` on this Mac): an index record, fsynced, then the entry.
    pub fn add(m: *Imprint, key: u64, at: u32, tokens: []const u32, starts: []const u32, bytes: u64) !void {
        if (tokens.len > 1 << 22 or at == 0 or at > tokens.len or key != keyOf(tokens) or !ordered(starts)) return error.ImprintWrite;
        if (m.has(key)) return;
        const took = m.hold() catch return error.ImprintWrite;
        defer if (took) m.unlock();
        const below = cut(starts, at);
        var path: [1100]u8 = undefined;
        const fd = platform.c.open(try std.fmt.bufPrintSentinel(&path, "{s}/index", .{m.dir}, 0), .{ .ACCMODE = .RDWR, .APPEND = true, .CREAT = true, .NOFOLLOW = true, .NONBLOCK = true }, @as(platform.c.mode_t, 0o600));
        if (fd < 0) return error.ImprintWrite;
        defer _ = platform.c.close(fd);
        _ = indexSize(fd) catch return error.ImprintWrite;
        var end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        if (end < 0) return error.ImprintWrite;
        if (end != m.index_end) {
            try m.reload(fd);
            if (m.has(key)) return;
            end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
            if (end < 0 or end != m.index_end) return error.ImprintWrite;
        }
        const t = try m.gpa.dupe(u32, tokens);
        errdefer m.gpa.free(t);
        const s = try m.gpa.dupe(u32, below);
        errdefer m.gpa.free(s);
        try m.metas.ensureUnusedCapacity(m.gpa, 1);
        try m.keys.ensureUnusedCapacity(m.gpa, 1);
        errdefer {
            if (platform.c.ftruncate(fd, end) == 0) _ = platform.c.fsync(fd);
        }
        try record(fd, key, at, tokens, below, bytes);
        if (platform.c.fsync(fd) != 0) return error.ImprintWrite;
        platform.atomic_file.syncParent(try std.fmt.bufPrintSentinel(&path, "{s}/index", .{m.dir}, 0)) catch return error.ImprintWrite;
        m.index_end = @as(u64, @intCast(end)) + HEAD * 4 + 4 * (tokens.len + below.len);
        m.clock += 1;
        m.keys.putAssumeCapacityNoClobber(key, m.metas.items.len);
        m.metas.appendAssumeCapacity(.{ .key = key, .at = at, .tokens = t, .starts = s, .bytes = bytes, .used = m.clock });
    }

    /// Forget state `key`: the index is rewritten without it (its family removes the files).
    pub fn remove(m: *Imprint, key: u64) !void {
        const took = m.hold() catch return error.ImprintWrite;
        defer if (took) m.unlock();
        var path: [1100]u8 = undefined;
        const final = try std.fmt.bufPrintSentinel(&path, "{s}/index", .{m.dir}, 0);
        const current = platform.c.open(final, .{ .ACCMODE = .RDWR, .NOFOLLOW = true, .NONBLOCK = true }, @as(platform.c.mode_t, 0));
        if (current < 0) {
            if (platform.c.errno(current) != .NOENT) return error.ImprintWrite;
            for (m.metas.items) |x| free(m.gpa, x);
            m.metas.clearRetainingCapacity();
            m.keys.clearRetainingCapacity();
            m.index_end = 0;
            return;
        }
        defer _ = platform.c.close(current);
        m.reload(current) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => return error.ImprintWrite,
        };
        const i = m.find(key) orelse return;
        var part: [1200]u8 = undefined;
        const staged = try stage(final, &part);
        const fd = staged.fd;
        const tmp = staged.path;
        errdefer _ = platform.c.unlink(tmp);
        {
            defer _ = platform.c.close(fd);
            for (m.metas.items, 0..) |x, j| if (j != i) try record(fd, x.key, x.at, x.tokens, x.starts, x.bytes);
            if (platform.c.fsync(fd) != 0) return error.ImprintWrite;
        }
        if (platform.c.rename(tmp, final) != 0) return error.ImprintWrite;
        free(m.gpa, m.metas.orderedRemove(i));
        _ = m.keys.remove(key);
        m.index_end = 0;
        for (m.metas.items, 0..) |x, j| {
            m.index_end += HEAD * 4 + 4 * (x.tokens.len + x.starts.len);
            if (j >= i) m.keys.getPtr(x.key).?.* = j;
        }
        platform.atomic_file.syncParent(final) catch return error.ImprintWrite;
    }

    /// Keep a valid prefix across torn or invalid suffixes; unknown versions and I/O errors refuse learning.
    fn load(m: *Imprint) !void {
        var path: [1100]u8 = undefined;
        const fd = platform.c.open(try std.fmt.bufPrintSentinel(&path, "{s}/index", .{m.dir}, 0), .{ .ACCMODE = .RDWR, .NOFOLLOW = true, .NONBLOCK = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) return if (platform.c.errno(fd) == .NOENT) {} else error.ImprintRead;
        defer _ = platform.c.close(fd);
        try m.readIndex(fd);
    }

    fn reload(m: *Imprint, fd: c_int) !void {
        var fresh: Imprint = .{ .gpa = m.gpa, .root = m.root, .dir = m.dir, .cap = m.cap, .reclaim_others = m.reclaim_others };
        defer {
            for (fresh.metas.items) |x| free(m.gpa, x);
            fresh.metas.deinit(m.gpa);
            fresh.keys.deinit(m.gpa);
        }
        try fresh.readIndex(fd);
        for (fresh.metas.items) |*x| {
            if (m.find(x.key)) |i| x.used = m.metas.items[i].used else {
                m.clock += 1;
                x.used = m.clock;
            }
        }
        std.mem.swap(std.ArrayList(Meta), &m.metas, &fresh.metas);
        std.mem.swap(@TypeOf(m.keys), &m.keys, &fresh.keys);
        m.index_end = fresh.index_end;
    }

    fn torn(m: *Imprint, fd: c_int, whole: u64, observed: u64) !void {
        try repairTail(fd, whole, observed);
        m.index_end = whole;
    }

    fn readIndex(m: *Imprint, fd: c_int) !void {
        const end = try indexSize(fd);
        var off: u64 = 0;
        while (off < end) {
            if (end - off < HEAD * 4) {
                if (end - off >= 8) {
                    var version: [2]u32 = undefined;
                    if (!readAt(fd, std.mem.sliceAsBytes(&version), off)) return error.ImprintRead;
                    if (version[0] == MAGIC and version[1] != VERSION) return error.LearnedIndexVersion;
                }
                return m.torn(fd, off, end);
            }
            var head: [HEAD]u32 = undefined;
            if (!readAt(fd, std.mem.sliceAsBytes(&head), off)) return error.ImprintRead;
            if (head[0] != MAGIC) return m.torn(fd, off, end);
            if (head[1] != VERSION) return error.LearnedIndexVersion;
            const n: usize = head[5];
            const k: usize = head[6];
            if (n > 1 << 22 or k > n or head[4] == 0 or head[4] > n) return m.torn(fd, off, end);
            const at = off + @sizeOf(@TypeOf(head));
            const next = at + 4 * (n + k);
            if (next > end) return m.torn(fd, off, end);
            const t = try m.gpa.alloc(u32, n);
            const s = m.gpa.alloc(u32, k) catch |err| {
                m.gpa.free(t);
                return err;
            };
            const x: Meta = .{ .key = word64(head[2..4]), .at = head[4], .tokens = t, .starts = s, .bytes = word64(head[7..9]) };
            if (!readAt(fd, std.mem.sliceAsBytes(t), at) or !readAt(fd, std.mem.sliceAsBytes(s), at + 4 * n)) {
                free(m.gpa, x);
                return error.ImprintRead;
            }
            if (x.key != keyOf(t) or !ordered(s) or (s.len > 0 and s[s.len - 1] >= x.at)) {
                free(m.gpa, x);
                return m.torn(fd, off, end);
            }
            const seen = m.keys.getOrPut(m.gpa, x.key) catch |err| { // kept so far: a later record of one is dropped
                free(m.gpa, x);
                return err;
            };
            if (seen.found_existing) free(m.gpa, x) else {
                seen.value_ptr.* = m.metas.items.len;
                m.clock += 1;
                var y = x;
                y.used = m.clock;
                m.metas.append(m.gpa, y) catch |err| {
                    _ = m.keys.remove(x.key);
                    free(m.gpa, x);
                    return err;
                };
            }
            off = next;
            m.index_end = off;
        }
    }

    /// This identity was opened: the newest under `root` for the sweep (root/clock counts opens).
    fn stamp(m: *const Imprint) void {
        var path: [1100]u8 = undefined;
        const clock = std.fmt.bufPrintSentinel(&path, "{s}/clock", .{m.root}, 0) catch return;
        const now = readWord(clock) +| 1;
        writeWord(clock, now);
        var used: [1100]u8 = undefined;
        writeWord(std.fmt.bufPrintSentinel(&used, "{s}/used", .{m.dir}, 0) catch return, now);
    }
};

/// Why an open refused, in the words its log line gives.
fn refusal(err: anyerror) []const u8 {
    return switch (err) {
        error.LearnedIndexVersion => "its index was written in another index format version",
        error.LearnedBusy => "another server's learn held it past the open's wait",
        error.ImprintWrite => "its index's torn tail could not be truncated",
        error.ImprintDir => "the directory cannot be made",
        error.ImprintRead => "a file or directory there cannot be read, or is not a regular file or directory",
        else => @errorName(err),
    };
}

fn indexSize(fd: c_int) !u64 {
    if (@import("builtin").os.tag == .linux) {
        const linux = std.os.linux;
        var sx: linux.Statx = undefined;
        if (platform.c.statx(fd, "", linux.AT.EMPTY_PATH, .{ .TYPE = true, .SIZE = true }, &sx) != 0) return error.ImprintRead;
        if (!sx.mask.TYPE or !sx.mask.SIZE or @as(u32, sx.mode) & platform.c.S.IFMT != platform.c.S.IFREG) return error.ImprintRead;
        if (sx.size > @as(u64, std.math.maxInt(i64))) return error.ImprintRead;
        return sx.size;
    } else {
        var stat: platform.c.Stat = undefined;
        if (platform.c.fstat(fd, &stat) != 0 or stat.mode & platform.c.S.IFMT != platform.c.S.IFREG or stat.size < 0) return error.ImprintRead;
        return @intCast(stat.size);
    }
}

fn repairTail(fd: c_int, whole: u64, observed: u64) !void {
    if (platform.c.lseek(fd, 0, platform.c.SEEK.END) != observed) return error.ImprintRead;
    if (platform.c.ftruncate(fd, @intCast(whole)) != 0 or platform.c.fsync(fd) != 0) return error.ImprintWrite;
}

fn ordered(starts: []const u32) bool {
    for (starts, 0..) |at, i| if (i > 0 and at <= starts[i - 1]) return false;
    return true;
}

/// One index record: its head, its tokens, then the chunk starts below its position.
fn record(fd: c_int, key: u64, at: u32, tokens: []const u32, starts: []const u32, bytes: u64) !void {
    const head = [HEAD]u32{ MAGIC, VERSION, @truncate(key), @truncate(key >> 32), at, @intCast(tokens.len), @intCast(starts.len), @truncate(bytes), @truncate(bytes >> 32) };
    try writeAll(fd, std.mem.sliceAsBytes(&head));
    try writeAll(fd, std.mem.sliceAsBytes(tokens));
    try writeAll(fd, std.mem.sliceAsBytes(starts));
}

fn word64(w: []const u32) u64 {
    return @as(u64, w[0]) | @as(u64, w[1]) << 32;
}

/// The chunk starts below `at`.
fn cut(starts: []const u32, at: u32) []const u32 {
    var n: usize = 0;
    while (n < starts.len and starts[n] < at) n += 1;
    return starts[0..n];
}

/// Whether a prompt's chunk starts below `at` are the learned pass's (a planned family's state depends on them).
fn sameBelow(starts: []const u32, learned: []const u32, at: u32) bool {
    return std.mem.eql(u32, cut(starts, at), learned) and std.mem.indexOfScalar(u32, starts, at) != null;
}

/// An identity directory's name: 16 hex digits.
fn identityName(name: []const u8) bool {
    if (name.len != 16) return false;
    for (name) |ch| if (!std.ascii.isHex(ch)) return false;
    return true;
}

/// Other identities' directories (16 hex digits, their files only) deleted, oldest first, down to `room` bytes.
fn sweep(gpa: Allocator, root: []const u8, keep: []const u8, room: u64) u64 {
    const Dir = struct { name: [16]u8, bytes: u64, used: u64 };
    var dirs: std.ArrayList(Dir) = .empty;
    defer dirs.deinit(gpa);
    var buf: [1100]u8 = undefined;
    const d = platform.c.opendir(std.fmt.bufPrintSentinel(&buf, "{s}", .{root}, 0) catch return 0) orelse return 0;
    var held: u64 = 0;
    while (platform.c.readdir(d)) |ent| {
        const name = std.mem.sliceTo(&ent.name, 0);
        if (!identityName(name) or std.mem.endsWith(u8, keep, name)) continue;
        var sub: [1100]u8 = undefined;
        const path = std.fmt.bufPrint(&sub, "{s}/{s}", .{ root, name }) catch continue;
        const used = readWord(std.fmt.bufPrintSentinel(&buf, "{s}/used", .{path}, 0) catch continue);
        const x: Dir = .{ .name = name[0..16].*, .bytes = files(path, false), .used = used };
        held += x.bytes;
        dirs.append(gpa, x) catch break;
    }
    _ = platform.c.closedir(d);
    std.mem.sort(Dir, dirs.items, {}, struct {
        fn older(_: void, a: Dir, b: Dir) bool {
            return a.used < b.used;
        }
    }.older);
    for (dirs.items) |x| {
        if (held <= room) break;
        var sub: [1100]u8 = undefined;
        const path = std.fmt.bufPrintSentinel(&sub, "{s}/{s}", .{ root, &x.name }, 0) catch continue;
        _ = files(path, true);
        @import("lanes").learned_dirs.dropLockFile(path); // a held identity keeps its lock file, so its folder stays
        if (platform.c.rmdir(path) == 0) {
            held -|= x.bytes;
            platform.atomic_file.syncParent(path) catch {};
        }
    }
    return held;
}

/// The bytes of the regular files directly in `dir`, each unlinked when `remove`.
fn files(dir: []const u8, remove: bool) u64 {
    var buf: [1100]u8 = undefined;
    const path = std.fmt.bufPrintSentinel(&buf, "{s}", .{dir}, 0) catch return 0;
    const dir_fd = platform.c.open(path, .{ .ACCMODE = .RDONLY, .DIRECTORY = true, .NOFOLLOW = true, .CLOEXEC = true }, @as(platform.c.mode_t, 0));
    if (dir_fd < 0) return 0;
    const d = platform.c.fdopendir(dir_fd) orelse {
        _ = platform.c.close(dir_fd);
        return 0;
    };
    defer _ = platform.c.closedir(d);
    var n: u64 = 0;
    while (platform.c.readdir(d)) |ent| {
        if (ent.type != platform.c.DT.REG or platform.folder_lock.isLockFile(std.mem.sliceTo(&ent.name, 0))) continue;
        const fd = platform.c.openat(dir_fd, @ptrCast(&ent.name), .{ .ACCMODE = .RDONLY, .NOFOLLOW = true }, @as(platform.c.mode_t, 0));
        if (fd < 0) continue;
        const end = platform.c.lseek(fd, 0, platform.c.SEEK.END);
        _ = platform.c.close(fd);
        if (end > 0) n += @intCast(end);
        if (remove) _ = platform.c.unlinkat(dir_fd, @ptrCast(&ent.name), 0);
    }
    if (remove) _ = platform.c.fsync(dir_fd);
    return n;
}

fn readWord(path: [:0]const u8) u64 {
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return 0;
    defer _ = platform.c.close(fd);
    var w: u64 = 0;
    return if (readAt(fd, std.mem.asBytes(&w), 0)) w else 0;
}

fn writeWord(path: [:0]const u8, w: u64) void {
    var buf: [1200]u8 = undefined;
    const staged = stage(path, &buf) catch return;
    const fd = staged.fd;
    const part = staged.path;
    defer _ = platform.c.close(fd);
    defer _ = platform.c.unlink(part);
    writeAll(fd, std.mem.asBytes(&w)) catch return;
    if (platform.c.fsync(fd) != 0) return;
    if (platform.c.rename(part, path) != 0) return;
    platform.atomic_file.syncParent(path) catch {};
}

pub fn writeAll(fd: c_int, bytes: []const u8) !void {
    var done: usize = 0;
    while (done < bytes.len) {
        const n = platform.c.write(fd, bytes.ptr + done, bytes.len - done);
        if (n <= 0) return error.ImprintWrite;
        done += @intCast(n);
    }
}

pub fn readAt(fd: c_int, dest: []u8, at: u64) bool {
    var done: usize = 0;
    while (done < dest.len) {
        const n = platform.c.pread(fd, dest.ptr + done, dest.len - done, @intCast(at + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

/// This Mac's OS build (sysctl kern.osversion): its Metal compiler can change a kernel's bits.
pub fn osBuild(buf: []u8) []const u8 {
    var n: usize = buf.len;
    if (platform.c.sysctlbyname("kern.osversion", buf.ptr, &n, null, 0) != 0) return "";
    return std.mem.sliceTo(buf[0..n], 0);
}

/// Where learned states live unless --learn-dir says: $HOME/.cache/tensorfold/learned.
pub fn defaultRoot(a: Allocator) ![]const u8 {
    const home = platform.c.getenv("HOME") orelse return error.ImprintDir;
    return std.fmt.allocPrint(a, "{s}/.cache/tensorfold/learned", .{std.mem.span(home)});
}

/// `dir` and its parents (mode 0700).
fn makePath(gpa: Allocator, dir: [:0]const u8) !void {
    const tmp = try gpa.dupeSentinel(u8, dir, 0);
    defer gpa.free(tmp);
    for (tmp[1..], 1..) |ch, i| if (ch == '/') {
        tmp[i] = 0;
        const rc = platform.c.mkdir(tmp.ptr, 0o700);
        try retry.syncCreatedOrRetry(tmp[0..i], rc == 0);
        tmp[i] = '/';
    };
    const rc = platform.c.mkdir(tmp.ptr, 0o700);
    if (rc != 0 and platform.c.errno(rc) != .EXIST) return error.ImprintDir;
    try retry.syncCreatedOrRetry(tmp, rc == 0);
}

/// A learned state's file under `imprint.dir`, read whole into a count (the single-rank reclaim).
pub fn singleReclaim(_: *anyopaque, dir: [:0]const u8, key: u64) !u64 {
    var buf: [1100]u8 = undefined;
    return @import("lanes").learned_dirs.fileBytes(try std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}.bin", .{ dir, key }, 0));
}

/// A learned state's file under `imprint.dir` removed (the cap needs room, or it no longer reads back).
pub fn singleForgetChecked(_: *anyopaque, dir: [:0]const u8, key: u64) !void {
    var buf: [1100]u8 = undefined;
    try @import("lanes").learned_dirs.unlink(try std.fmt.bufPrintSentinel(&buf, "{s}/{x:0>16}.bin", .{ dir, key }, 0));
}

test {
    _ = @import("prompt_imprint_test.zig");
    _ = @import("prompt_imprint_fault_test.zig");
    _ = @import("prompt_imprint_open_test.zig");
    _ = @import("prompt_imprint_keys_test.zig");
    _ = @import("learned_disk.zig");
    _ = @import("learned_index_shared_test.zig");
}

test "a failed tail truncation keeps the bytes and refuses repair" {
    var buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "/tmp/tf-index-repair-{d}", .{platform.c.getpid()}, 0);
    defer _ = platform.c.unlink(path);
    const writer = platform.c.open(path, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(platform.c.mode_t, 0o600));
    if (writer < 0) return error.TestFile;
    {
        defer _ = platform.c.close(writer);
        try writeAll(writer, "record");
    }
    const reader = platform.c.open(path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (reader < 0) return error.TestFile;
    defer _ = platform.c.close(reader);
    try std.testing.expectError(error.ImprintWrite, repairTail(reader, 0, 6));
    try std.testing.expectEqual(@as(i64, 6), platform.c.lseek(reader, 0, platform.c.SEEK.END));
    var actual: [6]u8 = undefined;
    try std.testing.expect(readAt(reader, &actual, 0));
    try std.testing.expectEqualStrings("record", &actual);
}
