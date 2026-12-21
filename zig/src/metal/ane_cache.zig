//! Cross-process persistent macOS ANE compile cache with per-key flock, manifest SHA-256 verification, and LRU.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const fs = @import("ane_cache_fs.zig");
const Allocator = std.mem.Allocator;

pub const cache_version = "tf.ane.v1";
pub const default_max_bytes: u64 = 2 * (1 << 30);
const max_manifest_bytes: usize = 4 << 20;

var tmp_serial: std.atomic.Value(u64) = .init(0);

/// Hardware, OS build, and ANE runtime components bound into every compiled program key.
pub const HostIdentity = struct { hw_model: []const u8, macos_build: []const u8, ane_ver: []const u8 };

/// 64 lowercase hexadecimal characters representing the SHA-256 cache key.
pub const Key = [64]u8;

/// Cache policy and storage limits; all fields default to safe production values.
pub const Config = struct {
    root_dir: ?[]const u8 = null,
    max_bytes: u64 = default_max_bytes,
    confidential: bool = false,
    enabled_override: ?bool = null,
};

pub const LookupStatus = enum { hit, miss, corrupt, disabled };
pub const Outcome = struct { status: LookupStatus, compiled: bool, persisted: bool };

/// Exclusive per-key flock lease held across lookup, compile, and atomic publish.
pub const LockGuard = struct {
    fd: platform.c.fd_t,

    pub fn release(self: LockGuard) void {
        if (comptime builtin.os.tag == .windows) return;
        _ = platform.c.flock(self.fd, platform.c.LOCK.UN);
        _ = platform.c.close(self.fd);
    }
};

/// SHA-256 digest of raw ANE weight blob bytes.
pub fn weightDigest(weights: []const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(weights);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn updateFramed(h: *std.crypto.hash.sha2.Sha256, bytes: []const u8) void {
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, bytes.len, .little);
    h.update(&len_buf);
    h.update(bytes);
}

/// Deterministic SHA-256 key over version, MIL text, weight SHA-256, hardware model, OS build, and ANE version.
pub fn computeKey(mil: []const u8, weights: []const u8, host: HostIdentity) Key {
    const w_sha = weightDigest(weights);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update(cache_version);
    updateFramed(&h, mil);
    h.update(&w_sha);
    updateFramed(&h, host.hw_model);
    updateFramed(&h, host.macos_build);
    updateFramed(&h, host.ane_ver);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}

fn parseEnvEnabled(raw: ?[]const u8) bool {
    const val = raw orelse return true;
    const trimmed = std.mem.trim(u8, val, " \t\r\n");
    if (trimmed.len == 0) return true;
    for ([_][]const u8{ "0", "false", "off", "no" }) |off| {
        if (std.ascii.eqlIgnoreCase(trimmed, off)) return false;
    }
    return true;
}

/// True unless confidential mode is active or TF_ANE_CACHE explicitly opts out.
pub fn isEnabled(cfg: Config) bool {
    if (cfg.confidential or platform.load_policy.isConfined()) return false;
    if (cfg.enabled_override) |ov| return ov;
    return parseEnvEnabled(platform.environment.rawText("TF_ANE_CACHE"));
}

fn validEnvDir(raw: ?[]const u8) ?[]const u8 {
    const text = raw orelse return null;
    if (text.len == 0) return null;
    for (text) |ch| if (ch < 0x20 or ch == 0x7f) return null;
    return text;
}

/// Resolves `${XDG_CACHE_HOME:-~/.cache}/tensorfold/ane-v1` (or `cfg.root_dir`); null when disabled or unavailable.
pub fn resolveRootDir(a: Allocator, cfg: Config) Allocator.Error!?[]u8 {
    if (!isEnabled(cfg)) return null;
    if (cfg.root_dir) |d| return if (validEnvDir(d)) |clean| try a.dupe(u8, clean) else null;
    if (validEnvDir(platform.environment.rawText("XDG_CACHE_HOME"))) |xdg| {
        return try std.fs.path.join(a, &.{ xdg, "tensorfold", "ane-v1" });
    }
    if (validEnvDir(platform.environment.rawText("HOME"))) |home| {
        return try std.fs.path.join(a, &.{ home, ".cache", "tensorfold", "ane-v1" });
    }
    return null;
}

fn lockKeyPath(a: Allocator, root: []const u8, key: *const Key, non_blocking: bool) !LockGuard {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    try fs.ensureDir0700(a, root);
    const locks_dir = try std.fs.path.join(a, &.{ root, "locks" });
    defer a.free(locks_dir);
    try fs.ensureDir0700(a, locks_dir);
    const locks_fd = try fs.openDirNoFollow(a, locks_dir);
    defer _ = platform.c.close(locks_fd);
    const lock_name = try std.fmt.allocPrintSentinel(a, "{s}.lock", .{key[0..]}, 0);
    defer a.free(lock_name);
    const o: platform.c.O = .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true, .NOFOLLOW = true };
    const fd = platform.c.openat(locks_fd, lock_name, o, @as(platform.c.mode_t, 0o600));
    if (fd < 0) return error.CacheLock;
    _ = platform.c.fchmod(fd, 0o600);
    const nb: c_int = if (non_blocking) platform.c.LOCK.NB else 0;
    while (true) {
        const rc = platform.c.flock(fd, platform.c.LOCK.EX | nb);
        if (rc == 0) return .{ .fd = fd };
        const err = platform.c.errno(rc);
        if (err == .INTR) continue;
        _ = platform.c.close(fd);
        return if (err == .AGAIN) error.CacheLockBusy else error.CacheLock;
    }
}

/// Acquires a blocking cross-process `flock(LOCK_EX)` for `key` under `<root>/locks/<key>.lock`.
pub fn acquireKeyLock(a: Allocator, root: []const u8, key: *const Key) !LockGuard {
    return lockKeyPath(a, root, key, false);
}

fn isHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |ch| if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) return false;
    return true;
}

fn touchLruFd(a: Allocator, entry_fd: platform.c.fd_t, now_ns: u64) void {
    var buf: [32]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "{d}\n", .{now_ns}) catch return;
    fs.writeAtSynced(a, entry_fd, ".lru", text, 0o600) catch {};
}

fn readLruStamp(a: Allocator, io: std.Io, entry_dir: []const u8) u64 {
    const entry_fd = fs.openDirNoFollow(a, entry_dir) catch return 0;
    defer _ = platform.c.close(entry_fd);
    if (fs.readAtNoFollow(a, io, entry_fd, ".lru", 64)) |raw| {
        defer a.free(raw);
        if (std.fmt.parseInt(u64, std.mem.trim(u8, raw, " \t\r\n"), 10)) |ts| return ts else |_| {}
    } else |_| {}
    const mpath = std.fs.path.join(a, &.{ entry_dir, "manifest.json" }) catch return 0;
    defer a.free(mpath);
    const st = std.Io.Dir.cwd().statFile(io, mpath, .{}) catch return 0;
    return if (st.mtime.nanoseconds > 0) @intCast(st.mtime.nanoseconds) else 0;
}

const ManifestFile = struct { path: []const u8, size: u64, sha256: [64]u8 };
const ParsedManifest = struct { total_bytes: u64, files: []ManifestFile };

fn parseManifestFiles(a: Allocator, key: *const Key, manifest_bytes: []const u8) !ParsedManifest {
    var parsed = std.json.parseFromSlice(std.json.Value, a, manifest_bytes, .{}) catch return error.CacheCorrupt;
    defer parsed.deinit();
    if (parsed.value != .object) return error.CacheCorrupt;
    const obj = parsed.value.object;
    const schema = obj.get("schema") orelse return error.CacheCorrupt;
    if (schema != .integer or schema.integer != 1) return error.CacheCorrupt;
    const k = obj.get("key") orelse return error.CacheCorrupt;
    if (k != .string or !std.mem.eql(u8, k.string, key[0..])) return error.CacheCorrupt;
    const files_v = obj.get("files") orelse return error.CacheCorrupt;
    if (files_v != .array or files_v.array.items.len == 0) return error.CacheCorrupt;
    var list: std.ArrayList(ManifestFile) = .empty;
    errdefer {
        for (list.items) |f| a.free(f.path);
        list.deinit(a);
    }
    var total: u64 = 0;
    for (files_v.array.items) |item| {
        if (item != .object) return error.CacheCorrupt;
        const pv = item.object.get("path") orelse return error.CacheCorrupt;
        const sv = item.object.get("size") orelse return error.CacheCorrupt;
        const hv = item.object.get("sha256") orelse return error.CacheCorrupt;
        if (pv != .string or !fs.isSafeRelPath(pv.string)) return error.CacheCorrupt;
        if (sv != .integer or sv.integer < 0) return error.CacheCorrupt;
        if (hv != .string or !isHex64(hv.string)) return error.CacheCorrupt;
        var sha: [64]u8 = undefined;
        @memcpy(&sha, hv.string);
        const size: u64 = @intCast(sv.integer);
        total = std.math.add(u64, total, size) catch return error.CacheCorrupt;
        try list.append(a, .{ .path = try a.dupe(u8, pv.string), .size = size, .sha256 = sha });
    }
    return .{ .total_bytes = total, .files = try list.toOwnedSlice(a) };
}

/// Verifies `manifest.json`, enforces `max_bytes`, verifies SHA-256s, and hydrates `dest_dir` via openat.
pub fn verifyAndHydrate(
    a: Allocator,
    io: std.Io,
    root: []const u8,
    key: *const Key,
    dest_dir: []const u8,
    max_bytes: u64,
    now_ns: u64,
) !LookupStatus {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    if (max_bytes == 0) {
        removeEntry(a, io, root, key);
        return .miss;
    }
    const status = try verifyAndHydrateInner(a, io, root, key, dest_dir, max_bytes, now_ns);
    if (status == .over_budget) {
        removeEntry(a, io, root, key);
        return .miss;
    }
    if (status == .hit) {
        evictLru(a, io, root, max_bytes, key);
        return .hit;
    }
    return if (status == .miss) .miss else .corrupt;
}

const HydrateCheck = enum { hit, miss, corrupt, over_budget };

fn verifyAndHydrateInner(
    a: Allocator,
    io: std.Io,
    root: []const u8,
    key: *const Key,
    dest_dir: []const u8,
    max_bytes: u64,
    now_ns: u64,
) !HydrateCheck {
    const entry_dir = try std.fs.path.join(a, &.{ root, key[0..] });
    defer a.free(entry_dir);
    const entry_fd = fs.openDirNoFollow(a, entry_dir) catch |err| switch (err) {
        error.CacheMissing => return .miss,
        else => return .corrupt,
    };
    defer _ = platform.c.close(entry_fd);
    const mbytes = fs.readAtNoFollow(a, io, entry_fd, "manifest.json", max_manifest_bytes) catch return .corrupt;
    defer a.free(mbytes);
    const parsed = parseManifestFiles(a, key, mbytes) catch return .corrupt;
    defer {
        for (parsed.files) |f| a.free(f.path);
        a.free(parsed.files);
    }
    if (parsed.total_bytes > max_bytes) return .over_budget;
    var verified_bytes: u64 = 0;
    for (parsed.files) |f| {
        const got = fs.streamAndHashRel(a, io, entry_fd, f.path, null, false) catch return .corrupt;
        if (got.size != f.size or !std.mem.eql(u8, &got.sha, &f.sha256)) return .corrupt;
        verified_bytes = std.math.add(u64, verified_bytes, got.size) catch return .over_budget;
        if (verified_bytes > max_bytes) return .over_budget;
    }
    try fs.ensureDir0700(a, dest_dir);
    const dest_fd = try fs.openDirNoFollow(a, dest_dir);
    defer _ = platform.c.close(dest_fd);
    for (parsed.files) |f| {
        const copied = try fs.streamAndHashRel(a, io, entry_fd, f.path, dest_fd, false);
        if (copied.size != f.size or !std.mem.eql(u8, &copied.sha, &f.sha256)) return .corrupt;
    }
    touchLruFd(a, entry_fd, now_ns);
    return .hit;
}

fn collectFiles(a: Allocator, io: std.Io, src_dir: []const u8) ![][]u8 {
    var d = try std.Io.Dir.cwd().openDir(io, src_dir, .{ .iterate = true });
    defer d.close(io);
    var walker = try d.walk(a);
    defer walker.deinit();
    var rels: std.ArrayList([]u8) = .empty;
    errdefer {
        for (rels.items) |p| a.free(p);
        rels.deinit(a);
    }
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or entry.basename.len == 0 or entry.basename[0] == '.') continue;
        if (std.mem.eql(u8, entry.path, "manifest.json") or !fs.isSafeRelPath(entry.path)) continue;
        try rels.append(a, try a.dupe(u8, entry.path));
    }
    std.mem.sort([]u8, rels.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lt);
    return rels.toOwnedSlice(a);
}

fn formatManifestJson(a: Allocator, key: *const Key, total_bytes: u64, files: []const ManifestFile) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    try out.writer.print("{{\"schema\":1,\"key\":\"{s}\",\"total_bytes\":{d},\"files\":[", .{ key[0..], total_bytes });
    for (files, 0..) |f, i| {
        if (i > 0) try out.writer.writeByte(',');
        try out.writer.print(
            "{{\"path\":\"{s}\",\"size\":{d},\"sha256\":\"{s}\"}}",
            .{ f.path, f.size, f.sha256[0..] },
        );
    }
    try out.writer.writeAll("]}\n");
    return out.toOwnedSlice();
}

/// Removes a cache entry directory under `<root>/<key>`.
pub fn removeEntry(a: Allocator, io: std.Io, root: []const u8, key: *const Key) void {
    const entry_dir = std.fs.path.join(a, &.{ root, key[0..] }) catch return;
    defer a.free(entry_dir);
    std.Io.Dir.cwd().deleteTree(io, entry_dir) catch {};
}

/// Atomically stages compiled files via dirfd walks, rejects entries exceeding `max_bytes`, and runs LRU.
pub fn storeFromDir(
    a: Allocator,
    io: std.Io,
    root: []const u8,
    key: *const Key,
    src_dir: []const u8,
    max_bytes: u64,
    now_ns: u64,
) !void {
    if (comptime builtin.os.tag == .windows) return error.CacheUnsupported;
    if (max_bytes == 0) return error.CacheEntryTooLarge;
    try fs.ensureDir0700(a, root);
    const src_fd = try fs.openDirNoFollow(a, src_dir);
    defer _ = platform.c.close(src_fd);
    const rels = try collectFiles(a, io, src_dir);
    defer {
        for (rels) |p| a.free(p);
        a.free(rels);
    }
    if (rels.len == 0) return error.CacheEmpty;
    const seq = tmp_serial.fetchAdd(1, .monotonic);
    const tmp_dir = try std.fmt.allocPrint(a, "{s}/{s}.tmp.{d}.{d}", .{ root, key[0..], platform.c.getpid(), seq });
    defer a.free(tmp_dir);
    try fs.ensureDir0700(a, tmp_dir);
    errdefer std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
    const tmp_fd = try fs.openDirNoFollow(a, tmp_dir);
    defer _ = platform.c.close(tmp_fd);

    const mfiles = try a.alloc(ManifestFile, rels.len);
    defer a.free(mfiles);
    var total_bytes: u64 = 0;
    for (rels, 0..) |rel, i| {
        const res = try fs.streamAndHashRel(a, io, src_fd, rel, tmp_fd, true);
        total_bytes = std.math.add(u64, total_bytes, res.size) catch return error.CacheEntryTooLarge;
        if (total_bytes > max_bytes) return error.CacheEntryTooLarge;
        mfiles[i] = .{ .path = rel, .size = res.size, .sha256 = res.sha };
    }
    const manifest_json = try formatManifestJson(a, key, total_bytes, mfiles);
    defer a.free(manifest_json);
    try fs.writeAtSynced(a, tmp_fd, "manifest.json", manifest_json, 0o600);
    touchLruFd(a, tmp_fd, now_ns);
    _ = platform.c.fsync(tmp_fd);

    const final_dir = try std.fs.path.join(a, &.{ root, key[0..] });
    defer a.free(final_dir);
    std.Io.Dir.cwd().deleteTree(io, final_dir) catch {};
    const tmp_z = try a.dupeSentinel(u8, tmp_dir, 0);
    defer a.free(tmp_z);
    const final_z = try a.dupeSentinel(u8, final_dir, 0);
    defer a.free(final_z);
    if (platform.c.rename(tmp_z, final_z) != 0) return error.CacheRename;
    fs.fsyncDir(a, root);
    evictLru(a, io, root, max_bytes, key);
}

const EvictCandidate = struct { key: Key, bytes: u64, stamp: u64 };

fn entryByteSize(a: Allocator, io: std.Io, entry_dir: []const u8) u64 {
    if (fs.openDirNoFollow(a, entry_dir)) |entry_fd| {
        defer _ = platform.c.close(entry_fd);
        if (fs.readAtNoFollow(a, io, entry_fd, "manifest.json", max_manifest_bytes)) |raw| {
            defer a.free(raw);
            if (std.json.parseFromSlice(std.json.Value, a, raw, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) if (parsed.value.object.get("total_bytes")) |tb| {
                    if (tb == .integer and tb.integer >= 0) return @intCast(tb.integer);
                };
            } else |_| {}
        } else |_| {}
    } else |_| {}
    var total: u64 = 0;
    var d = std.Io.Dir.cwd().openDir(io, entry_dir, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var walker = d.walk(a) catch return 0;
    defer walker.deinit();
    while (walker.next(io) catch null) |e| {
        if (e.kind != .file) continue;
        const st = e.dir.statFile(io, e.basename, .{}) catch continue;
        total +|= st.size;
    }
    return total;
}

/// Evicts oldest unused cache entries under `root` until total bytes fit within `max_bytes`, sparing `keep_key`.
pub fn evictLru(a: Allocator, io: std.Io, root: []const u8, max_bytes: u64, keep_key: ?*const Key) void {
    var d = std.Io.Dir.cwd().openDir(io, root, .{ .iterate = true }) catch return;
    defer d.close(io);
    var items: std.ArrayList(EvictCandidate) = .empty;
    defer items.deinit(a);
    var total: u64 = 0;
    var it = d.iterate();
    while (it.next(io) catch null) |entry| {
        if (entry.kind != .directory or !isHex64(entry.name)) continue;
        var k: Key = undefined;
        @memcpy(&k, entry.name);
        const full = std.fs.path.join(a, &.{ root, entry.name }) catch continue;
        defer a.free(full);
        const sz = entryByteSize(a, io, full);
        total +|= sz;
        items.append(a, .{ .key = k, .bytes = sz, .stamp = readLruStamp(a, io, full) }) catch continue;
    }
    if (total <= max_bytes) return;
    std.mem.sort(EvictCandidate, items.items, {}, struct {
        fn lt(_: void, lhs: EvictCandidate, rhs: EvictCandidate) bool {
            return if (lhs.stamp != rhs.stamp) lhs.stamp < rhs.stamp else std.mem.lessThan(u8, &lhs.key, &rhs.key);
        }
    }.lt);
    for (items.items) |cand| {
        if (total <= max_bytes) break;
        if (keep_key) |keep| if (std.mem.eql(u8, &cand.key, keep)) continue;
        const guard = lockKeyPath(a, root, &cand.key, true) catch continue;
        defer guard.release();
        removeEntry(a, io, root, &cand.key);
        total -|= cand.bytes;
    }
}

/// Fail-open cache wrapper: hydrates on verified hit, else compiles ephemerally and publishes atomically.
pub fn runWithCache(
    a: Allocator,
    io: std.Io,
    cfg: Config,
    key: *const Key,
    work_dir: []const u8,
    now_ns: u64,
    ctx: anytype,
    comptime compile_fn: fn (@TypeOf(ctx), []const u8) anyerror!void,
) !Outcome {
    const root_opt = resolveRootDir(a, cfg) catch null;
    defer if (root_opt) |r| a.free(r);
    const root = root_opt orelse {
        try compile_fn(ctx, work_dir);
        return .{ .status = .disabled, .compiled = true, .persisted = false };
    };
    const guard = acquireKeyLock(a, root, key) catch {
        try compile_fn(ctx, work_dir);
        return .{ .status = .miss, .compiled = true, .persisted = false };
    };
    defer guard.release();
    const lookup = verifyAndHydrate(a, io, root, key, work_dir, cfg.max_bytes, now_ns) catch |err| switch (err) {
        error.CacheSymlink => return err,
        else => LookupStatus.corrupt,
    };
    if (lookup == .hit) return .{ .status = .hit, .compiled = false, .persisted = true };
    if (lookup == .corrupt) removeEntry(a, io, root, key);
    try compile_fn(ctx, work_dir);
    const persisted = if (storeFromDir(a, io, root, key, work_dir, cfg.max_bytes, now_ns)) |_| true else |_| false;
    return .{ .status = lookup, .compiled = true, .persisted = persisted };
}

test {
    _ = @import("ane_cache_test.zig");
}
