//! A rank's checkpoint for the ranks' agreement: its identity before any weight loads, then every byte as it loads.
const std = @import("std");
const builtin = @import("builtin");
const Sha256 = std.crypto.hash.sha2.Sha256;
const Io = std.Io;
const digest_cache = @import("digest_cache.zig");
const runtime_sha = @import("runtime_sha256.zig");
const index_format = @import("checkpoint_index.zig");
const checkpoint = @import("checkpoint.zig");

/// Before any weight loads: config.json (a split's rank left out), the index, each shard's name, size and header.
pub fn identity(gpa: std.mem.Allocator, io: Io, dir: []const u8) ![32]u8 {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var h = Sha256.init(.{});
    const config = try Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(1 << 26));
    hashValue(&h, try std.json.parseFromSliceLeaky(std.json.Value, a, config, .{}), false);
    for (try shards(a, io, dir, &h)) |name| {
        h.update(name);
        const file = try Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ dir, name }), .{});
        defer file.close(io);
        const size = try file.length(io);
        h.update(std.mem.asBytes(&size));
        h.update(try header(a, io, file, size));
    }
    return h.finalResult();
}

/// The shard names `Content` reads, in name order: the index's, or the one model.safetensors.
pub fn shardNames(a: std.mem.Allocator, io: Io, dir: []const u8) ![]const []const u8 {
    return shards(a, io, dir, null);
}

/// The index's shard names (or the one model.safetensors) in name order, each once; the index text goes into `h`.
fn shards(a: std.mem.Allocator, io: Io, dir: []const u8, h: ?*Sha256) ![]const []const u8 {
    var names: std.ArrayList([]const u8) = .empty;
    const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
    if (Io.Dir.cwd().readFileAlloc(io, index, a, .limited(1 << 26))) |text| {
        if (h) |x| x.update(text);
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
        const map = try index_format.weightMap(root);
        for (map.values()) |v| try names.append(a, v.string);
    } else |err| switch (err) {
        // No index: the loader's own enumeration, every model*.safetensors, so an auxiliary shard cannot hide.
        error.FileNotFound => {
            const files = try checkpoint.shardFiles(a, io, dir);
            defer checkpoint.freeShardFiles(a, files);
            for (files) |path| try names.append(a, try a.dupe(u8, path[dir.len + 1 ..]));
        },
        else => return err,
    }
    std.mem.sort([]const u8, names.items, {}, lessThan);
    var out: std.ArrayList([]const u8) = .empty;
    for (names.items) |n| if (out.items.len == 0 or !std.mem.eql(u8, out.items[out.items.len - 1], n)) try out.append(a, n);
    return out.items;
}

/// A shard's JSON header, checked against its size.
fn header(a: std.mem.Allocator, io: Io, file: Io.File, size: u64) ![]u8 {
    var head: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &head, 0) != 8) return error.BadHeader;
    const n = std.mem.readInt(u64, &head, .little);
    const length = @import("safetensors.zig").headerSize(n, size) catch return error.BadHeader;
    const text = try a.alloc(u8, length);
    if (try file.readPositionalAll(io, text, 8) != text.len) return error.BadHeader;
    return text;
}

/// A JSON value in a fixed form; our split's record (tensorfold_tp) is digested without its rank, which differs.
fn hashValue(h: *Sha256, v: std.json.Value, in_split: bool) void {
    switch (v) {
        .null => h.update("n"),
        .bool => |b| h.update(if (b) "t" else "f"),
        .integer => |i| {
            h.update("i");
            h.update(std.mem.asBytes(&i));
        },
        .float => |f| {
            h.update("d");
            h.update(std.mem.asBytes(&f));
        },
        .number_string, .string => |s| {
            h.update("s");
            h.update(std.mem.asBytes(&s.len));
            h.update(s);
        },
        .array => |x| {
            h.update("[");
            for (x.items) |item| hashValue(h, item, false);
            h.update("]");
        },
        .object => |o| {
            h.update("{");
            for (o.keys(), o.values()) |k, item| {
                if (in_split and std.mem.eql(u8, k, "rank")) continue;
                hashValue(h, .{ .string = k }, false);
                hashValue(h, item, std.mem.eql(u8, k, "tensorfold_tp"));
            }
            h.update("}");
        },
    }
}

/// An expert tensor (routed or shared): a split checkpoint's halves hold different shares of it.
fn expert(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".experts.") != null or std.mem.indexOf(u8, name, ".shared_experts.") != null;
}

fn lessThan(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

/// A byte range of a shard: a non-expert tensor's payload.
const Range = struct { lo: u64, hi: u64 };

fn byLo(_: void, x: Range, y: Range) bool {
    return x.lo < y.lo;
}

/// Every byte of every shard, hashed in a few threads while the weights load (whole: all of it; split: see finish).
pub const Content = struct {
    gpa: std.mem.Allocator,
    io: Io,
    arena: std.heap.ArenaAllocator,
    dir: []const u8,
    split: bool,
    names: []const []const u8,
    cache_root: ?[]const u8 = null,
    keys: []digest_cache.Key,
    errors: []?anyerror,
    hits: std.atomic.Value(usize) = .init(0),
    files: [][32]u8, // each file's sha256, every byte
    plain: [][32]u8, // each file's non-expert tensor bytes (a split's shared part)
    next: std.atomic.Value(usize) = .init(0),
    failed: std.atomic.Value(usize) = .init(std.math.maxInt(usize)),
    stop: std.atomic.Value(bool) = .init(false),
    bytes: std.atomic.Value(u64) = .init(0),
    threads: [max_workers]?std.Thread = @splat(null),
    hash_backend: runtime_sha.Backend,
    t0: Io.Timestamp,
    want: ?[]const digest_cache.Key = null, // a Bound's stamps: each shard hashed is the file stamped before the load

    pub const max_workers = 8;
    const block = 8 << 20;
    pub const Options = struct { serving_threads: usize = 2, storage_workers: usize = max_workers, hash_mode: runtime_sha.Mode = .auto };

    pub fn workerCount(cpus: usize, serving: usize, files: usize, storage: usize) usize {
        return @min(files, max_workers, @max(1, cpus -| serving), @max(1, storage));
    }

    pub fn start(gpa: std.mem.Allocator, io: Io, dir: []const u8, split: bool) !*Content {
        const root = try digest_cache.environmentRoot(gpa);
        defer if (root) |path| gpa.free(path);
        return startWithCache(gpa, io, dir, split, root);
    }

    pub fn startWithCache(gpa: std.mem.Allocator, io: Io, dir: []const u8, split: bool, root: ?[]const u8) !*Content {
        return startWithOptions(gpa, io, dir, split, root, .{});
    }

    pub fn startWithOptions(gpa: std.mem.Allocator, io: Io, dir: []const u8, split: bool, root: ?[]const u8, options: Options) !*Content {
        const backend = try runtime_sha.select(options.hash_mode);
        const c = try gpa.create(Content);
        errdefer gpa.destroy(c);
        c.* = .{ .gpa = gpa, .io = io, .arena = .init(gpa), .dir = undefined, .split = split, .names = undefined, .files = undefined, .plain = undefined, .keys = undefined, .errors = undefined, .hash_backend = backend, .t0 = Io.Clock.awake.now(io) };
        errdefer c.arena.deinit();
        const a = c.arena.allocator();
        c.dir = try a.dupe(u8, dir);
        c.cache_root = if (root) |path| try a.dupe(u8, path) else null;
        c.names = try shards(a, io, dir, null);
        c.files = try a.alloc([32]u8, c.names.len);
        c.plain = try a.alloc([32]u8, c.names.len);
        c.keys = try a.alloc(digest_cache.Key, c.names.len);
        c.errors = try a.alloc(?anyerror, c.names.len);
        @memset(c.errors, null);
        const workers = workerCount(std.Thread.getCpuCount() catch 1, options.serving_threads, c.names.len, options.storage_workers);
        var started: usize = 0;
        for (c.threads[0..workers]) |*thread| {
            thread.* = std.Thread.spawn(.{}, work, .{c}) catch null;
            if (thread.* != null) started += 1;
        }
        if (workers > 0 and started == 0) c.work();
        return c;
    }

    fn work(c: *Content) void {
        const buf = std.heap.page_allocator.alloc(u8, block) catch return c.fail(c.names.len, error.OutOfMemory);
        defer std.heap.page_allocator.free(buf);
        while (!c.stop.load(.acquire)) {
            const i = c.next.fetchAdd(1, .monotonic);
            if (i >= c.names.len) return;
            c.file(i, buf) catch |err| return c.fail(i, err);
        }
    }

    fn fail(c: *Content, i: usize, err: anyerror) void {
        if (i < c.errors.len) c.errors[i] = err;
        _ = c.failed.fetchMin(i, .monotonic);
        c.stop.store(true, .release);
    }

    /// Reuse both the whole-file and shared-tensor digests under the same descriptor identity.
    fn file(c: *Content, i: usize, buf: []u8) !void {
        const path = try std.fs.path.join(c.gpa, &.{ c.dir, c.names[i] });
        defer c.gpa.free(path);
        const Reader = struct {
            owner: *Content,
            buffer: []u8,
            pub fn read(reader: @This(), f: Io.File, size: u64) !digest_cache.Value {
                return reader.owner.read(f, size, reader.buffer);
            }
        };
        const got = try (digest_cache.Cache{ .root = c.cache_root }).get(c.gpa, c.io, path, true, Reader{ .owner = c, .buffer = buf });
        c.files[i] = got.value.sha256;
        c.plain[i] = got.value.shared.?;
        c.keys[i] = got.key;
        if (got.hit) _ = c.hits.fetchAdd(1, .monotonic);
    }

    fn read(c: *Content, f: Io.File, size: u64, buf: []u8) !digest_cache.Value {
        var arena: std.heap.ArenaAllocator = .init(c.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var ranges: std.ArrayList(Range) = .empty;
        const text = try header(a, c.io, f, size);
        const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
        if (root != .object) return error.BadHeader;
        const start_at = 8 + @as(u64, text.len);
        for (root.object.keys(), root.object.values()) |k, t| {
            if (expert(k) or std.mem.eql(u8, k, "__metadata__")) continue;
            const offs = if (t == .object) t.object.get("data_offsets") else null;
            if (offs == null or offs.? != .array or offs.?.array.items.len != 2) return error.BadHeader;
            const pair = offs.?.array.items;
            if (pair[0] != .integer or pair[1] != .integer or pair[0].integer < 0 or pair[1].integer < 0)
                return error.BadHeader;
            const b0: u64 = @intCast(pair[0].integer);
            const b1: u64 = @intCast(pair[1].integer);
            if (b1 < b0 or b1 > size - start_at) return error.BadHeader;
            try ranges.append(a, .{ .lo = start_at + b0, .hi = start_at + b1 });
        }
        std.mem.sort(Range, ranges.items, {}, byLo);
        for (ranges.items, 0..) |range, i| if (i > 0 and range.lo < ranges.items[i - 1].hi) return error.BadHeader;
        var all = runtime_sha.Hash.init(c.hash_backend);
        var part = runtime_sha.Hash.init(c.hash_backend);
        var at: u64 = 0;
        var r: usize = 0;
        while (at < size) {
            if (c.stop.load(.acquire)) return error.Stopped;
            const n = try f.readPositionalAll(c.io, buf[0..@intCast(@min(buf.len, size - at))], at);
            if (n == 0) return error.FileShrank;
            all.update(buf[0..n]);
            const end = at + n;
            while (r < ranges.items.len and ranges.items[r].lo < end) {
                const lo = @max(ranges.items[r].lo, at);
                const hi = @min(ranges.items[r].hi, end);
                if (hi > lo) part.update(buf[@intCast(lo - at)..@intCast(hi - at)]);
                if (ranges.items[r].hi > end) break;
                r += 1;
            }
            drop(f, at, n);
            at = end;
            _ = c.bytes.fetchAdd(n, .monotonic);
        }
        return .{ .sha256 = all.finalResult(), .shared = part.finalResult() };
    }

    /// The pages just read leave the page cache: on unified memory they would take the device's.
    fn drop(f: Io.File, at: u64, n: usize) void {
        @import("checkpoint_drop.zig").range(f, at, n);
    }

    pub fn wait(c: *Content) void {
        for (&c.threads) |*t| if (t.*) |x| {
            x.join();
            t.* = null;
        };
    }

    /// Stops the threads and frees everything (a load that failed first).
    pub fn abandon(c: *Content) void {
        c.stop.store(true, .release);
        c.wait();
        c.arena.deinit();
        c.gpa.destroy(c);
    }

    /// Each file checked against its manifest or blob name; the digest: a whole one's bytes, a split's non-experts.
    pub fn finish(c: *Content) ![32]u8 {
        return (try c.finishWithStats()).digest;
    }

    pub const Stats = struct { digest: [32]u8, bytes_read: u64, cache_hits: usize };

    pub fn finishWithStats(c: *Content) !Stats {
        defer c.abandon();
        c.wait();
        const bad = c.failed.load(.monotonic);
        if (bad != std.math.maxInt(usize)) {
            if (!builtin.is_test) std.log.err("hashing the checkpoint failed at {s}", .{if (bad < c.names.len) c.names[bad] else "a buffer"});
            return if (bad < c.errors.len) c.errors[bad].? else error.OutOfMemory;
        }
        const a = c.arena.allocator();
        for (c.names, c.keys) |name, key| {
            const f = try Io.Dir.cwd().openFile(c.io, try std.fs.path.join(a, &.{ c.dir, name }), .{});
            defer f.close(c.io);
            if (!key.equal(try digest_cache.Key.of(f, c.io))) return error.DigestFileChanged;
        }
        if (c.want) |w| {
            if (w.len != c.keys.len) return error.CheckpointChanged;
            for (w, c.keys) |x, k| if (!x.equal(k)) return error.CheckpointChanged;
        }
        const want = if (c.split) try manifest(a, c.io, c.dir, c.names) else try blobNames(a, c.io, c.dir, c.names);
        for (c.names, c.files, want) |name, got, w| if (w) |x| if (!std.mem.eql(u8, &got, &x)) {
            if (!builtin.is_test) std.log.err("{s}'s bytes differ from its recorded sha256 ({s}): the copy is damaged or another revision", .{ name, if (c.split) "the export manifest" else "its Hugging Face blob name" });
            return error.ShardBytesDiffer;
        };
        var h = Sha256.init(.{});
        for (c.names, c.files, c.plain) |name, all, part| {
            h.update(name);
            h.update(if (c.split) &part else &all);
        }
        const s = @as(f64, @floatFromInt(Io.Clock.awake.now(c.io).toNanoseconds() - c.t0.toNanoseconds())) / 1e9;
        std.log.info("checkpoint digest: {d:.1} GiB read in {d:.1} s, {d}/{d} cached files", .{ @as(f64, @floatFromInt(c.bytes.load(.monotonic))) / (1 << 30), s, c.hits.load(.monotonic), c.names.len });
        return .{ .digest = h.finalResult(), .bytes_read = c.bytes.load(.monotonic), .cache_hits = c.hits.load(.monotonic) };
    }
};

/// A split's export manifest: each file's sha256 (every file must be listed).
fn manifest(a: std.mem.Allocator, io: Io, dir: []const u8, names: []const []const u8) ![]?[32]u8 {
    const path = try std.fs.path.join(a, &.{ dir, "tensorfold-export-manifest.json" });
    const text = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(1 << 26)) catch |err| {
        std.log.err("a split checkpoint needs its tensorfold-export-manifest.json to check its expert bytes ({t})", .{err});
        return error.NoManifest;
    };
    const root = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    const files = if (root == .object) root.object.get("files") else null;
    if (files == null or files.? != .object) return error.NoManifest;
    const out = try a.alloc(?[32]u8, names.len);
    for (names, out) |n, *o| {
        const e = files.?.object.get(n) orelse return error.NoManifest;
        const sha = if (e == .object) e.object.get("sha256") else null;
        if (sha == null or sha.? != .string) return error.NoManifest;
        o.* = hex(sha.?.string) orelse return error.NoManifest;
    }
    return out;
}

/// Each file's sha256 from its Hugging Face blob name (a snapshot's links into blobs/), or null.
fn blobNames(a: std.mem.Allocator, io: Io, dir: []const u8, names: []const []const u8) ![]?[32]u8 {
    const out = try a.alloc(?[32]u8, names.len);
    for (names, out) |n, *o| {
        o.* = null;
        const real = Io.Dir.cwd().realPathFileAlloc(io, try std.fs.path.join(a, &.{ dir, n }), a) catch continue;
        const parent = std.fs.path.dirname(real) orelse continue;
        if (std.mem.eql(u8, std.fs.path.basename(parent), "blobs")) o.* = hex(std.fs.path.basename(real));
    }
    return out;
}

fn hex(s: []const u8) ?[32]u8 {
    if (s.len != 64) return null;
    var out: [32]u8 = undefined;
    _ = std.fmt.hexToBytes(&out, s) catch return null;
    return out;
}

/// Metadata identity plus every shard byte, with no folder-name dependency.
pub fn fullIdentity(gpa: std.mem.Allocator, io: Io, dir: []const u8) ![32]u8 {
    const root = try digest_cache.environmentRoot(gpa);
    defer if (root) |path| gpa.free(path);
    return fullWithCache(gpa, io, dir, root);
}

pub fn fullWithCache(gpa: std.mem.Allocator, io: Io, dir: []const u8, root: ?[]const u8) ![32]u8 {
    return full(gpa, io, dir, root, null);
}

/// `fullWithCache`, each shard's bytes hashed under the descriptor `want` gives (in Content's order) when not null.
fn full(gpa: std.mem.Allocator, io: Io, dir: []const u8, root: ?[]const u8, want: ?[]const digest_cache.Key) ![32]u8 {
    const meta = try identity(gpa, io, dir);
    const c = try Content.startWithCache(gpa, io, dir, false, root);
    c.want = want;
    const bytes = try c.finish();
    var h = Sha256.init(.{});
    h.update("TensorFold full checkpoint v1");
    h.update(&meta);
    h.update(&bytes);
    return h.finalResult();
}

/// A hand-off's checkpoint opened before its load: `name` and the load read the same descriptors, not the pathnames.
pub const Bound = struct {
    arena: *std.heap.ArenaAllocator,
    io: Io,
    dir: []const u8,
    entries: []const Entry, // config.json, the index, then each shard in Content's order
    shard_from: usize,

    const Entry = struct { name: []const u8, file: ?Io.File, key: ?digest_cache.Key };

    pub fn stamp(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Bound {
        return stampWithCache(gpa, io, dir, null);
    }

    /// `root` is unread: a cache hit keys on metadata and would name bytes no load read; the parameter serves callers.
    pub fn stampWithCache(gpa: std.mem.Allocator, io: Io, dir: []const u8, root: ?[]const u8) !Bound {
        _ = root;
        const arena = try gpa.create(std.heap.ArenaAllocator);
        arena.* = .init(gpa);
        errdefer {
            arena.deinit();
            gpa.destroy(arena);
        }
        var b: Bound = .{ .arena = arena, .io = io, .dir = undefined, .entries = &.{}, .shard_from = 0 };
        const a = arena.allocator();
        b.dir = try a.dupe(u8, dir);
        const names = try shards(a, io, dir, null);
        const entries = try a.alloc(Bound.Entry, names.len + 2);
        var opened: usize = 0;
        errdefer for (entries[0..opened]) |e| if (e.file) |f| f.close(io);
        entries[0] = try openEntry(a, io, dir, "config.json");
        opened = 1;
        entries[1] = try openEntry(a, io, dir, "model.safetensors.index.json");
        opened = 2;
        b.shard_from = 2;
        for (names, 0..) |shard_name, i| {
            entries[2 + i] = try openEntry(a, io, dir, shard_name);
            opened += 1;
        }
        b.entries = entries;
        return b;
    }

    /// A shard's descriptor, in Content's order: the load must read these bytes rather than reopen the path.
    pub fn shard(b: *const Bound, i: usize) ?Io.File {
        return b.entries[b.shard_from + i].file;
    }

    pub fn shardCount(b: *const Bound) usize {
        return b.entries.len - b.shard_from;
    }

    pub fn readConfig(b: *const Bound, a: std.mem.Allocator) ![]u8 {
        return readHandle(b, a, b.entries[0].file orelse return error.FileNotFound);
    }

    pub fn readIndex(b: *const Bound, a: std.mem.Allocator) !?[]u8 {
        return if (b.entries[1].file) |f| try readHandle(b, a, f) else null;
    }

    pub fn dupShard(b: *const Bound, i: usize) !Io.File {
        const f = b.entries[b.shard_from + i].file orelse return error.FileNotFound;
        if (builtin.os.tag == .windows) {
            const w = std.os.windows;
            const K = struct {
                extern "kernel32" fn GetCurrentProcess() callconv(.winapi) w.HANDLE;
                extern "kernel32" fn DuplicateHandle(src_proc: w.HANDLE, src: w.HANDLE, dst_proc: w.HANDLE, dst: *w.HANDLE, access: u32, inherit: c_int, opts: u32) callconv(.winapi) c_int;
            };
            const cur = K.GetCurrentProcess();
            var dup: w.HANDLE = undefined;
            if (K.DuplicateHandle(cur, f.handle, cur, &dup, 0, 0, w.DUPLICATE_SAME_ACCESS) == 0) return error.Unexpected;
            return .{ .handle = dup, .flags = f.flags };
        }
        const fd = std.c.fcntl(f.handle, std.posix.F.DUPFD_CLOEXEC, @as(c_int, 0));
        if (fd < 0) return error.Unexpected;
        return .{ .handle = @intCast(fd), .flags = f.flags };
    }

    pub fn shardNames(b: *const Bound) ![]const []const u8 {
        const out = try b.arena.allocator().alloc([]const u8, b.entries.len - b.shard_from);
        for (b.entries[b.shard_from..], out) |e, *o| o.* = e.name;
        return out;
    }

    /// The name of the bytes these descriptors read; refuses when a name no longer refers to the file it was opened on.
    pub fn name(b: *const Bound, a: std.mem.Allocator) ![]const u8 {
        try b.referenced();
        const metadata = try b.meta();
        const blobs = try blobNames(a, b.io, b.dir, try b.shardNames());
        var bytes = Sha256.init(.{});
        const buf = try a.alloc(u8, 8 << 20); // one read buffer for every shard, not one per shard
        for (b.entries[b.shard_from..], 0..) |e, i| {
            const f = e.file orelse return error.FileNotFound;
            var one = Sha256.init(.{});
            try hashHandle(b, f, &one, buf);
            const got = one.finalResult();
            if (blobs[i]) |want| if (!std.mem.eql(u8, &got, &want)) return error.ShardBytesDiffer;
            bytes.update(e.name);
            bytes.update(&got);
        }
        try b.referenced();
        var h = Sha256.init(.{});
        h.update("TensorFold full checkpoint v1");
        h.update(&metadata);
        h.update(&bytes.finalResult());
        return std.fmt.allocPrint(a, "checkpoint-{x}", .{h.finalResult()[0..8]});
    }

    /// `identity`'s value, read from the descriptors: config, the index text, then each shard's name, size and header.
    fn meta(b: *const Bound) ![32]u8 {
        const a = b.arena.allocator();
        var h = Sha256.init(.{});
        const config = b.entries[0].file orelse return error.FileNotFound;
        const text = try readHandle(b, a, config);
        hashValue(&h, try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{}), false);
        if (b.entries[1].file) |index| h.update(try readHandle(b, a, index));
        for (b.entries[b.shard_from..]) |e| {
            const f = e.file orelse return error.FileNotFound;
            const size = try f.length(b.io);
            h.update(e.name);
            h.update(std.mem.asBytes(&size));
            h.update(try headerHandle(b, a, f, size));
        }
        return h.finalResult();
    }

    /// Each name still names the file opened under it: same device, inode, size and change time (a write sets it).
    pub fn referenced(b: *const Bound) !void {
        const a = b.arena.allocator();
        for (b.entries) |e| {
            const path = try std.fs.path.join(a, &.{ b.dir, e.name });
            const now = Io.Dir.cwd().openFile(b.io, path, .{}) catch |err| switch (err) {
                error.FileNotFound => {
                    if (e.file == null) continue; // absent when stamped and still absent
                    return error.CheckpointChanged; // the bytes read cannot be named by a folder that lost them
                },
                else => return err,
            };
            defer now.close(b.io);
            const was = e.file orelse return error.CheckpointChanged; // stamped absent, now present
            const x = e.key orelse return error.CheckpointChanged;
            if (!x.equal(try digest_cache.Key.of(was, b.io)) or !x.equal(try digest_cache.Key.of(now, b.io)))
                return error.CheckpointChanged;
        }
    }

    fn close(b: *Bound) void {
        for (b.entries) |e| if (e.file) |f| f.close(b.io);
    }

    pub fn deinit(b: *Bound) void {
        b.close();
        const gpa = b.arena.child_allocator;
        b.arena.deinit();
        gpa.destroy(b.arena);
    }
};

fn readHandle(b: *const Bound, a: std.mem.Allocator, file: Io.File) ![]u8 {
    const size = std.math.cast(usize, try file.length(b.io)) orelse return error.FileTooBig;
    const buf = try a.alloc(u8, size);
    if (try file.readPositionalAll(b.io, buf, 0) != buf.len) return error.BadHeader;
    return buf;
}

/// A shard's JSON header, read from its descriptor and checked against its size.
fn headerHandle(b: *const Bound, a: std.mem.Allocator, file: Io.File, size: u64) ![]u8 {
    var head: [8]u8 = undefined;
    if (try file.readPositionalAll(b.io, &head, 0) != 8) return error.BadHeader;
    const n = std.mem.readInt(u64, &head, .little);
    const length = @import("safetensors.zig").headerSize(n, size) catch return error.BadHeader;
    const text = try a.alloc(u8, length);
    if (try file.readPositionalAll(b.io, text, 8) != text.len) return error.BadHeader;
    return text;
}

fn hashHandle(b: *const Bound, file: Io.File, h: *Sha256, buf: []u8) !void {
    const size = try file.length(b.io);
    var off: u64 = 0;
    while (off < size) {
        const n: usize = @intCast(@min(@as(u64, buf.len), size - off));
        if (try file.readPositionalAll(b.io, buf[0..n], off) != n) return error.BadHeader;
        h.update(buf[0..n]);
        off += n;
    }
}

fn openEntry(a: std.mem.Allocator, io: Io, dir: []const u8, name: []const u8) !Bound.Entry {
    const path = try std.fs.path.join(a, &.{ dir, name });
    const own = try a.dupe(u8, name);
    const file = Io.Dir.cwd().openFile(io, path, .{}) catch |e| return if (e == error.FileNotFound) Bound.Entry{ .name = own, .file = null, .key = null } else e;
    errdefer file.close(io);
    return .{ .name = own, .file = file, .key = try digest_cache.Key.of(file, io) };
}

test {
    _ = @import("checkpoint_identity_test.zig");
    _ = @import("checkpoint_handoff_test.zig");
}
