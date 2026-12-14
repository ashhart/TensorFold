//! TF_X_DRAFT_CACHE: the DFlash2 drafter's affine-4 tables on disk, so a start reads them instead of quantizing again.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;

const magic = "TFXDQ01\n";
/// Bump for entry layout changes; the caller supplies the affine quantizer version.
const layout_version = "x-start draft quant: MLX affine-4 group 64, scale bf16((max-min)/15) RNE, bias bf16(min), nibble round((w-bias)*(1/scale)) clamp 0..15, low first; entry (n u64, k u64, words, scales, biases)";
const block = 16 << 20;
const Header = extern struct { magic: [8]u8, key: [32]u8, entries: u64, payload: u64, blocks: u64 };

fn flag() !bool {
    return @import("sys").environment.read(bool, "TF_X_DRAFT_CACHE", false);
}

/// TF_X_DRAFT_CACHE_DIR when set, else ~/.cache/tensorfold/draft-quant, into `buf` when it does not fit the setting.
fn rootDir(buf: []u8) ![]const u8 {
    const environment = @import("sys").environment;
    if (try environment.path("TF_X_DRAFT_CACHE_DIR", environment.rawText("TF_X_DRAFT_CACHE_DIR"))) |v| return v;
    const home = std.c.getenv("HOME") orelse return error.NoHome;
    return std.fmt.bufPrint(buf, "{s}/.cache/tensorfold/draft-quant", .{std.mem.span(home)});
}

pub fn wordsLen(n: usize, k: usize) usize {
    return n * k / 2;
}
pub fn tableLen(n: usize, k: usize) usize {
    return n * (k / 64) * 2;
}

pub const Cache = struct {
    gpa: std.mem.Allocator,
    path: [:0]u8,
    // reading: the mapped file, the payload after the hashes, the next entry's offset
    map: ?[]align(std.heap.page_size_min) const u8 = null,
    payload: []const u8 = &.{},
    at: usize = 0,
    entries: u64 = 0,
    used: u64 = 0,
    // writing: the entries as they are quantized
    out: ?std.ArrayList(u8) = null,
    written: u64 = 0,
    failed: bool = false,

    pub fn readFile(gpa: std.mem.Allocator, path: [:0]const u8, key: [32]u8) !Cache {
        if (builtin.os.tag != .linux) return error.UnsupportedPlatform;
        const m = try mapVerified(path, key);
        errdefer std.posix.munmap(m.map);
        return .{ .gpa = gpa, .path = try gpa.dupeSentinel(u8, path, 0), .map = m.map, .payload = m.payload, .entries = m.entries };
    }

    pub fn reading(c: *const Cache) bool {
        return c.map != null;
    }

    /// The next entry's three parts when it is for an n-by-k projection, else null (the cache is then dropped).
    pub fn next(c: *Cache, n: usize, k: usize) ?[3][]const u8 {
        if (c.map == null) return null;
        const wl = wordsLen(n, k);
        const tl = tableLen(n, k);
        if (c.used >= c.entries or c.at + 16 + wl + 2 * tl > c.payload.len) return c.miss();
        const en = std.mem.readInt(u64, c.payload[c.at..][0..8], .little);
        const ek = std.mem.readInt(u64, c.payload[c.at + 8 ..][0..8], .little);
        if (en != n or ek != k) return c.miss();
        const base = c.at + 16;
        c.at = base + wl + 2 * tl;
        c.used += 1;
        return .{ c.payload[base..][0..wl], c.payload[base + wl ..][0..tl], c.payload[base + wl + tl ..][0..tl] };
    }

    fn miss(c: *Cache) ?[3][]const u8 {
        // mid-load disagreement: the caller quantizes this and every later projection; nothing is written
        c.failed = true;
        c.unmap();
        return null;
    }

    pub fn record(c: *Cache, n: usize, k: usize, parts: [3][]const u8) void {
        const out = if (c.out) |*o| o else return;
        var nk: [16]u8 = undefined;
        std.mem.writeInt(u64, nk[0..8], n, .little);
        std.mem.writeInt(u64, nk[8..16], k, .little);
        out.appendSlice(c.gpa, &nk) catch return c.drop();
        for (parts) |p| out.appendSlice(c.gpa, p) catch return c.drop();
        c.written += 1;
    }

    fn drop(c: *Cache) void {
        if (c.out) |*o| o.deinit(c.gpa);
        c.out = null;
    }

    fn unmap(c: *Cache) void {
        if (builtin.os.tag == .linux) if (c.map) |m| std.posix.munmap(m);
        c.map = null;
        c.payload = &.{};
    }

    /// After a whole load: a file read to its end is fine; a fresh one is written (tmp, then rename).
    pub fn finish(c: *Cache, key: [32]u8) void {
        if (builtin.os.tag != .linux) return;
        const out = c.out orelse return;
        if (c.failed) return;
        write(c.gpa, c.path, key, c.written, out.items) catch |err| {
            std.log.warn("x-start: drafter quant cache not written to {s}: {s}", .{ c.path, @errorName(err) });
            return;
        };
        std.log.info("x-start: drafter quant cache written: {s} ({d} projections, {d} MiB)", .{ c.path, c.written, out.items.len >> 20 });
    }

    pub fn deinit(c: *Cache) void {
        c.unmap();
        c.drop();
        c.gpa.free(c.path);
    }
};

fn part(h: *std.crypto.hash.sha2.Sha256, bytes: []const u8) void {
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, bytes.len, .little);
    h.update(&len);
    h.update(bytes);
}

/// The cache for the loader-selected checkpoint and shape; off before any identity work when the switch is unset.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, shape: anytype, quantizer_version: u32, key_out: *[32]u8) !?Cache {
    if (builtin.os.tag != .linux or !try flag()) return null;
    return openInner(gpa, io, dir, shape, quantizer_version, key_out, null) catch |err| {
        std.log.warn("x-start: drafter quant cache off for this start: {s}", .{@errorName(err)});
        return null;
    };
}

fn openInner(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, shape: anytype, quantizer_version: u32, key_out: *[32]u8, cache_root: ?[]const u8) !Cache {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    part(&h, layout_version);
    var version: [4]u8 = undefined;
    std.mem.writeInt(u32, &version, quantizer_version, .little);
    part(&h, &version);
    try @import("core").disk_checkpoint_identity.forLoader(&h, gpa, io, dir);
    var sbuf: [512]u8 = undefined;
    part(&h, try std.fmt.bufPrint(&sbuf, "{any}", .{shape}));
    const key = h.finalResult();
    key_out.* = key;
    var root_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}.bin", .{ cache_root orelse try rootDir(&root_buf), std.fmt.bytesToHex(key, .lower) }, 0);
    errdefer gpa.free(path);
    var c: Cache = .{ .gpa = gpa, .path = path };
    if (Cache.readFile(gpa, path, key)) |hit| {
        gpa.free(path);
        return hit;
    } else |_| {}
    c.out = .empty;
    return c;
}

const Mapped = struct { map: []align(std.heap.page_size_min) const u8, payload: []const u8, entries: u64 };

fn mapVerified(path: [:0]const u8, key: [32]u8) !Mapped {
    if (builtin.os.tag != .linux) return error.UnsupportedPlatform;
    const rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return error.NoFile;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    var st: linux.Statx = undefined;
    if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &st)) != .SUCCESS) return error.StatFailed;
    if (st.size < @sizeOf(Header)) return error.Short;
    const map = try std.posix.mmap(null, st.size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    errdefer std.posix.munmap(map);
    const hd: *align(1) const Header = @ptrCast(map.ptr);
    if (!std.mem.eql(u8, &hd.magic, magic) or !std.mem.eql(u8, &hd.key, &key)) return error.NotOurs;
    const blocks = std.math.divCeil(u64, hd.payload, block) catch return error.NotOurs;
    if (blocks != hd.blocks) return error.NotOurs;
    const hashes = std.math.mul(u64, 8, blocks) catch return error.NotOurs;
    const start = std.math.add(u64, @sizeOf(Header), hashes) catch return error.NotOurs;
    const end = std.math.add(u64, start, hd.payload) catch return error.NotOurs;
    if (st.size != end) return error.Truncated;
    const payload = map[start..][0..hd.payload];
    const sums = map[@sizeOf(Header)..][0 .. 8 * blocks];
    if (!verify(payload, sums)) return error.HashMismatch;
    return .{ .map = map, .payload = payload, .entries = hd.entries };
}

fn blockHash(payload: []const u8, i: usize) u64 {
    const from = i * block;
    return std.hash.XxHash3.hash(0, payload[from..@min(payload.len, from + block)]);
}

const Verify = struct {
    payload: []const u8,
    sums: []const u8,
    bad: std.atomic.Value(bool) = .init(false),
    fn run(v: *Verify, from: usize, to: usize) void {
        for (from..to) |i| if (blockHash(v.payload, i) != std.mem.readInt(u64, v.sums[8 * i ..][0..8], .little)) v.bad.store(true, .monotonic);
    }
};

fn verify(payload: []const u8, sums: []const u8) bool {
    const blocks = sums.len / 8;
    var v: Verify = .{ .payload = payload, .sums = sums };
    const cpus = std.Thread.getCpuCount() catch 1;
    const t = @min(@max(cpus, 1), 16, @max(blocks, 1));
    var threads: [16]?std.Thread = @splat(null);
    for (1..t) |i| threads[i] = std.Thread.spawn(.{}, Verify.run, .{ &v, blocks * i / t, blocks * (i + 1) / t }) catch blk: {
        v.run(blocks * i / t, blocks * (i + 1) / t);
        break :blk null;
    };
    v.run(0, blocks / t);
    for (threads[1..t]) |th| if (th) |x| x.join();
    return !v.bad.load(.monotonic);
}

fn write(gpa: std.mem.Allocator, path: [:0]const u8, key: [32]u8, entries: u64, payload: []const u8) !void {
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.BadPath;
    try mkdirs(gpa, path[0..slash]);
    const tmp = try std.fmt.allocPrintSentinel(gpa, "{s}.tmp.{d}", .{ path, linux.getpid() }, 0);
    defer gpa.free(tmp);
    const blocks = std.math.divCeil(u64, payload.len, block) catch unreachable;
    const sums = try gpa.alloc(u8, 8 * blocks);
    defer gpa.free(sums);
    for (0..blocks) |i| std.mem.writeInt(u64, sums[8 * i ..][0..8], blockHash(payload, i), .little);
    const hd: Header = .{ .magic = magic.*, .key = key, .entries = entries, .payload = payload.len, .blocks = blocks };
    const rc = linux.open(tmp, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(rc) != .SUCCESS) return error.CreateFailed;
    const fd: linux.fd_t = @intCast(rc);
    var ok = false;
    defer {
        _ = linux.close(fd);
        if (!ok) _ = linux.unlink(tmp);
    }
    var off: u64 = 0;
    for ([_][]const u8{ std.mem.asBytes(&hd), sums, payload }) |piece| {
        var done: usize = 0;
        while (done < piece.len) {
            const n = linux.pwrite(fd, piece[done..].ptr, @min(piece.len - done, 1 << 30), @intCast(off));
            if (linux.errno(n) != .SUCCESS or n == 0) return error.WriteFailed;
            done += n;
            off += n;
        }
    }
    if (linux.errno(linux.fsync(fd)) != .SUCCESS) return error.SyncFailed;
    if (linux.errno(linux.rename(tmp, path)) != .SUCCESS) return error.RenameFailed;
    ok = true;
}

fn mkdirs(gpa: std.mem.Allocator, dir: []const u8) !void {
    var i: usize = 1;
    while (i <= dir.len) : (i += 1) {
        if (i != dir.len and dir[i] != '/') continue;
        const z = try gpa.dupeSentinel(u8, dir[0..i], 0);
        defer gpa.free(z);
        const rc = linux.mkdir(z, 0o755);
        switch (linux.errno(rc)) {
            .SUCCESS, .EXIST => {},
            else => return error.MkdirFailed,
        }
    }
}

test "drafter quant cache: every checksummed payload block is verified" {
    const t = std.testing;
    const payload = try t.allocator.alloc(u8, block + 13);
    defer t.allocator.free(payload);
    @memset(payload, 0x63);
    var sums: [16]u8 = undefined;
    for (0..2) |i| std.mem.writeInt(u64, sums[i * 8 ..][0..8], blockHash(payload, i), .little);
    try t.expect(verify(payload, &sums));
    payload[payload.len - 1] ^= 1;
    try t.expect(!verify(payload, &sums));
    payload[payload.len - 1] ^= 1;
    sums[0] ^= 1;
    try t.expect(!verify(payload, &sums));
}

test "drafter quant cache: indexed shards invalidate, unused files hit and quantizer versions miss" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    try @import("cuda_draft_quant_cache_test.zig").indexed(openInner);
}

test "drafter quant cache: a nested indexed shard is keyed by its path, not an unused root file of its basename" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    try @import("cuda_draft_quant_cache_test.zig").nested(openInner);
}

test "drafter quant cache: unindexed file and config changes invalidate prepared weights" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    try @import("cuda_draft_quant_cache_test.zig").single(openInner);
}

test "drafter quant cache: default off touches no identity and unavailable identity disables the load cache" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    try @import("cuda_draft_quant_cache_test.zig").boundary(open);
}
