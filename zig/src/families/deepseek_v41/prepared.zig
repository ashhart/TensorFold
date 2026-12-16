//! Prepared weight folders (TF_DSV41_PREPARED, _WRITE, _VERIFY): built layer images cached on disk for a fast boot.
const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const named = @import("named.zig");
const pack_mod = @import("pack.zig");
const digests = @import("core").digest_cache;
const Io = std.Io;
const Allocator = std.mem.Allocator;

const magic = "TFDSV41P";
// the image layout; the pack identity's v3 framing moves every key's folder, so old folders are never read
const version: u32 = 2;
const page: u64 = 4096;

/// What the images depend on besides the pack's bytes.
pub const Key = struct {
    rank: u32,
    world: u32,
    o_groups: u32,
    blocks: []const u32,
    dspark: bool,
    /// the checkpoint's weight format; EXL3 keys hash as before
    format: @import("config.zig").Format = .exl3,
    /// the release's resolved cuts (release_shard.zig over the mesh): a slice that moves at the same shape is a new key
    cuts: ?@import("release_shard.zig").Cuts = null,
};

/// The key of rank `rank` of `world`: the checkpoint's format and, for the release, its cuts on the mesh.
pub fn keyFor(c: *const @import("config.zig").Config, rank: u32, world: u32, blocks: []const u32, dspark: bool) !Key {
    const cuts = if (c.format == .release_fp8) try @import("release_shard.zig").Cuts.of(c, rank, world) else null;
    return .{ .rank = rank, .world = world, .o_groups = c.o_groups, .blocks = blocks, .dspark = dspark, .format = c.format, .cuts = cuts };
}

test "a serving key carries the release format and its rank's cuts; EXL3 keys keep the defaults" {
    var c: @import("config.zig").Config = .{};
    const exl3 = try keyFor(&c, 1, 4, &.{ 0, 1 }, false);
    try std.testing.expectEqual(@import("config.zig").Format.exl3, exl3.format);
    try std.testing.expect(exl3.cuts == null);
    c.format = .release_fp8;
    const rel = try keyFor(&c, 1, 4, &.{ 0, 1 }, false);
    try std.testing.expectEqual(@import("config.zig").Format.release_fp8, rel.format);
    try std.testing.expectEqualDeep(try @import("release_shard.zig").Cuts.of(&c, 1, 4), rel.cuts.?);
}

/// The builders' source, so a change to how images are made never reads an old folder.
const sources = [_][]const u8{ @embedFile("named.zig"), @embedFile("plan.zig"), @embedFile("partition.zig"), @embedFile("stage.zig"), @embedFile("pack.zig"), @embedFile("pack_read.zig"), @embedFile("projection.zig"), @embedFile("names.zig"), @embedFile("plan_release.zig"), @embedFile("stage_release.zig"), @embedFile("release_shard.zig"), @import("core").exl3_layout.source_bytes, @import("prepare.zig").source_bytes };

pub const Stats = struct { hits: u32 = 0, misses: u32 = 0, written: u32 = 0, read_bytes: u64 = 0, read_ns: u64 = 0, write_ns: u64 = 0 };

pub const Cache = struct {
    gpa: Allocator,
    io: Io,
    /// ``<dir>/<key>/rank<r>``
    root: []u8,
    write: bool,
    verify: bool,
    /// The pack's content identity the key holds for other owners (``packDigest`` reuses verified digests)
    pack_digest: [32]u8,
    stats: Stats = .{},

    /// The cache TF_DSV41_PREPARED names, or null when unset.
    pub fn fromEnv(gpa: Allocator, io: Io, p: *const pack_mod.Pack, key: Key) !?Cache {
        const dir = (try @import("sys").environment.path("TF_DSV41_PREPARED", @import("sys").environment.Process.get(.{}, "TF_DSV41_PREPARED"))) orelse return null;
        return try open(gpa, io, dir, try packDigest(io, p), key, try @import("sys").environment.read(bool, "TF_DSV41_PREPARED_WRITE", false), try @import("sys").environment.read(bool, "TF_DSV41_PREPARED_VERIFY", false));
    }

    pub fn open(gpa: Allocator, io: Io, dir: []const u8, pack_digest: [32]u8, key: Key, write: bool, verify: bool) !Cache {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update(magic);
        h.update(std.mem.asBytes(&version));
        for (sources) |s| h.update(s);
        h.update(&pack_digest);
        // canon's split is outside `sources`, so the key holds its result
        const own = try @import("partition.zig").outputGroups(key.o_groups, key.rank, key.world);
        h.update(std.mem.asBytes(&[_]u32{ key.rank, key.world, key.o_groups, @intFromBool(key.dspark), @intCast(key.blocks.len), own.lo, own.len }));
        h.update(std.mem.sliceAsBytes(key.blocks));
        if (key.format != .exl3) h.update(@tagName(key.format));
        // the mesh's split is outside `sources` too, so a release key holds its resolved ranges
        if (key.cuts) |c| for ([_]@import("partition.zig").Share{ c.groups, c.width, c.ids, c.vocab }) |r|
            h.update(std.mem.asBytes(&[_]u32{ r.lo, r.len }));
        var d: [32]u8 = undefined;
        h.final(&d);
        const hex = std.fmt.bytesToHex(d, .lower);
        const root = try std.fmt.allocPrint(gpa, "{s}/{s}/rank{d}", .{ dir, &hex, key.rank });
        errdefer gpa.free(root);
        if (write) try Io.Dir.cwd().createDirPath(io, root);
        return .{ .gpa = gpa, .io = io, .root = root, .write = write, .verify = verify, .pack_digest = pack_digest };
    }

    pub fn deinit(c: *Cache) void {
        c.gpa.free(c.root);
    }

    fn path(c: *const Cache, buf: []u8, tag: []const u8, suffix: []const u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}.bin{s}", .{ c.root, tag, suffix });
    }

    /// Asks the kernel to read `<tag>.bin` ahead (POSIX_FADV_WILLNEED); a missing file is ignored, nothing waits.
    pub fn willNeed(c: *const Cache, tag: []const u8) void {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const p = c.path(pbuf[0 .. pbuf.len - 1], tag, "") catch return;
        pbuf[p.len] = 0;
        const linux = std.os.linux;
        const rc = linux.openat(linux.AT.FDCWD, pbuf[0..p.len :0], .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return;
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        _ = linux.fadvise(fd, 0, 0, linux.POSIX_FADV.WILLNEED);
    }

    /// Fills `b` from ``<tag>.bin``: true when read, false when there is no usable file (`b` is then untouched).
    pub fn get(c: *Cache, b: *named.Builder, tag: []const u8, expected: []const named.Named) !bool {
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        const t0 = Io.Clock.awake.now(c.io).toNanoseconds();
        const file = Io.Dir.cwd().openFile(c.io, try c.path(&pbuf, tag, ""), .{}) catch {
            c.stats.misses += 1;
            return false;
        };
        defer file.close(c.io);
        defer @import("core").checkpoint.cache.drop(file);
        const got = readInto(b.gpa, c.io, file, b, c.verify, expected) catch |e| {
            if (!quiet) std.log.warn("dsv41 prepared: {s} unusable ({t}); building it from the pack", .{ pbuf[0 .. c.root.len + tag.len + 5], e });
            c.stats.misses += 1;
            return false;
        };
        c.stats.hits += 1;
        c.stats.read_bytes += got;
        c.stats.read_ns += @intCast(Io.Clock.awake.now(c.io).toNanoseconds() - t0);
        return true;
    }

    /// Writes ``<tag>.bin`` from `b` when writing is on and the file is missing.
    pub fn put(c: *Cache, b: *const named.Builder, tag: []const u8) !void {
        if (!c.write) return;
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        var tbuf: [std.fs.max_path_bytes]u8 = undefined;
        const final_path = try c.path(&pbuf, tag, "");
        const tmp_path = try c.path(&tbuf, tag, ".tmp");
        const t0 = Io.Clock.awake.now(c.io).toNanoseconds();
        const dir = Io.Dir.cwd();
        {
            const file = try dir.createFile(c.io, tmp_path, .{ .truncate = true });
            defer file.close(c.io);
            try writeOut(c.gpa, c.io, file, b);
        }
        try dir.rename(tmp_path, dir, final_path, c.io);
        c.stats.written += 1;
        c.stats.write_ns += @intCast(Io.Clock.awake.now(c.io).toNanoseconds() - t0);
    }
};

/// Content identity through the shared per-file digest cache: names, lengths, verified headers and tensor bytes.
pub fn packDigest(io: Io, p: *const pack_mod.Pack) ![32]u8 {
    const a = p.arena.child_allocator;
    const root = try digests.environmentRoot(a);
    defer if (root) |r| a.free(r);
    return packDigestWithCache(io, p, .{ .root = root }, ShardReader{ .io = io });
}

fn packDigestWithCache(io: Io, p: *const pack_mod.Pack, cache: digests.Cache, reader: anytype) ![32]u8 {
    const a = p.arena.child_allocator;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    h.update("TensorFold dsv41 pack v3");
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var size_buf: [8]u8 = undefined;
    for (p.files.items, 0..) |name, i| {
        const path = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ p.dir, name });
        const result = try cache.get(a, io, path, false, reader);
        if (i < p.handles.items.len) {
            const held = try digests.Key.of(p.handles.items[i], io);
            if (!result.key.equal(held)) return error.CheckpointChanged;
        }
        std.mem.writeInt(u64, &size_buf, @intCast(name.len), .little);
        h.update(&size_buf);
        h.update(name);
        std.mem.writeInt(u64, &size_buf, result.key.size, .little);
        h.update(&size_buf);
        h.update(&result.value.sha256);
    }
    return h.finalResult();
}

const ShardReader = struct {
    io: Io,

    pub fn read(r: @This(), file: Io.File, size: u64) !digests.Value {
        defer @import("core").checkpoint.cache.drop(file);
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        var chunk: [65536]u8 = undefined;
        var off: u64 = 0;
        while (off < size) {
            const want: usize = @intCast(@min(chunk.len, size - off));
            if (try file.readPositionalAll(r.io, chunk[0..want], off) != want) return error.ShortRead;
            h.update(chunk[0..want]);
            off += want;
        }
        return .{ .sha256 = h.finalResult() };
    }
};

/// The pack's content digest: an open cache's, else reuse verified per-file digests here.
pub fn packIdentity(io: Io, p: *const pack_mod.Pack, cache: ?*const Cache) ![32]u8 {
    if (cache) |c| return c.pack_digest;
    return packDigest(io, p);
}

const Entry = extern struct {
    kind: u8,
    rank: u8,
    name_len: u16,
    pad: u32 = 0,
    shape: [4]u64,
    offset: u64,
    len: u64,
    sha256: [32]u8,
};

fn aligned(n: u64) !u64 {
    return (try std.math.add(u64, n, page - 1)) & ~(page - 1);
}

fn writeOut(gpa: Allocator, io: Io, file: Io.File, b: *const named.Builder) !void {
    var head: std.ArrayList(u8) = .empty;
    defer head.deinit(gpa);
    try head.appendSlice(gpa, magic);
    try head.appendSlice(gpa, std.mem.asBytes(&version));
    try head.appendSlice(gpa, std.mem.asBytes(&@as(u32, @intCast(b.out.items.len))));
    var size: u64 = 16;
    for (b.out.items) |n| {
        if (n.name.len > std.math.maxInt(u16)) return error.BadEntry;
        size = try std.math.add(u64, size, try std.math.add(u64, @sizeOf(Entry), n.name.len));
    }
    var at = try aligned(size);
    for (b.out.items) |n| {
        var e: Entry = .{ .kind = @backingInt(n.kind), .rank = n.rank, .name_len = @intCast(n.name.len), .shape = undefined, .offset = at, .len = n.bytes.len, .sha256 = undefined };
        for (&e.shape, n.shape) |*d, s| d.* = s;
        std.crypto.hash.sha2.Sha256.hash(n.bytes, &e.sha256, .{});
        try head.appendSlice(gpa, std.mem.asBytes(&e));
        try head.appendSlice(gpa, n.name);
        at = try aligned(try std.math.add(u64, at, n.bytes.len));
    }
    try file.writePositionalAll(io, head.items, 0);
    var cursor = try aligned(size);
    for (b.out.items) |n| {
        try file.writePositionalAll(io, n.bytes, cursor);
        cursor = try aligned(try std.math.add(u64, cursor, n.bytes.len));
    }
    try file.setLength(io, cursor);
}

/// Reads every tensor of a file into `b` (each into its own buffer); returns payload bytes. On error `b` gets nothing.
fn readInto(gpa: Allocator, io: Io, file: Io.File, b: *named.Builder, verify: bool, expected: []const named.Named) !u64 {
    var fixed: [16]u8 = undefined;
    if (try file.readPositionalAll(io, &fixed, 0) != 16) return error.Truncated;
    if (!std.mem.eql(u8, fixed[0..8], magic)) return error.BadMagic;
    if (std.mem.readInt(u32, fixed[8..12], .little) != version) return error.BadVersion;
    const count = std.mem.readInt(u32, fixed[12..16], .little);
    const total = try file.length(io);
    if (count != expected.len or count > 1_000_000 or total < 16 or count > (total - 16) / (@sizeOf(Entry) + 1)) return error.BadEntry;
    var got: std.ArrayList(named.Named) = .empty;
    errdefer {
        for (got.items) |n| {
            gpa.free(n.name);
            gpa.free(n.bytes);
        }
        got.deinit(gpa);
    }
    var off: u64 = 16;
    var first_payload: u64 = total;
    var payload_end: u64 = 0;
    var bytes: u64 = 0;
    for (0..count) |_| {
        var e: Entry = undefined;
        if (try file.readPositionalAll(io, std.mem.asBytes(&e), off) != @sizeOf(Entry)) return error.Truncated;
        off = std.math.add(u64, off, @sizeOf(Entry)) catch return error.BadEntry;
        const end = std.math.add(u64, e.offset, e.len) catch return error.BadEntry;
        const name_end = std.math.add(u64, off, e.name_len) catch return error.BadEntry;
        if (e.offset < payload_end) return error.BadEntry;
        first_payload = @min(first_payload, e.offset);
        payload_end = end;
        if (name_end > first_payload) return error.BadEntry;
        if (end > total or e.offset % page != 0 or name_end > e.offset or e.name_len == 0 or
            e.rank == 0 or e.rank > 4 or e.pad != 0 or e.kind > @backingInt(named.Kind.u8)) return error.BadEntry;
        var elements: u64 = 1;
        for (e.shape[0..e.rank]) |d| {
            if (d == 0) return error.BadEntry;
            elements = std.math.mul(u64, elements, d) catch return error.BadEntry;
        }
        for (e.shape[e.rank..]) |d| if (d != 1) return error.BadEntry;
        const item_size: u64 = (@as(named.Kind, @fromBackingInt(@intCast(e.kind)))).size();
        if ((std.math.mul(u64, elements, item_size) catch return error.BadEntry) != e.len) return error.BadEntry;
        const name = try gpa.alloc(u8, e.name_len);
        errdefer gpa.free(name);
        if (try file.readPositionalAll(io, name, off) != name.len) return error.Truncated;
        off = name_end;
        const want = expected[got.items.len];
        if (!std.mem.eql(u8, name, want.name) or e.kind != @backingInt(want.kind) or e.rank != want.rank) return error.BadEntry;
        for (e.shape, want.shape) |stored, planned| if (stored != planned) return error.BadEntry;
        for (got.items) |prior| {
            if (std.mem.eql(u8, name, prior.name)) return error.BadEntry;
        }
        const data = try gpa.alignedAlloc(u8, .@"16", e.len);
        errdefer gpa.free(data);
        if (try file.readPositionalAll(io, data, e.offset) != data.len) return error.Truncated;
        if (verify) {
            var sha: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(data, &sha, .{});
            if (!std.mem.eql(u8, &sha, &e.sha256)) return error.DigestMismatch;
        }
        var n: named.Named = .{ .name = name, .kind = @fromBackingInt(@intCast(e.kind)), .shape = undefined, .rank = e.rank, .bytes = data };
        for (&n.shape, e.shape) |*d, s| d.* = @intCast(s);
        bytes = std.math.add(u64, bytes, e.len) catch return error.BadEntry;
        try got.append(gpa, n);
    }
    try b.out.appendSlice(b.gpa, got.items);
    got.deinit(gpa);
    return bytes;
}

test "a layer's images round-trip through its prepared file, and another key misses" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var p = pack_mod.Pack.init(gpa);
    defer p.deinit();
    const key: Key = .{ .rank = 1, .world = 2, .o_groups = 8, .blocks = &.{ 0, 1, 2 }, .dspark = true };
    var c = try Cache.open(gpa, io, root, try packDigest(io, &p), key, true, true);
    defer c.deinit();
    var b: named.Builder = .{ .gpa = gpa, .io = io, .pack = &p };
    defer b.deinit();
    // f32, bf16, f16, i16, then the release's u8 FP8 codes, E2M1 pairs and E8M0 scales (one byte an element)
    const sizes = [_]usize{ 4096, 5000, 16, 2, 4096, 2304, 77 };
    for (sizes, 0..) |n, i| {
        const bytes = try gpa.alignedAlloc(u8, .@"16", n);
        for (bytes, 0..) |*x, j| x.* = @truncate(j *% 31 +% i);
        const kind: named.Kind = if (i < 4) @fromBackingInt(@intCast(i)) else .u8;
        try b.out.append(gpa, .{ .name = try std.fmt.allocPrint(gpa, "L1.t{d}.trellis", .{i}), .kind = kind, .shape = .{ n / kind.size(), 1, 1, 1 }, .rank = 1, .bytes = bytes });
    }
    var miss: named.Builder = .{ .gpa = gpa, .io = io, .pack = &p };
    defer miss.deinit();
    try std.testing.expect(!try c.get(&miss, "L1", b.out.items));
    try c.put(&b, "L1");
    var back: named.Builder = .{ .gpa = gpa, .io = io, .pack = &p };
    defer back.deinit();
    try std.testing.expect(try c.get(&back, "L1", b.out.items));
    try std.testing.expectEqual(b.out.items.len, back.out.items.len);
    for (b.out.items, back.out.items) |x, y| {
        try std.testing.expectEqualStrings(x.name, y.name);
        try std.testing.expectEqual(x.kind, y.kind);
        try std.testing.expectEqual(x.rank, y.rank);
        try std.testing.expectEqualSlices(usize, &x.shape, &y.shape);
        try std.testing.expectEqualSlices(u8, x.bytes, y.bytes);
        try std.testing.expect(std.mem.isAligned(@intFromPtr(y.bytes.ptr), 16));
    }
    try std.testing.expectEqual(@as(u32, 1), c.stats.hits);
    // another rank (or blocks, pack, builder source) is another folder
    var other = try Cache.open(gpa, io, root, try packDigest(io, &p), .{ .rank = 0, .world = 2, .o_groups = 8, .blocks = &.{ 0, 1, 2 }, .dspark = true }, false, false);
    defer other.deinit();
    var none: named.Builder = .{ .gpa = gpa, .io = io, .pack = &p };
    defer none.deinit();
    try std.testing.expect(!try other.get(&none, "L1", b.out.items));
    // a damaged payload is refused with VERIFY and the builder stays empty
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const f = try Io.Dir.cwd().openFile(io, try c.path(&pbuf, "L1", ""), .{ .mode = .read_write });
    try f.writePositionalAll(io, "x", page);
    f.close(io);
    var bad: named.Builder = .{ .gpa = gpa, .io = io, .pack = &p };
    defer bad.deinit();
    try std.testing.expect(!try c.get(&bad, "L1", b.out.items));
    try std.testing.expectEqual(@as(usize, 0), bad.out.items.len);
}

test "real cache separates equal-stat checkpoints by payload and shares identical content" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "a", .default_dir);
    try tmp.dir.createDir(io, "b", .default_dir);
    const image = try pack_mod.image(a, &.{.{ .name = "q", .dtype = "BF16", .shape = &.{1} }});
    defer a.free(image);
    try tmp.dir.writeFile(io, .{ .sub_path = "a/model.safetensors", .data = image });
    image[image.len - 1] ^= 1;
    try tmp.dir.writeFile(io, .{ .sub_path = "b/model.safetensors", .data = image });
    const fa = try tmp.dir.openFile(io, "a/model.safetensors", .{});
    defer fa.close(io);
    const fb = try tmp.dir.openFile(io, "b/model.safetensors", .{ .mode = .read_write });
    defer fb.close(io);
    const stat = try fa.stat(io);
    try fb.setTimestamps(io, .{ .access_timestamp = .unchanged, .modify_timestamp = .{ .new = stat.mtime } });
    try std.testing.expectEqual(stat.size, (try fb.stat(io)).size);
    try std.testing.expectEqual(stat.mtime, (try fb.stat(io)).mtime);
    const dir_a = try tmp.dir.realPathFileAlloc(io, "a", a);
    defer a.free(dir_a);
    const dir_b = try tmp.dir.realPathFileAlloc(io, "b", a);
    defer a.free(dir_b);
    var pa = try pack_mod.Pack.open(a, io, dir_a);
    defer pa.deinit();
    var pb = try pack_mod.Pack.open(a, io, dir_b);
    defer pb.deinit();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const key: Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var ca = try Cache.open(a, io, root, try packDigest(io, &pa), key, true, true);
    defer ca.deinit();
    var cb = try Cache.open(a, io, root, try packDigest(io, &pb), key, true, true);
    defer cb.deinit();
    var original: named.Builder = .{ .gpa = a, .io = io, .pack = &pa };
    defer original.deinit();
    const bytes = try a.alignedAlloc(u8, .@"16", 2);
    @memset(bytes, 1);
    try original.out.append(a, .{ .name = try a.dupe(u8, "q"), .kind = .bf16, .shape = .{ 1, 1, 1, 1 }, .rank = 1, .bytes = bytes });
    try ca.put(&original, "L0");
    var back: named.Builder = .{ .gpa = a, .io = io, .pack = &pb };
    defer back.deinit();
    try std.testing.expect(!try cb.get(&back, "L0", original.out.items));
    try std.testing.expectEqual(@as(usize, 0), back.out.items.len);
    image[image.len - 1] ^= 1;
    try fb.writePositionalAll(io, image, 0);
    var same = try Cache.open(a, io, root, try packDigest(io, &pb), key, false, true);
    defer same.deinit();
    try std.testing.expectEqualStrings(ca.root, same.root);
    try std.testing.expect(try same.get(&back, "L0", original.out.items));
}

test "prepared metadata corruption is a clean miss with no partial publication" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var p = pack_mod.Pack.init(a);
    defer p.deinit();
    const key: Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var c = try Cache.open(a, io, root, @splat(1), key, true, false);
    defer c.deinit();
    var b: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer b.deinit();
    const bytes = try a.alignedAlloc(u8, .@"16", 2);
    @memset(bytes, 7);
    try b.out.append(a, .{ .name = try a.dupe(u8, "q"), .kind = .bf16, .shape = .{ 1, 1, 1, 1 }, .rank = 1, .bytes = bytes });
    for ([_]bool{ false, true }) |verify| {
        c.verify = verify;
        try c.put(&b, "L0");
        var valid: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
        defer valid.deinit();
        try std.testing.expect(try c.get(&valid, "L0", b.out.items));
        for (0..10) |bad_case| {
            try c.put(&b, "L0");
            var buf: [std.fs.max_path_bytes]u8 = undefined;
            const file = try Io.Dir.cwd().openFile(io, try c.path(&buf, "L0", ""), .{ .mode = .read_write });
            defer file.close(io);
            var entry: Entry = undefined;
            _ = try file.readPositionalAll(io, std.mem.asBytes(&entry), 16);
            switch (bad_case) {
                0 => entry.shape[0] = 5120,
                1 => entry.kind = @backingInt(named.Kind.f32),
                2 => entry.offset = std.math.maxInt(u64),
                3 => entry.rank = 0,
                4 => entry.name_len = std.math.maxInt(u16),
                5 => entry.shape[1] = std.math.maxInt(u64),
                7 => {
                    entry.shape[0] = 2;
                    entry.len = 4;
                },
                8 => entry.kind = @backingInt(named.Kind.f16),
                9 => {
                    entry.shape[0] = std.math.maxInt(u64);
                    entry.shape[1] = 2;
                    entry.rank = 2;
                },
                6 => {
                    var count: u32 = std.math.maxInt(u32);
                    try file.writePositionalAll(io, std.mem.asBytes(&count), 12);
                },
                else => unreachable,
            }
            try file.writePositionalAll(io, std.mem.asBytes(&entry), 16);
            var back: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
            defer back.deinit();
            try std.testing.expect(!try c.get(&back, "L0", b.out.items));
            try std.testing.expectEqual(@as(usize, 0), back.out.items.len);
        }
    }
}

test "Pack identity: a boot with the prepared cache reads the pack's bytes once, not again for sessions" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var pack = pack_mod.Pack.init(a);
    defer pack.deinit();
    pack.dir = "/nonexistent-dsv41-pack";
    try pack.files.append(pack.arena.allocator(), "absent.safetensors");
    const key: Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var cache = try Cache.open(a, io, root, @splat(7), key, false, false);
    defer cache.deinit();
    const want: [32]u8 = @splat(7);
    try std.testing.expectEqualSlices(u8, &want, &try packIdentity(io, &pack, &cache));
    try std.testing.expectError(error.FileNotFound, packIdentity(io, &pack, null));
}

test "prepared digest: cold reads every shard and warm reads none" {
    try @import("prepared_digest_test.zig").reuse(packDigestWithCache, ShardReader);
}

test "prepared digest: restored mtime invalidates only the rewritten shard" {
    try @import("prepared_digest_test.zig").invalidate(packDigestWithCache, ShardReader);
}

test "prepared digest: disabled cache rehashes and broken indexes fail closed" {
    try @import("prepared_digest_test.zig").disabled(packDigestWithCache, ShardReader);
}

test "prepared digest: v3 identity moves the folder and images keep their version 2 bytes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    try std.testing.expectEqual(@as(u32, 2), version);
    try @import("prepared_digest_test.zig").identity(packDigestWithCache, ShardReader, sources);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    var p = pack_mod.Pack.init(a);
    defer p.deinit();
    const key: Key = .{ .rank = 0, .world = 1, .o_groups = 1, .blocks = &.{}, .dspark = false };
    var c = try Cache.open(a, io, root, @splat(1), key, true, false);
    defer c.deinit();
    var b: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer b.deinit();
    const bytes = try a.alignedAlloc(u8, .@"16", 2);
    @memset(bytes, 9);
    try b.out.append(a, .{ .name = try a.dupe(u8, "q"), .kind = .bf16, .shape = .{ 1, 1, 1, 1 }, .rank = 1, .bytes = bytes });
    try c.put(&b, "L0");
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const path = try c.path(&pbuf, "L0", "");
    var v: [4]u8 = undefined;
    {
        const f = try Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
        defer f.close(io);
        try std.testing.expectEqual(@as(usize, 4), try f.readPositionalAll(io, &v, 8));
        try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, &v, .little));
        std.mem.writeInt(u32, &v, 3, .little);
        try f.writePositionalAll(io, &v, 8);
    }
    var back: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer back.deinit();
    {
        const f = try Io.Dir.cwd().openFile(io, path, .{});
        defer f.close(io);
        try std.testing.expectError(error.BadVersion, readInto(a, io, f, &back, false, b.out.items));
    }
    try std.testing.expectEqual(@as(usize, 0), back.out.items.len);
    c.verify = false;
    var miss: named.Builder = .{ .gpa = a, .io = io, .pack = &p };
    defer miss.deinit();
    try std.testing.expect(!try c.get(&miss, "L0", b.out.items));
    try std.testing.expectEqual(@as(usize, 0), miss.out.items.len);
}

test "prepared: a release key moves with its resolved cuts, even at the same shape" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var c: @import("config.zig").Config = .{};
    c.format = .release_fp8;
    const cuts = try @import("release_shard.zig").Cuts.of(&c, 1, 4);
    var moved = cuts;
    moved.width.lo += 64;
    const digest: [32]u8 = @splat(7);
    var roots: [3][]const u8 = undefined;
    for ([_]?@import("release_shard.zig").Cuts{ cuts, moved, cuts }, &roots) |k, *r| {
        const key: Key = .{ .rank = 1, .world = 4, .o_groups = 8, .blocks = &.{ 0, 1 }, .dspark = false, .format = .release_fp8, .cuts = k };
        var cache = try Cache.open(gpa, io, "/nonexistent-prepared", digest, key, false, false);
        r.* = try gpa.dupe(u8, cache.root);
        cache.deinit();
    }
    defer for (roots) |r| gpa.free(r);
    try std.testing.expect(!std.mem.eql(u8, roots[0], roots[1]));
    try std.testing.expectEqualStrings(roots[0], roots[2]);
}
