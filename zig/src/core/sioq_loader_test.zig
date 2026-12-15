//! SiOQ reader tests: hand-built wire images independent of the reader, one refusal table, and the views.

const std = @import("std");
const builtin = @import("builtin");
const sioq = @import("sioq_loader.zig");
const st = @import("safetensors.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const crc32c = std.hash.crc.@"CRC-32/ISCSI";
const meta_name = "__sioq_tensor_meta__";
const magic: u64 = 0x31303030514f4953;
const default_meta = "{\"format\":\"sioq\",\"version\":\"0.9.0\"}";

fn put(comptime T: type, b: []u8, off: usize, v: T) void {
    std.mem.writeInt(T, b[off..][0..@sizeOf(T)], v, .little);
}

fn get(comptime T: type, b: []const u8, off: usize) T {
    return std.mem.readInt(T, b[off..][0..@sizeOf(T)], .little);
}

/// The header CRC, over the 256-byte copy with the stored CRC field zeroed.
fn fixHeader(img: []u8) void {
    var head: [256]u8 = img[0..256].*;
    @memset(head[68..72], 0);
    put(u32, img, 68, crc32c.hash(&head));
}

/// The metadata descriptor's record hash, over whatever its data span holds now.
fn fixMeta(img: []u8) void {
    put(u32, img, 256 + 236, crc32c.hash(img[@intCast(get(u64, img, 256 + 172))..][0..@intCast(get(u64, img, 256 + 180))]));
}

fn shardFile(id: u32) [16]u8 {
    var name = "model-00000.sioq".*;
    name[10] = '0' + @as(u8, @intCast(id % 10));
    name[9] = '0' + @as(u8, @intCast(id / 10 % 10));
    return name;
}

const Item = struct { name: []const u8, dtype: []const u8 = "U8", elems: ?usize = null, bytes: []const u8 = "", tier: u32 = 0, json_shift: usize = 0 };

const Shard = struct {
    id: u32 = 0,
    shards: u32 = 1,
    count: ?u32 = null,
    abi: u32 = 3,
    align_bytes: u32 = 0,
    flags: u32 = 1 << 23,
    items: []const Item,
};

/// One complete shard image: 256-byte header, local table, page-aligned metadata JSON and tensor pages.
fn image(a: Allocator, s: Shard) ![]u8 {
    const page: u32 = if (s.align_bytes != 0) s.align_bytes else if (s.abi <= 2) 16384 else 4096;
    const count: u32 = s.count orelse @as(u32, @intCast(1 + s.items.len));
    const payload: usize = std.mem.alignForward(usize, 256 + count * 256, page);
    const size: usize = payload + page * (1 + s.items.len);
    var json: [2048]u8 = undefined;
    var n: usize = (try std.fmt.bufPrint(&json, "{{\"__metadata__\":{{\"format\":\"sioq\"}}", .{})).len;
    for (s.items, 0..) |it, i| {
        const at = payload + page * (1 + i) + it.json_shift;
        n += (try std.fmt.bufPrint(json[n..], ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ it.name, it.dtype, it.elems orelse it.bytes.len, at, at + it.bytes.len })).len;
    }
    n += (try std.fmt.bufPrint(json[n..], "}}", .{})).len;
    const img = try a.alloc(u8, size);
    @memset(img, 0);
    put(u64, img, 0, magic);
    put(u16, img, 8, 9);
    put(u32, img, 12, 256);
    put(u32, img, 20, s.id);
    put(u32, img, 24, s.shards);
    put(u32, img, 28, count);
    put(u64, img, 32, @intCast(size));
    put(u64, img, 40, 256);
    put(u64, img, 48, @intCast(payload));
    put(u64, img, 56, @intCast(size - payload));
    put(u32, img, 64, s.flags);
    @memset(img[72..104], 0x11);
    @memset(img[104..136], 0x22);
    put(u32, img, 168, s.abi);
    put(u32, img, 172, s.align_bytes);
    const meta = img[256..512];
    @memcpy(meta[0..meta_name.len], meta_name);
    put(u32, meta, 132, 25);
    put(u64, meta, 172, @intCast(payload));
    put(u64, meta, 180, @intCast(n));
    meta[248] = 0x10;
    meta[249] = 1;
    put(u32, meta, 236, crc32c.hash(json[0..n]));
    @memcpy(img[payload..][0..n], json[0..n]);
    for (s.items, 0..) |it, i| {
        const win = img[256 * (2 + i) ..][0..256];
        @memcpy(win[0..it.name.len], it.name);
        put(u32, win, 132, it.tier);
        put(u32, win, 136, 1);
        put(u32, win, 164, 1);
        put(u32, win, 168, 1);
        if (it.bytes.len == 0) continue;
        const at = payload + page * (1 + i);
        put(u64, win, 172, @intCast(at));
        put(u64, win, 180, @intCast(it.bytes.len));
        put(u32, win, 236, crc32c.hash(it.bytes));
        @memcpy(img[at..][0..it.bytes.len], it.bytes);
    }
    fixHeader(img);
    return img;
}

const item_a: Item = .{ .name = "a", .bytes = &.{ 0, 1, 2, 3, 4, 5, 6, 255 } };
const item_b: Item = .{ .name = "b", .bytes = &.{ 255, 7, 8, 9, 10, 11, 12, 0 } };
const one_a = [_]Item{item_a};
const one_b = [_]Item{item_b};
const dup_a = [_]Item{ item_a, .{ .name = "a", .bytes = &.{ 9, 9, 9, 9, 9, 9, 9, 9 } } };

const Pair = struct { name: []const u8, file: []const u8 };
/// The standard map, reversed: b first, in another file than a.
const standard_pairs = [_]Pair{ .{ .name = "b", .file = "model-00001.sioq" }, .{ .name = "a", .file = "model-00000.sioq" } };

fn indexText(a: Allocator, meta: []const u8, pairs: []const Pair) ![]u8 {
    var buf: [4096]u8 = undefined;
    var n: usize = (try std.fmt.bufPrint(&buf, "{{\"metadata\":{s},\"weight_map\":{{", .{meta})).len;
    for (pairs, 0..) |p, i| {
        if (i > 0) n += (try std.fmt.bufPrint(buf[n..], ",", .{})).len;
        n += (try std.fmt.bufPrint(buf[n..], "\"{s}\":\"{s}\"", .{ p.name, p.file })).len;
    }
    n += (try std.fmt.bufPrint(buf[n..], "}}}}", .{})).len;
    return a.dupe(u8, buf[0..n]);
}

/// The files a case writes: two shard images and the index text, each independently replaceable.
const Files = struct {
    s0: ?[]u8 = null,
    s1: ?[]u8 = null,
    idx: []u8 = &.{},

    fn deinit(self: *Files, a: Allocator) void {
        if (self.s0) |b| a.free(b);
        if (self.s1) |b| a.free(b);
        if (self.idx.len != 0) a.free(self.idx);
        self.* = .{};
    }

    fn standard(a: Allocator) !Files {
        var f: Files = .{};
        errdefer f.deinit(a);
        f.s0 = try image(a, .{ .id = 0, .shards = 2, .items = &one_a });
        f.s1 = try image(a, .{ .id = 1, .shards = 2, .items = &one_b });
        f.idx = try indexText(a, default_meta, &standard_pairs);
        return f;
    }

    fn setIndex(self: *Files, a: Allocator, text: []const u8) !void {
        a.free(self.idx);
        self.idx = try a.dupe(u8, text);
    }

    fn rebuild(self: *Files, a: Allocator, s: Shard) !void {
        a.free(self.s0.?);
        self.s0 = try image(a, s);
    }

    fn cut(self: *Files, a: Allocator, id: u32, to: usize) !void {
        const old = if (id == 0) self.s0.? else self.s1.?;
        const copy = try a.dupe(u8, old[0..to]);
        a.free(old);
        if (id == 0) self.s0 = copy else self.s1 = copy;
    }

    fn write(self: *const Files, io: Io, dir: Io.Dir) !void {
        if (self.s0) |b| try dir.writeFile(io, .{ .sub_path = &shardFile(0), .data = b });
        if (self.s1) |b| try dir.writeFile(io, .{ .sub_path = &shardFile(1), .data = b });
        try dir.writeFile(io, .{ .sub_path = sioq.index_name, .data = self.idx });
    }
};

/// What to break before opening, and the refusal it must produce.
const Mutation = enum {
    none,
    magic,
    major,
    minor,
    short_file,
    header_size,
    source_hash,
    profile,
    abi,
    flags,
    table_offset,
    table_cut,
    count_zero,
    count_one,
    align64,
    payload_shift,
    data_shift,
    data_past,
    cut_byte,
    data_overflow,
    payload_overflow,
    data_in_meta,
    payload_crc,
    meta_crc,
    stored_crc,
    dup_descriptor,
    empty_name,
    bad_utf8,
    name_padding,
    name_no_nul,
    missing_shard,
    absent_gap,
    tier_hint,
    aux_subtype,
    missing_marker,
    shape,
    json_offset,
    swap_routes,
    absent_key,
    extra_key,
    unknown_abi,
    prequant,
    symlink,
};

fn apply(f: *Files, a: Allocator, m: Mutation) !void {
    const s0 = f.s0.?;
    const head = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":";
    switch (m) {
        .none => {},
        .magic => {
            put(u64, s0, 0, magic + 1);
            fixHeader(s0);
        },
        .major, .minor => {
            put(u16, s0, 8, if (m == .major) 8 else 9);
            put(u16, s0, 10, if (m == .minor) 1 else 0);
            fixHeader(s0);
        },
        .short_file => try f.cut(a, 0, 255),
        .header_size => {
            put(u32, s0, 12, 255);
            fixHeader(s0);
        },
        .source_hash => put(u8, s0, 72, 0x99),
        .profile => {
            put(u32, s0, 16, 1);
            fixHeader(s0);
        },
        .abi => {
            put(u32, s0, 168, 13);
            fixHeader(s0);
        },
        .flags => {
            put(u32, s0, 64, 1 << 20);
            fixHeader(s0);
        },
        .table_offset => {
            put(u64, s0, 40, 128);
            fixHeader(s0);
        },
        .table_cut => {
            put(u32, s0, 28, 48);
            fixHeader(s0);
        },
        .count_zero, .count_one => {
            put(u32, s0, 28, if (m == .count_zero) 0 else 1);
            fixHeader(s0);
        },
        .align64 => {
            put(u32, s0, 172, 64);
            fixHeader(s0);
        },
        .payload_shift => {
            put(u64, s0, 48, get(u64, s0, 48) + 1);
            put(u64, s0, 56, get(u64, s0, 56) - 1);
            fixHeader(s0);
        },
        .data_shift => put(u64, s0, 684, 8193),
        .data_past => put(u64, s0, 684, @intCast(s0.len)),
        .cut_byte => try f.cut(a, 0, s0.len - 1),
        .data_overflow => {
            put(u64, s0, 684, 0xffff_ffff_ffff_f000);
            put(u64, s0, 692, 4096);
        },
        .payload_overflow => {
            put(u64, s0, 56, std.math.maxInt(u64));
            fixHeader(s0);
        },
        .data_in_meta => put(u64, s0, 684, 4096),
        .payload_crc => put(u8, s0, 8192, s0[8192] ^ 0xff),
        .meta_crc => put(u8, s0, 4096, s0[4096] ^ 0xff),
        .stored_crc => put(u32, s0, 512 + 236, 0),
        .dup_descriptor => try f.rebuild(a, .{ .id = 0, .shards = 2, .count = 3, .items = &dup_a }),
        .empty_name => @memset(s0[512..640], 0),
        .bad_utf8 => put(u8, s0, 512, 0xff),
        .name_padding => put(u8, s0, 512 + item_a.name.len + 1, 0x41),
        .name_no_nul => @memset(s0[512..640], 'x'),
        .missing_shard => {
            a.free(f.s1.?);
            f.s1 = null;
        },
        .absent_gap => {
            try f.rebuild(a, .{ .id = 0, .shards = 3, .items = &one_a });
            try f.setIndex(a, head ++ "{\"a\":\"model-00000.sioq\",\"b\":\"model-00002.sioq\"}}");
        },
        .tier_hint => put(u32, s0, 512 + 132, 24),
        .aux_subtype => {
            put(u32, s0, 256 + 132, 26);
            fixMeta(s0);
        },
        .missing_marker => put(u8, s0, 256 + 248, 0),
        .shape => try f.rebuild(a, .{ .id = 0, .shards = 2, .items = &[_]Item{.{ .name = "a", .elems = 4, .bytes = item_a.bytes }} }),
        .json_offset => try f.rebuild(a, .{ .id = 0, .shards = 2, .items = &[_]Item{.{ .name = "a", .bytes = item_a.bytes, .json_shift = 1 }} }),
        .swap_routes => try f.setIndex(a, head ++ "{\"a\":\"model-00001.sioq\",\"b\":\"model-00000.sioq\"}}"),
        .absent_key => try f.setIndex(a, head ++ "{\"a\":\"model-00000.sioq\",\"c\":\"model-00001.sioq\"}}"),
        .extra_key => try f.setIndex(a, head ++ "{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\",\"c\":\"model-00000.sioq\"}}"),
        .unknown_abi => try f.setIndex(a, "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"layout_abi\":13},\"weight_map\":{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\"}}"),
        .prequant => try f.setIndex(a, "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"prequant_e2m3\":true},\"weight_map\":{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\"}}"),
        .symlink => {
            a.free(f.s1.?);
            f.s1 = null;
        },
    }
}

const Case = struct { m: Mutation, want: anyerror };

test "SiOQ: two shards, reversed weight_map, byte-exact zero-copy views" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    try f.write(io, tmp.dir);
    var r = try sioq.Reader.open(a, io, tmp.dir, null);
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 2), r.all().len);
    try std.testing.expectEqualStrings("b", r.all()[0].name);
    try std.testing.expectEqual(@as(u32, 0), r.find("a").?.shard);
    try std.testing.expectEqual(@as(u32, 1), r.find("b").?.shard);
    const entry = r.find("a").?.entry;
    try std.testing.expectEqual(st.DType.u8, entry.dtype);
    try std.testing.expectEqual(@as(u8, 1), entry.rank);
    try std.testing.expectEqual(@as(usize, 8), entry.shape[0]);
    try std.testing.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
    try std.testing.expectEqualSlices(u8, item_b.bytes, r.view("b").?);
    try std.testing.expectEqual(@intFromPtr(r.maps[0].?.ptr) + 8192, @intFromPtr(r.view("a").?.ptr));
    try std.testing.expect(r.find("missing") == null and r.view("missing") == null);
}

test "SiOQ: ABI 1 defaults to 16 KiB and an unindexed prefix is never opened" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const img = try image(a, .{ .id = 1, .shards = 2, .abi = 1, .items = &one_a });
    defer a.free(img);
    var name = shardFile(1);
    try tmp.dir.writeFile(io, .{ .sub_path = &name, .data = img });
    const idx = try indexText(a, default_meta, &[_]Pair{.{ .name = "a", .file = "model-00001.sioq" }});
    defer a.free(idx);
    try tmp.dir.writeFile(io, .{ .sub_path = sioq.index_name, .data = idx });
    var r = try sioq.Reader.open(a, io, tmp.dir, null);
    defer r.deinit();
    try std.testing.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
    try std.testing.expectEqual(@intFromPtr(r.maps[1].?.ptr) + 32768, @intFromPtr(r.view("a").?.ptr));
}

test "SiOQ: the CRC-32C check value, and altered padding still opens" {
    try std.testing.expectEqual(@as(u32, 0xe3069283), crc32c.hash("123456789"));
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    f.s0.?[f.s0.?.len - 1] ^= 0xff;
    try f.write(io, tmp.dir);
    var r = try sioq.Reader.open(a, io, tmp.dir, null);
    defer r.deinit();
    try std.testing.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
}

test "SiOQ: an empty tensor is a non-null empty view" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    try f.rebuild(a, .{ .id = 0, .shards = 2, .items = &[_]Item{.{ .name = "a" }} });
    try f.write(io, tmp.dir);
    var r = try sioq.Reader.open(a, io, tmp.dir, null);
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 0), r.view("a").?.len);
    const entry = r.find("a").?.entry;
    try std.testing.expectEqual(@as(usize, 0), entry.end - entry.begin);
}

test "SiOQ: an unknown tier names the tensor and the raw tier" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    put(u32, f.s0.?, 512 + 132, 65535);
    try f.write(io, tmp.dir);
    var why: sioq.Why = .{};
    try std.testing.expectError(error.UnknownEncoding, sioq.Reader.open(a, io, tmp.dir, &why));
    try std.testing.expectEqual(@as(u32, 65535), why.tier.?);
    try std.testing.expectEqual(@as(u32, 0), why.shard.?);
    try std.testing.expectEqualStrings("a", why.name[0..why.len]);
}

var maps_made: usize = 0;
var unmaps_made: usize = 0;
var fail_from: usize = 0;

fn countingMap(size: usize, fd: std.posix.fd_t) sioq.Refusal![]align(std.heap.page_size_min) const u8 {
    maps_made += 1;
    if (fail_from != 0 and maps_made >= fail_from) return error.MapFailed;
    return sioq.Mapper.real.map(size, fd);
}

fn countingUnmap(m: []align(std.heap.page_size_min) const u8) void {
    unmaps_made += 1;
    sioq.Mapper.real.unmap(m);
}

test "SiOQ: a second map failure unmaps the first shard once" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    try f.write(io, tmp.dir);
    maps_made = 0;
    unmaps_made = 0;
    fail_from = 2;
    defer fail_from = 0;
    const mapper = sioq.Mapper{ .map = countingMap, .unmap = countingUnmap };
    try std.testing.expectError(error.MapFailed, sioq.Reader.openWith(a, io, tmp.dir, null, mapper));
    try std.testing.expectEqual(@as(usize, 2), maps_made);
    try std.testing.expectEqual(@as(usize, 1), unmaps_made);
    var r = try sioq.Reader.open(a, io, tmp.dir, null);
    r.deinit();
}

fn openOnce(gpa: Allocator, io: Io, dir: Io.Dir) !void {
    var r = sioq.Reader.open(gpa, io, dir, null) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.UnexpectedRefusal,
    };
    r.deinit();
}

test "SiOQ: opening under allocation failure only ever reports OutOfMemory" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var f = try Files.standard(a);
    defer f.deinit(a);
    try f.write(io, tmp.dir);
    try std.testing.checkAllAllocationFailures(a, openOnce, .{ io, tmp.dir });
}

test "SiOQ: shard and record refusals come from one mutation table" {
    const cases = [_]Case{
        .{ .m = .magic, .want = error.BadMagic },
        .{ .m = .major, .want = error.UnsupportedMajor },
        .{ .m = .minor, .want = error.UnsupportedMinor },
        .{ .m = .short_file, .want = error.TruncatedHeader },
        .{ .m = .header_size, .want = error.BadHeader },
        .{ .m = .source_hash, .want = error.HeaderCrc },
        .{ .m = .profile, .want = error.UnsupportedProfile },
        .{ .m = .abi, .want = error.UnsupportedAbi },
        .{ .m = .flags, .want = error.UnsupportedFlags },
        .{ .m = .table_offset, .want = error.BadTable },
        .{ .m = .table_cut, .want = error.TruncatedTable },
        .{ .m = .count_zero, .want = error.EmptyShard },
        .{ .m = .count_one, .want = error.EmptyShard },
        .{ .m = .align64, .want = error.Misaligned },
        .{ .m = .payload_shift, .want = error.Misaligned },
        .{ .m = .data_shift, .want = error.Misaligned },
        .{ .m = .data_past, .want = error.OutOfBounds },
        .{ .m = .cut_byte, .want = error.OutOfBounds },
        .{ .m = .data_overflow, .want = error.Overflow },
        .{ .m = .payload_overflow, .want = error.Overflow },
        .{ .m = .data_in_meta, .want = error.Overlap },
        .{ .m = .payload_crc, .want = error.PayloadCrc },
        .{ .m = .meta_crc, .want = error.PayloadCrc },
        .{ .m = .stored_crc, .want = error.PayloadCrc },
        .{ .m = .dup_descriptor, .want = error.DuplicateName },
        .{ .m = .empty_name, .want = error.InvalidName },
        .{ .m = .bad_utf8, .want = error.InvalidName },
        .{ .m = .name_padding, .want = error.InvalidName },
        .{ .m = .name_no_nul, .want = error.NameTooLong },
        .{ .m = .missing_shard, .want = error.MissingShard },
        .{ .m = .absent_gap, .want = error.AbsentShard },
        .{ .m = .tier_hint, .want = error.UnsupportedEncoding },
        .{ .m = .aux_subtype, .want = error.UnsupportedEncoding },
        .{ .m = .missing_marker, .want = error.BadMetadata },
        .{ .m = .shape, .want = error.BadMetadata },
        .{ .m = .json_offset, .want = error.BadMetadata },
        .{ .m = .swap_routes, .want = error.IndexMismatch },
        .{ .m = .absent_key, .want = error.IndexMismatch },
        .{ .m = .extra_key, .want = error.IndexMismatch },
        .{ .m = .unknown_abi, .want = error.UnsupportedAbi },
        .{ .m = .prequant, .want = error.UnsupportedEncoding },
    };
    for (cases) |c| {
        const a = std.testing.allocator;
        const io = std.testing.io;
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var f = try Files.standard(a);
        defer f.deinit(a);
        try apply(&f, a, c.m);
        try f.write(io, tmp.dir);
        if (sioq.Reader.open(a, io, tmp.dir, null)) |r| {
            var opened = r;
            opened.deinit();
            return error.UnexpectedOpen;
        } else |e| {
            if (e != c.want) {
                std.debug.print("case {s}: wanted {s}, got {s}\n", .{ @tagName(c.m), @errorName(c.want), @errorName(e) });
                return error.WrongRefusal;
            }
        }
    }
}

test "SiOQ: a shard replaced by a symlink is an I/O refusal, an absent index is named" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try std.testing.expectError(error.MissingIndex, sioq.Reader.open(a, io, tmp.dir, null));
    var f = try Files.standard(a);
    defer f.deinit(a);
    try f.write(io, tmp.dir);
    try tmp.dir.deleteFile(io, "model-00001.sioq");
    try tmp.dir.symLink(io, "model-00000.sioq", "model-00001.sioq", .{});
    try std.testing.expectError(error.IoFailure, sioq.Reader.open(a, io, tmp.dir, null));
}

test "SiOQ: index-only refusals" {
    const a = std.testing.allocator;
    const good = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}";
    const cases = [_]struct { text: []const u8, want: anyerror }{
        .{ .text = good[0 .. good.len - 1], .want = error.TruncatedIndex },
        .{ .text = "", .want = error.TruncatedIndex },
        .{ .text = good ++ "{}", .want = error.BadIndex },
        .{ .text = "[]", .want = error.BadIndex },
        .{ .text = "{\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq2\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.1\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":5}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{}}", .want = error.EmptyIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\",\"\\u0061\":\"model-00001.sioq\"}}", .want = error.DuplicateName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"../model-00000.sioq\"}}", .want = error.BadShardName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-000a0.sioq\"}}", .want = error.BadShardName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\"},\"extra\":1}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"layout_abi\":13},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.UnsupportedAbi },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"payload_align_bytes\":64},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.Misaligned },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"total_size\":\"8\"},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"prequant_e2m3\":true},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.UnsupportedEncoding },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"\":\"model-00000.sioq\"}}", .want = error.InvalidName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"__metadata__\":\"model-00000.sioq\"}}", .want = error.InvalidName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"__sioq_tensor_meta__\":\"model-00000.sioq\"}}", .want = error.InvalidName },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{\"a\":\"model-00000.sioq\"},}", .want = error.BadIndex },
        .{ .text = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\",\"deep\":[[[[[[[[[[1]]]]]]]]]]},\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .want = error.BadIndex },
    };
    for (cases) |c| try std.testing.expectError(c.want, sioq.parseIndex(a, c.text));
    var long: [160]u8 = @splat('x');
    const key128 = try std.mem.concat(a, u8, &.{ "{\"metadata\":", default_meta, ",\"weight_map\":{\"", long[0..128], "\":\"model-00000.sioq\"}}" });
    defer a.free(key128);
    try std.testing.expectError(error.NameTooLong, sioq.parseIndex(a, key128));
    const key127 = try std.mem.concat(a, u8, &.{ "{\"metadata\":", default_meta, ",\"weight_map\":{\"", long[0..127], "\":\"model-00000.sioq\"}}" });
    defer a.free(key127);
    var index = try sioq.parseIndex(a, key127);
    index.deinit();
}

test "SiOQ: mapping is supported on POSIX hosts only" {
    try std.testing.expectEqual(builtin.os.tag != .windows, sioq.supported);
    if (comptime !sioq.supported) {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try std.testing.expectError(error.MappingUnsupported, sioq.Reader.open(std.testing.allocator, std.testing.io, tmp.dir, null));
    }
}
