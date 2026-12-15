const std = @import("std");
const T = std.testing;
const builtin = @import("builtin");
const sioq = @import("sioq_loader.zig");
const st = @import("safetensors.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const crc32c = std.hash.crc.@"CRC-32/ISCSI";
const meta_name = "__sioq_tensor_meta__";
const magic: u64 = 0x31303030514f4953;
const default_meta = "{\"format\":\"sioq\",\"version\":\"0.9.0\"}";
fn put(comptime Ty: type, b: []u8, off: usize, v: Ty) void {
    std.mem.writeInt(Ty, b[off..][0..@sizeOf(Ty)], v, .little);
}
fn puts(b: []u8, fields: anytype) void {
    inline for (fields) |f| put(@TypeOf(f[1]), b, f[0], f[1]);
}
fn get(comptime Ty: type, b: []const u8, off: usize) Ty {
    return std.mem.readInt(Ty, b[off..][0..@sizeOf(Ty)], .little);
}
fn fixHeader(img: []u8) void {
    var head: [256]u8 = img[0..256].*;
    @memset(head[68..72], 0);
    put(u32, img, 68, crc32c.hash(&head));
}
fn fixField(comptime Ty: type, img: []u8, off: usize, v: Ty) void {
    put(Ty, img, off, v);
    fixHeader(img);
}
fn setJson(img: []u8, json: []const u8) void {
    const payload: usize = @intCast(get(u64, img, 48));
    @memcpy(img[payload..][0..json.len], json);
    put(u64, img, 256 + 180, @intCast(json.len));
    put(u32, img, 256 + 236, crc32c.hash(json));
}
fn shardFile(id: u32) [16]u8 {
    var name = "model-00000.sioq".*;
    name[10] = '0' + @as(u8, @intCast(id % 10));
    name[9] = '0' + @as(u8, @intCast(id / 10 % 10));
    return name;
}
const Item = struct { name: []const u8, elems: ?usize = null, bytes: []const u8 = "", json_shift: usize = 0 };
const Shard = struct { id: u32 = 0, shards: u32 = 1, abi: u32 = 3, align_bytes: u32 = 0, items: []const Item };
fn image(a: Allocator, s: Shard) ![]u8 {
    const page: u32 = if (s.align_bytes != 0) s.align_bytes else if (s.abi <= 2) 16384 else 4096;
    const count: u32 = @intCast(1 + s.items.len);
    const payload: usize = std.mem.alignForward(usize, 256 + count * 256, page);
    const size: usize = payload + page * (1 + s.items.len);
    var json: [2048]u8 = undefined;
    var n: usize = (try std.fmt.bufPrint(&json, "{{\"__metadata__\":{{\"format\":\"sioq\"}}", .{})).len;
    for (s.items, 0..) |it, i| {
        const at = payload + page * (1 + i) + it.json_shift;
        const line = try std.fmt.bufPrint(
            json[n..],
            ",\"{s}\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}",
            .{ it.name, it.elems orelse it.bytes.len, at, at + it.bytes.len },
        );
        n += line.len;
    }
    n += (try std.fmt.bufPrint(json[n..], "}}", .{})).len;
    const img = try a.alloc(u8, size);
    @memset(img, 0);
    puts(img, .{ .{ 0, magic }, .{ 8, @as(u16, 9) }, .{ 12, @as(u32, 256) }, .{ 20, s.id } });
    puts(img, .{ .{ 24, s.shards }, .{ 28, count }, .{ 32, @as(u64, @intCast(size)) }, .{ 40, @as(u64, 256) } });
    puts(img, .{ .{ 48, @as(u64, @intCast(payload)) }, .{ 56, @as(u64, @intCast(size - payload)) } });
    puts(img, .{ .{ 64, @as(u32, 1 << 23) }, .{ 168, s.abi }, .{ 172, s.align_bytes } });
    const meta = img[256..512];
    @memcpy(meta[0..meta_name.len], meta_name);
    puts(meta, .{ .{ 128, s.id }, .{ 132, @as(u32, 25) }, .{ 172, @as(u64, @intCast(payload)) } });
    puts(meta, .{ .{ 180, @as(u64, @intCast(n)) }, .{ 236, crc32c.hash(json[0..n]) } });
    meta[248] = 0x10;
    meta[249] = 1;
    @memcpy(img[payload..][0..n], json[0..n]);
    for (s.items, 0..) |it, i| {
        const win = img[256 * (2 + i) ..][0..256];
        @memcpy(win[0..it.name.len], it.name);
        puts(win, .{ .{ 128, s.id }, .{ 136, @as(u32, 1) }, .{ 164, @as(u32, 1) }, .{ 168, @as(u32, 1) } });
        if (it.bytes.len == 0) continue;
        const at = payload + page * (1 + i);
        puts(win, .{ .{ 172, @as(u64, @intCast(at)) }, .{ 180, @as(u64, @intCast(it.bytes.len)) } });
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
const Pair = struct { name: []const u8, file: []const u8 };
const standard_pairs = [_]Pair{
    .{ .name = "b", .file = "model-00001.sioq" },
    .{ .name = "a", .file = "model-00000.sioq" },
};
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
const Mutation = enum {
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
    meta_overflow,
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
    shard_count,
    header_id,
    meta_id,
    desc_id,
    tier_hint,
    aux_subtype,
    missing_marker,
    meta_object,
    meta_deep,
    json_alias,
    meta_alias,
    shape,
    json_offset,
    swap_routes,
    absent_key,
    extra_key,
    unknown_abi,
    prequant,
    total_size,
    zero_align,
};
fn md(comptime extra: []const u8) []const u8 {
    return "{\"format\":\"sioq\",\"version\":\"0.9.0\"" ++ extra ++ "}";
}
fn oneShard(f: *Files, a: Allocator, it: Item) !void {
    try f.rebuild(a, .{ .id = 0, .shards = 2, .items = &[_]Item{it} });
}
fn setDoc(f: *Files, a: Allocator, meta: []const u8, map: []const u8) !void {
    const text = try std.fmt.allocPrint(a, "{{\"metadata\":{s},\"weight_map\":{s}}}", .{ meta, map });
    defer a.free(text);
    try f.setIndex(a, text);
}
fn mutate(f: *Files, a: Allocator, m: Mutation) !void {
    const s0 = f.s0.?;
    const head = "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":";
    const map2 = "{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\"}";
    const meta2 = "{\"format\":\"sioq\",\"version\":\"0.9.0\",";
    const a_json = "{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[8192,8200]}";
    const big: u64 = 0xffff_ffff_ffff_f000;
    switch (m) {
        .magic => fixField(u64, s0, 0, magic + 1),
        .major, .minor => {
            put(u16, s0, 8, if (m == .major) 8 else 9);
            put(u16, s0, 10, if (m == .minor) 1 else 0);
            fixHeader(s0);
        },
        .short_file => try f.cut(a, 0, 255),
        .header_size => fixField(u32, s0, 12, 255),
        .source_hash => put(u8, s0, 72, 0x99),
        .profile => fixField(u32, s0, 16, 1),
        .abi => fixField(u32, s0, 168, 13),
        .flags => fixField(u32, s0, 64, (1 << 23) | (1 << 22)),
        .table_offset => fixField(u64, s0, 40, 128),
        .table_cut => try f.cut(a, 0, 600),
        .count_zero => fixField(u32, s0, 28, 0),
        .count_one => fixField(u32, s0, 28, 1),
        .align64 => fixField(u32, s0, 172, 64),
        .payload_shift => {
            put(u64, s0, 48, get(u64, s0, 48) + 1);
            put(u64, s0, 56, get(u64, s0, 56) - 1);
            fixHeader(s0);
        },
        .data_shift => put(u64, s0, 684, 8193),
        .data_past => put(u64, s0, 684, @intCast(s0.len)),
        .cut_byte => try f.cut(a, 0, s0.len - 1),
        .data_overflow => puts(s0, .{ .{ 684, big }, .{ 692, @as(u64, 4096) } }),
        .payload_overflow => fixField(u64, s0, 56, std.math.maxInt(u64)),
        .meta_overflow => puts(s0, .{ .{ 256 + 172, big }, .{ 256 + 180, @as(u64, 4096) } }),
        .data_in_meta => put(u64, s0, 684, 4096),
        .payload_crc => put(u8, s0, 8192, s0[8192] ^ 0xff),
        .meta_crc => put(u8, s0, 4096, s0[4096] ^ 0xff),
        .stored_crc => put(u32, s0, 512 + 236, 0),
        .dup_descriptor => {
            @memcpy(s0[768..1024], s0[512..768]);
            fixField(u32, s0, 28, 3);
        },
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
        .shard_count => fixField(u32, f.s1.?, 24, 3),
        .header_id => fixField(u32, s0, 20, 1),
        .meta_id => put(u32, s0, 256 + 128, 1),
        .desc_id => put(u32, s0, 512 + 128, 1),
        .tier_hint => put(u32, s0, 512 + 132, 24),
        .aux_subtype => put(u8, s0, 256 + 248, 2),
        .missing_marker => put(u8, s0, 256 + 248, 0),
        .meta_object => setJson(s0, "{\"__metadata__\":null,\"a\":" ++ a_json ++ "}"),
        .meta_deep => setJson(s0, "{\"__metadata__\":{\"x\":[[[[[[[[1]]]]]]]]},\"a\":" ++ a_json ++ "}"),
        .json_alias => setJson(s0, "{\"__metadata__\":{\"format\":\"sioq\"},\"a\":" ++ a_json ++
            ",\"\\u0061\":" ++ a_json ++ "}"),
        .meta_alias => setJson(s0, "{\"\\u005f_metadata__\":null,\"a\":" ++ a_json ++ "}"),
        .shape => try oneShard(f, a, .{ .name = "a", .elems = 4, .bytes = item_a.bytes }),
        .json_offset => try oneShard(f, a, .{ .name = "a", .bytes = item_a.bytes, .json_shift = 1 }),
        .swap_routes => try setDoc(f, a, default_meta, "{\"a\":\"model-00001.sioq\",\"b\":\"model-00000.sioq\"}"),
        .absent_key => try setDoc(f, a, default_meta, "{\"a\":\"model-00000.sioq\",\"c\":\"model-00001.sioq\"}"),
        .extra_key => try setDoc(
            f,
            a,
            default_meta,
            "{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\",\"c\":\"model-00000.sioq\"}",
        ),
        .unknown_abi => try setDoc(f, a, meta2 ++ "\"layout_abi\":13}", map2),
        .prequant => try setDoc(f, a, meta2 ++ "\"prequant_e2m3\":true}", map2),
        .total_size => try setDoc(f, a, meta2 ++ "\"total_size\":9}", map2),
        .zero_align => {
            try f.rebuild(a, .{ .id = 0, .shards = 2, .abi = 3, .align_bytes = 16384, .items = &one_a });
            a.free(f.s1.?);
            f.s1 = try image(a, .{ .id = 1, .shards = 2, .abi = 3, .align_bytes = 16384, .items = &one_b });
            try setDoc(f, a, meta2 ++ "\"layout_abi\":3,\"payload_align_bytes\":0}", map2);
        },
    }
}
const Fixture = struct {
    tmp: T.TmpDir,
    f: Files,
    fn init() !Fixture {
        if (comptime !sioq.supported) return error.SkipZigTest;
        const f = try Files.standard(T.allocator);
        return .{ .tmp = T.tmpDir(.{}), .f = f };
    }
    fn deinit(self: *Fixture) void {
        self.f.deinit(T.allocator);
        self.tmp.cleanup();
    }
    fn write(self: *Fixture) !void {
        try self.f.write(T.io, self.tmp.dir);
    }
    fn open(self: *Fixture, why: ?*sioq.Why) sioq.Refusal!sioq.Reader {
        return sioq.Reader.open(T.allocator, T.io, self.tmp.dir, why);
    }
};
const Case = struct { m: Mutation, e: anyerror };
test "SiOQ: two shards, reversed weight_map, byte-exact zero-copy views" {
    var x = try Fixture.init();
    defer x.deinit();
    try x.write();
    var r = try x.open(null);
    defer r.deinit();
    try T.expectEqual(@as(usize, 2), r.all().len);
    try T.expectEqualStrings("b", r.all()[0].name);
    try T.expectEqual(@as(u32, 0), r.find("a").?.shard);
    try T.expectEqual(@as(u32, 1), r.find("b").?.shard);
    const entry = r.find("a").?.entry;
    try T.expectEqual(st.DType.u8, entry.dtype);
    try T.expectEqual(@as(u8, 1), entry.rank);
    try T.expectEqual(@as(usize, 8), entry.shape[0]);
    try T.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
    try T.expectEqualSlices(u8, item_b.bytes, r.view("b").?);
    try T.expectEqual(@intFromPtr(r.maps[0].?.ptr) + 8192, @intFromPtr(r.view("a").?.ptr));
    try T.expect(r.find("missing") == null and r.view("missing") == null);
}
test "SiOQ: layout, CRC and view edge cases" {
    try T.expectEqual(@as(u32, 0xe3069283), crc32c.hash("123456789"));
    var x = try Fixture.init();
    defer x.deinit();
    x.f.s0.?[x.f.s0.?.len - 1] ^= 0xff;
    try x.write();
    var r = try x.open(null);
    defer r.deinit();
    try T.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    const img = try image(T.allocator, .{ .id = 1, .shards = 2, .abi = 1, .items = &one_a });
    defer T.allocator.free(img);
    var name = shardFile(1);
    try tmp.dir.writeFile(T.io, .{ .sub_path = &name, .data = img });
    const meta = "{\"format\":\"sioq\",\"version\":\"0.9.0\",\"layout_abi\":1,\"payload_align_bytes\":0}";
    const idx = try indexText(T.allocator, meta, &[_]Pair{.{ .name = "a", .file = "model-00001.sioq" }});
    defer T.allocator.free(idx);
    try tmp.dir.writeFile(T.io, .{ .sub_path = sioq.index_name, .data = idx });
    var r1 = try sioq.Reader.open(T.allocator, T.io, tmp.dir, null);
    defer r1.deinit();
    try T.expectEqualSlices(u8, item_a.bytes, r1.view("a").?);
    try T.expectEqual(@intFromPtr(r1.maps[1].?.ptr) + 32768, @intFromPtr(r1.view("a").?.ptr));
    var x2 = try Fixture.init();
    defer x2.deinit();
    try x2.f.rebuild(T.allocator, .{ .id = 0, .shards = 2, .items = &[_]Item{.{ .name = "a" }} });
    try x2.write();
    var r2 = try x2.open(null);
    defer r2.deinit();
    try T.expectEqual(@as(usize, 0), r2.view("a").?.len);
    const entry = r2.find("a").?.entry;
    try T.expectEqual(@as(usize, 0), entry.end - entry.begin);
}
test "SiOQ: an unknown tier names the tensor and the raw tier" {
    var x = try Fixture.init();
    defer x.deinit();
    put(u32, x.f.s0.?, 512 + 132, 65535);
    try x.write();
    var why: sioq.Why = .{};
    try T.expectError(error.UnknownEncoding, x.open(&why));
    try T.expectEqual(@as(u32, 65535), why.tier.?);
    try T.expectEqual(@as(u32, 0), why.shard.?);
    try T.expectEqualStrings("a", why.name[0..why.len]);
}
var ctr = struct { m: usize = 0, u: usize = 0, f: usize = 0 }{};
fn countingMap(size: usize, fd: std.posix.fd_t) sioq.Refusal![]align(std.heap.page_size_min) const u8 {
    if (comptime !sioq.supported) return error.MappingUnsupported;
    ctr.m += 1;
    if (ctr.f != 0 and ctr.m >= ctr.f) return error.MapFailed;
    return sioq.Mapper.real.map(size, fd);
}
fn countingUnmap(m: []align(std.heap.page_size_min) const u8) void {
    if (comptime !sioq.supported) return;
    ctr.u += 1;
    sioq.Mapper.real.unmap(m);
}
test "SiOQ: map failures, injected cleanup, handles and unreadable shards" {
    var x = try Fixture.init();
    defer x.deinit();
    try T.expectError(error.MissingIndex, x.open(null));
    try x.write();
    const mapper = sioq.Mapper{ .map = countingMap, .unmap = countingUnmap };
    ctr.m = 0;
    ctr.u = 0;
    ctr.f = 2;
    defer ctr.f = 0;
    try T.expectError(error.MapFailed, sioq.Reader.openWith(T.allocator, T.io, x.tmp.dir, null, mapper));
    try T.expectEqual(@as(usize, 2), ctr.m);
    try T.expectEqual(@as(usize, 1), ctr.u);
    ctr.f = 0;
    ctr.m = 0;
    ctr.u = 0;
    var ok = try sioq.Reader.openWith(T.allocator, T.io, x.tmp.dir, null, mapper);
    ok.deinit();
    try T.expectEqual(@as(usize, 2), ctr.m);
    try T.expectEqual(@as(usize, 2), ctr.u);
    var missing = try Fixture.init();
    defer missing.deinit();
    try mutate(&missing.f, T.allocator, .missing_shard);
    try missing.write();
    const before = try fdCount(T.io);
    ctr.m = 0;
    ctr.u = 0;
    try T.expectError(error.MissingShard, sioq.Reader.openWith(T.allocator, T.io, missing.tmp.dir, null, mapper));
    try T.expectEqual(@as(usize, 1), ctr.m);
    try T.expectEqual(@as(usize, 1), ctr.u);
    try T.expectEqual(before, try fdCount(T.io));
    try x.tmp.dir.deleteFile(T.io, "model-00001.sioq");
    try x.tmp.dir.symLink(T.io, "model-00000.sioq", "model-00001.sioq", .{});
    try T.expectError(error.IoFailure, x.open(null));
    const file = try x.tmp.dir.createFile(T.io, sioq.index_name, .{});
    defer file.close(T.io);
    try file.setLength(T.io, sioq.max_json_bytes + 1);
    try T.expectError(error.TooLarge, x.open(null));
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(T.allocator);
    try list.appendSlice(T.allocator, "{\"metadata\":{\"format\":\"sioq\",\"version\":\"0.9.0\"},\"weight_map\":{");
    var buf: [64]u8 = undefined;
    for (0..sioq.max_names + 1) |i| {
        if (i != 0) try list.append(T.allocator, ',');
        try list.appendSlice(T.allocator, try std.fmt.bufPrint(&buf, "\"{d}\":\"model-00000.sioq\"", .{i}));
    }
    try list.appendSlice(T.allocator, "}}");
    try T.expectError(error.TooLarge, sioq.parseIndex(T.allocator, list.items));
}
test "SiOQ: opening under allocation failure only ever reports OutOfMemory" {
    var x = try Fixture.init();
    defer x.deinit();
    try x.write();
    try T.checkAllAllocationFailures(T.allocator, openOnce, .{ T.io, x.tmp.dir });
}
fn openOnce(gpa: Allocator, io: Io, dir: Io.Dir) !void {
    var r = sioq.Reader.open(gpa, io, dir, null) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.UnexpectedRefusal,
    };
    r.deinit();
}
fn fdCount(io: Io) !usize {
    var d = try Io.Dir.cwd().openDir(io, "/dev/fd", .{ .iterate = true });
    defer d.close(io);
    var n: usize = 0;
    var it = d.iterate();
    while (try it.next(io)) |_| n += 1;
    return n;
}
test "SiOQ: shard and record refusals come from one mutation table" {
    const cases = [_]Case{
        .{ .m = .magic, .e = error.BadMagic },                .{ .m = .major, .e = error.UnsupportedMajor },
        .{ .m = .minor, .e = error.UnsupportedMinor },        .{ .m = .short_file, .e = error.TruncatedHeader },
        .{ .m = .header_size, .e = error.BadHeader },         .{ .m = .source_hash, .e = error.HeaderCrc },
        .{ .m = .profile, .e = error.UnsupportedProfile },    .{ .m = .abi, .e = error.UnsupportedAbi },
        .{ .m = .flags, .e = error.UnsupportedFlags },        .{ .m = .table_offset, .e = error.BadTable },
        .{ .m = .table_cut, .e = error.TruncatedTable },      .{ .m = .count_zero, .e = error.EmptyShard },
        .{ .m = .count_one, .e = error.EmptyShard },          .{ .m = .align64, .e = error.Misaligned },
        .{ .m = .payload_shift, .e = error.Misaligned },      .{ .m = .data_shift, .e = error.Misaligned },
        .{ .m = .data_past, .e = error.OutOfBounds },         .{ .m = .cut_byte, .e = error.OutOfBounds },
        .{ .m = .data_overflow, .e = error.Overflow },        .{ .m = .payload_overflow, .e = error.Overflow },
        .{ .m = .meta_overflow, .e = error.Overflow },        .{ .m = .data_in_meta, .e = error.Overlap },
        .{ .m = .payload_crc, .e = error.PayloadCrc },        .{ .m = .meta_crc, .e = error.PayloadCrc },
        .{ .m = .stored_crc, .e = error.PayloadCrc },         .{ .m = .dup_descriptor, .e = error.DuplicateName },
        .{ .m = .empty_name, .e = error.InvalidName },        .{ .m = .bad_utf8, .e = error.InvalidName },
        .{ .m = .name_padding, .e = error.InvalidName },      .{ .m = .name_no_nul, .e = error.NameTooLong },
        .{ .m = .missing_shard, .e = error.MissingShard },    .{ .m = .absent_gap, .e = error.AbsentShard },
        .{ .m = .shard_count, .e = error.ShardMismatch },     .{ .m = .header_id, .e = error.ShardMismatch },
        .{ .m = .meta_id, .e = error.ShardMismatch },         .{ .m = .desc_id, .e = error.ShardMismatch },
        .{ .m = .tier_hint, .e = error.UnsupportedEncoding }, .{ .m = .aux_subtype, .e = error.UnsupportedEncoding },
        .{ .m = .missing_marker, .e = error.BadMetadata },    .{ .m = .meta_object, .e = error.BadMetadata },
        .{ .m = .meta_deep, .e = error.BadMetadata },         .{ .m = .json_alias, .e = error.DuplicateName },
        .{ .m = .meta_alias, .e = error.BadMetadata },        .{ .m = .shape, .e = error.BadMetadata },
        .{ .m = .json_offset, .e = error.BadMetadata },       .{ .m = .swap_routes, .e = error.IndexMismatch },
        .{ .m = .absent_key, .e = error.IndexMismatch },      .{ .m = .extra_key, .e = error.IndexMismatch },
        .{ .m = .unknown_abi, .e = error.UnsupportedAbi },    .{ .m = .prequant, .e = error.UnsupportedEncoding },
        .{ .m = .total_size, .e = error.IndexMismatch },      .{ .m = .zero_align, .e = error.IndexMismatch },
    };
    for (cases) |c| {
        var x = try Fixture.init();
        defer x.deinit();
        try mutate(&x.f, T.allocator, c.m);
        try x.write();
        if (x.open(null)) |r| {
            var opened = r;
            opened.deinit();
            return error.UnexpectedOpen;
        } else |e| {
            if (e != c.e) {
                std.debug.print(
                    "case {s}: wanted {s}, got {s}\n",
                    .{ @tagName(c.m), @errorName(c.e), @errorName(e) },
                );
                return error.WrongRefusal;
            }
        }
    }
}
const Idx = struct { j: []const u8, m: []const u8, w: anyerror };
fn longKey(a: Allocator, len: usize) ![]u8 {
    var long: [160]u8 = @splat('x');
    return std.mem.concat(a, u8, &.{
        "{\"metadata\":",            default_meta, ",\"weight_map\":{\"", long[0..len],
        "\":\"model-00000.sioq\"}}",
    });
}
test "SiOQ: index-only refusals" {
    const a = T.allocator;
    const m = "{\"a\":\"model-00000.sioq\"}";
    const gm = "{\"metadata\":" ++ default_meta ++ ",\"weight_map\":{\"a\":\"model-00000.sioq\"}";
    const good = gm ++ "}";
    const dup_meta = md(",\"form\\u0061t\":\"sioq\"");
    const dup_map = "{\"a\":\"model-00000.sioq\",\"\\u0061\":\"model-00001.sioq\"}";
    const raw = [_]struct { t: []const u8, w: anyerror }{
        .{ .t = good[0 .. good.len - 1], .w = error.TruncatedIndex },
        .{ .t = "", .w = error.TruncatedIndex },
        .{ .t = good ++ "{}", .w = error.BadIndex },
        .{ .t = "[]", .w = error.BadIndex },
        .{ .t = "{\"weight_map\":{\"a\":\"model-00000.sioq\"}}", .w = error.BadIndex },
        .{ .t = gm ++ ",\"extra\":1}", .w = error.BadIndex },
        .{ .t = gm ++ ",}", .w = error.BadIndex },
        .{ .t = "{\"metadata\":" ++ default_meta ++ ",\"met\\u0061data\":" ++ default_meta ++
            ",\"weight_map\":" ++ m ++ "}", .w = error.BadIndex },
    };
    for (raw) |c| try T.expectError(c.w, sioq.parseIndex(a, c.t));
    const cases = [_]Idx{
        .{ .j = default_meta, .m = "{}", .w = error.EmptyIndex },
        .{ .j = "{\"format\":\"sioq2\",\"version\":\"0.9.0\"}", .m = m, .w = error.BadIndex },
        .{ .j = "{\"format\":\"sioq\",\"version\":\"0.9.1\"}", .m = m, .w = error.BadIndex },
        .{ .j = "{\"version\":\"0.9.0\"}", .m = m, .w = error.BadIndex },
        .{ .j = "{\"format\":\"sioq\"}", .m = m, .w = error.BadIndex },
        .{ .j = dup_meta, .m = m, .w = error.BadIndex },
        .{ .j = default_meta, .m = dup_map, .w = error.DuplicateName },
        .{ .j = default_meta, .m = "5", .w = error.BadIndex },
        .{ .j = default_meta, .m = "{\"a\":\"../model-00000.sioq\"}", .w = error.BadShardName },
        .{ .j = default_meta, .m = "{\"a\":\"model-000a0.sioq\"}", .w = error.BadShardName },
        .{ .j = default_meta, .m = "{\"a\":\"model-00064.sioq\"}", .w = error.AbsentShard },
        .{ .j = md(",\"layout_abi\":13"), .m = m, .w = error.UnsupportedAbi },
        .{ .j = md(",\"payload_align_bytes\":64"), .m = m, .w = error.Misaligned },
        .{ .j = md(",\"layout_abi\":1,\"payload_align_bytes\":4096"), .m = m, .w = error.Misaligned },
        .{ .j = md(",\"total_size\":\"8\""), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"total_size\":-1"), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"total_size\":-0"), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"total_size\":1.0"), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"total_size\":1e2"), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"layout_abi\":-0"), .m = m, .w = error.BadIndex },
        .{ .j = md(",\"prequant_e2m3\":true"), .m = m, .w = error.UnsupportedEncoding },
        .{ .j = md(",\"deep\":[[[[[[[[[[1]]]]]]]]]]"), .m = m, .w = error.BadIndex },
        .{ .j = default_meta, .m = "{\"\":\"model-00000.sioq\"}", .w = error.InvalidName },
        .{ .j = default_meta, .m = "{\"__metadata__\":\"model-00000.sioq\"}", .w = error.InvalidName },
        .{ .j = default_meta, .m = "{\"__sioq_tensor_meta__\":\"model-00000.sioq\"}", .w = error.InvalidName },
    };
    for (cases) |c| {
        const text = try std.fmt.allocPrint(a, "{{\"metadata\":{s},\"weight_map\":{s}}}", .{ c.j, c.m });
        defer a.free(text);
        try T.expectError(c.w, sioq.parseIndex(a, text));
    }
    const esc = try std.fmt.allocPrint(
        a,
        "{{\"metadata\":{{\"format\":\"si\\u006fq\",\"version\":\"0.9.\\u0030\"}},\"weight_map\":{s}}}",
        .{m},
    );
    defer a.free(esc);
    var ok = try sioq.parseIndex(a, esc);
    ok.deinit();
    const k128 = try longKey(a, 128);
    defer a.free(k128);
    try T.expectError(error.NameTooLong, sioq.parseIndex(a, k128));
    const k127 = try longKey(a, 127);
    defer a.free(k127);
    var index = try sioq.parseIndex(a, k127);
    index.deinit();
}
test "SiOQ: mapping is supported on POSIX hosts only" {
    const posix = builtin.os.tag == .macos or builtin.os.tag == .linux;
    try T.expectEqual(posix, sioq.supported);
    if (comptime !sioq.supported) {
        var tmp = T.tmpDir(.{});
        defer tmp.cleanup();
        var why: sioq.Why = .{ .len = 7 };
        try T.expectError(error.MappingUnsupported, sioq.Reader.open(T.allocator, T.io, tmp.dir, &why));
        try T.expectEqual(@as(u8, 0), why.len);
    }
}
