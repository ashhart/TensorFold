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
const Mapped = []align(std.heap.page_size_min) const u8;
const S = []const u8;
extern "c" fn mkfifo(path: [*:0]const u8, mode: std.posix.mode_t) c_int;
extern "c" fn alarm(seconds: c_uint) c_uint;
// zig fmt: off
fn put(comptime Ty: type, b: []u8, o: usize, v: Ty) void { std.mem.writeInt(Ty, b[o..][0..@sizeOf(Ty)], v, .little); }
fn puts(b: []u8, fs: anytype) void { inline for (fs) |f| put(@TypeOf(f[1]), b, f[0], f[1]); }
fn get(comptime Ty: type, b: []const u8, o: usize) Ty { return std.mem.readInt(Ty, b[o..][0..@sizeOf(Ty)], .little); }
fn fixHeader(img: []u8) void {
    var h: [256]u8 = img[0..256].*; @memset(h[68..72], 0); put(u32, img, 68, crc32c.hash(&h));
}
fn setJson(img: []u8, json: []const u8) void {
    const p: usize = @intCast(get(u64, img, 48)); @memcpy(img[p..][0..json.len], json);
    put(u64, img, 256 + 180, @intCast(json.len)); put(u32, img, 256 + 236, crc32c.hash(json));
}
fn shardFile(id: u32) [16]u8 {
    var n = "model-00000.sioq".*; n[10] = '0' + @as(u8, @intCast(id % 10));
    n[9] = '0' + @as(u8, @intCast(id / 10 % 10)); return n;
}
// zig fmt: on
const Item = struct { name: S, dtype: S = "U8", tier: u32 = 0, elems: ?usize = null, bytes: S = "", shift: u8 = 0 };
const Shard = struct { id: u32 = 0, shards: u32 = 1, abi: u32 = 3, al: u32 = 0, items: []const Item, raw: ?S = null };
fn image(a: Allocator, s: Shard) ![]u8 {
    const page: u32 = if (s.al != 0) s.al else if (s.abi <= 2) 16384 else 4096;
    const count: u32 = @intCast(1 + s.items.len);
    const payload: usize = std.mem.alignForward(usize, 256 + count * 256, page);
    var local: [2048]u8 = undefined;
    var n: usize = 0;
    if (s.raw == null) {
        n = (try std.fmt.bufPrint(&local, "{{\"__metadata__\":{{\"format\":\"sioq\"}}", .{})).len;
        for (s.items, 0..) |it, i| {
            const at = payload + page * (1 + i) + it.shift;
            const line = try std.fmt.bufPrint(
                local[n..],
                ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}",
                .{ it.name, it.dtype, it.elems orelse it.bytes.len, at, at + it.bytes.len },
            );
            n += line.len;
        }
        n += (try std.fmt.bufPrint(local[n..], "}}", .{})).len;
    }
    const json = s.raw orelse local[0..n];
    const tail: usize = std.mem.alignForward(usize, json.len, page);
    const size: usize = payload + tail + page * s.items.len;
    const img = try a.alloc(u8, size);
    @memset(img, 0);
    puts(img, .{ .{ 0, magic }, .{ 8, @as(u16, 9) }, .{ 12, @as(u32, 256) }, .{ 20, s.id } });
    puts(img, .{ .{ 24, s.shards }, .{ 28, count }, .{ 32, @as(u64, @intCast(size)) }, .{ 40, @as(u64, 256) } });
    puts(img, .{ .{ 48, @as(u64, @intCast(payload)) }, .{ 56, @as(u64, @intCast(size - payload)) } });
    puts(img, .{ .{ 64, @as(u32, 1 << 23) }, .{ 168, s.abi }, .{ 172, s.al } });
    const meta = img[256..512];
    @memcpy(meta[0..meta_name.len], meta_name);
    puts(meta, .{ .{ 128, s.id }, .{ 132, @as(u32, 25) }, .{ 172, @as(u64, @intCast(payload)) } });
    puts(meta, .{ .{ 180, @as(u64, @intCast(json.len)) }, .{ 236, crc32c.hash(json) } });
    meta[248] = 0x10;
    meta[249] = 1;
    @memcpy(img[payload..][0..json.len], json);
    for (s.items, 0..) |it, i| {
        const win = img[256 * (2 + i) ..][0..256];
        @memcpy(win[0..it.name.len], it.name);
        puts(win, .{ .{ 128, s.id }, .{ 132, it.tier }, .{ 136, @as(u32, 1) } });
        puts(win, .{ .{ 164, @as(u32, 1) }, .{ 168, @as(u32, 1) } });
        if (it.bytes.len == 0) continue;
        const at = payload + tail + page * i;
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
const mixed = [_]Item{
    .{ .name = "a", .dtype = "F16", .tier = 1, .elems = 4, .bytes = &.{ 0, 1, 2, 3, 4, 5, 6, 7 } },
    .{ .name = "b", .dtype = "F32", .tier = 2, .elems = 2, .bytes = &.{ 8, 9, 10, 11, 12, 13, 14, 15 } },
};
const Pair = struct { name: []const u8, file: []const u8 };
const standard_pairs = [_]Pair{
    .{ .name = "b", .file = "model-00001.sioq" },
    .{ .name = "a", .file = "model-00000.sioq" },
};
fn indexText(a: Allocator, meta: []const u8, pairs: []const Pair) ![]u8 {
    var buf: [4096]u8 = undefined;
    var n: usize = (try std.fmt.bufPrint(&buf, "{{\"metadata\":{s},\"weight_map\":{{", .{meta})).len;
    for (pairs, 0..) |pair, i| {
        if (i > 0) n += (try std.fmt.bufPrint(buf[n..], ",", .{})).len;
        n += (try std.fmt.bufPrint(buf[n..], "\"{s}\":\"{s}\"", .{ pair.name, pair.file })).len;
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
        const copy = try a.dupe(u8, text);
        a.free(self.idx);
        self.idx = copy;
    }
    fn rebuild(self: *Files, a: Allocator, s: Shard) !void {
        const img = try image(a, s);
        a.free(self.s0.?);
        self.s0 = img;
    }
    fn write(self: *const Files, io: Io, dir: Io.Dir) !void {
        if (self.s0) |b| try dir.writeFile(io, .{ .sub_path = &shardFile(0), .data = b });
        if (self.s1) |b| try dir.writeFile(io, .{ .sub_path = &shardFile(1), .data = b });
        try dir.writeFile(io, .{ .sub_path = sioq.index_name, .data = self.idx });
    }
};
// K: byte/half/word/quad put, xor, fill, cut, shift, overflow, dup, drop, gap, shape, offset, json, etc.
const K = enum { b, h, w, q, xr, fl, ct, sh, ov, du, dr, ga, sp, of, js, sw, ab, ex, bi, pq, tt, zo, cr, src, s1 };
const Mut = struct { n: S, w: anyerror, k: K, o: u32 = 0, v: u64 = 0, t: S = "" };
// zig fmt: off
fn mk(n: S, w: anyerror, k: K) Mut { return .{ .n = n, .w = w, .k = k }; }
fn mko(n: S, w: anyerror, k: K, o: u32) Mut { return .{ .n = n, .w = w, .k = k, .o = o }; }
fn mkp(n: S, w: anyerror, k: K, o: u32, v: u64) Mut { return .{ .n = n, .w = w, .k = k, .o = o, .v = v }; }
fn mkt(n: S, w: anyerror, k: K, o: u32, v: u64, x: S) Mut {
    return .{ .n = n, .w = w, .k = k, .o = o, .v = v, .t = x };
}
// zig fmt: on
const a_json = "{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[8192,8200]}";
const meta_json = "{\"__metadata__\":{\"format\":\"sioq\"},\"a\":" ++ a_json;
const deep_json = "{\"__metadata__\":{\"x\":[[[[[[[[1]]]]]]]]},\"a\":" ++ a_json ++ "}";
const map2 = "{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\"}";
const meta2 = "{\"format\":\"sioq\",\"version\":\"0.9.0\",";
const extra_map = "{\"a\":\"model-00000.sioq\",\"b\":\"model-00001.sioq\",\"c\":\"model-00000.sioq\"}";
// zig fmt: off
const mut_missing = mk("missing_shard", error.MissingShard, .dr);
const mut_payload_crc = mkp("payload_crc", error.PayloadCrc, .xr, 8192, 0xff);
const muts = [_]Mut{
    mkp("magic",error.BadMagic,.q,0,magic+1), mkp("major",error.UnsupportedMajor,.h,8,8),
    mkp("minor",error.UnsupportedMinor,.h,10,1), mko("short_file",error.TruncatedHeader,.ct,255),
    mkp("header_size",error.BadHeader,.w,12,255), mk("source_hash",error.HeaderCrc,.src),
    mkp("profile",error.UnsupportedProfile,.w,16,1), mkp("abi",error.UnsupportedAbi,.w,168,13),
    mkp("flags",error.UnsupportedFlags,.w,64,(1<<23)|(1<<22)), mkp("table_offset",error.BadTable,.q,40,128),
    mko("table_cut",error.TruncatedTable,.ct,600), mko("zero_shard",error.TruncatedHeader,.ct,0),
    mkp("count_zero",error.EmptyShard,.w,28,0), mkp("count_one",error.EmptyShard,.w,28,1),
    mkp("align64",error.Misaligned,.w,172,64), mk("payload_shift",error.Misaligned,.sh),
    mkp("data_shift",error.Misaligned,.q,684,8193), mkp("data_past",error.OutOfBounds,.q,684,12288),
    mko("cut_byte",error.OutOfBounds,.ct,12287), mko("data_overflow",error.Overflow,.ov,512),
    mkp("payload_overflow",error.Overflow,.q,56,std.math.maxInt(u64)), mko("meta_overflow",error.Overflow,.ov,256),
    mkp("data_in_meta",error.Overlap,.q,684,4096), mut_payload_crc, mkp("meta_crc",error.PayloadCrc,.xr,4096,0xff),
    mkp("stored_crc",error.PayloadCrc,.w,512+236,0), mk("dup_descriptor",error.DuplicateName,.du),
    mkp("empty_name",error.InvalidName,.fl,512,0), mkp("bad_utf8",error.InvalidName,.b,512,0xff),
    mkp("name_padding",error.InvalidName,.b,514,0x41), mkp("name_no_nul",error.NameTooLong,.fl,512,'x'), mut_missing,
    mk("absent_gap",error.AbsentShard,.ga), mk("shard_count",error.ShardMismatch,.s1),
    mkp("count_high",error.AbsentShard,.w,24,3), mkp("count_low",error.AbsentShard,.w,24,1),
    mkp("header_id",error.ShardMismatch,.w,20,1), mkp("meta_id",error.ShardMismatch,.w,384,1),
    mkp("desc_id",error.ShardMismatch,.w,640,1), mkp("tier_hint",error.UnsupportedEncoding,.w,644,24),
    mkp("aux_subtype",error.UnsupportedEncoding,.b,504,2), mkp("missing_marker",error.BadMetadata,.b,504,0),
    mkt("meta_object",error.BadMetadata,.js,0,0,"{\"__metadata__\":null,\"a\":"++a_json++"}"),
    mkt("meta_deep",error.BadMetadata,.js,0,0,deep_json),
    mkt("json_alias",error.DuplicateName,.js,0,0,meta_json++",\"\\u0061\":"++a_json++"}"),
    mkt("json_overlap",error.Overlap,.js,0,0,meta_json++",\"z\":"++a_json++"}"),
    mkt("meta_alias",error.BadMetadata,.js,0,0,"{\"\\u005f_metadata__\":null,\"a\":"++a_json++"}"),
    mk("shape",error.BadMetadata,.sp), mk("json_offset",error.BadMetadata,.of),
    mk("swap_routes",error.IndexMismatch,.sw), mk("absent_key",error.IndexMismatch,.ab),
    mk("extra_key",error.IndexMismatch,.ex), mk("unknown_abi",error.UnsupportedAbi,.bi),
    mk("prequant",error.UnsupportedEncoding,.pq), mk("total_size",error.IndexMismatch,.tt),
    mk("zero_align",error.IndexMismatch,.zo), mk("empty_crc",error.PayloadCrc,.cr),
};
// zig fmt: on

// zig fmt: off
fn md(comptime x: []const u8) []const u8 { return "{\"format\":\"sioq\",\"version\":\"0.9.0\"" ++ x ++ "}"; }
fn oneShard(f: *Files, a: Allocator, it: Item) !void {
    try f.rebuild(a, .{ .id = 0, .shards = 2, .items = &[_]Item{it} });
}
fn setDoc(f: *Files, a: Allocator, meta: []const u8, map: []const u8) !void {
    const t = try std.fmt.allocPrint(a, "{{\"metadata\":{s},\"weight_map\":{s}}}", .{ meta, map });
    defer a.free(t); try f.setIndex(a, t);
}
// zig fmt: on
fn mutate(f: *Files, a: Allocator, m0: Mut) !void {
    const s0 = f.s0.?;
    const big: u64 = 0xffff_ffff_ffff_f000;
    switch (m0.k) {
        .b => put(u8, s0, m0.o, @intCast(m0.v)),
        .h => put(u16, s0, m0.o, @intCast(m0.v)),
        .w => put(u32, s0, m0.o, @intCast(m0.v)),
        .q => put(u64, s0, m0.o, m0.v),
        .xr => put(u8, s0, m0.o, s0[m0.o] ^ @as(u8, @intCast(m0.v))),
        .fl => @memset(s0[m0.o..][0..128], @intCast(m0.v)),
        .ct => {
            const old = f.s0.?;
            const copy = try a.dupe(u8, old[0..m0.o]);
            a.free(old);
            f.s0 = copy;
        },
        .sh => {
            put(u64, s0, 48, get(u64, s0, 48) + 1);
            put(u64, s0, 56, get(u64, s0, 56) - 1);
            fixHeader(s0);
        },
        .ov => puts(s0, .{ .{ m0.o + 172, big }, .{ m0.o + 180, @as(u64, 4096) } }),
        .du => {
            @memcpy(s0[768..1024], s0[512..768]);
            put(u32, s0, 28, 3);
            fixHeader(s0);
        },
        .dr => {
            a.free(f.s1.?);
            f.s1 = null;
        },
        .ga => {
            try f.rebuild(a, .{ .id = 0, .shards = 3, .items = &one_a });
            try f.setIndex(a, "{\"metadata\":" ++ default_meta ++
                ",\"weight_map\":{\"a\":\"model-00000.sioq\",\"b\":\"model-00002.sioq\"}}");
        },
        .sp => try oneShard(f, a, .{ .name = "a", .elems = 4, .bytes = item_a.bytes }),
        .of => try oneShard(f, a, .{ .name = "a", .bytes = item_a.bytes, .shift = 1 }),
        .js => setJson(s0, m0.t),
        .sw => try setDoc(f, a, default_meta, "{\"a\":\"model-00001.sioq\",\"b\":\"model-00000.sioq\"}"),
        .ab => try setDoc(f, a, default_meta, "{\"a\":\"model-00000.sioq\",\"c\":\"model-00001.sioq\"}"),
        .ex => try setDoc(f, a, default_meta, extra_map),
        .bi => try setDoc(f, a, meta2 ++ "\"layout_abi\":13}", map2),
        .pq => try setDoc(f, a, meta2 ++ "\"prequant_e2m3\":true}", map2),
        .tt => try setDoc(f, a, meta2 ++ "\"total_size\":9}", map2),
        .zo => {
            try f.rebuild(a, .{ .id = 0, .shards = 2, .abi = 3, .al = 16384, .items = &one_a });
            const img = try image(a, .{ .id = 1, .shards = 2, .abi = 3, .al = 16384, .items = &one_b });
            a.free(f.s1.?);
            f.s1 = img;
            try setDoc(f, a, meta2 ++ "\"layout_abi\":3,\"payload_align_bytes\":0}", map2);
        },
        .cr => {
            try oneShard(f, a, .{ .name = "a" });
            put(u32, f.s0.?, 512 + 236, 1);
        },
        .src => put(u8, s0, 72, 0x99),
        .s1 => {
            put(u32, f.s1.?, 24, 3);
            fixHeader(f.s1.?);
        },
    }
    if (m0.k == .b or m0.k == .h or m0.k == .w or m0.k == .q) if (m0.o < 256) fixHeader(s0);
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
test "SiOQ: two shards, reversed weight_map, byte-exact zero-copy views" {
    // zig fmt: off
    var x = try Fixture.init();
    defer x.deinit();
    try x.write();
    var r = try x.open(null);
    defer r.deinit();
try T.expectEqual(@as(usize, 2), r.all().len); try T.expectEqualStrings("b", r.all()[0].name);
try T.expectEqual(@as(u32, 0), r.find("a").?.shard); try T.expectEqual(@as(u32, 1), r.find("b").?.shard);
    const entry = r.find("a").?.entry;
try T.expectEqual(st.DType.u8, entry.dtype); try T.expectEqual(@as(u8, 1), entry.rank);
try T.expectEqual(@as(usize, 8), entry.shape[0]); try T.expectEqualSlices(u8, item_a.bytes, r.view("a").?);
    try T.expectEqualSlices(u8, item_b.bytes, r.view("b").?);
    try T.expectEqual(@intFromPtr(r.maps[0].?.ptr) + 8192, @intFromPtr(r.view("a").?.ptr));
    try T.expect(r.find("missing") == null and r.view("missing") == null);
// zig fmt: on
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
    const img = try image(T.allocator, .{ .id = 1, .shards = 2, .abi = 1, .items = &mixed });
    defer T.allocator.free(img);
    var name = shardFile(1);
    try tmp.dir.writeFile(T.io, .{ .sub_path = &name, .data = img });
    const meta = "{\"format\":\"sioq\",\"version\":\"0.9.0\",\"layout_abi\":1,\"payload_align_bytes\":0}";
    const pairs = [_]Pair{
        .{ .name = "a", .file = "model-00001.sioq" }, .{ .name = "b", .file = "model-00001.sioq" },
    };
    const idx = try indexText(T.allocator, meta, &pairs);
    defer T.allocator.free(idx);
    try tmp.dir.writeFile(T.io, .{ .sub_path = sioq.index_name, .data = idx });
    var r1 = try sioq.Reader.open(T.allocator, T.io, tmp.dir, null);
    defer r1.deinit();
    try T.expectEqual(@as(usize, 2), r1.all().len);
    try T.expectEqual(st.DType.f16, r1.find("a").?.entry.dtype);
    try T.expectEqual(st.DType.f32, r1.find("b").?.entry.dtype);
    try T.expectEqualSlices(u8, mixed[0].bytes, r1.view("a").?);
    try T.expectEqualSlices(u8, mixed[1].bytes, r1.view("b").?);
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
test "SiOQ: tier refusal precedes wrapper fields and records Why" {
    const cases = [_]struct { tier: u32, e: anyerror }{
        .{ .tier = 20, .e = error.UnsupportedEncoding }, .{ .tier = 65535, .e = error.UnknownEncoding },
    };
    for (cases) |row| {
        var x = try Fixture.init();
        defer x.deinit();
        puts(x.f.s0.?, .{ .{ 512 + 132, row.tier }, .{ 512 + 144, @as(u32, 2) }, .{ 512 + 152, @as(u16, 25) } });
        try x.write();
        var why: sioq.Why = .{ .len = 9, .tier = 1, .shard = 9 };
        try T.expectError(row.e, x.open(&why));
        try T.expectEqual(row.tier, why.tier.?);
        try T.expectEqual(@as(u32, 0), why.shard.?);
        try T.expectEqualStrings("a", why.name[0..why.len]);
    }
}
const Counter = struct { m: usize = 0, u: usize = 0, f: usize = 0 };
// zig fmt: off
fn countingMap(ctx: ?*anyopaque, size: usize, fd: std.posix.fd_t) sioq.Refusal!Mapped {
    if (comptime !sioq.supported) return error.MappingUnsupported;
    const cnt: *Counter = @ptrCast(@alignCast(ctx.?)); cnt.m += 1;
    if (cnt.f != 0 and cnt.m >= cnt.f) return error.MapFailed; return sioq.Mapper.real.map(null, size, fd);
}
fn countingUnmap(ctx: ?*anyopaque, mapped: Mapped) void {
    if (comptime !sioq.supported) return; const cnt: *Counter = @ptrCast(@alignCast(ctx.?)); cnt.u += 1;
    sioq.Mapper.real.unmap(null, mapped);
}
// zig fmt: on
test "SiOQ: map failures, injected cleanup, handles and unreadable shards" {
    // zig fmt: off
    var x = try Fixture.init();
    defer x.deinit();
    var ctr: Counter = .{};
    var why: sioq.Why = .{ .len = 7, .tier = 3, .shard = 1 };
    const base_fd = try fdCount(T.io);
try T.expectError(error.MissingIndex, x.open(&why)); try T.expectEqual(sioq.Why{}, why);
try T.expectEqual(base_fd, try fdCount(T.io)); try x.write();
    const mapper = sioq.Mapper{ .ctx = &ctr, .map = countingMap, .unmap = countingUnmap };
    ctr = .{ .f = 2 };
    defer ctr.f = 0;
    try T.expectError(error.MapFailed, sioq.Reader.openWith(T.allocator, T.io, x.tmp.dir, null, mapper));
try T.expectEqual([2]usize{ 2, 1 }, [2]usize{ ctr.m, ctr.u }); try T.expectEqual(base_fd, try fdCount(T.io));
    ctr = .{};
    why = .{ .len = 7, .tier = 3, .shard = 1 };
    var ok = try sioq.Reader.openWith(T.allocator, T.io, x.tmp.dir, &why, mapper);
    ok.deinit();
try T.expectEqual([2]usize{ 2, 2 }, [2]usize{ ctr.m, ctr.u }); try T.expectEqual(sioq.Why{}, why);
    try T.expectEqual(base_fd, try fdCount(T.io));
    var missing = try Fixture.init();
    defer missing.deinit();
try mutate(&missing.f, T.allocator, mut_missing); try missing.write();
    const before = try fdCount(T.io);
    ctr = .{};
    try T.expectError(error.MissingShard, sioq.Reader.openWith(T.allocator, T.io, missing.tmp.dir, null, mapper));
try T.expectEqual([2]usize{ 1, 1 }, [2]usize{ ctr.m, ctr.u }); try T.expectEqual(before, try fdCount(T.io));
try mutate(&missing.f, T.allocator, mut_payload_crc); try missing.write();
    ctr = .{};
    try T.expectError(error.PayloadCrc, sioq.Reader.openWith(T.allocator, T.io, missing.tmp.dir, null, mapper));
try T.expectEqual([2]usize{ 1, 1 }, [2]usize{ ctr.m, ctr.u }); try T.expectEqual(before, try fdCount(T.io));
try missing.tmp.dir.deleteFile(T.io, "model-00000.sioq"); try T.expectError(error.MissingShard, missing.open(null));
try T.expectEqual(before, try fdCount(T.io)); try x.tmp.dir.deleteFile(T.io, "model-00001.sioq");
    try x.tmp.dir.symLink(T.io, "model-00000.sioq", "model-00001.sioq", .{});
    const sym_fd = try fdCount(T.io);
try T.expectError(error.IoFailure, x.open(null)); try T.expectEqual(sym_fd, try fdCount(T.io));
    const file = try x.tmp.dir.createFile(T.io, sioq.index_name, .{});
    defer file.close(T.io);
    try file.setLength(T.io, sioq.max_json_bytes + 1);
    const held_fd = try fdCount(T.io);
try T.expectError(error.TooLarge, x.open(null)); try T.expectEqual(held_fd, try fdCount(T.io));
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
// zig fmt: on
}
test "SiOQ: opening under allocation failure only ever reports OutOfMemory" {
    var x = try Fixture.init();
    defer x.deinit();
    try x.write();
    try T.checkAllAllocationFailures(T.allocator, openOnce, .{ T.io, x.tmp.dir });
}
fn openOnce(gpa: Allocator, io: Io, dir: Io.Dir) !void {
    var r = sioq.Reader.open(gpa, io, dir, null) catch |e|
        return if (e == error.OutOfMemory) error.OutOfMemory else error.UnexpectedRefusal;
    r.deinit();
}
// zig fmt: off
fn fdCount(io: Io) !usize {
    var d = try Io.Dir.cwd().openDir(io, "/dev/fd", .{ .iterate = true }); defer d.close(io);
    var n: usize = 0; var it = d.iterate(); while (try it.next(io)) |_| n += 1; return n;
}
// zig fmt: on
test "SiOQ: shard and record refusals come from one mutation table" {
    for (muts) |m0| {
        var x = try Fixture.init();
        defer x.deinit();
        try mutate(&x.f, T.allocator, m0);
        try x.write();
        if (x.open(null)) |r| {
            var rr = r;
            rr.deinit();
            return error.UnexpectedOpen;
        } else |e| {
            if (e != m0.w) {
                std.debug.print("case {s}: wanted {s}, got {s}\n", .{ m0.n, @errorName(m0.w), @errorName(e) });
                return error.WrongRefusal;
            }
        }
    }
}
fn longKey(a: Allocator, len: usize) ![]u8 {
    var long: [160]u8 = @splat('x');
    return std.mem.concat(a, u8, &.{
        "{\"metadata\":",            default_meta, ",\"weight_map\":{\"", long[0..len],
        "\":\"model-00000.sioq\"}}",
    });
}
test "SiOQ: index-only refusals" {
    const a = T.allocator;
    const bad = error.BadIndex;
    const inv = error.InvalidName;
    const map_a = "{\"a\":\"model-00000.sioq\"}";
    const gm = "{\"metadata\":" ++ default_meta ++ ",\"weight_map\":{\"a\":\"model-00000.sioq\"}";
    const good = gm ++ "}";
    const dup_meta = md(",\"form\\u0061t\":\"sioq\"");
    const dup_map = "{\"a\":\"model-00000.sioq\",\"\\u0061\":\"model-00001.sioq\"}";
    // zig fmt: off
    const raw = [_]@Tuple(&.{ []const u8, anyerror }){
        .{ good[0 .. good.len - 1], error.TruncatedIndex }, .{ "", error.TruncatedIndex }, .{ good ++ "{}", bad },
        .{ "[]", bad }, .{ "{\"weight_map\":{\"a\":\"model-00000.sioq\"}}", bad }, .{ gm ++ ",\"extra\":1}", bad },
        .{ gm ++ ",}", bad },
        .{ "{\"metadata\":" ++ default_meta ++ ",\"met\\u0061data\":" ++ default_meta ++
            ",\"weight_map\":" ++ map_a ++ "}", bad },
    };
    for (raw) |c| try T.expectError(c[1], sioq.parseIndex(a, c[0]));
    const cases = [_]@Tuple(&.{ []const u8, []const u8, anyerror }){
        .{ default_meta, "{}", error.EmptyIndex }, .{ "{\"format\":\"sioq2\",\"version\":\"0.9.0\"}", map_a, bad },
        .{ "{\"format\":\"sioq\",\"version\":\"0.9.1\"}", map_a, bad }, .{ "{\"version\":\"0.9.0\"}", map_a, bad },
        .{ "{\"format\":\"sioq\"}", map_a, bad }, .{ dup_meta, map_a, bad },
        .{ default_meta, dup_map, error.DuplicateName }, .{ default_meta, "5", bad },
        .{ default_meta, "{\"a\":\"../model-00000.sioq\"}", error.BadShardName },
        .{ default_meta, "{\"a\":\"model-000a0.sioq\"}", error.BadShardName },
        .{ default_meta, "{\"a\":\"model-00064.sioq\"}", error.AbsentShard },
        .{ md(",\"layout_abi\":13"), map_a, error.UnsupportedAbi },
        .{ md(",\"payload_align_bytes\":64"), map_a, error.Misaligned },
        .{ md(",\"layout_abi\":1,\"payload_align_bytes\":4096"), map_a, error.Misaligned },
        .{ md(",\"total_size\":\"8\""), map_a, bad }, .{ md(",\"total_size\":-1"), map_a, bad },
        .{ md(",\"total_size\":-0"), map_a, bad }, .{ md(",\"total_size\":1.0"), map_a, bad },
        .{ md(",\"total_size\":1e2"), map_a, bad }, .{ md(",\"layout_abi\":-0"), map_a, bad },
        .{ md(",\"prequant_e2m3\":true"), map_a, error.UnsupportedEncoding },
        .{ md(",\"deep\":[[[[[[[[[[1]]]]]]]]]]"), map_a, bad }, .{ md(",\"opaque\":{\"x\":1,\"x\":2}"), map_a, bad },
        .{ md(",\"opaque\":[{\"x\":1,\"\\u0078\":2}]"), map_a, bad },
        .{ default_meta, "{\"\":\"model-00000.sioq\"}", inv },
        .{ default_meta, "{\"__metadata__\":\"model-00000.sioq\"}", inv },
        .{ default_meta, "{\"__sioq_tensor_meta__\":\"model-00000.sioq\"}", inv },
    };
// zig fmt: on
    for (cases) |c| {
        const text = try std.fmt.allocPrint(a, "{{\"metadata\":{s},\"weight_map\":{s}}}", .{ c[0], c[1] });
        defer a.free(text);
        try T.expectError(c[2], sioq.parseIndex(a, text));
    }
    const good_metas = [_][]const u8{
        "{\"format\":\"si\\u006fq\",\"version\":\"0.9.\\u0030\"}", md(",\"opaque\":[{\"x\":1},{\"x\":2}]"),
    };
    for (good_metas) |j| {
        const text = try std.fmt.allocPrint(a, "{{\"metadata\":{s},\"weight_map\":{s}}}", .{ j, map_a });
        defer a.free(text);
        var ok = try sioq.parseIndex(a, text);
        ok.deinit();
    }
    const k128 = try longKey(a, 128);
    defer a.free(k128);
    try T.expectError(error.NameTooLong, sioq.parseIndex(a, k128));
    const k127 = try longKey(a, 127);
    defer a.free(k127);
    var index = try sioq.parseIndex(a, k127);
    index.deinit();
}
fn checkFifo(dir: Io.Dir, name: S) !void {
    const root = try dir.realPathFileAlloc(T.io, ".", T.allocator);
    defer T.allocator.free(root);
    const path = try std.fs.path.joinZ(T.allocator, &.{ root, name });
    defer T.allocator.free(path);
    try T.expectEqual(@as(c_int, 0), mkfifo(path.ptr, 0o600));
    _ = alarm(2);
    defer _ = alarm(0);
    try T.expectError(error.IoFailure, sioq.Reader.open(T.allocator, T.io, dir, null));
}
test "SiOQ: FIFO index, FIFO shard and permission failures" {
    // zig fmt: off
    if (comptime !sioq.supported) return error.SkipZigTest;
    var x = try Fixture.init();
    defer x.deinit();
    try checkFifo(x.tmp.dir, sioq.index_name); try x.tmp.dir.deleteFile(T.io, sioq.index_name); try x.write();
    try x.tmp.dir.deleteFile(T.io, "model-00001.sioq"); try checkFifo(x.tmp.dir, "model-00001.sioq");
    try x.tmp.dir.deleteFile(T.io, "model-00001.sioq"); try x.write();
    if (std.c.geteuid() != 0) {
        try x.tmp.dir.setFilePermissions(T.io, "model-00001.sioq", .fromMode(0), .{});
        defer x.tmp.dir.setFilePermissions(T.io, "model-00001.sioq", .fromMode(0o644), .{}) catch {};
        const before = try fdCount(T.io); try T.expectError(error.IoFailure, x.open(null));
        try T.expectEqual(before, try fdCount(T.io));
    }
    // zig fmt: on
}
fn keysJson(a: Allocator, n: usize) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.append(a, '{');
    var buf: [32]u8 = undefined;
    for (0..n) |i| {
        if (i != 0) try out.append(a, ',');
        try out.appendSlice(a, try std.fmt.bufPrint(&buf, "\"{d}\":0", .{i}));
    }
    try out.append(a, '}');
    return out.toOwnedSlice(a);
}
fn metaDoc(a: Allocator, obj: S) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"metadata\":{{\"format\":\"sioq\"," ++
        "\"version\":\"0.9.0\",\"opaque\":{s}}},\"weight_map\":{{\"a\":\"model-00000.sioq\"}}}}", .{obj});
}
test "SiOQ: embedded and aggregate metadata key caps" {
    var arena = std.heap.ArenaAllocator.init(T.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var ok = try sioq.parseIndex(a, try metaDoc(a, try keysJson(a, sioq.max_names - 3)));
    ok.deinit();
    try T.expectError(error.TooLarge, sioq.parseIndex(a, try metaDoc(a, try keysJson(a, sioq.max_names - 2))));
    const img = try image(a, .{ .id = 0, .shards = 1, .items = &one_a, .raw = try keysJson(a, sioq.max_names + 1) });
    var tmp = T.tmpDir(.{});
    defer tmp.cleanup();
    var name = shardFile(0);
    try tmp.dir.writeFile(T.io, .{ .sub_path = &name, .data = img });
    const idx = try indexText(a, default_meta, &[_]Pair{.{ .name = "a", .file = "model-00000.sioq" }});
    try tmp.dir.writeFile(T.io, .{ .sub_path = sioq.index_name, .data = idx });
    try T.expectError(error.TooLarge, sioq.Reader.open(a, T.io, tmp.dir, null));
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
