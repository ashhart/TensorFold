//! SiOQ 9.0 indexed L0 wrapper: an index JSON, per-shard 256-byte wire records, eager CRC-32C and read-only maps.
const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const crc32c = std.hash.crc.@"CRC-32/ISCSI";
pub const index_name = "model.sioq.index.json";
pub const max_names: usize = 1_000_000;
pub const max_json_bytes: usize = 100_000_000;
pub const supported = builtin.os.tag == .macos or builtin.os.tag == .linux;
const Map = []align(std.heap.page_size_min) const u8;
const header_bytes: usize = 256;
const record_bytes: usize = 256;
const version_major: u16 = 9;
const version_minor: u16 = 0;
const profile_l0: u32 = 0;
const aux_tier: u32 = 25;
const meta_name = "__sioq_tensor_meta__";
const max_shards: u32 = 64;
const magic: u64 = 0x31303030514f4953; // "SIOQ0001", read little-endian
const flags_known: u32 = (1 << 20) | (1 << 23) | (1 << 24);
const flag_aux: u32 = 1 << 23;
const flag_canonical: u32 = 1 << 24;
const ErrRt = error{ OutOfMemory, IoFailure, MapFailed, MappingUnsupported, MissingIndex, MissingShard, TooLarge };
const ErrDoc = error{ Overflow, BadIndex, TruncatedIndex, BadShardName, AbsentShard, IndexMismatch };
const ErrIndex = error{ EmptyIndex, EmptyShard, InvalidName, NameTooLong, DuplicateName, TruncatedHeader };
const ErrName = error{ BadMagic, UnsupportedMajor, UnsupportedMinor, BadHeader, HeaderCrc, UnsupportedProfile };
const ErrShard = error{ UnsupportedAbi, UnsupportedFlags, ShardMismatch, BadTable, TruncatedTable, Misaligned };
const ErrData = error{ OutOfBounds, Overlap, UnknownEncoding, UnsupportedEncoding, BadMetadata, PayloadCrc };
pub const Refusal = ErrRt || ErrDoc || ErrIndex || ErrName || ErrShard || ErrData;
pub const Why = struct { name: [127]u8 = @splat(0), len: u8 = 0, tier: ?u32 = null, shard: ?u32 = null };
/// Borrowed from Reader until deinit; entry offsets are absolute file offsets, not header-relative.
pub const Tensor = struct { name: []const u8, shard: u32, tier: u32, entry: st.Entry, bytes: []const u8 };
/// Move-only by convention; deinit once. Owns its arena and decoded names, which borrow this Index.
pub const Index = struct {
    arena: std.heap.ArenaAllocator,
    names: std.StringArrayHashMapUnmanaged(u32),
    layout_abi: ?u32 = null,
    payload_align_bytes: ?u32 = null,
    total_size: ?u64 = null,
    pub fn deinit(self: *Index) void {
        self.arena.deinit();
        self.* = undefined;
    }
};
const Wire = struct {
    id: u32,
    shards: u32,
    count: usize,
    abi: u32,
    align_bytes: u64,
    payload: u64,
    size: usize,
    source: [32]u8,
    expect: usize,
};
const Rec = struct { name: []const u8, tier: u32, data: usize, len: usize, crc: u32 };
/// Injection seam larger than planned API; map/unmap paired; ctx must outlive Reader.deinit (cleanup reads it).
pub const Mapper = struct {
    ctx: ?*anyopaque,
    map: *const fn (ctx: ?*anyopaque, size: usize, fd: std.posix.fd_t) Refusal!Map,
    unmap: *const fn (ctx: ?*anyopaque, m: Map) void,
    pub const real: Mapper = .{ .ctx = null, .map = mapReal, .unmap = unmapReal };
    fn mapReal(_: ?*anyopaque, size: usize, fd: std.posix.fd_t) Refusal!Map {
        return std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch error.MapFailed;
    }
    fn unmapReal(_: ?*anyopaque, m: Map) void {
        std.posix.munmap(@constCast(m));
    }
};
/// Move-only; deinit once. Owns index/maps/tensors; names/views borrow; keep files immutable (maps unstable on change).
pub const Reader = struct {
    gpa: Allocator,
    index: Index,
    maps: [max_shards]?Map,
    tensors: []Tensor,
    /// Injected Mapper.ctx must remain alive until Reader.deinit because cleanup reads it.
    mapper: Mapper,
    /// Opens a wrapper directory; clears why on entry and copies refusal details for encoding and CRC errors.
    pub fn open(gpa: Allocator, io: Io, dir: Io.Dir, why: ?*Why) Refusal!Reader {
        if (comptime supported) return openWith(gpa, io, dir, why, Mapper.real);
        if (why) |w| w.* = .{};
        return error.MappingUnsupported;
    }
    /// Like open with an injected paired mapper; unsupported targets clear why and return MappingUnsupported.
    pub fn openWith(gpa: Allocator, io: Io, dir: Io.Dir, why: ?*Why, mapper: Mapper) Refusal!Reader {
        if (why) |w| w.* = .{};
        if (comptime !supported) return error.MappingUnsupported;
        var index: Index = .{ .arena = .init(gpa), .names = .empty };
        var maps: [max_shards]?Map = @splat(null);
        var tensors: ?[]Tensor = null;
        var seen: ?[]bool = null;
        errdefer {
            for (maps) |m| if (m) |x| mapper.unmap(mapper.ctx, x);
            if (seen) |s| gpa.free(s);
            if (tensors) |t| gpa.free(t);
            index.deinit();
        }
        const bytes = try readIndex(gpa, io, dir);
        defer gpa.free(bytes);
        index = try parseIndex(gpa, bytes);
        var expect: [max_shards]usize = @splat(0);
        var min_id: u32 = max_shards;
        var max_id: u32 = 0;
        var names = index.names.iterator();
        while (names.next()) |kv| {
            const id = kv.value_ptr.*;
            if (id >= max_shards) return error.AbsentShard;
            expect[id] += 1;
            min_id = @min(min_id, id);
            max_id = @max(max_id, id);
        }
        var k = min_id;
        while (k <= max_id) : (k += 1) if (expect[k] == 0) return error.AbsentShard;
        var first: Wire = undefined;
        var id = min_id;
        while (true) : (id += 1) {
            const map = try openShard(io, dir, id, mapper);
            maps[id] = map;
            var w = try wire(map, id);
            w.expect = expect[id];
            if (id == min_id) {
                first = w;
                if (max_id + 1 != w.shards) return error.AbsentShard;
                if (index.layout_abi) |abi| if (abi != w.abi) return error.IndexMismatch;
                if (index.payload_align_bytes) |raw| {
                    const hint = if (raw == 0) alignDefault(w.abi).? else raw;
                    if (hint != w.align_bytes) return error.IndexMismatch;
                }
                const n = index.names.count();
                seen = gpa.alloc(bool, n) catch return error.OutOfMemory;
                tensors = gpa.alloc(Tensor, n) catch return error.OutOfMemory;
                @memset(seen.?, false);
            } else if (w.shards != first.shards or w.abi != first.abi or w.align_bytes != first.align_bytes or
                !std.mem.eql(u8, &w.source, &first.source)) return error.ShardMismatch;
            try fillShard(gpa, map, w, &index, seen.?, tensors.?, why);
            if (id + 1 == first.shards) break;
        }
        const rows = tensors.?;
        var total: u64 = 0;
        for (rows) |t| total = std.math.add(u64, total, t.bytes.len) catch return error.Overflow;
        if (index.total_size) |want| if (want != total) return error.IndexMismatch;
        gpa.free(seen.?);
        seen = null;
        return .{ .gpa = gpa, .index = index, .maps = maps, .tensors = rows, .mapper = mapper };
    }
    /// Borrowed tensor slice in index insertion order; valid until deinit.
    pub fn all(self: *const Reader) []const Tensor {
        return self.tensors;
    }
    /// Borrowed tensor for name or null; pointer and name bytes stay valid until deinit.
    pub fn find(self: *const Reader, name: []const u8) ?*const Tensor {
        return &self.tensors[self.index.names.getIndex(name) orelse return null];
    }
    /// Borrowed bytes or null when absent; an empty tensor is a non-null empty slice, valid until deinit.
    pub fn view(self: *const Reader, name: []const u8) ?[]const u8 {
        return (self.find(name) orelse return null).bytes;
    }
    /// Unmaps each backing map once and frees index and tensors; call exactly once.
    pub fn deinit(self: *Reader) void {
        for (self.maps) |m| if (m) |x| self.mapper.unmap(self.mapper.ctx, x);
        self.index.deinit();
        if (self.tensors.len != 0) self.gpa.free(self.tensors);
        self.* = undefined;
    }
};
fn openRegular(io: Io, dir: Io.Dir, name: []const u8, missing: Refusal) Refusal!Io.File {
    if (comptime !supported) return error.MappingUnsupported;
    var flags: std.posix.O = .{ .ACCMODE = .RDONLY, .NOFOLLOW = true, .NONBLOCK = true };
    if (@hasField(std.posix.O, "CLOEXEC")) flags.CLOEXEC = true;
    if (@hasField(std.posix.O, "NOCTTY")) flags.NOCTTY = true;
    const fd = std.posix.openat(dir.handle, name, flags, 0) catch |e|
        return if (e == error.FileNotFound) missing else error.IoFailure;
    const file: Io.File = .{ .handle = fd, .flags = .{ .nonblocking = true } };
    errdefer file.close(io);
    if ((file.stat(io) catch return error.IoFailure).kind != .file) return error.IoFailure;
    return file;
}
fn readIndex(gpa: Allocator, io: Io, dir: Io.Dir) Refusal![]u8 {
    const file = try openRegular(io, dir, index_name, error.MissingIndex);
    defer file.close(io);
    const size = std.math.cast(usize, file.length(io) catch return error.IoFailure) orelse return error.TooLarge;
    if (size > max_json_bytes) return error.TooLarge;
    const bytes = gpa.alloc(u8, size) catch return error.OutOfMemory;
    errdefer gpa.free(bytes);
    if ((file.readPositionalAll(io, bytes, 0) catch return error.IoFailure) != bytes.len) return error.IoFailure;
    return bytes;
}
fn openShard(io: Io, dir: Io.Dir, id: u32, mapper: Mapper) Refusal!Map {
    var name = "model-00000.sioq".*;
    name[10] = '0' + @as(u8, @intCast(id % 10));
    name[9] = '0' + @as(u8, @intCast(id / 10 % 10));
    const file = try openRegular(io, dir, &name, error.MissingShard);
    defer file.close(io);
    const size = std.math.cast(usize, file.length(io) catch return error.IoFailure) orelse return error.TooLarge;
    if (size < header_bytes) return error.TruncatedHeader;
    return mapper.map(mapper.ctx, size, file.handle);
}
fn checkName(name: []const u8) Refusal!void {
    if (name.len == 0) return error.InvalidName;
    if (name.len > 127) return error.NameTooLong;
    if (!std.unicode.utf8ValidateSlice(name)) return error.InvalidName;
    if (std.mem.indexOfScalar(u8, name, 0) != null) return error.InvalidName;
    if (std.mem.eql(u8, name, "__metadata__")) return error.InvalidName;
}
fn at(comptime T: type, b: []const u8, off: usize) T {
    return std.mem.readInt(T, b[off..][0..@sizeOf(T)], .little);
}
fn alignDefault(abi: u32) ?u64 {
    if (abi <= 2) return 16384;
    return if (abi <= 12 or abi == 16) 4096 else null;
}
fn refuse(why: ?*Why, name: []const u8, tier: ?u32, shard: u32, e: Refusal) Refusal {
    if (why) |w| {
        w.len = @intCast(@min(name.len, w.name.len));
        @memcpy(w.name[0..w.len], name[0..w.len]);
        w.tier = tier;
        w.shard = shard;
    }
    return e;
}
fn wire(map: Map, id: u32) Refusal!Wire {
    const size = map.len;
    if (size < header_bytes) return error.TruncatedHeader;
    if (at(u64, map, 0) != magic) return error.BadMagic;
    if (at(u16, map, 8) != version_major) return error.UnsupportedMajor;
    if (at(u16, map, 10) != version_minor) return error.UnsupportedMinor;
    if (at(u32, map, 12) != header_bytes) return error.BadHeader;
    var head: [header_bytes]u8 = map[0..header_bytes].*;
    @memset(head[68..72], 0);
    var h = crc32c.init();
    h.update(&head);
    if (h.final() != at(u32, map, 68)) return error.HeaderCrc;
    if (at(u32, map, 16) != profile_l0) return error.UnsupportedProfile;
    const abi = at(u32, map, 168);
    const fallback = alignDefault(abi) orelse return error.UnsupportedAbi;
    const raw = at(u32, map, 172);
    const page: u64 = if (raw == 0) fallback else raw;
    if ((page != 4096 and page != 16384) or page < fallback) return error.Misaligned;
    const flags = at(u32, map, 64);
    if (flags & ~flags_known != 0 or flags & flag_aux == 0) return error.UnsupportedFlags;
    if (flags & flag_canonical != 0 and abi != 16) return error.UnsupportedFlags;
    if (at(u16, map, 176) != 0 or at(u16, map, 178) != 0 or
        at(u16, map, 180) != 0) return error.BadHeader;
    if (at(u16, map, 182) != 0 or !std.mem.allEqual(u8, map[184..header_bytes], 0))
        return error.BadHeader;
    const shards = at(u32, map, 24);
    if (shards == 0 or shards > max_shards) return error.BadHeader;
    if (at(u32, map, 20) != id or at(u32, map, 20) >= shards) return error.ShardMismatch;
    if (at(u64, map, 32) < size) return error.BadHeader;
    const count = at(u32, map, 28);
    if (count < 2) return error.EmptyShard;
    if (at(u64, map, 40) != header_bytes) return error.BadTable;
    const rows = std.math.mul(u64, count, record_bytes) catch return error.Overflow;
    const table_end = std.math.add(u64, header_bytes, rows) catch return error.Overflow;
    if (table_end > size) return error.TruncatedTable;
    const payload = at(u64, map, 48);
    const payload_end = std.math.add(u64, payload, at(u64, map, 56)) catch return error.Overflow;
    if (payload_end > size) return error.OutOfBounds;
    const slack = (page - table_end % page) % page;
    if (payload != std.math.add(u64, table_end, slack) catch return error.Overflow)
        return error.Misaligned;
    if (payload_end < @as(u64, size)) return error.BadHeader;
    if (@as(u64, size) % page != 0) return error.Misaligned;
    return .{
        .id = id,
        .shards = shards,
        .count = count,
        .abi = abi,
        .align_bytes = page,
        .payload = payload,
        .size = size,
        .source = map[72..104].*,
        .expect = 0,
    };
}
fn record(win: []const u8, w: Wire, aux: bool, why: ?*Why) Refusal!Rec {
    const name_end = std.mem.indexOfScalar(u8, win[0..128], 0) orelse return error.NameTooLong;
    const name = win[0..name_end];
    try checkName(name);
    if (!std.mem.allEqual(u8, win[name_end..128], 0)) return error.InvalidName;
    if (at(u32, win, 128) != w.id) return error.ShardMismatch;
    const tier = at(u32, win, 132);
    const reserve = win[240..256];
    if (aux) {
        if (!std.mem.eql(u8, name, meta_name)) return error.BadMetadata;
        if (tier != aux_tier) return refuse(why, name, tier, w.id, error.UnsupportedEncoding);
    } else {
        if (std.mem.eql(u8, name, meta_name)) return error.InvalidName;
        if (tier > 3) {
            const e: Refusal = if (tier <= aux_tier) error.UnsupportedEncoding else error.UnknownEncoding;
            return refuse(why, name, tier, w.id, e);
        }
    }
    if (at(u64, win, 188) != 0 or at(u64, win, 196) != 0 or
        at(u64, win, 204) != 0 or at(u64, win, 212) != 0) return error.BadMetadata;
    if (at(u32, win, 140) != 0 or at(u32, win, 144) != 0 or
        at(u32, win, 148) != 0) return error.BadMetadata;
    if (at(u16, win, 152) != 0 or at(u16, win, 154) != 0) return error.BadMetadata;
    if (at(u64, win, 220) != 0 or at(u64, win, 228) != 0) return error.BadMetadata;
    if (aux) {
        if (reserve[8] == 0) return error.BadMetadata;
        if (reserve[8] != 0x10) return refuse(why, name, tier, w.id, error.UnsupportedEncoding);
        if (reserve[9] != 1 or reserve[10] != 0) return error.BadMetadata;
        if (!std.mem.allEqual(u8, reserve[0..8], 0) or
            !std.mem.allEqual(u8, reserve[11..16], 0)) return error.BadMetadata;
    } else {
        if (at(u32, win, 136) != 1 or at(u32, win, 164) != 1 or
            at(u32, win, 168) != 1) return error.BadMetadata;
        if (!std.mem.allEqual(u8, reserve, 0)) return error.BadMetadata;
    }
    const data = at(u64, win, 172);
    const len = at(u64, win, 180);
    const end = std.math.add(u64, data, len) catch return error.Overflow;
    if (aux and (data != w.payload or len == 0)) return error.BadMetadata;
    if (len == 0) {
        if (data != 0) return error.BadMetadata;
        return .{ .name = name, .tier = tier, .data = 0, .len = 0, .crc = at(u32, win, 236) };
    }
    if (data % w.align_bytes != 0) return error.Misaligned;
    if (data < w.payload) return error.OutOfBounds;
    if (end > @as(u64, w.size)) return error.OutOfBounds;
    const data_idx = std.math.cast(usize, data) orelse return error.OutOfBounds;
    const len_idx = std.math.cast(usize, len) orelse return error.OutOfBounds;
    return .{ .name = name, .tier = tier, .data = data_idx, .len = len_idx, .crc = at(u32, win, 236) };
}
fn shapeError(e: anyerror) Refusal {
    return if (e == error.OutOfMemory) error.OutOfMemory else error.BadMetadata;
}
fn jsonError(e: anyerror) Refusal {
    return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.UnexpectedEndOfInput => error.TruncatedIndex,
        else => error.BadIndex,
    };
}
fn metaShape(bytes: []const u8, arena: Allocator) Refusal!void {
    nesting(bytes, arena) catch |e| return shapeError(e);
    var scan = std.json.Scanner.initCompleteInput(arena, bytes);
    var tok = scan.nextAllocMax(arena, .alloc_if_needed, max_json_bytes) catch |e| return shapeError(e);
    if (tok != .object_begin) return error.BadMetadata;
    var ordinary: usize = 0;
    while (true) {
        tok = scan.nextAllocMax(arena, .alloc_if_needed, max_json_bytes) catch |e| return shapeError(e);
        if (tok == .object_end) break;
        const key = text(tok) orelse return error.BadMetadata;
        if (std.mem.eql(u8, key, "__metadata__")) {
            const kind = scan.peekNextTokenType() catch return error.BadMetadata;
            if (kind != .object_begin) return error.BadMetadata;
        } else {
            if (ordinary >= max_names) return error.TooLarge;
            ordinary += 1;
        }
        scan.skipValue() catch |e| return shapeError(e);
    }
    tok = scan.nextAllocMax(arena, .alloc_if_needed, max_json_bytes) catch |e| return shapeError(e);
    if (tok != .end_of_document) return error.BadMetadata;
}
fn fillShard(a: Allocator, m: Map, w: Wire, idx: *const Index, seen: []bool, rows: []Tensor, why: ?*Why) Refusal!void {
    if (w.count > idx.names.count() + 1) return error.TooLarge;
    const meta = try record(m[header_bytes..][0..record_bytes], w, true, why);
    if (meta.len > max_json_bytes) return error.TooLarge;
    if (crc32c.hash(m[meta.data..][0..meta.len]) != meta.crc)
        return refuse(why, meta.name, meta.tier, w.id, error.PayloadCrc);
    const meta_end = std.math.add(usize, meta.data, meta.len) catch return error.Overflow;
    if (meta_end > w.size) return error.OutOfBounds;
    var scratch: std.heap.ArenaAllocator = .init(a);
    defer scratch.deinit();
    const meta_bytes = m[meta.data..][0..meta.len];
    try metaShape(meta_bytes, scratch.allocator());
    const header = st.parseHeader(scratch.allocator(), meta_bytes, w.size) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.DuplicateField => error.DuplicateName,
        error.OverlappingTensors => error.Overlap,
        else => error.BadMetadata,
    };
    if (header.contains(meta_name)) return error.BadMetadata;
    var routed: usize = 0;
    var i: usize = 1;
    while (i < w.count) : (i += 1) {
        const row = std.math.mul(usize, i, record_bytes) catch return error.Overflow;
        const off = std.math.add(usize, header_bytes, row) catch return error.Overflow;
        const rec = try record(m[off..][0..record_bytes], w, false, why);
        const slot = idx.names.getIndex(rec.name) orelse return error.IndexMismatch;
        if (seen[slot]) return error.DuplicateName;
        if (idx.names.values()[slot] != w.id) return error.IndexMismatch;
        if (rec.len > 0 and rec.data < meta_end) return error.Overlap;
        const entry = header.get(rec.name) orelse return error.BadMetadata;
        if (!switch (rec.tier) {
            1 => entry.dtype == .f16,
            2 => entry.dtype == .f32,
            3 => entry.dtype == .f8_e4m3,
            else => entry.dtype != .f16 and entry.dtype != .f32 and entry.dtype != .f8_e4m3,
        }) return error.BadMetadata;
        const rec_end = std.math.add(usize, rec.data, rec.len) catch return error.Overflow;
        if (rec.len == 0) {
            if (entry.begin != entry.end) return error.BadMetadata;
            if (entry.begin < meta_end or entry.begin > w.size) return error.BadMetadata;
            if (@as(u64, entry.begin) % w.align_bytes != 0) return error.Misaligned;
        } else if (entry.begin != rec.data or entry.end != rec_end) return error.BadMetadata;
        if (crc32c.hash(m[rec.data..][0..rec.len]) != rec.crc)
            return refuse(why, rec.name, rec.tier, w.id, error.PayloadCrc);
        seen[slot] = true;
        routed += 1;
        const key = idx.names.keys()[slot];
        const bytes = if (rec.len == 0) &.{} else m[rec.data..][0..rec.len];
        rows[slot] = .{ .name = key, .shard = w.id, .tier = rec.tier, .entry = entry, .bytes = bytes };
    }
    if (routed != w.expect) return error.IndexMismatch;
    if (header.count() != routed) return error.BadMetadata;
}
fn document(c: *Cursor, out: *Index) Refusal!void {
    try c.next();
    if (c.tok != .object_begin) return error.BadIndex;
    var have_meta = false;
    var have_map = false;
    while (true) {
        try c.next();
        if (c.tok == .object_end) break;
        const key = text(c.tok) orelse return error.BadIndex;
        if (std.mem.eql(u8, key, "metadata")) {
            if (have_meta) return error.BadIndex;
            have_meta = true;
            try metadata(c, out);
        } else if (std.mem.eql(u8, key, "weight_map")) {
            if (have_map) return error.BadIndex;
            have_map = true;
            try weightMap(c, out);
        } else return error.BadIndex;
    }
    if (!have_meta or !have_map) return error.BadIndex;
    try c.next();
    if (c.tok != .end_of_document) return error.BadIndex;
    if (out.names.count() == 0) return error.EmptyIndex;
}
fn uniqueValue(c: *Cursor, arena: Allocator, keys: *usize) Refusal!void {
    switch (c.tok) {
        .object_begin => {
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(arena);
            while (true) {
                try c.next();
                if (c.tok == .object_end) break;
                const key = text(c.tok) orelse return error.BadIndex;
                if (keys.* >= max_names) return error.TooLarge;
                keys.* += 1;
                const gop = seen.getOrPut(arena, key) catch return error.OutOfMemory;
                if (gop.found_existing) return error.BadIndex;
                try c.next();
                try uniqueValue(c, arena, keys);
            }
        },
        .array_begin => {
            while (true) {
                try c.next();
                if (c.tok == .array_end) break;
                try uniqueValue(c, arena, keys);
            }
        },
        .object_end, .array_end, .end_of_document => return error.BadIndex,
        else => {},
    }
}
/// Separate metadata key budget counts format, version, opaque direct keys and every nested object key, not weight_map.
fn metadata(c: *Cursor, out: *Index) Refusal!void {
    try c.next();
    if (c.tok != .object_begin) return error.BadIndex;
    const arena = out.arena.allocator();
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer seen.deinit(arena);
    var keys: usize = 0;
    var have_format = false;
    var have_version = false;
    while (true) {
        try c.next();
        if (c.tok == .object_end) break;
        const key = text(c.tok) orelse return error.BadIndex;
        if (keys >= max_names) return error.TooLarge;
        keys += 1;
        const gop = seen.getOrPut(arena, key) catch return error.OutOfMemory;
        if (gop.found_existing) return error.BadIndex;
        if (std.mem.eql(u8, key, "format") or std.mem.eql(u8, key, "version")) {
            try c.next();
            const want = if (key[0] == 'f') "sioq" else "0.9.0";
            if (!std.mem.eql(u8, text(c.tok) orelse return error.BadIndex, want)) return error.BadIndex;
            if (key[0] == 'f') have_format = true else have_version = true;
        } else if (std.mem.eql(u8, key, "layout_abi")) {
            try c.next();
            const abi = try unsigned(c, u32);
            if (alignDefault(abi) == null) return error.UnsupportedAbi;
            out.layout_abi = abi;
        } else if (std.mem.eql(u8, key, "payload_align_bytes")) {
            try c.next();
            const align_hint = try unsigned(c, u32);
            if (align_hint != 0 and align_hint != 4096 and align_hint != 16384) return error.Misaligned;
            out.payload_align_bytes = align_hint;
        } else if (std.mem.eql(u8, key, "total_size")) {
            try c.next();
            out.total_size = try unsigned(c, u64);
        } else if (std.mem.eql(u8, key, "prequant_e2m3")) {
            try c.next();
            if (c.tok == .true) return error.UnsupportedEncoding;
            if (c.tok != .false) return error.BadIndex;
        } else if (std.mem.eql(u8, key, "abi_name") or std.mem.eql(u8, key, "weights_sha256")) {
            try c.next();
            if (text(c.tok) == null) return error.BadIndex;
        } else {
            try c.next();
            try uniqueValue(c, arena, &keys);
        }
    }
    if (!have_format or !have_version) return error.BadIndex;
    if (out.layout_abi) |abi| if (out.payload_align_bytes) |raw| {
        if (raw != 0 and raw < alignDefault(abi).?) return error.Misaligned;
    };
}
fn weightMap(c: *Cursor, out: *Index) Refusal!void {
    try c.next();
    if (c.tok != .object_begin) return error.BadIndex;
    const arena = out.arena.allocator();
    while (true) {
        try c.next();
        if (c.tok == .object_end) break;
        if (out.names.count() >= max_names) return error.TooLarge;
        const key = text(c.tok) orelse return error.BadIndex;
        try checkName(key);
        if (std.mem.eql(u8, key, meta_name)) return error.InvalidName;
        if (out.names.contains(key)) return error.DuplicateName;
        try c.next();
        const file = text(c.tok) orelse return error.BadIndex;
        if (file.len != 16 or !std.mem.startsWith(u8, file, "model-") or
            !std.mem.endsWith(u8, file, ".sioq")) return error.BadShardName;
        for (file[6..11]) |d| if (d < '0' or d > '9') return error.BadShardName;
        const id = std.fmt.parseInt(u32, file[6..11], 10) catch return error.BadShardName;
        if (id >= max_shards) return error.AbsentShard;
        const owned = arena.dupe(u8, key) catch return error.OutOfMemory;
        out.names.put(arena, owned, id) catch return error.OutOfMemory;
    }
}
fn unsigned(c: *Cursor, comptime T: type) Refusal!T {
    const digits = switch (c.tok) {
        .number, .allocated_number => |s| s,
        else => return error.BadIndex,
    };
    for (digits) |d| if (d < '0' or d > '9') return error.BadIndex;
    return std.fmt.parseInt(T, digits, 10) catch error.BadIndex;
}
fn text(tok: std.json.Token) ?[]const u8 {
    return switch (tok) {
        .string, .allocated_string => |s| s,
        else => null,
    };
}
const Cursor = struct {
    scan: std.json.Scanner,
    tok: std.json.Token = .null,
    arena: Allocator,
    fn next(self: *Cursor) Refusal!void {
        self.tok = self.scan.nextAllocMax(self.arena, .alloc_if_needed, max_json_bytes) catch |e|
            return jsonError(e);
    }
};
fn nesting(bytes: []const u8, arena: Allocator) Refusal!void {
    var scan = std.json.Scanner.initCompleteInput(arena, bytes);
    var d: u8 = 0;
    while (true) {
        const tok = scan.next() catch |e| return jsonError(e);
        switch (tok) {
            .object_begin, .array_begin => {
                d += 1;
                if (d > 8) return error.BadIndex;
            },
            .object_end, .array_end => {
                if (d == 0) return error.BadIndex;
                d -= 1;
            },
            .end_of_document => return,
            else => {},
        }
    }
}
pub fn parseIndex(gpa: Allocator, bytes: []const u8) Refusal!Index {
    if (bytes.len > max_json_bytes) return error.TooLarge;
    var out: Index = .{ .arena = .init(gpa), .names = .empty };
    errdefer out.deinit();
    const arena = out.arena.allocator();
    try nesting(bytes, arena);
    var c = Cursor{ .scan = .initCompleteInput(arena, bytes), .arena = arena };
    try document(&c, &out);
    return out;
}
