//! SiOQ 9.0 indexed L0 wrapper: an index JSON, per-shard 256-byte wire records, eager CRC-32C and read-only maps.

const std = @import("std");
const builtin = @import("builtin");
const st = @import("safetensors.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const crc32c = std.hash.crc.@"CRC-32/ISCSI";

pub const index_name = "model.sioq.index.json";
/// The most ordinary names one index may list, and the largest index or metadata blob read.
pub const max_names: usize = 1_000_000;
pub const max_json_bytes: usize = 100_000_000;
/// Read-only private maps go through POSIX mmap, so a Windows build refuses the open by name.
pub const supported = builtin.os.tag != .windows;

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

/// Every way this reader refuses an index, a shard or a record.
pub const Refusal = error{
    OutOfMemory,
    IoFailure,
    MapFailed,
    MappingUnsupported,
    MissingIndex,
    MissingShard,
    TooLarge,
    Overflow,
    BadIndex,
    TruncatedIndex,
    BadShardName,
    AbsentShard,
    IndexMismatch,
    EmptyIndex,
    EmptyShard,
    InvalidName,
    NameTooLong,
    DuplicateName,
    TruncatedHeader,
    BadMagic,
    UnsupportedMajor,
    UnsupportedMinor,
    BadHeader,
    HeaderCrc,
    UnsupportedProfile,
    UnsupportedAbi,
    UnsupportedFlags,
    ShardMismatch,
    BadTable,
    TruncatedTable,
    Misaligned,
    OutOfBounds,
    Overlap,
    UnknownEncoding,
    UnsupportedEncoding,
    BadMetadata,
    PayloadCrc,
};

pub const Why = struct { name: [127]u8 = @splat(0), len: u8 = 0, tier: ?u32 = null, shard: ?u32 = null };

pub const Tensor = struct { name: []const u8, shard: u32, tier: u32, entry: st.Entry, bytes: []const u8 };

/// A decoded index: owned names in insertion order, each mapped to the shard the weight_map names.
pub const Index = struct {
    arena: std.heap.ArenaAllocator,
    names: std.StringArrayHashMapUnmanaged(u32),
    layout_abi: ?u32,
    payload_align_bytes: ?u32,
    total_size: ?u64,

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

pub const Mapper = struct {
    map: *const fn (size: usize, fd: std.posix.fd_t) Refusal!Map,
    unmap: *const fn (m: Map) void,

    pub const real: Mapper = .{ .map = mapReal, .unmap = unmapReal };

    fn mapReal(size: usize, fd: std.posix.fd_t) Refusal!Map {
        return std.posix.mmap(null, size, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0) catch error.MapFailed;
    }

    fn unmapReal(m: Map) void {
        std.posix.munmap(@constCast(m));
    }
};

/// A directory's indexed SiOQ wrapper: the index, one immutable map per referenced shard and its records.
pub const Reader = struct {
    gpa: Allocator,
    index: Index,
    maps: [max_shards]?Map,
    tensors: []Tensor,

    /// Reads `model.sioq.index.json` from `dir` and every shard it references; a refusal sets `why`.
    pub fn open(gpa: Allocator, io: Io, dir: Io.Dir, why: ?*Why) Refusal!Reader {
        if (comptime !supported) return error.MappingUnsupported;
        return openWith(gpa, io, dir, why, Mapper.real);
    }

    /// `open` through an injected mapper: the seam that counts mappings and injects a failure.
    pub fn openWith(gpa: Allocator, io: Io, dir: Io.Dir, why: ?*Why, mapper: Mapper) Refusal!Reader {
        if (comptime !supported) return error.MappingUnsupported;
        if (why) |w| w.* = .{};
        var index: Index = .{ .arena = .init(gpa), .names = .empty, .layout_abi = null, .payload_align_bytes = null, .total_size = null };
        var maps: [max_shards]?Map = @splat(null);
        var tensors: ?[]Tensor = null;
        var seen: ?[]bool = null;
        errdefer {
            for (maps) |m| if (m) |x| mapper.unmap(x);
            if (seen) |s| gpa.free(s);
            if (tensors) |t| gpa.free(t);
            index.deinit();
        }
        const bytes = try readIndex(gpa, io, dir);
        defer gpa.free(bytes);
        index = try parseIndex(gpa, bytes);
        var expect: [max_shards]usize = @splat(0);
        var min_id: u32 = max_shards;
        var names = index.names.iterator();
        while (names.next()) |kv| {
            const id = kv.value_ptr.*;
            if (id >= max_shards) return error.AbsentShard;
            expect[id] += 1;
            min_id = @min(min_id, id);
        }
        var first: Wire = undefined;
        var id = min_id;
        while (true) : (id += 1) {
            const map = try openShard(io, dir, id, mapper);
            maps[id] = map;
            var w = try wire(map, id);
            w.expect = expect[id];
            if (id == min_id) {
                first = w;
                if (min_id >= w.shards) return error.AbsentShard;
                var k = min_id;
                while (k < w.shards) : (k += 1) if (expect[k] == 0) return error.AbsentShard;
                if (index.layout_abi) |abi| if (abi != w.abi) return error.IndexMismatch;
                if (index.payload_align_bytes) |al| if (al != 0 and al != w.align_bytes) return error.IndexMismatch;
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
        return .{ .gpa = gpa, .index = index, .maps = maps, .tensors = rows };
    }

    pub fn all(self: *const Reader) []const Tensor {
        return self.tensors;
    }
    pub fn find(self: *const Reader, name: []const u8) ?*const Tensor {
        return &self.tensors[self.index.names.getIndex(name) orelse return null];
    }
    /// `name`'s bytes, borrowed from the shard's map until `deinit`; an empty tensor is a non-null empty slice.
    pub fn view(self: *const Reader, name: []const u8) ?[]const u8 {
        return (self.find(name) orelse return null).bytes;
    }

    pub fn deinit(self: *Reader) void {
        for (self.maps) |m| if (m) |x| Mapper.unmapReal(x);
        self.index.deinit();
        if (self.tensors.len != 0) self.gpa.free(self.tensors);
        self.* = undefined;
    }
};

fn readIndex(gpa: Allocator, io: Io, dir: Io.Dir) Refusal![]u8 {
    const file = dir.openFile(io, index_name, .{ .follow_symlinks = false }) catch |e| return switch (e) {
        error.FileNotFound => error.MissingIndex,
        else => error.IoFailure,
    };
    defer file.close(io);
    if ((file.stat(io) catch return error.IoFailure).kind != .file) return error.IoFailure;
    const size = std.math.cast(usize, file.length(io) catch return error.IoFailure) orelse return error.TooLarge;
    if (size > max_json_bytes) return error.TooLarge;
    const bytes = gpa.alloc(u8, size) catch return error.OutOfMemory;
    errdefer gpa.free(bytes);
    if ((file.readPositionalAll(io, bytes, 0) catch return error.IoFailure) != bytes.len) return error.IoFailure;
    return bytes;
}

/// Maps one referenced shard read-only; its name is rebuilt from the index's id, never taken from a path.
fn openShard(io: Io, dir: Io.Dir, id: u32, mapper: Mapper) Refusal!Map {
    const name = shardName(id);
    const file = dir.openFile(io, &name, .{ .follow_symlinks = false }) catch |e| return switch (e) {
        error.FileNotFound => error.MissingShard,
        else => error.IoFailure,
    };
    defer file.close(io);
    if ((file.stat(io) catch return error.IoFailure).kind != .file) return error.IoFailure;
    const size = std.math.cast(usize, file.length(io) catch return error.IoFailure) orelse return error.TooLarge;
    if (size < header_bytes) return error.TruncatedHeader;
    return mapper.map(size, file.handle);
}

/// `model-` + five digits + `.sioq`, with no path, sign or escape in it.
fn shardName(id: u32) [16]u8 {
    var name = "model-00000.sioq".*;
    name[10] = '0' + @as(u8, @intCast(id % 10));
    name[9] = '0' + @as(u8, @intCast(id / 10 % 10));
    return name;
}

/// The shard id a weight_map value names, or null when it is not `model-` + five digits + `.sioq`.
fn shardId(name: []const u8) ?u32 {
    if (name.len != 16 or !std.mem.startsWith(u8, name, "model-") or !std.mem.endsWith(u8, name, ".sioq")) return null;
    for (name[6..11]) |d| if (d < '0' or d > '9') return null;
    return std.fmt.parseInt(u32, name[6..11], 10) catch null;
}

fn wireName(field: []const u8) Refusal![]const u8 {
    const end = std.mem.indexOfScalar(u8, field, 0) orelse return error.NameTooLong;
    try checkName(field[0..end]);
    if (!std.mem.allEqual(u8, field[end..], 0)) return error.InvalidName;
    return field[0..end];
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

fn zeroes(b: []const u8) bool {
    return std.mem.allEqual(u8, b, 0);
}

fn alignDefault(abi: u32) ?u64 {
    return switch (abi) {
        0, 1, 2 => 16384,
        3...12, 16 => 4096,
        else => null,
    };
}

fn note(why: ?*Why, name: []const u8, tier: ?u32, shard: ?u32) void {
    const w = why orelse return;
    w.len = @intCast(@min(name.len, w.name.len));
    @memcpy(w.name[0..w.len], name[0..w.len]);
    w.tier = tier;
    w.shard = shard;
}

fn crcOf(map: Map, r: Rec) u32 {
    var h = crc32c.init();
    h.update(map[r.data..][0..r.len]);
    return h.final();
}

/// One shard header: length, magic, version and size before the CRC, then every semantic field in order.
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
    if (page != 4096 and page != 16384) return error.Misaligned;
    if (page < fallback) return error.Misaligned;
    const flags = at(u32, map, 64);
    if (flags & ~flags_known != 0 or flags & flag_aux == 0) return error.UnsupportedFlags;
    if (flags & flag_canonical != 0 and abi != 16) return error.UnsupportedFlags;
    if (at(u16, map, 176) != 0 or at(u16, map, 178) != 0 or at(u16, map, 180) != 0) return error.BadHeader;
    if (at(u16, map, 182) != 0 or !zeroes(map[184..header_bytes])) return error.BadHeader;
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
    const payload_bytes = at(u64, map, 56);
    const payload_end = std.math.add(u64, payload, payload_bytes) catch return error.Overflow;
    if (payload_end > size) return error.OutOfBounds;
    const slack = (page - table_end % page) % page;
    if (payload != std.math.add(u64, table_end, slack) catch return error.Overflow) return error.Misaligned;
    if (payload_end < @as(u64, size)) return error.BadHeader;
    if (@as(u64, size) % page != 0) return error.Misaligned;
    return .{ .id = id, .shards = shards, .count = count, .abi = abi, .align_bytes = page, .payload = payload, .size = size, .source = map[72..104].*, .expect = 0 };
}

/// One 256-byte descriptor window: name, tier, reserve marker, geometry and its checked data span.
fn record(win: []const u8, w: Wire, aux: bool, why: ?*Why) Refusal!Rec {
    const name = try wireName(win[0..128]);
    const tier = at(u32, win, 132);
    if (at(u64, win, 188) != 0 or at(u64, win, 196) != 0 or at(u64, win, 204) != 0 or at(u64, win, 212) != 0)
        return error.BadMetadata;
    if (at(u32, win, 140) != 0 or at(u32, win, 144) != 0 or at(u32, win, 148) != 0) return error.BadMetadata;
    if (at(u16, win, 152) != 0 or at(u16, win, 154) != 0) return error.BadMetadata;
    if (at(u64, win, 220) != 0 or at(u64, win, 228) != 0) return error.BadMetadata;
    const reserve = win[240..256];
    if (aux) {
        if (!std.mem.eql(u8, name, meta_name)) return error.BadMetadata;
        if (tier != aux_tier) return error.UnsupportedEncoding;
        if (reserve[8] != 0x10 or reserve[9] != 1 or reserve[10] != 0) return error.BadMetadata;
        if (!zeroes(reserve[0..8]) or !zeroes(reserve[11..16])) return error.BadMetadata;
    } else {
        if (std.mem.eql(u8, name, meta_name)) return error.InvalidName;
        if (tier > 3) {
            note(why, name, tier, w.id);
            return if (tier <= aux_tier) error.UnsupportedEncoding else error.UnknownEncoding;
        }
        if (at(u32, win, 136) != 1 or at(u32, win, 164) != 1 or at(u32, win, 168) != 1) return error.BadMetadata;
        if (!zeroes(reserve)) return error.BadMetadata;
    }
    const data = at(u64, win, 172);
    const len = at(u64, win, 180);
    if (aux and (data != w.payload or len == 0)) return error.BadMetadata;
    if (len == 0) {
        if (data != 0) return error.BadMetadata;
        return .{ .name = name, .tier = tier, .data = 0, .len = 0, .crc = at(u32, win, 236) };
    }
    const end = std.math.add(u64, data, len) catch return error.Overflow;
    if (data % w.align_bytes != 0) return error.Misaligned;
    if (data < w.payload) return error.OutOfBounds;
    if (end > @as(u64, w.size)) return error.OutOfBounds;
    return .{ .name = name, .tier = tier, .data = std.math.cast(usize, data) orelse return error.OutOfBounds, .len = std.math.cast(usize, len) orelse return error.OutOfBounds, .crc = at(u32, win, 236) };
}

fn dtypeFits(dtype: st.DType, tier: u32) bool {
    return switch (tier) {
        1 => dtype == .f16,
        2 => dtype == .f32,
        3 => dtype == .f8_e4m3,
        else => dtype != .f16 and dtype != .f32 and dtype != .f8_e4m3,
    };
}

/// One shard's records: metadata CRC, embedded JSON, then every ordinary descriptor against the index.
fn fillShard(gpa: Allocator, map: Map, w: Wire, index: *const Index, seen: []bool, tensors: []Tensor, why: ?*Why) Refusal!void {
    const meta = try record(map[header_bytes..][0..record_bytes], w, true, why);
    if (crcOf(map, meta) != meta.crc) {
        note(why, meta.name, meta.tier, w.id);
        return error.PayloadCrc;
    }
    if (meta.len > max_json_bytes) return error.TooLarge;
    const meta_end = meta.data + meta.len;
    var scratch: std.heap.ArenaAllocator = .init(gpa);
    defer scratch.deinit();
    const header = st.parseHeader(scratch.allocator(), map[meta.data..][0..meta.len], w.size) catch |e| return switch (e) {
        error.OutOfMemory => error.OutOfMemory,
        error.DuplicateField => error.DuplicateName,
        error.OverlappingTensors => error.Overlap,
        else => error.BadMetadata,
    };
    if (header.contains(meta_name)) return error.BadMetadata;
    var routed: usize = 0;
    var i: usize = 1;
    while (i < w.count) : (i += 1) {
        const rec = try record(map[header_bytes + i * record_bytes ..][0..record_bytes], w, false, why);
        const slot = index.names.getIndex(rec.name) orelse return error.IndexMismatch;
        if (index.names.values()[slot] != w.id) return error.IndexMismatch;
        if (seen[slot]) return error.DuplicateName;
        if (rec.len > 0 and rec.data < meta_end) return error.Overlap;
        const entry = header.get(rec.name) orelse return error.BadMetadata;
        if (!dtypeFits(entry.dtype, rec.tier)) return error.BadMetadata;
        if (rec.len == 0) {
            if (entry.begin != entry.end) return error.BadMetadata;
            if (entry.begin < meta_end or entry.begin > w.size) return error.BadMetadata;
            if (@as(u64, entry.begin) % w.align_bytes != 0) return error.Misaligned;
        } else if (entry.begin != rec.data or entry.end != rec.data + rec.len) return error.BadMetadata;
        if (crcOf(map, rec) != rec.crc) {
            note(why, rec.name, rec.tier, w.id);
            return error.PayloadCrc;
        }
        seen[slot] = true;
        routed += 1;
        tensors[slot] = .{ .name = index.names.keys()[slot], .shard = w.id, .tier = rec.tier, .entry = entry, .bytes = if (rec.len == 0) &.{} else map[rec.data..][0..rec.len] };
    }
    if (routed != w.expect) return error.IndexMismatch;
    if (header.count() != routed) return error.BadMetadata;
}

/// The index document: `metadata` and `weight_map` only, both required, one complete trailing object.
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

/// The packer's metadata: format and version required, the optional hints checked, unknown keys opaque.
fn metadata(c: *Cursor, out: *Index) Refusal!void {
    try c.next();
    if (c.tok != .object_begin) return error.BadIndex;
    var have_format = false;
    var have_version = false;
    while (true) {
        try c.next();
        if (c.tok == .object_end) break;
        const key = text(c.tok) orelse return error.BadIndex;
        if (std.mem.eql(u8, key, "format")) {
            try c.next();
            if (!std.mem.eql(u8, text(c.tok) orelse return error.BadIndex, "sioq")) return error.BadIndex;
            have_format = true;
        } else if (std.mem.eql(u8, key, "version")) {
            try c.next();
            if (!std.mem.eql(u8, text(c.tok) orelse return error.BadIndex, "0.9.0")) return error.BadIndex;
            have_version = true;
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
        } else try c.skip();
    }
    if (!have_format or !have_version) return error.BadIndex;
}

/// The weight_map: name → `model-00000.sioq`, decoded keys unique, insertion order kept.
fn weightMap(c: *Cursor, out: *Index) Refusal!void {
    try c.next();
    if (c.tok != .object_begin) return error.BadIndex;
    const arena = out.arena.allocator();
    while (true) {
        try c.next();
        if (c.tok == .object_end) break;
        const key = text(c.tok) orelse return error.BadIndex;
        try checkName(key);
        if (std.mem.eql(u8, key, meta_name)) return error.InvalidName;
        if (out.names.contains(key)) return error.DuplicateName;
        try c.next();
        const id = shardId(text(c.tok) orelse return error.BadIndex) orelse return error.BadShardName;
        if (out.names.count() >= max_names) return error.TooLarge;
        out.names.put(arena, arena.dupe(u8, key) catch return error.OutOfMemory, id) catch return error.OutOfMemory;
    }
}

/// One JSON number, which must be an unsigned decimal integer literal that fits `T`.
fn unsigned(c: *Cursor, comptime T: type) Refusal!T {
    const digits = switch (c.tok) {
        .number => |s| s,
        .allocated_number => |s| s,
        else => return error.BadIndex,
    };
    return std.fmt.parseInt(T, digits, 10) catch error.BadIndex;
}

fn text(tok: std.json.Token) ?[]const u8 {
    return switch (tok) {
        .string => |s| s,
        .allocated_string => |s| s,
        else => null,
    };
}

/// A JSON token cursor over the whole index: escaped keys arrive decoded, nesting is capped at 8.
const Cursor = struct {
    scan: std.json.Scanner,
    tok: std.json.Token = .null,
    arena: Allocator,

    fn next(self: *Cursor) Refusal!void {
        self.tok = self.scan.nextAllocMax(self.arena, .alloc_if_needed, max_json_bytes) catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.UnexpectedEndOfInput => error.TruncatedIndex,
            else => error.BadIndex,
        };
    }

    fn skip(self: *Cursor) Refusal!void {
        self.scan.skipValue() catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.UnexpectedEndOfInput => error.TruncatedIndex,
            else => error.BadIndex,
        };
    }
};

/// Every container nests no deeper than 8, checked on the token stream before any structural parse.
fn nesting(bytes: []const u8, arena: Allocator) Refusal!void {
    var scan = std.json.Scanner.initCompleteInput(arena, bytes);
    var d: u8 = 0;
    while (true) {
        const tok = scan.next() catch |e| return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.UnexpectedEndOfInput => error.TruncatedIndex,
            else => error.BadIndex,
        };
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

/// `bytes` as the wrapper's index; every key is copied into the returned arena, none borrows `bytes`.
pub fn parseIndex(gpa: Allocator, bytes: []const u8) Refusal!Index {
    if (bytes.len > max_json_bytes) return error.TooLarge;
    var out: Index = .{ .arena = .init(gpa), .names = .empty, .layout_abi = null, .payload_align_bytes = null, .total_size = null };
    errdefer out.deinit();
    const arena = out.arena.allocator();
    try nesting(bytes, arena);
    var c = Cursor{ .scan = .initCompleteInput(arena, bytes), .arena = arena };
    try document(&c, &out);
    return out;
}
