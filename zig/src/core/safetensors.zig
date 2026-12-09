//! safetensors: the JSON header's names, dtypes, shapes and byte ranges (every backend's index), and read-only maps.

const std = @import("std");
pub const mapped_tables = @import("mapped_tables.zig");
const Io = std.Io;
pub const index = @import("checkpoint_index.zig");
/// Rows a lookup reads from a mapped tensor, advised to the OS ahead of the reads (see mapped_rows.zig).
pub const mapped_rows = @import("mapped_rows.zig");
pub const max_header_bytes = 100_000_000;

pub fn headerSize(header_len: u64, file_size: u64) error{BadSafetensors}!usize {
    if (file_size < 8 or header_len > max_header_bytes or header_len > file_size - 8) return error.BadSafetensors;
    return std.math.cast(usize, header_len) orelse error.BadSafetensors;
}

pub const DType = enum {
    bool,
    u8,
    i8,
    u16,
    i16,
    f16,
    bf16,
    u32,
    i32,
    f32,
    u64,
    i64,
    f64,
    f8_e4m3, // FP8 checkpoints: codes as stored, the scales come as their own tensors
    f8_e5m2,
    f8_e8m0,

    pub fn size(self: DType) usize {
        return switch (self) {
            .bool, .u8, .i8, .f8_e4m3, .f8_e5m2, .f8_e8m0 => 1,
            .u16, .i16, .f16, .bf16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
        };
    }

    pub fn parse(text: []const u8) ?DType {
        const names = .{ .{ "BOOL", .bool }, .{ "U8", .u8 }, .{ "I8", .i8 }, .{ "U16", .u16 }, .{ "I16", .i16 }, .{ "F16", .f16 }, .{ "BF16", .bf16 }, .{ "U32", .u32 }, .{ "I32", .i32 }, .{ "F32", .f32 }, .{ "U64", .u64 }, .{ "I64", .i64 }, .{ "F64", .f64 }, .{ "F8_E4M3", .f8_e4m3 }, .{ "F8_E5M2", .f8_e5m2 }, .{ "F8_E8M0", .f8_e8m0 } };
        inline for (names) |n| if (std.mem.eql(u8, text, n[0])) return n[1];
        return null;
    }
};

pub const max_rank = 5;

/// A tensor's header entry: `begin` and `end` count from the data region's start (8 + the header's length).
pub const Entry = struct {
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
    begin: usize,
    end: usize,

    pub fn dim(self: Entry, i: usize) usize {
        return if (i < self.rank) self.shape[i] else 1;
    }
};

pub const Header = std.StringArrayHashMapUnmanaged(Entry);

/// Header entries (names live in `arena`); an entry breaking the format, past `data_len` bytes or mis-sized is refused.
pub fn parseHeader(arena: std.mem.Allocator, json: []const u8, data_len: usize) !Header {
    return parseHeaderPrefix(arena, json, data_len, null);
}

/// Select one tensor namespace before interpreting shapes, so a text engine need not admit a vision tower's layouts.
pub fn parseHeaderPrefix(arena: std.mem.Allocator, json: []const u8, data_len: usize, prefix: ?[]const u8) !Header {
    return parseHeaderPrefixes(arena, json, data_len, if (prefix) |p| &.{p} else &.{});
}

/// Select multiple namespaces in one header parse; an empty list admits every name.
pub fn parseHeaderPrefixes(arena: std.mem.Allocator, json: []const u8, data_len: usize, prefixes: []const []const u8) !Header {
    return parseHeaderOptions(arena, json, data_len, .{ .prefixes = prefixes });
}

pub const ParseOptions = struct {
    prefixes: []const []const u8 = &.{},
    /// `omit` leaves an unnamed dtype or a rank past `max_rank` out of the index (Qwen's GPU loader), not refused.
    unsupported: enum { refuse, omit } = .refuse,
};

/// `parseHeaderPrefixes` with the unsupported layouts' refusal a choice; every entry kept is checked the same way.
pub fn parseHeaderOptions(arena: std.mem.Allocator, json: []const u8, data_len: usize, options: ParseOptions) !Header {
    const object = try parseHeaderObject(arena, json);
    return parseEntries(arena, object, data_len, options);
}

fn parseHeaderObject(arena: std.mem.Allocator, json: []const u8) !std.json.ObjectMap {
    if (json.len > max_header_bytes) return error.BadSafetensors;
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, arena, json, .{});
    if (parsed != .object) return error.BadSafetensors;
    return parsed.object;
}

fn parseEntries(arena: std.mem.Allocator, object: std.json.ObjectMap, data_len: usize, options: ParseOptions) !Header {
    var out: Header = .empty;
    var it = object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        if (options.prefixes.len > 0) {
            for (options.prefixes) |p| {
                if (std.mem.startsWith(u8, kv.key_ptr.*, p)) break;
            } else continue;
        }
        if (kv.value_ptr.* != .object) return error.BadSafetensors;
        const o = kv.value_ptr.object;
        const dtype = DType.parse(str(o.get("dtype")) orelse return error.BadSafetensors) orelse {
            if (options.unsupported == .omit) continue;
            return error.UnsupportedDType;
        };
        const shape = list(o.get("shape")) orelse return error.BadSafetensors;
        if (shape.len > max_rank) {
            if (options.unsupported == .omit) continue;
            return error.RankTooHigh;
        }
        var e: Entry = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .begin = 0, .end = 0 };
        var n: usize = dtype.size();
        for (shape, 0..) |d, i| {
            e.shape[i] = uint(d) orelse return error.BadSafetensors;
            n = std.math.mul(usize, n, e.shape[i]) catch return error.BadSafetensors;
        }
        const offs = list(o.get("data_offsets")) orelse return error.BadSafetensors;
        if (offs.len != 2) return error.BadSafetensors;
        e.begin = uint(offs[0]) orelse return error.BadSafetensors;
        e.end = uint(offs[1]) orelse return error.BadSafetensors;
        if (e.end < e.begin or e.end - e.begin != n or e.end > data_len) return error.BadSafetensors;
        try out.put(arena, kv.key_ptr.*, e);
    }
    const ranges = try arena.dupe(Entry, out.values());
    defer arena.free(ranges);
    std.mem.sort(Entry, ranges, {}, struct {
        fn less(_: void, a: Entry, b: Entry) bool {
            return a.begin < b.begin;
        }
    }.less);
    var end: usize = 0;
    for (ranges) |e| {
        if (e.begin == e.end) continue;
        if (e.begin < end) return error.OverlappingTensors;
        end = e.end;
    }
    return out;
}

fn str(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn list(v: ?std.json.Value) ?[]const std.json.Value {
    const x = v orelse return null;
    return if (x == .array) x.array.items else null;
}

/// A non-negative JSON integer, as `zig/src/cluster/checkpoint.zig` reads one; one past i64 arrives as a number string.
fn uint(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| std.math.cast(usize, i),
        .number_string => |s| std.fmt.parseInt(usize, s, 10) catch null,
        else => null,
    };
}

/// One tensor's bytes in a mapped file (they live as long as the file).
pub const Tensor = struct {
    dtype: DType,
    rank: u8,
    shape: [max_rank]usize,
    bytes: []const u8,

    pub fn dim(self: Tensor, i: usize) usize {
        return if (i < self.rank) self.shape[i] else 1;
    }

    pub fn numel(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn is(self: Tensor, dtype: DType, shape: []const usize) bool {
        return self.dtype == dtype and self.rank == shape.len and std.mem.eql(usize, self.shape[0..self.rank], shape);
    }
};

/// One file's header read on its own: no mapping, and no tensor byte read or held.
pub const Metadata = struct {
    names: Header,
    user_metadata: ?std.json.Value,
    data: usize,
    file_size: usize,
    arena: std.heap.ArenaAllocator,

    pub fn read(gpa: std.mem.Allocator, io: Io, path: []const u8) !Metadata {
        const file = try Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        var prefix: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.BadSafetensors;
        const header_len = try headerSize(std.mem.readInt(u64, &prefix, .little), size);
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const text = try arena.allocator().alloc(u8, header_len);
        if (try file.readPositionalAll(io, text, 8) != text.len) return error.BadSafetensors;
        const object = try parseHeaderObject(arena.allocator(), text);
        const names = try parseEntries(arena.allocator(), object, size - 8 - header_len, .{});
        // the length the ranges were checked against must still hold once the header is read
        if (try file.length(io) != size) return error.BadSafetensors;
        return .{
            .names = names,
            .user_metadata = object.get("__metadata__"),
            .data = 8 + header_len,
            .file_size = size,
            .arena = arena,
        };
    }

    pub fn deinit(self: *Metadata) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

/// A tensor's on-disk byte range inside an open safetensors file (for zero-VA pread()).
pub const Location = struct {
    file: Io.File,
    offset: u64,
    len: usize,

    pub fn readInto(self: Location, sub_offset: u64, dst: []u8) !void {
        if (sub_offset > self.len or dst.len > self.len - @as(usize, @intCast(sub_offset))) return error.BadSafetensors;
        const c_pread = struct {
            extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
        }.pread;
        var done: usize = 0;
        while (done < dst.len) {
            const n = c_pread(self.file.handle, dst.ptr + done, dst.len - done, @intCast(self.offset + sub_offset + done));
            if (n <= 0) return error.InputOutput;
            done += @intCast(n);
        }
    }
};

/// A file mapped read-only with its header indexed.
pub const File = struct {
    path: [:0]const u8,
    file: Io.File,
    map: Io.File.MemoryMap,
    data: usize,
    names: Header,
    arena: std.heap.ArenaAllocator,
    snapshot: ?[]align(std.heap.page_size_min) u8 = null,
    snapshot_gpa: ?std.mem.Allocator = null,
    /// Set by `openLazy`: `map.memory` is empty, and `get` maps one tensor's pages at a time (safetensors_lazy.zig).
    lazy: ?*Lazy = null,

    pub const Lazy = @import("safetensors_lazy.zig").Views;

    pub fn open(gpa: std.mem.Allocator, io: Io, path: []const u8) !File {
        return openPrefix(gpa, io, path, null);
    }
    pub fn openPrefix(gpa: std.mem.Allocator, io: Io, path: []const u8, prefix: ?[]const u8) !File {
        return openPrefixes(gpa, io, path, if (prefix) |p| &.{p} else &.{});
    }
    /// The file with only names under `prefixes` indexed (an empty list: every name).
    pub fn openPrefixes(gpa: std.mem.Allocator, io: Io, path: []const u8, prefixes: []const []const u8) !File {
        return openHandlePrefixes(gpa, io, try Io.Dir.cwd().openFile(io, path, .{}), path, prefixes);
    }

    /// As `openPrefixes`, taking ownership of an already-opened descriptor (`label` recorded in `.path`).
    pub fn openHandlePrefixes(gpa: std.mem.Allocator, io: Io, file: Io.File, label: []const u8, prefixes: []const []const u8) !File {
        var owned = file;
        errdefer owned.close(io);
        const len = std.math.cast(usize, try owned.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        var map = try Io.File.MemoryMap.create(io, owned, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const header_len = try headerSize(std.mem.readInt(u64, map.memory[0..8], .little), len);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const names = try parseHeaderPrefixes(arena.allocator(), map.memory[8..][0..header_len], len - 8 - header_len, prefixes);
        const own = try arena.allocator().dupeSentinel(u8, label, 0);
        return .{ .path = own, .file = owned, .map = map, .data = 8 + header_len, .names = names, .arena = arena };
    }

    /// As `openHandlePrefixes`, reading into an immutable private buffer and closing the descriptor immediately.
    pub fn openHandleSnapshot(gpa: std.mem.Allocator, io: Io, file: Io.File, label: []const u8, prefixes: []const []const u8) !File {
        var owned = file;
        defer owned.close(io);
        const len = std.math.cast(usize, try owned.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        const snap = try gpa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
        errdefer gpa.free(snap);
        if (try owned.readPositionalAll(io, snap, 0) != len) return error.BadSafetensors;
        const header_len = try headerSize(std.mem.readInt(u64, snap[0..8], .little), len);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const names = try parseHeaderPrefixes(arena.allocator(), snap[8..][0..header_len], len - 8 - header_len, prefixes);
        const own = try arena.allocator().dupeSentinel(u8, label, 0);
        return .{
            .path = own,
            .file = undefined,
            .map = .{ .file = undefined, .offset = 0, .memory = snap, .section = null },
            .data = 8 + header_len,
            .names = names,
            .arena = arena,
            .snapshot = snap,
            .snapshot_gpa = gpa,
        };
    }

    /// The file with every name indexed and nothing mapped, for an address space smaller than the file.
    pub fn openLazy(gpa: std.mem.Allocator, io: Io, path: []const u8) !File {
        if (comptime !Lazy.supported) return error.LazyMapsUnsupported;
        var file = try Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        var prefix: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.BadSafetensors;
        const header_len = try headerSize(std.mem.readInt(u64, &prefix, .little), len);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const text = try arena.allocator().alloc(u8, header_len);
        if (try file.readPositionalAll(io, text, 8) != text.len) return error.BadSafetensors;
        const names = try parseHeader(arena.allocator(), text, len - 8 - header_len);
        const own = try arena.allocator().dupeSentinel(u8, path, 0);
        const lazy = try arena.allocator().create(Lazy);
        lazy.* = .{};
        lazy.clock = &lazy.ticks;
        const map: Io.File.MemoryMap = .{ .file = file, .offset = 0, .memory = Lazy.none, .section = null };
        return .{ .path = own, .file = file, .map = map, .data = 8 + header_len, .names = names, .arena = arena, .lazy = lazy };
    }

    /// Bytes [from, from + dest.len) of tensor `name`, read and not mapped; false when this file does not hold it.
    pub fn readAt(self: *const File, io: Io, name: []const u8, from: usize, dest: []u8) !bool {
        const e = self.names.get(name) orelse return false;
        if (from > e.end - e.begin or dest.len > e.end - e.begin - from) return error.ShortRead;
        if (self.snapshot) |snap| {
            // a snapshot holds the file's bytes and no open descriptor
            @memcpy(dest, snap[self.data + e.begin + from ..][0..dest.len]);
            return true;
        }
        if (try self.file.readPositionalAll(io, dest, self.data + e.begin + from) != dest.len) return error.ShortRead;
        return true;
    }

    /// Unmaps the tensors a lazy file mapped at tick `since` or later; only once none of their slices is in use.
    pub fn unmapViews(self: *const File, since: u64) void {
        if (self.lazy) |l| l.unmap(since);
    }

    pub fn close(self: *File, io: Io) void {
        self.finish(io, false);
    }

    /// Only after the last borrowed tensor was copied; unmap first, then best-effort copied-file cache release.
    pub fn closeCopied(self: *File, io: Io) void {
        self.finish(io, true);
    }

    fn finish(self: *File, io: Io, copied: bool) void {
        if (self.snapshot) |snap| {
            self.snapshot_gpa.?.free(snap);
            self.arena.deinit();
            self.* = undefined;
            return;
        }
        if (self.lazy) |l| l.deinit(self.arena.child_allocator) else self.map.destroy(io);
        if (copied) @import("checkpoint_file_cache.zig").release(self.file.handle);
        self.file.close(io);
        self.arena.deinit();
        self.* = undefined;
    }

    /// The file's pages out of the mapping and the page cache (unified memory needs the room); Linux only, refaults.
    pub fn release(self: *const File, scratch: std.mem.Allocator) void {
        self.releaseExcept(&.{}, scratch);
    }

    /// `release`, with `keep`'s bytes (parts of this mapping read later) left in the pages they live in.
    pub fn releaseExcept(self: *const File, keep: []const []const u8, scratch: std.mem.Allocator) void {
        if (self.snapshot != null or @import("builtin").os.tag != .linux) return;
        // a map that fell back to a heap copy (no mmap) holds the only bytes: DONTNEED would zero them
        const mem = self.map.memory;
        // page-cache advice goes through checkpoint_drop, which holds it until every TP rank has loaded
        if (self.map.section == null or keep.len == 0) {
            if (self.map.section != null) _ = std.os.linux.madvise(mem.ptr, mem.len, std.os.linux.MADV.DONTNEED);
            @import("checkpoint_drop.zig").drop(self.file);
            return;
        }
        dropExcept(mem.ptr, mem.len, self.file, keep, scratch);
    }

    /// `bytes` (part of this file's mapping) marked read in no order, e.g. a table's rows; Linux only.
    pub fn adviseRandom(self: *const File, bytes: []const u8) void {
        if (self.snapshot != null or @import("builtin").os.tag != .linux or bytes.len == 0) return;
        // a map that fell back to a heap copy has no file pages to advise
        if (self.map.section == null) return;
        const page = std.heap.pageSize();
        const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
        const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        _ = std.os.linux.madvise(@ptrFromInt(lo), hi - lo, std.os.linux.MADV.RANDOM);
    }

    pub fn locate(self: *const File, name: []const u8) ?Location {
        if (self.snapshot != null) return null;
        const e = self.names.get(name) orelse return null;
        return .{ .file = self.file, .offset = self.data + e.begin, .len = e.end - e.begin };
    }

    pub fn get(self: *const File, name: []const u8) ?Tensor {
        return self.tensor(name) catch |err| {
            std.log.err("{s}: mapping {s} failed: {t}", .{ self.path, name, err });
            return null;
        };
    }

    /// `get`, with a lazy file's failed mapping an error of its own instead of a missing name.
    pub fn tensor(self: *const File, name: []const u8) !?Tensor {
        const at = self.names.getIndex(name) orelse return null;
        const e = self.names.values()[at];
        const bytes = if (self.lazy) |l|
            try l.view(self.arena.child_allocator, self.file.handle, self.names.keys()[at], self.data + e.begin, e.end - e.begin)
        else
            self.map.memory[self.data + e.begin .. self.data + e.end];
        return .{ .dtype = e.dtype, .rank = e.rank, .shape = e.shape, .bytes = bytes };
    }
};

/// A mapped file's pages out of memory and its page cache, except the pages holding `keep`'s bytes.
fn dropExcept(
    map: [*]u8,
    map_len: usize,
    file: std.Io.File,
    keep: []const []const u8,
    scratch: std.mem.Allocator,
) void {
    const linux = std.os.linux;
    const base = @intFromPtr(map);
    const page = std.heap.pageSize();
    var spans: [8][2]usize = undefined;
    const kept = if (keep.len <= spans.len) spans[0..keep.len] else scratch.alloc([2]usize, keep.len) catch {
        _ = linux.madvise(map, map_len, linux.MADV.DONTNEED);
        @import("checkpoint_drop.zig").drop(file);
        return;
    };
    defer if (kept.len > spans.len) scratch.free(kept);
    var n: usize = 0;
    for (keep) |k| {
        if (k.len == 0) continue;
        const lo = @intFromPtr(k.ptr);
        if (lo < base or lo + k.len > base + map_len) continue;
        kept[n] = .{
            std.mem.alignBackward(usize, lo - base, page),
            @min(map_len, std.mem.alignForward(usize, lo - base + k.len, page)),
        };
        n += 1;
    }
    std.mem.sort([2]usize, kept[0..n], {}, struct {
        fn less(_: void, x: [2]usize, y: [2]usize) bool {
            return x[0] < y[0];
        }
    }.less);
    var at: usize = 0;
    for (kept[0..n]) |sp| {
        if (sp[0] > at) gap(map, file, at, sp[0] - at);
        at = @max(at, sp[1]);
    }
    if (at < map_len) gap(map, file, at, map_len - at);
}

/// One run of a mapped shard's bytes out of memory and the page cache: a later read faults them back in.
fn gap(map: [*]u8, file: std.Io.File, at: usize, len: usize) void {
    _ = std.os.linux.madvise(map + at, len, std.os.linux.MADV.DONTNEED);
    @import("checkpoint_drop.zig").range(file, at, len);
}

test "header entries" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"__metadata__": {"format": "mlx"}, "a.weight": {"dtype": "U32", "shape": [2, 3], "data_offsets": [0, 24]},
        \\ "a.scales": {"dtype": "BF16", "shape": [2], "data_offsets": [24, 28]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 28);
    try std.testing.expectEqual(@as(usize, 2), h.count());
    try std.testing.expectEqual(DType.bf16, h.get("a.scales").?.dtype);
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 20));
}

test "FP8 entries parse with one byte an element, as cluster/checkpoint.zig sizes them" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"w": {"dtype": "F8_E4M3", "shape": [2, 128], "data_offsets": [0, 256]},
        \\ "s": {"dtype": "F8_E8M0", "shape": [2, 4], "data_offsets": [256, 264]},
        \\ "g": {"dtype": "F8_E5M2", "shape": [8], "data_offsets": [264, 272]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 272);
    try std.testing.expectEqual(DType.f8_e4m3, h.get("w").?.dtype);
    try std.testing.expectEqual(DType.f8_e8m0, h.get("s").?.dtype);
    try std.testing.expectEqual(DType.f8_e5m2, h.get("g").?.dtype);
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 271));
}

test "vision patch tensors preserve temporal convolution geometry" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.patch":{"dtype":"BF16","shape":[1024,3,2,14,14],
        \\ "data_offsets":[0,2408448]}}
    ;
    const h = try parseHeader(arena.allocator(), json, 2408448);
    const patch = h.get("vision.patch").?;
    try std.testing.expectEqualSlices(usize, &.{ 1024, 3, 2, 14, 14 }, patch.shape[0..patch.rank]);
    try std.testing.expectEqual(@as(usize, 2408448), patch.end - patch.begin);
    const tensor = Tensor{ .dtype = patch.dtype, .rank = patch.rank, .shape = patch.shape, .bytes = &.{} };
    try std.testing.expectEqual(@as(usize, 1204224), tensor.numel());
    try std.testing.expect(tensor.is(.bf16, &.{ 1024, 3, 2, 14, 14 }));
    try std.testing.expectEqual(@as(usize, 14), tensor.dim(4));
    try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 2408447));
}

test "rank-five entries retain shape and byte-count validation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const rank_six = "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,1,1],\"data_offsets\":[0,1]}}";
    try std.testing.expectError(error.RankTooHigh, parseHeader(arena.allocator(), rank_six, 1));
    const bad = [_][]const u8{
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,-1],\"data_offsets\":[0,1]}}",
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,1,2],\"data_offsets\":[0,1]}}",
        "{\"t\":{\"dtype\":\"U8\",\"shape\":[1,1,1,4611686018427387904,4],\"data_offsets\":[0,0]}}",
    };
    for (bad) |json| try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 2));
}

test "namespace selection admits text without interpreting vision layouts" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.weight":{"dtype":"BF16","shape":[1,1,1,1,1],"data_offsets":[0,2]},
        \\ "text.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[2,26]}}
    ;
    const all = try parseHeader(arena.allocator(), json, 26);
    try std.testing.expectEqual(@as(usize, 2), all.count());
    const h = try parseHeaderPrefix(arena.allocator(), json, 26, "text.");
    try std.testing.expectEqual(@as(usize, 1), h.count());
    try std.testing.expectEqual(@as(usize, 2), h.get("text.weight").?.begin);
    try std.testing.expectError(error.BadSafetensors, parseHeaderPrefix(arena.allocator(), json, 25, "text."));
    const empty = try parseHeaderPrefix(arena.allocator(), json, 26, "missing.");
    try std.testing.expectEqual(@as(usize, 0), empty.count());
}

test "a header that breaks the format, or whose byte count overflows, is refused" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const bad = [_][]const u8{
        // 2^62 rows of 4 bytes is 2^64 bytes, which wraps to 0 in a usize: the size of the empty range [0, 0]
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [4611686018427387904, 4], \"data_offsets\": [0, 0]}}",
        "[1]",
        "{\"t\": 5}",
        "{\"t\": {\"shape\": [1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": 5, \"shape\": [1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [-1], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1.0], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [\"1\"], \"data_offsets\": [0, 1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [0]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [0, 1, 2]}}",
        "{\"t\": {\"dtype\": \"U8\", \"shape\": [1], \"data_offsets\": [\"0\", \"1\"]}}",
    };
    for (bad) |json| try std.testing.expectError(error.BadSafetensors, parseHeader(arena.allocator(), json, 16));
}

test "text namespace filtering skips rank-six vision metadata without hiding invalid text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const json =
        \\{"vision.patch.weight":{"dtype":"BF16","shape":[1,1,1,1,1,1],"data_offsets":[0,2]},
        \\ "language_model.lm_head.weight":{"dtype":"U32","shape":[2,3],"data_offsets":[2,26]}}
    ;
    try std.testing.expectError(error.RankTooHigh, parseHeader(arena.allocator(), json, 26));
    const h = try parseHeaderPrefix(arena.allocator(), json, 26, "language_model.");
    try std.testing.expectEqual(@as(usize, 1), h.count());
    try std.testing.expect(h.contains("language_model.lm_head.weight"));
    try std.testing.expectError(error.BadSafetensors, parseHeaderPrefix(arena.allocator(), json, 25, "language_model."));
}

test {
    _ = @import("safetensors_security_test.zig");
    _ = @import("safetensors_copied_test.zig");
    _ = @import("safetensors_lazy_test.zig");
}
