//! A DeepSeek-V4.1 pack folder by its safetensors headers alone, read with pread and no mmap.

const std = @import("std");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel
const log = std.log.scoped(.dsv41);
const core = @import("core");
const exl3 = @import("core").exl3_layout;
const st = core.safetensors;
const Io = std.Io;
const reads = @import("pack_read.zig");

pub const DType = st.DType;

/// One stored tensor: its shard, dtype, shape and where its bytes start in that file.
pub const Info = struct {
    file: u32,
    dtype: DType,
    rank: u8,
    shape: [st.max_rank]usize,
    /// absolute byte offset of the first byte in the shard file
    start: u64,
    nbytes: u64,

    pub fn dims(i: *const Info) []const usize {
        return i.shape[0..i.rank];
    }

    pub fn is(i: *const Info, dtype: DType, shape: []const usize) bool {
        return i.dtype == dtype and std.mem.eql(usize, i.dims(), shape);
    }
};

/// Whether an odd-k2 (half-bit) group is marked mul1 or mcg; an unmarked group is 3INST, which has no half steps.
pub fn halfStepMarker(marker_name: ?[]const u8) bool {
    const name = marker_name orelse return false;
    return std.mem.endsWith(u8, name, ".mul1") or std.mem.endsWith(u8, name, ".mcg");
}

pub const Pack = struct {
    arena: std.heap.ArenaAllocator,
    /// the folder, else "" for header-only packs (tests, header dumps)
    dir: []const u8 = "",
    /// shards the index lists that the folder does not hold
    missing: u32 = 0,
    io: ?Io = null,
    files: std.ArrayList([]const u8) = .empty,
    handles: std.ArrayList(Io.File) = .empty,
    direct_handles: std.ArrayList(?core.direct_io.File) = .empty,
    names: std.StringArrayHashMapUnmanaged(Info) = .empty,
    /// the index's weight map (name -> shard); when set, names another shard owns are skipped
    owner: std.StringHashMapUnmanaged([]const u8) = .empty,
    bound: ?*const core.checkpoint_identity.Bound = null,
    bound_indices: std.ArrayList(usize) = .empty,
    cache: ?*ActiveCache = null,

    const ActiveCache = struct {
        lock: std.atomic.Mutex = .unlocked,
        file: ?usize = null,
        bytes: ?[]u8 = null,
    };

    pub fn init(gpa: std.mem.Allocator) Pack {
        return .{ .arena = std.heap.ArenaAllocator.init(gpa) };
    }

    pub fn deinit(p: *Pack) void {
        if (p.cache) |c| if (c.bytes) |b| p.arena.child_allocator.free(b);
        for (p.direct_handles.items) |*df| if (df.*) |*f| f.close();
        if (p.io) |io| for (p.handles.items) |f| f.close(io);
        p.arena.deinit();
        p.* = undefined;
    }

    /// Every shard bound by `bound`, verified against an immutable snapshot without reading mutable pathnames.
    pub fn openBound(gpa: std.mem.Allocator, io: Io, bound: *const core.checkpoint_identity.Bound) !Pack {
        try bound.referenced();
        var p = init(gpa);
        p.io = io;
        p.bound = bound;
        errdefer p.deinit();
        const a = p.arena.allocator();
        const cache = try a.create(ActiveCache);
        cache.* = .{};
        p.cache = cache;
        p.dir = try a.dupe(u8, bound.dir);
        if (try bound.readIndex(a)) |text| try p.useIndex(text);
        const shards = try bound.shardNames();
        if (shards.len == 0) return error.NoSafetensors;
        for (shards, 0..) |name, i| {
            const file = bound.dupShard(i) catch |e| switch (e) {
                error.FileNotFound => {
                    p.missing += 1;
                    continue;
                },
                else => return e,
            };
            errdefer file.close(io);
            const buf = try readAllFile(gpa, io, file);
            errdefer gpa.free(buf);
            try bound.verifyShardBytes(i, buf);
            const hdr_len = try st.headerSize(std.mem.readInt(u64, buf[0..8], .little), buf.len);
            try p.handles.ensureUnusedCapacity(a, 1);
            try p.bound_indices.ensureUnusedCapacity(a, 1);
            try p.addHeader(name, buf[8..][0..hdr_len], buf.len - 8 - hdr_len);
            p.bound_indices.appendAssumeCapacity(i);
            p.handles.appendAssumeCapacity(file);
            if (cache.bytes) |old| gpa.free(old);
            cache.file = p.handles.items.len - 1;
            cache.bytes = buf;
        }
        try bound.referenced();
        return p;
    }

    fn readAllFile(gpa: std.mem.Allocator, io: Io, file: Io.File) ![]u8 {
        const len = std.math.cast(usize, try file.length(io)) orelse return error.BadSafetensors;
        if (len < 8) return error.BadSafetensors;
        const buf = try gpa.alloc(u8, len);
        errdefer gpa.free(buf);
        if (try file.readPositionalAll(io, buf, 0) != len) return error.ShortRead;
        return buf;
    }

    /// Every shard's header in `dir`: the index's weight map if present, else every *.safetensors file.
    pub fn open(gpa: std.mem.Allocator, io: Io, dir: []const u8) !Pack {
        var p = init(gpa);
        p.io = io;
        errdefer p.deinit();
        const a = p.arena.allocator();
        p.dir = try a.dupe(u8, dir);
        const cwd = Io.Dir.cwd();
        var shards: std.ArrayList([]const u8) = .empty;
        const index = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        if (cwd.readFileAlloc(io, index, a, .limited(1 << 28))) |text| {
            try p.useIndex(text);
            var it = p.owner.valueIterator();
            while (it.next()) |f| {
                for (shards.items) |s| {
                    if (std.mem.eql(u8, s, f.*)) break;
                } else try shards.append(a, f.*);
            }
        } else |err| switch (err) {
            error.FileNotFound => {
                var d = try cwd.openDir(io, dir, .{ .iterate = true });
                defer d.close(io);
                var it = d.iterate();
                while (try it.next(io)) |e| if (std.mem.endsWith(u8, e.name, ".safetensors")) try shards.append(a, try a.dupe(u8, e.name));
            },
            else => return err,
        }
        if (shards.items.len == 0) return error.NoSafetensors;
        std.mem.sort([]const u8, shards.items, {}, lessStr);
        for (shards.items) |name| {
            const path = try std.fs.path.joinZ(a, &.{ dir, name });
            // a shard the index lists but the folder lacks: its tensors stay unknown (a plan needing one fails)
            const file = cwd.openFile(io, path, .{}) catch |e| switch (e) {
                error.FileNotFound => {
                    p.missing += 1;
                    continue;
                },
                else => return e,
            };
            errdefer file.close(io);
            var df: ?core.direct_io.File = if (core.direct_io.enabled()) try reads.openDirect(path) else null;
            errdefer if (df) |*f| f.close();
            try p.handles.ensureUnusedCapacity(a, 1);
            try p.direct_handles.ensureUnusedCapacity(a, 1);
            try p.readFileHeader(a, io, name, file);
            p.handles.appendAssumeCapacity(file);
            p.direct_handles.appendAssumeCapacity(df);
        }
        return p;
    }

    fn readFileHeader(p: *Pack, a: std.mem.Allocator, io: Io, name: []const u8, file: Io.File) !void {
        var head: [8]u8 = undefined;
        if (try file.readPositionalAll(io, &head, 0) != 8) return error.BadSafetensors;
        const len = try file.length(io);
        const n = try st.headerSize(std.mem.readInt(u64, &head, .little), len);
        const json = try a.alloc(u8, n);
        if (try file.readPositionalAll(io, json, 8) != json.len) return error.BadSafetensors;
        try p.addHeader(name, json, len - 8 - n);
    }

    /// model.safetensors.index.json's weight map, before any header is added.
    pub fn useIndex(p: *Pack, json: []const u8) !void {
        const a = p.arena.allocator();
        const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, json, .{});
        if (parsed != .object) return error.BadIndex;
        const map = (parsed.object.get("weight_map") orelse return error.BadIndex);
        if (map != .object) return error.BadIndex;
        if (p.files.items.len != 0 or p.owner.count() != 0 or map.object.count() == 0) return error.BadIndex;
        var check = map.object.iterator();
        while (check.next()) |entry| {
            if (entry.value_ptr.* != .string) return error.BadIndex;
            const file = entry.value_ptr.string;
            if (file.len == 0 or std.mem.indexOfAny(u8, file, "/\\") != null or
                std.mem.eql(u8, file, ".") or std.mem.eql(u8, file, "..")) return error.BadIndex;
        }
        try p.owner.ensureTotalCapacity(a, @intCast(map.object.count()));
        var it = map.object.iterator();
        while (it.next()) |e| {
            if (e.value_ptr.* != .string) return error.BadIndex;
            p.owner.putAssumeCapacity(e.key_ptr.*, e.value_ptr.string);
        }
    }

    /// A shard's header JSON (`data_len` bytes follow; maxInt(u64) for dumps); a name already indexed is refused.
    pub fn addHeader(p: *Pack, file_name: []const u8, json: []const u8, data_len: u64) !void {
        const a = p.arena.allocator();
        const id: u32 = @intCast(p.files.items.len);
        const file_copy = try a.dupe(u8, file_name);
        const header = try st.parseHeader(a, json, @intCast(data_len));
        var check = header.iterator();
        while (check.next()) |e| {
            if (p.owner.count() > 0) {
                const owner = p.owner.get(e.key_ptr.*) orelse continue;
                if (!std.mem.eql(u8, owner, file_name)) continue;
            }
            if (p.names.contains(e.key_ptr.*)) return error.DuplicateTensor;
            _ = std.math.add(u64, 8 + json.len, e.value_ptr.begin) catch return error.BadSafetensors;
        }
        try p.names.ensureUnusedCapacity(a, header.count());
        try p.files.ensureUnusedCapacity(a, 1);
        p.files.appendAssumeCapacity(file_copy);
        var it = header.iterator();
        while (it.next()) |e| {
            const v = e.value_ptr.*;
            if (p.owner.count() > 0) {
                const f = p.owner.get(e.key_ptr.*) orelse continue;
                if (!std.mem.eql(u8, f, file_name)) continue;
            }
            const gop = p.names.getOrPutAssumeCapacity(e.key_ptr.*);
            if (gop.found_existing) return error.DuplicateTensor;
            gop.value_ptr.* = .{ .file = id, .dtype = v.dtype, .rank = v.rank, .shape = v.shape, .start = 8 + json.len + v.begin, .nbytes = v.end - v.begin };
        }
    }

    /// A header dump (the 8-byte length, then the JSON; nothing after) as shard `file_name`.
    pub fn addHeaderDump(p: *Pack, file_name: []const u8, bytes: []const u8) !void {
        if (bytes.len < 8) return error.BadSafetensors;
        const n = std.mem.readInt(u64, bytes[0..8], .little);
        if (n > bytes.len - 8) return error.BadSafetensors;
        try p.addHeader(file_name, bytes[8..][0..@intCast(n)], std.math.maxInt(u64));
    }

    pub fn get(p: *const Pack, name: []const u8) ?Info {
        return p.names.get(name);
    }

    pub fn has(p: *const Pack, name: []const u8) bool {
        return p.names.contains(name);
    }

    /// A required tensor; a missing name is logged and refused.
    pub fn need(p: *const Pack, name: []const u8) !Info {
        return p.get(name) orelse {
            if (!quiet) log.warn("pack has no tensor {s}", .{name});
            return error.MissingTensor;
        };
    }

    pub const Projection = @import("projection.zig").Projection;
    pub fn projection(p: *const Pack, prefix: []const u8) !Projection {
        return @import("projection.zig").read(p, prefix);
    }
    /// Current CUDA rank adapter. Complete dense/packed storage remains available through projection().
    pub fn group(p: *const Pack, prefix: []const u8, buf: []u8) !exl3.Group {
        _ = buf;
        return @import("projection.zig").cudaGroup(p, prefix);
    }

    /// The group's marker tensor name (mul1 or mcg) if it has one; its value picks the codebook at load time.
    pub fn marker(p: *const Pack, prefix: []const u8, buf: []u8) !?[]const u8 {
        var found: ?[]const u8 = null;
        for ([_][]const u8{ "mul1", "mcg" }) |m| {
            const name = try std.fmt.bufPrint(buf, "{s}.{s}", .{ prefix, m });
            if (p.names.getKey(name)) |k| {
                if (found != null) return error.BadMarker;
                const info = p.get(k).?;
                if (!info.is(.i32, &.{}) or info.nbytes != 4) return error.BadMarker;
                found = k;
            }
        }
        return found;
    }

    /// The release's block-scale tensor of a prefix, when it has one; its shape says how the weights are scaled.
    pub fn scale(p: *const Pack, prefix: []const u8, buf: []u8) !?Info {
        const name = try std.fmt.bufPrint(buf, "{s}.scale", .{prefix});
        return p.get(name);
    }

    /// `span` of tensor `info`'s bytes into `out` (span.bytes() long), run by run.
    pub fn read(p: *const Pack, io: Io, info: Info, span: exl3.Span, out: []u8) !void {
        var scratch: reads.Scratch = .{};
        defer scratch.deinit(std.heap.page_allocator);
        return p.readScratch(io, info, span, out, &scratch, std.heap.page_allocator);
    }

    /// `read` reusing caller-owned `scratch` and persistent shard handles to avoid per-tensor open/mmap/munmap.
    pub fn readScratch(
        p: *const Pack,
        io: Io,
        info: Info,
        span: exl3.Span,
        out: []u8,
        scratch: *reads.Scratch,
        scratch_gpa: std.mem.Allocator,
    ) !void {
        const bytes = std.math.mul(u64, span.len, span.count) catch return error.BadSpan;
        if (out.len != bytes) return error.BadSpan;
        const last = std.math.mul(u64, span.count -| 1, span.stride) catch return error.BadSpan;
        const tail = std.math.add(u64, span.offset, last) catch return error.BadSpan;
        const end = std.math.add(u64, tail, span.len) catch return error.BadSpan;
        if (span.count > 0 and end > info.nbytes) return error.BadSpan;
        _ = std.math.add(u64, info.start, end) catch return error.BadSpan;
        if (bytes == 0) return;
        if (p.bound) |b| {
            if (info.file >= p.handles.items.len) return error.HeaderOnlyPack;
            const handle = p.handles.items[info.file];
            const c = p.cache.?;
            while (!c.lock.tryLock()) std.atomic.spinLoopHint();
            defer c.lock.unlock();
            if (c.file != info.file or c.bytes == null) {
                const buf = try readAllFile(p.arena.child_allocator, io, handle);
                errdefer p.arena.child_allocator.free(buf);
                try b.verifyShardBytes(p.bound_indices.items[info.file], buf);
                if (c.bytes) |old| p.arena.child_allocator.free(old);
                c.file = info.file;
                c.bytes = buf;
            }
            const src = c.bytes.?[info.start..];
            if (span.count <= 1) {
                @memcpy(out, src[@intCast(span.offset)..][0..out.len]);
                return;
            }
            const len: usize = @intCast(span.len);
            for (0..@intCast(span.count)) |i| @memcpy(out[i * len ..][0..len], src[@intCast(span.at(i))..][0..len]);
            return;
        }
        const want_direct = core.direct_io.enabled();
        if (info.file < p.handles.items.len) {
            if (!want_direct) {
                return reads.readSpan(scratch_gpa, io, null, p.handles.items[info.file], info.start, span, out, scratch);
            }
            if (info.file < p.direct_handles.items.len) {
                const df = p.direct_handles.items[info.file];
                return reads.readSpan(scratch_gpa, io, df, p.handles.items[info.file], info.start, span, out, scratch);
            }
        }
        if (p.dir.len == 0) return error.HeaderOnlyPack;
        var path_buf: [Io.Dir.max_path_bytes + 1]u8 = undefined;
        const path = try std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/{s}", .{ p.dir, p.files.items[info.file] });
        path_buf[path.len] = 0;
        return reads.readSpanPath(scratch_gpa, io, path_buf[0..path.len :0], want_direct, info.start, span, out, scratch);
    }

    /// The codebook of the group at `prefix`: its marker's value, else the 3-instruction default.
    pub fn codebook(p: *const Pack, io: Io, prefix: []const u8) !exl3.Codebook {
        var scratch: reads.Scratch = .{};
        defer scratch.deinit(std.heap.page_allocator);
        return p.codebookScratch(io, prefix, &scratch, std.heap.page_allocator);
    }

    /// `codebook` reusing `scratch` and persistent shard handles across bulk admission scans.
    pub fn codebookScratch(
        p: *const Pack,
        io: Io,
        prefix: []const u8,
        scratch: *reads.Scratch,
        scratch_gpa: std.mem.Allocator,
    ) !exl3.Codebook {
        var buf: [256]u8 = undefined;
        const marker_name = try p.marker(prefix, &buf);
        if (p.get(try std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}))) |t| {
            const g = try exl3.Group.fromShape(t.dims());
            if (g.k2() % 2 != 0 and !halfStepMarker(marker_name)) return error.BadMarker;
        }
        const name = marker_name orelse return .inst3;
        const info = p.get(name).?;
        if (info.nbytes < 4) return error.BadMarker;
        var v: [4]u8 = undefined;
        try p.readScratch(io, info, .{ .offset = 0, .len = 4 }, &v, scratch, scratch_gpa);
        return exl3.fromMarker(std.mem.readInt(u32, &v, .little));
    }
};

fn lessStr(_: void, x: []const u8, y: []const u8) bool {
    return std.mem.order(u8, x, y) == .lt;
}

const testing = std.testing;

test {
    _ = @import("pack_read_test.zig");
}

/// One tensor of an in-memory image.
pub const Spec = struct { name: []const u8, dtype: []const u8, shape: []const usize, fill: u8 = 0 };

/// A safetensors header alone: the tensors' names, dtypes, shapes and byte ranges, without their bytes.
pub fn headerOnly(a: std.mem.Allocator, specs: []const Spec) ![]u8 {
    var json: std.Io.Writer.Allocating = .init(a);
    defer json.deinit();
    try json.writer.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    var at: usize = 0;
    for (specs) |s| {
        var n = (DType.parse(s.dtype) orelse return error.UnsupportedDType).size();
        for (s.shape) |d| n *= d;
        try json.writer.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ s.name, s.dtype });
        for (s.shape, 0..) |d, i| try json.writer.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try json.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + n });
        at += n;
    }
    try json.writer.writeAll("}");
    const head = json.written();
    const out = try a.alloc(u8, 8 + head.len);
    std.mem.writeInt(u64, out[0..8], head.len, .little);
    @memcpy(out[8..][0..head.len], head);
    return out;
}

/// A safetensors image in memory: tensors in order, each filled with `fill`.
pub fn image(a: std.mem.Allocator, specs: []const Spec) ![]u8 {
    var json: std.Io.Writer.Allocating = .init(a);
    defer json.deinit();
    try json.writer.writeAll("{\"__metadata__\":{\"format\":\"pt\"}");
    var at: usize = 0;
    for (specs) |s| {
        var n = (DType.parse(s.dtype) orelse return error.UnsupportedDType).size();
        for (s.shape) |d| n *= d;
        try json.writer.print(",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ s.name, s.dtype });
        for (s.shape, 0..) |d, i| try json.writer.print("{s}{d}", .{ if (i == 0) "" else ",", d });
        try json.writer.print("],\"data_offsets\":[{d},{d}]}}", .{ at, at + n });
        at += n;
    }
    try json.writer.writeAll("}");
    const head = json.written();
    const out = try a.alloc(u8, 8 + head.len + at);
    std.mem.writeInt(u64, out[0..8], head.len, .little);
    @memcpy(out[8..][0..head.len], head);
    var pos = 8 + head.len;
    for (specs) |s| {
        var n = DType.parse(s.dtype).?.size();
        for (s.shape) |d| n *= d;
        @memset(out[pos..][0..n], s.fill);
        pos += n;
    }
    return out;
}

test "a folder by its headers: index order, groups checked, strided reads, codebook markers" {
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const a = testing.allocator;
    const one = try image(a, &.{
        .{ .name = "x.trellis", .dtype = "I16", .shape = &.{ 2, 16, 16 }, .fill = 0 },
        .{ .name = "x.suh", .dtype = "F16", .shape = &.{32} },
        .{ .name = "x.svh", .dtype = "F16", .shape = &.{256} },
        .{ .name = "x.mcg", .dtype = "I32", .shape = &.{}, .fill = 0 },
    });
    defer a.free(one);
    // tile (kt, nt) holds bytes of value 16 kt + nt, so a column part's runs are checkable
    const hl = std.mem.readInt(u64, one[0..8], .little);
    const data = one[8 + hl ..];
    for (0..2) |kt| for (0..16) |nt| @memset(data[(kt * 16 + nt) * 32 ..][0..32], @intCast(16 * kt + nt));
    std.mem.writeInt(u32, data[2 * 16 * 32 + 64 + 512 ..][0..4], exl3.marker_mcg, .little);
    const two = try image(a, &.{.{ .name = "y.weight", .dtype = "BF16", .shape = &.{ 3, 2 }, .fill = 7 }});
    defer a.free(two);
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = one });
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = two });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    var p = try Pack.open(a, io, dir);
    defer p.deinit();
    try testing.expectEqualStrings("a.safetensors", p.files.items[0]);
    var buf: [128]u8 = undefined;
    const g = try p.group("x", &buf);
    try testing.expectEqual(@as(u32, 256), g.n());
    const part = try g.part(.col, 1, 2);
    const out = try a.alloc(u8, @intCast(part.trellis.bytes()));
    defer a.free(out);
    try p.read(io, p.get("x.trellis").?, part.trellis, out);
    for (0..2) |kt| for (0..8) |j| try testing.expectEqual(@as(u8, @intCast(16 * kt + 8 + j)), out[(kt * 8 + j) * 32]);
    try testing.expectEqual(exl3.Codebook.mcg, try p.codebook(io, "x"));
    try testing.expectEqual(exl3.Codebook.inst3, try p.codebook(io, "y"));
    try testing.expectError(error.MissingTensor, p.group("y", &buf));
    try testing.expectError(error.BadSpan, p.read(io, p.get("y.weight").?, .{ .offset = 8, .len = 8 }, out[0..8]));
}

test "a shard's header length is read as core reads it: past the file, past 100 MB or the u64 maximum is refused" {
    const io = testing.io;
    const a = testing.allocator;
    const good = try image(a, &.{.{ .name = "y.weight", .dtype = "BF16", .shape = &.{ 3, 2 }, .fill = 7 }});
    defer a.free(good);
    const lengths = [_]?u64{ null, good.len - 7, st.max_header_bytes + 1, std.math.maxInt(u64), std.math.maxInt(u64) - 7 };
    for (lengths) |length| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const bytes = try a.dupe(u8, good);
        defer a.free(bytes);
        if (length) |n| std.mem.writeInt(u64, bytes[0..8], n, .little);
        try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = bytes });
        if (length == st.max_header_bytes + 1) { // a sparse file long enough to hold that header
            const f = try tmp.dir.openFile(io, "a.safetensors", .{ .mode = .read_write });
            defer f.close(io);
            try f.setLength(io, st.max_header_bytes + 16);
        }
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        if (length == null) {
            var p = try Pack.open(a, io, dir);
            defer p.deinit();
            try testing.expectEqual(@as(u64, 12), p.get("y.weight").?.nbytes);
        } else try testing.expectError(error.BadSafetensors, Pack.open(a, io, dir));
    }
}

test "bound pack A->B->A: consumer swap refuses load; loaded pack reads stamped bytes across directory swap" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const img_a = try image(a, &.{.{ .name = "y.weight", .dtype = "U8", .shape = &.{16}, .fill = 0x11 }});
    defer a.free(img_a);
    const img_b = try image(a, &.{.{ .name = "y.weight", .dtype = "U8", .shape = &.{16}, .fill = 0x22 }});
    defer a.free(img_b);
    for ([_][]const u8{ "a", "b" }, [_][]const u8{ img_a, img_b }) |sub, bytes| {
        var d = try tmp.dir.createDirPathOpen(io, sub, .{});
        defer d.close(io);
        try d.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
        try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = bytes });
    }
    const dir_a = try tmp.dir.realPathFileAlloc(io, "a", a);
    defer a.free(dir_a);
    var bound = try core.checkpoint_identity.Bound.stamp(a, io, dir_a);
    defer bound.deinit();
    // Consumer order: swap A aside, put B at A before openBound -> refused
    try Io.Dir.rename(tmp.dir, "a", tmp.dir, "a_aside", io);
    try Io.Dir.rename(tmp.dir, "b", tmp.dir, "a", io);
    try testing.expectError(error.CheckpointChanged, Pack.openBound(a, io, &bound));
    // Restore A -> openBound succeeds and reads A
    try Io.Dir.rename(tmp.dir, "a", tmp.dir, "b", io);
    try Io.Dir.rename(tmp.dir, "a_aside", tmp.dir, "a", io);
    var pk = try Pack.openBound(a, io, &bound);
    defer pk.deinit();
    // Producer order: swap B into A after openBound -> Pack.read keeps A's descriptor while bound.name refuses
    try Io.Dir.rename(tmp.dir, "a", tmp.dir, "a_aside", io);
    try Io.Dir.rename(tmp.dir, "b", tmp.dir, "a", io);
    var out: [16]u8 = undefined;
    try pk.read(io, pk.get("y.weight").?, .{ .offset = 0, .len = 16 }, &out);
    try testing.expectEqualSlices(u8, &@as([16]u8, @splat(0x11)), &out);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    try testing.expectError(error.CheckpointChanged, bound.name(arena.allocator()));
}

test "bound pack same-tick in-place rewrite: refuses openBound and bound.name without mtime change" {
    const io = testing.io;
    const a = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const img_a = try image(a, &.{.{ .name = "y.weight", .dtype = "U8", .shape = &.{16}, .fill = 0x11 }});
    defer a.free(img_a);
    const img_b = try image(a, &.{.{ .name = "y.weight", .dtype = "U8", .shape = &.{16}, .fill = 0x22 }});
    defer a.free(img_b);
    var d = try tmp.dir.createDirPathOpen(io, "a", .{});
    defer d.close(io);
    try d.writeFile(io, .{ .sub_path = "config.json", .data = "{}" });
    try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = img_a });
    const dir_a = try tmp.dir.realPathFileAlloc(io, "a", a);
    defer a.free(dir_a);
    const f = try d.openFile(io, "model.safetensors", .{ .mode = .read_write });
    defer f.close(io);
    const st0 = try f.stat(io);
    var bound = try core.checkpoint_identity.Bound.stamp(a, io, dir_a);
    defer bound.deinit();
    try f.writePositionalAll(io, img_b, 0);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = st0.mtime } });
    // Consumer control: openBound rejects the same-tick rewrite.
    try testing.expectError(error.CheckpointChanged, Pack.openBound(a, io, &bound));
    // Producer control: bound.name rejects the same-tick rewrite even after restore.
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    try testing.expectError(error.CheckpointChanged, bound.name(arena.allocator()));
    try f.writePositionalAll(io, img_a, 0);
    try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = st0.mtime } });
    try testing.expectError(error.CheckpointChanged, bound.name(arena.allocator()));
}
