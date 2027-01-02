//! Header-only indexing for Mistral consolidated safetensors. Keep each checked descriptor for subsequent transfers.
const std = @import("std");
const st = @import("core").safetensors;
const A = std.mem.Allocator;
const Io = std.Io;

pub const DType = st.DType;
pub const index_files = [_][]const u8{ "consolidated.safetensors.index.json", "model.safetensors.index.json" };
pub const Index = struct { name: []const u8, bytes: []u8 };

pub fn readIndex(a: A, io: Io, dir: []const u8) !Index {
    for (index_files) |name| {
        const path = try std.fs.path.join(a, &.{ dir, name });
        defer a.free(path);
        const bytes = Io.Dir.cwd().readFileAlloc(io, path, a, .limited(st.index.max_bytes)) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        return .{ .name = name, .bytes = bytes };
    }
    return error.FileNotFound;
}

pub const TensorLoc = struct {
    shard: u32,
    offset: u64 = 0, // absolute file byte, including the length and JSON header
    bytes: usize = 0,
    dtype: DType = .u8,
    shape: [4]u32 = @splat(1),
    rank: u8 = 0,

    pub fn expect(t: TensorLoc, dtype: DType, shape: []const u32) !void {
        if (t.dtype != dtype or t.rank != shape.len or !std.mem.eql(u32, t.shape[0..t.rank], shape))
            return error.TensorShape;
    }
};

pub const File = struct {
    handle: Io.File,
    size: u64,

    pub fn read(f: File, io: Io, offset: u64, dest: []u8) !void {
        if (offset > f.size or dest.len > f.size - offset) return error.BadShardRange;
        if (try f.handle.readPositionalAll(io, dest, offset) != dest.len) return error.ShortRead;
    }
};

pub const Shards = struct {
    io: Io,
    arena: std.heap.ArenaAllocator,
    files: std.ArrayList(File) = .empty,
    tensors: std.StringArrayHashMapUnmanaged(TensorLoc) = .empty,
    payload_bytes: u64 = 0,

    pub fn open(gpa: A, io: Io, dir: []const u8) !Shards {
        const index = try readIndex(gpa, io, dir);
        defer gpa.free(index.bytes);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, index.bytes, .{});
        defer parsed.deinit();
        const map = try st.index.plainWeightMap(parsed.value);
        if (map.count() == 0) return error.BadIndex;
        var s: Shards = .{ .io = io, .arena = .init(gpa) };
        errdefer s.deinit();
        const a = s.arena.allocator();
        var paths: std.StringArrayHashMapUnmanaged(void) = .empty;
        try s.tensors.ensureTotalCapacity(a, map.count());
        for (map.keys(), map.values()) |name, value| {
            const path = value.string;
            if (name.len == 0 or !std.mem.endsWith(u8, path, ".safetensors")) return error.BadIndex;
            const shard = try paths.getOrPut(parsed.arena.allocator(), path);
            try s.tensors.putNoClobber(a, try a.dupe(u8, name), .{ .shard = @intCast(shard.index) });
        }
        try s.files.ensureTotalCapacity(a, paths.count());
        for (paths.keys()) |name| {
            const path = try std.fs.path.join(gpa, &.{ dir, name });
            defer gpa.free(path);
            try s.addFile(gpa, path);
        }
        for (s.tensors.values()) |t| if (t.offset == 0) return error.MissingTensor;
        if (parsed.value.object.get("metadata")) |meta| {
            if (meta != .object) return error.BadIndex;
            if (meta.object.get("total_size")) |size| {
                if (size != .integer or size.integer != s.payload_bytes) return error.BadIndexSize;
            }
        }
        return s;
    }

    fn addFile(s: *Shards, gpa: A, path: []const u8) !void {
        const handle = try Io.Dir.cwd().openFile(s.io, path, .{});
        errdefer handle.close(s.io);
        const size = try handle.length(s.io);
        if (size < 8) return error.BadSafetensors;
        const f: File = .{ .handle = handle, .size = size };
        var first: [8]u8 = undefined;
        try f.read(s.io, 0, &first);
        const len = try st.headerSize(std.mem.readInt(u64, &first, .little), size);
        const data = 8 + len;
        if (data % 8 != 0) return error.MisalignedShard;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const text = try arena.allocator().alloc(u8, len);
        try f.read(s.io, 8, text);
        const payload = std.math.cast(usize, size - data) orelse return error.BadSafetensors;
        const header = try st.parseHeader(arena.allocator(), text, payload);
        var covered: u64 = 0;
        for (header.keys(), header.values()) |key, entry| {
            const t = s.tensors.getPtr(key) orelse return error.UnindexedTensor;
            if (t.offset != 0) return error.DuplicateTensor;
            if (t.shard != s.files.items.len) return error.TensorShardMismatch;
            if (entry.rank == 0 or entry.rank > t.shape.len or entry.end == entry.begin) return error.TensorShape;
            t.offset = data + entry.begin;
            t.bytes = entry.end - entry.begin;
            t.dtype = entry.dtype;
            t.rank = entry.rank;
            if (t.offset % entry.dtype.size() != 0) return error.MisalignedTensor;
            for (entry.shape[0..entry.rank], 0..) |d, i| t.shape[i] = std.math.cast(u32, d) orelse return error.TensorShape;
            covered += t.bytes;
        }
        // parseHeader already established non-overlap and bounds. Equal byte counts rule out holes.
        if (covered != payload) return error.NonContiguousShard;
        if (try handle.length(s.io) != size) return error.BadSafetensors;
        s.payload_bytes = try std.math.add(u64, s.payload_bytes, covered);
        s.files.appendAssumeCapacity(f);
    }

    pub fn get(s: *const Shards, name: []const u8, dtype: DType, shape: []const u32) !TensorLoc {
        const t = s.tensors.get(name) orelse return error.MissingTensor;
        try t.expect(dtype, shape);
        return t;
    }

    pub fn read(s: *const Shards, t: TensorLoc, from: u64, dest: []u8) !void {
        if (t.shard >= s.files.items.len or from > t.bytes or dest.len > t.bytes - from)
            return error.BadShardRange;
        const at = std.math.add(u64, t.offset, from) catch return error.BadShardRange;
        try s.files.items[t.shard].read(s.io, at, dest);
    }

    pub fn deinit(s: *Shards) void {
        for (s.files.items) |f| f.handle.close(s.io);
        s.arena.deinit();
        s.* = undefined;
    }
};

fn makeShard(dir: Io.Dir, name: []const u8, json: []const u8, payload: u64) !void {
    const io = std.testing.io;
    const file = try dir.createFile(io, name, .{});
    defer file.close(io);
    const len = std.mem.alignForward(usize, json.len, 8);
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, len, .little);
    try file.writePositionalAll(io, &prefix, 0);
    try file.writePositionalAll(io, json, 8);
    try file.writePositionalAll(io, "        "[0 .. len - json.len], 8 + json.len);
    try file.setLength(io, 8 + len + payload);
}

test "index and header agree across 4 GiB; reads and dtype and shape checks are bounded to the tensor" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"metadata":{"total_size":4294967302},"weight_map":{"pad":"a.safetensors","v":"a.safetensors"}}
    });
    try makeShard(tmp.dir, "a.safetensors",
        \\{"pad":{"dtype":"U8","shape":[65536,65536],"data_offsets":[0,4294967296]},
        \\ "v":{"dtype":"BF16","shape":[3],"data_offsets":[4294967296,4294967302]}}
    , 4294967302);
    var shards = try Shards.open(a, io, dir);
    defer shards.deinit();
    const v = try shards.get("v", .bf16, &.{3});
    try std.testing.expect(v.offset > 1 << 32);
    try std.testing.expectEqual(6, v.bytes);
    try std.testing.expectEqual(1, shards.files.items.len);
    try std.testing.expectError(error.TensorShape, shards.get("v", .bf16, &.{ 3, 1 }));
    try std.testing.expectError(error.TensorShape, shards.get("v", .f16, &.{3}));
    try std.testing.expectError(error.MissingTensor, shards.get("q", .bf16, &.{3}));
    var data: [6]u8 = undefined;
    try shards.read(v, 0, &data);
    try std.testing.expectEqualSlices(u8, &@as([6]u8, @splat(0)), &data);
    try std.testing.expectError(error.BadShardRange, shards.read(v, 1, &data));
    try std.testing.expectError(error.BadShardRange, shards.read(v, std.math.maxInt(u64), &data));
}

test "consolidated index is authoritative and rejects unassigned names, missing entries, wrong shards and escapes" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try makeShard(tmp.dir, "a.safetensors",
        \\{"v":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}
    , 6);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data =
        \\{"weight_map":{"v":"a.safetensors"}}
    });
    const cases = [_]struct { []const u8, anyerror }{
        .{ "{\"weight_map\":{\"v\":\"../a.safetensors\"}}", error.BadIndex },
        .{ "{\"weight_map\":{\"v\":\"b/s.safetensors\"}}", error.BadIndex },
        .{ "{\"weight_map\":{\"z\":\"a.safetensors\"}}", error.UnindexedTensor },
        .{ "{\"weight_map\":{\"v\":\"a.safetensors\",\"z\":\"a.safetensors\"}}", error.MissingTensor },
        .{ "{\"weight_map\":{\"z\":\"a.safetensors\",\"v\":\"b.safetensors\"}}", error.TensorShardMismatch },
        .{ "{\"metadata\":{\"total_size\":42},\"weight_map\":{\"v\":\"a.safetensors\"}}", error.BadIndexSize },
    };
    for (cases) |item| {
        try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data = item[0] });
        try std.testing.expectError(item[1], Shards.open(a, io, dir));
    }
}

test "refuse truncated, misaligned, overlapping or noncontiguous safetensors payloads" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors.index.json", .data =
        \\{"weight_map":{"v":"a.safetensors","u":"a.safetensors"}}
    });
    const cases = [_]struct { []const u8, u64, anyerror }{
        .{ "[0,6]", 5, error.BadSafetensors },
        .{ "[1,7]", 7, error.MisalignedTensor },
        .{ "[4,10]", 10, error.NonContiguousShard },
        .{ "[0,6]", 7, error.OverlappingTensors },
    };
    for (cases) |item| {
        const text = try std.mem.concat(a, u8, &.{
            "{\"v\":{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":",       item[0],
            "},\"u\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}",
        });
        defer a.free(text);
        try makeShard(tmp.dir, "a.safetensors", text, item[1]);
        try std.testing.expectError(item[2], Shards.open(a, io, dir));
    }
}
