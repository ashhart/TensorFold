// Zero-copy mmap safetensors loader for single-file and sharded HuggingFace checkpoints.
const std = @import("std");
const os = @import("os.zig");

pub const mapFile = os.mapFile;
pub const unmapFile = os.unmapFile;

pub const Error = error{
    FileNotFound,
    MapFailed,
    InvalidCheckpoint,
    MissingTensor,
};

pub const DType = enum {
    u32,
    bf16,
    f16,
    f32,
    u8,
    i8,
    other,

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .u32, .f32 => 4,
            .bf16, .f16 => 2,
            .u8, .i8, .other => 1,
        };
    }
};

pub const Tensor = struct {
    bytes: []const u8,
    dtype: DType,
    shape: [6]usize = @splat(0),
    rank: usize = 0,

    pub fn asSlice(self: Tensor, comptime T: type) []align(1) const T {
        return std.mem.bytesAsSlice(T, self.bytes);
    }

    pub fn elemCount(self: Tensor) usize {
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn checkedElemCount(self: Tensor) Error!usize {
        if (self.rank > self.shape.len) return error.InvalidCheckpoint;
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n = std.math.mul(usize, n, d) catch return error.InvalidCheckpoint;
        return n;
    }
};

pub const Checkpoint = struct {
    a: std.mem.Allocator,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,
    maps: std.ArrayList([]const u8) = .empty,
    shard_paths: std.ArrayList([]u8) = .empty,

    // Open an indexed multi-shard checkpoint directory or a single model.safetensors directory.
    pub fn openDir(a: std.mem.Allocator, dir: []const u8) !Checkpoint {
        var ckpt = Checkpoint{ .a = a };
        errdefer ckpt.close();

        const index_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        defer a.free(index_path);

        if (os.mapFile(a, index_path)) |index_bytes| {
            defer os.unmapFile(index_bytes);
            const parsed = try std.json.parseFromSlice(std.json.Value, a, index_bytes, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidCheckpoint;
            const wm = parsed.value.object.get("weight_map") orelse return error.InvalidCheckpoint;
            if (wm != .object) return error.InvalidCheckpoint;
            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(a);
            var it = wm.object.iterator();
            while (it.next()) |entry| {
                if (entry.value_ptr.* != .string) return error.InvalidCheckpoint;
                const fname = entry.value_ptr.string;
                if (seen.contains(fname)) continue;
                try seen.put(a, fname, {});
                const shard_path = try std.fs.path.join(a, &.{ dir, fname });
                defer a.free(shard_path);
                try ckpt.loadShard(shard_path, .{ .weights = &wm.object, .name = fname });
            }
            for (wm.object.keys()) |key| {
                if (!ckpt.tensors.contains(key)) return error.InvalidCheckpoint;
            }
            return ckpt;
        } else |err| switch (err) {
            error.FileNotFound => {
                const single = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
                defer a.free(single);
                try ckpt.addShard(single);
                return ckpt;
            },
            error.EmptyFile => return error.InvalidCheckpoint,
            else => return err,
        }
    }

    pub fn openFile(a: std.mem.Allocator, path: []const u8) !Checkpoint {
        var ckpt = Checkpoint{ .a = a };
        errdefer ckpt.close();
        try ckpt.addShard(path);
        return ckpt;
    }

    fn addShard(self: *Checkpoint, path: []const u8) !void {
        try self.loadShard(path, null);
    }

    const ShardIndex = struct { weights: *const std.json.ObjectMap, name: []const u8 };

    fn loadShard(self: *Checkpoint, path: []const u8, index: ?ShardIndex) !void {
        const file = try os.mapFile(self.a, path);
        self.maps.append(self.a, file) catch |err| {
            os.unmapFile(file);
            return err;
        };
        if (self.a.dupe(u8, path)) |pdup| {
            self.shard_paths.append(self.a, pdup) catch self.a.free(pdup);
        } else |_| {}
        if (file.len < 8) return error.InvalidCheckpoint;
        const header_len = std.mem.readInt(u64, file[0..8], .little);
        if (header_len > file.len - 8) return error.InvalidCheckpoint;

        const parsed = try std.json.parseFromSlice(std.json.Value, self.a, file[8..][0..@intCast(header_len)], .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidCheckpoint;
        const data = file[8 + @as(usize, @intCast(header_len)) ..];

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            if (std.mem.eql(u8, entry.key_ptr.*, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidCheckpoint;
            const obj = entry.value_ptr.object;
            const offsets_val = obj.get("data_offsets") orelse return error.InvalidCheckpoint;
            if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidCheckpoint;
            const start = uint(offsets_val.array.items[0]) orelse return error.InvalidCheckpoint;
            const end = uint(offsets_val.array.items[1]) orelse return error.InvalidCheckpoint;
            if (start > end or end > data.len) return error.InvalidCheckpoint;

            const dt_val = obj.get("dtype") orelse return error.InvalidCheckpoint;
            if (dt_val != .string) return error.InvalidCheckpoint;
            const dt = parseDType(dt_val.string);

            var t = Tensor{ .bytes = data[start..end], .dtype = dt };
            const shape_val = obj.get("shape") orelse return error.InvalidCheckpoint;
            if (shape_val != .array) return error.InvalidCheckpoint;
            const shape_arr = shape_val.array.items;
            if (shape_arr.len > t.shape.len) return error.InvalidCheckpoint;
            for (shape_arr, 0..) |dim, i| t.shape[i] = uint(dim) orelse return error.InvalidCheckpoint;
            t.rank = shape_arr.len;
            if (dt != .other) {
                // the shape times the dtype width must be the data_offsets span exactly
                var need: usize = dt.byteSize();
                for (t.shape[0..t.rank]) |d| need = std.math.mul(usize, need, d) catch return error.InvalidCheckpoint;
                if (t.bytes.len != need) return error.InvalidCheckpoint;
            } else {
                // an unknown dtype has no width to check, but its element count must still fit usize for elemCount()
                _ = try t.checkedElemCount();
            }

            // A second copy must not override the shard named in weight_map.
            if (index) |idx| {
                if (idx.weights.get(entry.key_ptr.*)) |owner| {
                    if (owner != .string) return error.InvalidCheckpoint;
                    if (!std.mem.eql(u8, owner.string, idx.name)) continue;
                }
            }
            if (self.tensors.getPtr(entry.key_ptr.*)) |existing| {
                existing.* = t;
            } else {
                const key_copy = try self.a.dupe(u8, entry.key_ptr.*);
                self.tensors.putNoClobber(self.a, key_copy, t) catch |err| {
                    self.a.free(key_copy);
                    return err;
                };
            }
        }
    }

    pub fn get(self: *const Checkpoint, name: []const u8) Error!Tensor {
        return self.tensors.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
    }

    pub fn getOptional(self: *const Checkpoint, name: []const u8) ?Tensor {
        return self.tensors.get(name);
    }

    pub fn takeMaps(self: *Checkpoint) std.ArrayList([]const u8) {
        const out = self.maps;
        self.maps = .empty;
        return out;
    }

    pub fn close(self: *Checkpoint) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.tensors.deinit(self.a);
        const dropped = self.maps.items.len > 0;
        for (self.maps.items) |m| os.unmapFile(m);
        self.maps.deinit(self.a);
        for (self.shard_paths.items) |p| {
            if (dropped) os.dropFileCache(self.a, p);
            self.a.free(p);
        }
        self.shard_paths.deinit(self.a);
    }
};

fn parseDType(dt_str: []const u8) DType {
    if (std.mem.eql(u8, dt_str, "U32")) return .u32;
    if (std.mem.eql(u8, dt_str, "BF16")) return .bf16;
    if (std.mem.eql(u8, dt_str, "F16")) return .f16;
    if (std.mem.eql(u8, dt_str, "F32")) return .f32;
    if (std.mem.eql(u8, dt_str, "U8")) return .u8;
    if (std.mem.eql(u8, dt_str, "I8")) return .i8;
    return .other;
}

fn uint(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |i| std.math.cast(usize, i),
        else => null,
    };
}

test "safetensors: malformed shards refuse instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const name = "shard.safetensors";

    const writeShard = struct {
        fn write(alloc: std.mem.Allocator, out_io: std.Io, dir: std.Io.Dir, sub: []const u8, hdr_len: u64, header: []const u8, data: []const u8) !void {
            const bytes = try alloc.alloc(u8, 8 + header.len + data.len);
            defer alloc.free(bytes);
            std.mem.writeInt(u64, bytes[0..8], hdr_len, .little);
            @memcpy(bytes[8..][0..header.len], header);
            @memcpy(bytes[8 + header.len ..], data);
            try dir.writeFile(out_io, .{ .sub_path = sub, .data = bytes });
        }
    }.write;

    const loadShard = struct {
        fn load(alloc: std.mem.Allocator, p: []const u8) !void {
            var ck = Checkpoint{ .a = alloc };
            defer ck.close();
            try ck.addShard(p);
        }
    }.load;

    // A well-formed shard still loads and exposes its tensor.
    const good = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    try writeShard(a, io, tmp.dir, name, good.len, good, &[8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 });
    const path = try tmp.dir.realPathFileAlloc(io, name, a);
    defer a.free(path);
    var ck = Checkpoint{ .a = a };
    defer ck.close();
    try ck.addShard(path);
    const t = ck.get("w") catch unreachable;
    try std.testing.expectEqual(DType.u32, t.dtype);
    try std.testing.expectEqual(@as(usize, 2), t.shape[0]);
    try std.testing.expectEqual(@as(usize, 8), t.bytes.len);

    // header_len so large that `8 + header_len` wraps u64 back below file.len.
    try writeShard(a, io, tmp.dir, name, std.math.maxInt(u64) - 7, "{}", &@as([8]u8, @splat(0)));
    try std.testing.expectError(error.InvalidCheckpoint, loadShard(a, path));

    // tensor entries whose offsets or shapes escape the data section.
    const bad_headers = [_][]const u8{
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,4096]}}", // end past the data section
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[8,0]}}", // reversed offsets
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0.5,8]}}", // non-integer offset
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[-1,8]}}", // negative offset
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2]}}", // missing data_offsets
        "{\"w\":{\"dtype\":\"U32\",\"data_offsets\":[0,8]}}", // missing shape
        "{\"w\":{\"dtype\":\"U32\",\"shape\":4,\"data_offsets\":[0,8]}}", // non-array shape
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2,-1],\"data_offsets\":[0,8]}}", // negative dim
        "{\"w\":4}", // non-object tensor entry
    };
    for (bad_headers) |hdr| {
        try writeShard(a, io, tmp.dir, name, hdr.len, hdr, &@as([8]u8, @splat(0)));
        try std.testing.expectError(error.InvalidCheckpoint, loadShard(a, path));
    }

    // A non-object top level refuses too.
    try writeShard(a, io, tmp.dir, name, 2, "[]", &@as([8]u8, @splat(0)));
    try std.testing.expectError(error.InvalidCheckpoint, loadShard(a, path));
}

test "safetensors: tensors whose bytes do not match their shape refuse" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const name = "shard.safetensors";

    const writeShard = struct {
        fn write(alloc: std.mem.Allocator, out_io: std.Io, dir: std.Io.Dir, sub: []const u8, header: []const u8, data: []const u8) !void {
            const bytes = try alloc.alloc(u8, 8 + header.len + data.len);
            defer alloc.free(bytes);
            std.mem.writeInt(u64, bytes[0..8], header.len, .little);
            @memcpy(bytes[8..][0..header.len], header);
            @memcpy(bytes[8 + header.len ..], data);
            try dir.writeFile(out_io, .{ .sub_path = sub, .data = bytes });
        }
    }.write;

    const loadShard = struct {
        fn load(alloc: std.mem.Allocator, p: []const u8) !void {
            var ck = Checkpoint{ .a = alloc };
            defer ck.close();
            try ck.addShard(p);
        }
    }.load;

    // Shapes whose element count disagrees with data_offsets' byte span refuse
    // instead of handing consumers a tensor that overruns its own bytes.
    const bad_headers = [_][]const u8{
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[3],\"data_offsets\":[0,8]}}", // needs 12 bytes, gets 8
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[2,3],\"data_offsets\":[0,8]}}", // needs 24
        "{\"w\":{\"dtype\":\"BF16\",\"shape\":[4],\"data_offsets\":[0,4]}}", // needs 8
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[1],\"data_offsets\":[0,8]}}", // needs 4
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[4611686018427387904,4],\"data_offsets\":[0,0]}}", // numel wraps
        "{\"w\":{\"dtype\":\"U32\",\"shape\":[0],\"data_offsets\":[0,4]}}", // zero elems but 4 bytes
    };
    for (bad_headers) |hdr| {
        try writeShard(a, io, tmp.dir, name, hdr, &@as([8]u8, @splat(0)));
        const path = try tmp.dir.realPathFileAlloc(io, name, a);
        defer a.free(path);
        try std.testing.expectError(error.InvalidCheckpoint, loadShard(a, path));
    }

    // Consistent tensors still load: matching span, a rank-0 scalar, a
    // zero-element dim, and an unknown dtype (whose width is not checked).
    const good_headers = [_]struct { hdr: []const u8, data: []const u8 }{
        .{ .hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}", .data = &[8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 } },
        .{ .hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[],\"data_offsets\":[0,4]}}", .data = &[4]u8{ 1, 2, 3, 4 } },
        .{ .hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[0],\"data_offsets\":[0,0]}}", .data = &[0]u8{} },
        .{ .hdr = "{\"w\":{\"dtype\":\"X9\",\"shape\":[2],\"data_offsets\":[0,8]}}", .data = &[8]u8{ 1, 2, 3, 4, 5, 6, 7, 8 } },
    };
    for (good_headers) |case| {
        try writeShard(a, io, tmp.dir, name, case.hdr, case.data);
        const path = try tmp.dir.realPathFileAlloc(io, name, a);
        defer a.free(path);
        try loadShard(a, path);
    }
}

test "safetensors: duplicate keys avoid UAF/double-free/leaks, OOM and bad index refuse cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var raw_a: [8 + hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, raw_a[0..8], hdr.len, .little);
    @memcpy(raw_a[8..][0..hdr.len], hdr);
    raw_a[8 + hdr.len] = 0x11;
    var raw_b = raw_a;
    raw_b[8 + hdr.len] = 0x22;
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = &raw_a });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = &raw_b });
    const pa = try tmp.dir.realPathFileAlloc(io, "a.safetensors", a);
    defer a.free(pa);
    const pb = try tmp.dir.realPathFileAlloc(io, "b.safetensors", a);
    defer a.free(pb);

    var ck = Checkpoint{ .a = a };
    defer ck.close();
    try ck.addShard(pa);
    try ck.addShard(pb);
    const got = try ck.get("w");
    try std.testing.expectEqual(@as(u8, 0x22), got.bytes[0]);

    var fail_idx: usize = 0;
    while (fail_idx < 24) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var oom_ck = Checkpoint{ .a = fa.allocator() };
        defer oom_ck.close();
        if (oom_ck.addShard(pa)) |_| break else |err| try std.testing.expectEqual(error.OutOfMemory, err);
    }

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &raw_a });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "" });
    try std.testing.expectError(error.InvalidCheckpoint, Checkpoint.openDir(a, dir));

    const bad_off = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8,16]}}";
    var bad_raw: [8 + bad_off.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, bad_raw[0..8], bad_off.len, .little);
    @memcpy(bad_raw[8..][0..bad_off.len], bad_off);
    try tmp.dir.writeFile(io, .{ .sub_path = "bad.safetensors", .data = &bad_raw });
    const pbad = try tmp.dir.realPathFileAlloc(io, "bad.safetensors", a);
    defer a.free(pbad);
    try std.testing.expectError(error.InvalidCheckpoint, Checkpoint.openFile(a, pbad));

    const ovf = Tensor{ .bytes = &.{}, .dtype = .u32, .shape = .{ std.math.maxInt(usize), 2, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, ovf.checkedElemCount());
    const bad_rank = Tensor{ .bytes = &.{}, .dtype = .u32, .shape = .{ 2, 0, 0, 0, 0, 0 }, .rank = 7 };
    try std.testing.expectError(error.InvalidCheckpoint, bad_rank.checkedElemCount());
    try std.testing.expectEqual(@as(usize, 2), try got.checkedElemCount());
}

test "safetensors: unknown dtypes refuse shapes whose element count overflows" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const write = struct {
        fn shard(al: std.mem.Allocator, w_io: std.Io, dir: std.Io.Dir, header: []const u8, data: []const u8) !void {
            const bytes = try al.alloc(u8, 8 + header.len + data.len);
            defer al.free(bytes);
            std.mem.writeInt(u64, bytes[0..8], header.len, .little);
            @memcpy(bytes[8..][0..header.len], header);
            @memcpy(bytes[8 + header.len ..], data);
            try dir.writeFile(w_io, .{ .sub_path = "shard.safetensors", .data = bytes });
        }
    }.shard;
    const data: [16]u8 = @splat(0);
    const good = "{\"f\":{\"dtype\":\"F64\",\"shape\":[2],\"data_offsets\":[0,16]}," ++
        "\"q\":{\"dtype\":\"F4\",\"shape\":[2,8],\"data_offsets\":[0,8]}}";
    try write(a, io, tmp.dir, good, &data);
    const path = try tmp.dir.realPathFileAlloc(io, "shard.safetensors", a);
    defer a.free(path);
    var ck = Checkpoint{ .a = a };
    defer ck.close();
    try ck.addShard(path);
    try std.testing.expectEqual(DType.other, (try ck.get("f")).dtype);
    try std.testing.expectEqual(@as(usize, 2), (try ck.get("f")).elemCount());
    try std.testing.expectEqual(@as(usize, 16), (try ck.get("q")).elemCount());
    try std.testing.expectEqual(@as(usize, 8), (try ck.get("q")).bytes.len);

    const bad = [_][]const u8{
        "{\"w\":{\"dtype\":\"F64\",\"shape\":[4294967296,4294967297],\"data_offsets\":[0,0]}}",
        "{\"w\":{\"dtype\":\"I64\",\"shape\":[4,9223372036854775807],\"data_offsets\":[0,16]}}",
        "{\"w\":{\"dtype\":\"BOOL\",\"shape\":[65536,65536,65536,65536,2],\"data_offsets\":[0,1]}}",
    };
    for (bad) |hdr| {
        try write(a, io, tmp.dir, hdr, &data);
        var refused = Checkpoint{ .a = a };
        defer refused.close();
        try std.testing.expectError(error.InvalidCheckpoint, refused.addShard(path));
        try std.testing.expect(refused.getOptional("w") == null);
    }
}

test "safetensors: weight_map selects the shard regardless of index order" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const write = struct {
        fn shard(d: std.Io.Dir, name: []const u8, comptime header: []const u8, comptime data: []const u8) !void {
            var bytes: [8 + header.len + data.len]u8 = undefined;
            std.mem.writeInt(u64, bytes[0..8], header.len, .little);
            @memcpy(bytes[8..], header ++ data);
            try d.writeFile(std.testing.io, .{ .sub_path = name, .data = &bytes });
        }
    }.shard;
    const w = "\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}";
    const b = "\"b\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[1,2]}";
    try write(tmp.dir, "one.safetensors", "{" ++ w ++ "}", "A");
    try write(tmp.dir, "two.safetensors", "{" ++ w ++ "," ++ b ++ "}", "BC");

    const index = "model.safetensors.index.json";
    for ([_][]const u8{
        \\{"weight_map":{"w":"one.safetensors","b":"two.safetensors"}}
        ,
        \\{"weight_map":{"b":"two.safetensors","w":"one.safetensors"}}
        ,
    }) |json| {
        try tmp.dir.writeFile(io, .{ .sub_path = index, .data = json });
        var ck = try Checkpoint.openDir(a, dir);
        defer ck.close();
        try std.testing.expectEqualStrings("A", (try ck.get("w")).bytes);
        try std.testing.expectEqualStrings("C", (try ck.get("b")).bytes);
    }

    // Only the wrong shard has b.
    try tmp.dir.writeFile(io, .{ .sub_path = index, .data =
        \\{"weight_map":{"w":"two.safetensors","b":"one.safetensors"}}
    });
    try std.testing.expectError(error.InvalidCheckpoint, Checkpoint.openDir(a, dir));
}

test "safetensors: scalar count is one" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var payload: [4]u8 = undefined;
    std.mem.writeInt(u32, &payload, 0x3f800000, .little);

    const direct: Tensor = .{ .dtype = .f32, .shape = @splat(0), .rank = 0, .bytes = &payload };
    try std.testing.expectEqual(@as(usize, 1), direct.elemCount());
    try std.testing.expectEqual(@as(usize, 1), try direct.checkedElemCount());

    const zero_dim: Tensor = .{ .dtype = .f32, .shape = .{ 0, 0, 0, 0, 0, 0 }, .rank = 1, .bytes = &.{} };
    try std.testing.expectEqual(@as(usize, 0), zero_dim.elemCount());
    try std.testing.expectEqual(@as(usize, 0), try zero_dim.checkedElemCount());

    const one_dim: Tensor = .{ .dtype = .f32, .shape = .{ 1, 0, 0, 0, 0, 0 }, .rank = 1, .bytes = &payload };
    try std.testing.expectEqual(@as(usize, 1), one_dim.elemCount());
    try std.testing.expectEqual(@as(usize, 1), try one_dim.checkedElemCount());

    const two_by_three: Tensor = .{ .dtype = .f32, .shape = .{ 2, 3, 0, 0, 0, 0 }, .rank = 2, .bytes = &.{} };
    try std.testing.expectEqual(@as(usize, 6), two_by_three.elemCount());
    try std.testing.expectEqual(@as(usize, 6), try two_by_three.checkedElemCount());

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"scalar\":{\"dtype\":\"F32\",\"shape\":[],\"data_offsets\":[0,4]}}";
    const bytes = try a.alloc(u8, 8 + hdr.len + payload.len);
    defer a.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], hdr.len, .little);
    @memcpy(bytes[8..][0..hdr.len], hdr);
    @memcpy(bytes[8 + hdr.len ..], &payload);
    try tmp.dir.writeFile(io, .{ .sub_path = "scalar.safetensors", .data = bytes });
    const path = try tmp.dir.realPathFileAlloc(io, "scalar.safetensors", a);
    defer a.free(path);

    var ck = try Checkpoint.openFile(a, path);
    defer ck.close();
    const got = try ck.get("scalar");
    try std.testing.expectEqual(@as(usize, 0), got.rank);
    try std.testing.expectEqualSlices(u8, &payload, got.bytes);
    try std.testing.expectEqual(@as(usize, 1), got.elemCount());
    try std.testing.expectEqual(@as(usize, 1), try got.checkedElemCount());
}
