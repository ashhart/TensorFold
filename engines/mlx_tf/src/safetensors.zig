//! Zero-copy mmap safetensors loader for single-file and sharded HuggingFace checkpoints.
const std = @import("std");

extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
extern "c" fn close(fd: c_int) c_int;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

const prot_read: c_int = 1;
const map_shared: c_int = 1;
const seek_end: c_int = 2;

pub const Error = error{
    FileNotFound,
    MapFailed,
    InvalidCheckpoint,
    MissingTensor,
};

pub fn mapFile(a: std.mem.Allocator, path: []const u8) (Error || std.mem.Allocator.Error)![]const u8 {
    if (comptime @import("builtin").os.tag == .windows) return error.MapFailed;
    const zpath = try a.dupeSentinel(u8, path, 0);
    defer a.free(zpath);
    const fd = open(zpath.ptr, 0);
    if (fd < 0) return error.FileNotFound;
    defer _ = close(fd);
    const size = lseek(fd, 0, seek_end);
    if (size <= 0) return error.InvalidCheckpoint;
    const ptr = mmap(null, @intCast(size), prot_read, map_shared, fd, 0);
    if (ptr == null or @intFromPtr(ptr) == std.math.maxInt(usize)) return error.MapFailed;
    return @as([*]const u8, @ptrCast(ptr.?))[0..@intCast(size)];
}

pub fn unmapFile(bytes: []const u8) void {
    if (comptime @import("builtin").os.tag != .windows) _ = munmap(@ptrCast(@constCast(bytes.ptr)), bytes.len);
}

pub const DType = enum {
    u32,
    bf16,
    f16,
    f32,
    other,

    /// Element width for the dtypes this engine reads; `.other` returns 0 since its width is unknown.
    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .u32, .f32 => 4,
            .bf16, .f16 => 2,
            .other => 0,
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
        if (self.rank == 0) return 0;
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n *= d;
        return n;
    }

    pub fn checkedElemCount(self: Tensor) Error!usize {
        if (self.rank > self.shape.len) return error.InvalidCheckpoint;
        if (self.rank == 0) return 0;
        var n: usize = 1;
        for (self.shape[0..self.rank]) |d| n = std.math.mul(usize, n, d) catch return error.InvalidCheckpoint;
        return n;
    }
};

pub const Checkpoint = struct {
    a: std.mem.Allocator,
    tensors: std.StringHashMapUnmanaged(Tensor) = .empty,
    maps: std.ArrayList([]const u8) = .empty,

    /// Open either an indexed multi-shard checkpoint directory or a single model.safetensors directory.
    pub fn openDir(a: std.mem.Allocator, dir: []const u8) !Checkpoint {
        var ckpt = Checkpoint{ .a = a };
        errdefer ckpt.close();

        const index_path = try std.fs.path.join(a, &.{ dir, "model.safetensors.index.json" });
        defer a.free(index_path);

        if (mapFile(a, index_path)) |index_bytes| {
            defer unmapFile(index_bytes);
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
                try ckpt.addShard(shard_path);
            }
            return ckpt;
        } else |err| switch (err) {
            error.FileNotFound => {
                const single = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
                defer a.free(single);
                try ckpt.addShard(single);
                return ckpt;
            },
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
        const file = try mapFile(self.a, path);
        self.maps.append(self.a, file) catch |err| {
            unmapFile(file);
            return err;
        };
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
            const dt_str = dt_val.string;
            const dt: DType = if (std.mem.eql(u8, dt_str, "U32"))
                .u32
            else if (std.mem.eql(u8, dt_str, "BF16"))
                .bf16
            else if (std.mem.eql(u8, dt_str, "F16"))
                .f16
            else if (std.mem.eql(u8, dt_str, "F32"))
                .f32
            else
                .other;

            var t = Tensor{ .bytes = data[start..end], .dtype = dt };
            const shape_val = obj.get("shape") orelse return error.InvalidCheckpoint;
            if (shape_val != .array) return error.InvalidCheckpoint;
            const shape_arr = shape_val.array.items;
            if (shape_arr.len > t.shape.len) return error.InvalidCheckpoint;
            for (shape_arr, 0..) |dim, i| t.shape[i] = uint(dim) orelse return error.InvalidCheckpoint;
            t.rank = shape_arr.len;
            // Any whole-byte dtype, not only the four this engine reads, must span shape x width exactly.
            try @import("safetensors_dtype.zig").checkSpan(dt_str, t.shape[0..t.rank], t.bytes.len);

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

    pub fn close(self: *Checkpoint) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.tensors.deinit(self.a);
        for (self.maps.items) |m| unmapFile(m);
        self.maps.deinit(self.a);
    }
};

pub const PackedEmbed = struct {
    bits: u8,
    group_size: u16,
};

/// Validates a packed-quantized embedding set (MLX affine form): `ew` is the
/// U32 codes tensor of declared shape `[vocab, words]` packing `hidden` codes
/// per row at `bits` each, and `es`/`eb` are the scales and biases covering
/// `[vocab, hidden / group_size]` elements each.
/// Checks dtype, declared shape, and payload span independently: deriving the
/// bit width from `bytes.len` alone cannot tell a truncated or padded tensor
/// from a valid one, and `elemCount` counts packed words, not logical codes.
/// Bits and group size come from the tensors alone, as the loaders derive every
/// other linear's: MLX configs may override the embedding's width per module.
pub fn checkPackedEmbed(ew: Tensor, es: Tensor, eb: Tensor, vocab: usize, hidden: usize) Error!PackedEmbed {
    if (hidden == 0) return error.InvalidCheckpoint;
    // Codes are packed U32 words; a float dtype of equal byte length misreads.
    if (ew.dtype != .u32) return error.InvalidCheckpoint;
    if (ew.rank != 2 or ew.shape[0] != vocab) return error.InvalidCheckpoint;
    // Payload must cover exactly the declared element count: refuses a
    // truncated or padded tensor whose byte length is a plausible multiple.
    const words = try checkedElemCount(ew.shape[0..ew.rank]);
    const w_span = std.math.mul(usize, words, 4) catch return error.InvalidCheckpoint;
    if (ew.bytes.len != w_span) return error.InvalidCheckpoint;
    const row_bits = std.math.mul(usize, ew.shape[1], 32) catch return error.InvalidCheckpoint;
    if (row_bits % hidden != 0) return error.InvalidCheckpoint;
    const bits_raw = row_bits / hidden;
    if (bits_raw == 0 or bits_raw > 31) return error.InvalidCheckpoint;
    if (es.rank == 0 or es.rank > es.shape.len or eb.rank > eb.shape.len) return error.InvalidCheckpoint;
    if (es.dtype != .bf16 and es.dtype != .f16 and es.dtype != .f32) return error.InvalidCheckpoint;
    // The loader reads biases with the scales' dtype and grouping.
    if (eb.dtype != es.dtype or eb.rank != es.rank) return error.InvalidCheckpoint;
    if (!std.mem.eql(usize, eb.shape[0..eb.rank], es.shape[0..es.rank])) return error.InvalidCheckpoint;
    const groups = es.shape[es.rank - 1];
    if (groups == 0 or groups > hidden or hidden % groups != 0) return error.InvalidCheckpoint;
    if (hidden / groups > std.math.maxInt(u16)) return error.InvalidCheckpoint;
    const gs: u16 = @intCast(hidden / groups);
    // Scales and biases each cover one element per (vocab row, hidden group).
    const need = std.math.mul(usize, vocab, groups) catch return error.InvalidCheckpoint;
    const scales = try checkedElemCount(es.shape[0..es.rank]);
    const biases = try checkedElemCount(eb.shape[0..eb.rank]);
    if (scales < need or biases < need) return error.InvalidCheckpoint;
    const s_span = std.math.mul(usize, scales, sbElemBytes(es.dtype)) catch return error.InvalidCheckpoint;
    const b_span = std.math.mul(usize, biases, sbElemBytes(eb.dtype)) catch return error.InvalidCheckpoint;
    if (es.bytes.len != s_span) return error.InvalidCheckpoint;
    if (eb.bytes.len != b_span) return error.InvalidCheckpoint;
    return .{ .bits = @intCast(bits_raw), .group_size = gs };
}

fn checkedElemCount(shape: []const usize) Error!usize {
    var count: usize = 1;
    for (shape) |dim| count = std.math.mul(usize, count, dim) catch return error.InvalidCheckpoint;
    return count;
}

fn sbElemBytes(dt: DType) usize {
    return if (dt == .f32) 4 else 2;
}

test "checkPackedEmbed refuses overflowing code element count" {
    const max = std.math.maxInt(usize);
    const weight = Tensor{ .bytes = &.{}, .dtype = .u32, .shape = .{ max, 2, 0, 0, 0, 0 }, .rank = 2 };
    const scales = Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ max, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, checkPackedEmbed(weight, scales, scales, max, 64));
}

test "checkPackedEmbed refuses overflowing scale element count" {
    const weight = Tensor{ .bytes = &@as([64]u8, @splat(0)), .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const scales = Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ std.math.maxInt(usize), 2, 1, 0, 0, 0 }, .rank = 3 };
    try std.testing.expectError(error.InvalidCheckpoint, checkPackedEmbed(weight, scales, scales, 2, 64));
}

test "checkPackedEmbed refuses overflowing scale byte count" {
    const weight = Tensor{ .bytes = &@as([64]u8, @splat(0)), .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const rows = std.math.maxInt(usize) / 2 + 1;
    const scales = Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ rows, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, checkPackedEmbed(weight, scales, scales, 2, 64));
}

test "checkPackedEmbed accepts published packed embeddings" {
    const a = std.testing.allocator;
    // mlx-community/Qwen3.5-0.8B-4bit @ da28692b: U32 [vocab,128] packs
    // hidden 1024 at 4 bits/row; scales/biases BF16 [vocab,16] (g64). Here
    // shrunk to vocab 2, hidden 64 — the exact shape review finding 1 cited.
    var w_bytes: [2 * 8 * 4]u8 = undefined;
    var s_bytes: [2 * 1 * 2]u8 = undefined;
    const ew = Tensor{ .bytes = &w_bytes, .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const es = Tensor{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    const p = try checkPackedEmbed(ew, es, es, 2, 64);
    try std.testing.expectEqual(@as(u8, 4), p.bits);
    try std.testing.expectEqual(@as(u16, 64), p.group_size);

    // TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit @ d9d758fb,
    // backbone.embeddings.*: U32 [131072,336] packs hidden 2688 at 4 bits;
    // scales/biases BF16 [131072,42] (g64, vocab 131072).
    const nw = try a.alloc(u8, 131072 * 336 * 4);
    defer a.free(nw);
    const ns = try a.alloc(u8, 131072 * 42 * 2);
    defer a.free(ns);
    const n_ew = Tensor{ .bytes = nw, .dtype = .u32, .shape = .{ 131072, 336, 0, 0, 0, 0 }, .rank = 2 };
    const n_es = Tensor{ .bytes = ns, .dtype = .bf16, .shape = .{ 131072, 42, 0, 0, 0, 0 }, .rank = 2 };
    const np = try checkPackedEmbed(n_ew, n_es, n_es, 131072, 2688);
    try std.testing.expectEqual(@as(u8, 4), np.bits);
    try std.testing.expectEqual(@as(u16, 64), np.group_size);
}

test "checkPackedEmbed takes a per-module width over the global quantization" {
    // mixed precision, as MLX writes it: 4-bit g64 layers and an 8-bit g64 embedding
    // ("model.embed_tokens": {"bits": 8, "group_size": 64}) at vocab 2, hidden 64.
    var w8: [2 * 16 * 4]u8 = undefined;
    var s_bytes: [2 * 1 * 2]u8 = undefined;
    const es = Tensor{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    const p8 = try checkPackedEmbed(.{ .bytes = &w8, .dtype = .u32, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64);
    try std.testing.expectEqual(@as(u8, 8), p8.bits);
    try std.testing.expectEqual(@as(u16, 64), p8.group_size);
    // LiquidAI/LFM2.5-24B-A2B-MLX-4bit: hidden 2048, 6-bit g64 embedding over 4-bit layers.
    // U32 [vocab,384] and BF16 [vocab,32]; vocab 2 stands in for 128000.
    var w6: [2 * 384 * 4]u8 = undefined;
    var s6: [2 * 32 * 2]u8 = undefined;
    const es6 = Tensor{ .bytes = &s6, .dtype = .bf16, .shape = .{ 2, 32, 0, 0, 0, 0 }, .rank = 2 };
    const p6 = try checkPackedEmbed(.{ .bytes = &w6, .dtype = .u32, .shape = .{ 2, 384, 0, 0, 0, 0 }, .rank = 2 }, es6, es6, 2, 2048);
    try std.testing.expectEqual(@as(u8, 6), p6.bits);
    try std.testing.expectEqual(@as(u16, 64), p6.group_size);

    // a real mismatch still refuses: 8-bit codes cut to 4 words a row, and biases
    // whose grouping or dtype disagrees with the scales'.
    const err = error.InvalidCheckpoint;
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = w8[0..64], .dtype = .u32, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    var b2: [2 * 2 * 2]u8 = undefined;
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &w8, .dtype = .u32, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 }, es, .{ .bytes = &b2, .dtype = .bf16, .shape = .{ 2, 2, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &w8, .dtype = .u32, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 }, es, .{ .bytes = &s_bytes, .dtype = .f16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
}

test "checkPackedEmbed refuses mismatched config or tensor" {
    var w_bytes: [2 * 8 * 4]u8 = undefined;
    var s_bytes: [2 * 1 * 2]u8 = undefined;
    var wide: [2 * 64 * 4]u8 = undefined;
    const ew = Tensor{ .bytes = &w_bytes, .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const es = Tensor{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
    const err = error.InvalidCheckpoint;

    // dtype: a float tensor of equal byte length is not packed codes.
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &w_bytes, .dtype = .bf16, .shape = .{ 2, 16, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    // declared shape: wrong vocab dim, wrong rank.
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &w_bytes, .dtype = .u32, .shape = .{ 4, 4, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &w_bytes, .dtype = .u32, .shape = .{ 256, 0, 0, 0, 0, 0 }, .rank = 1 }, es, es, 2, 64));
    // span: truncated or padded payload vs the declared [vocab, words] shape.
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = w_bytes[0..60], .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = w_bytes[0..64], .dtype = .u32, .shape = .{ 2, 9, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    // a declared width that does not tile the row (72 bytes cover [2,9]).
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = wide[0..72], .dtype = .u32, .shape = .{ 2, 9, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    // a declared width implying bits outside 1..31 ([2,64] gives 32).
    try std.testing.expectError(err, checkPackedEmbed(.{ .bytes = &wide, .dtype = .u32, .shape = .{ 2, 64, 0, 0, 0, 0 }, .rank = 2 }, es, es, 2, 64));
    // scales geometry: zero/over-wide/non-dividing group count.
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 0, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 0, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 128, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 128, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 3, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 2, 3, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    // scales/biases under-cover [vocab, groups], or wrong dtype/span.
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = &s_bytes, .dtype = .u32, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = &s_bytes, .dtype = .u32, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(ew, .{ .bytes = s_bytes[0..2], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 }, .{ .bytes = s_bytes[0..2], .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
    try std.testing.expectError(err, checkPackedEmbed(ew, es, .{ .bytes = &s_bytes, .dtype = .bf16, .shape = .{ 1, 1, 0, 0, 0, 0 }, .rank = 2 }, 2, 64));
}

test "model.safetensors.index.json malformed shapes refuse instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // A valid index pointing at a real empty-header shard loads.
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"model.safetensors\"}}" });
    var shard: [10]u8 = @splat(0);
    shard[0] = 2;
    shard[8] = '{';
    shard[9] = '}';
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &shard });
    var ck = try Checkpoint.openDir(a, dir);
    ck.close();

    const bad = [_][]const u8{
        // Index root is not an object.
        "[1,2,3]",
        "\"x\"",
        // weight_map missing or not an object.
        "{}",
        "{\"weight_map\":5}",
        "{\"weight_map\":[\"model.safetensors\"]}",
        // weight_map values that are not filenames.
        "{\"weight_map\":{\"w\":5}}",
        "{\"weight_map\":{\"w\":[1]}}",
        "{\"weight_map\":{\"w\":{}}}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = body });
        try std.testing.expectError(error.InvalidCheckpoint, Checkpoint.openDir(a, dir));
    }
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

test "safetensors: duplicate keys, OOM, bad index, and extra offsets refuse cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const hdr = "{\"w\":{\"dtype\":\"U32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var raw: [8 + hdr.len + 8]u8 = @splat(0);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8..][0..hdr.len], hdr);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = &raw });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = &raw });
    const pa = try tmp.dir.realPathFileAlloc(io, "a.safetensors", a);
    defer a.free(pa);
    const pb = try tmp.dir.realPathFileAlloc(io, "b.safetensors", a);
    defer a.free(pb);

    var ck = Checkpoint{ .a = a };
    defer ck.close();
    try ck.addShard(pa);
    try ck.addShard(pb);
    try std.testing.expectEqual(@as(usize, 8), (try ck.get("w")).bytes.len);

    var fail_idx: usize = 0;
    while (fail_idx < 24) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_idx });
        var oom_ck = Checkpoint{ .a = fa.allocator() };
        defer oom_ck.close();
        if (oom_ck.addShard(pa)) |_| break else |err| try std.testing.expectEqual(error.OutOfMemory, err);
    }

    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &raw });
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
}

test "mapFile refuses a missing path, and maps nothing on Windows" {
    const want: anyerror = if (@import("builtin").os.tag == .windows) error.MapFailed else error.FileNotFound;
    try std.testing.expectError(want, mapFile(std.testing.allocator, "tf-no-such-dir/model.safetensors"));
}

test {
    _ = @import("packed_embed_rank_test.zig");
}
