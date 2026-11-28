//! Rank-cuttable BF16 views of the routed-TFQ3 checkpoint's MLX affine residual tensors.
const std = @import("std");
const core = @import("core");
const deq = @import("cuda_tfq3_dequant.zig");
const Tensor = core.checkpoint.Tensor;

pub const Geometry = struct { rows: usize, cols: usize };

pub fn affineAux(ck: *core.Checkpoint, name: []const u8) bool {
    inline for (.{ ".scales", ".biases" }) |suffix| if (std.mem.endsWith(u8, name, suffix)) {
        var buf: [256]u8 = undefined;
        const key = std.fmt.bufPrint(&buf, "{s}.weight", .{name[0 .. name.len - suffix.len]}) catch return false;
        const w = ck.get(key) catch return false;
        return w.dtype == .u32;
    };
    return false;
}

pub fn affineGeometry(ck: *core.Checkpoint, name: []const u8, raw: Tensor) !?Geometry {
    if (raw.dtype != .u32 or !std.mem.endsWith(u8, name, ".weight")) return null;
    const module = name[0 .. name.len - ".weight".len];
    var buf: [256]u8 = undefined;
    const scales = try ck.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{module}));
    const biases = try ck.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{module}));
    return try geometry(raw, scales, biases);
}

pub fn geometry(w: Tensor, s: Tensor, b: Tensor) !Geometry {
    if (w.dtype != .u32 or w.rank < 2 or w.rank > w.shape.len or s.rank != w.rank or b.rank != w.rank) return error.UnexpectedTensor;
    if (s.dtype != .bf16 and s.dtype != .f16 and s.dtype != .f32) return error.UnexpectedTensor;
    if (b.dtype != .bf16 and b.dtype != .f16 and b.dtype != .f32) return error.UnexpectedTensor;
    var rows: usize = 1;
    const last = w.rank - 1;
    for (0..last) |i| {
        if (w.shape[i] != s.shape[i] or w.shape[i] != b.shape[i]) return error.UnexpectedTensor;
        rows = try std.math.mul(usize, rows, w.shape[i]);
    }
    const cols = try std.math.mul(usize, s.shape[last], 64);
    if (rows == 0 or cols == 0 or s.shape[last] != b.shape[last]) return error.UnexpectedTensor;
    const packed_bits = try std.math.mul(usize, w.shape[last], 32);
    if (packed_bits % cols != 0 or (packed_bits / cols != 4 and packed_bits / cols != 8)) return error.UnexpectedTensor;
    if (w.bytes.len != try std.math.mul(usize, try std.math.mul(usize, rows, w.shape[last]), 4)) return error.UnexpectedTensor;
    const groups = try std.math.mul(usize, rows, s.shape[last]);
    if (s.bytes.len != try std.math.mul(usize, groups, s.dtype.size()) or b.bytes.len != try std.math.mul(usize, groups, b.dtype.size())) return error.UnexpectedTensor;
    return .{ .rows = rows, .cols = cols };
}

pub const Cache = struct {
    entries: std.StringHashMapUnmanaged(struct { tensor: Tensor, values: []u16 }) = .empty,

    pub fn clear(c: *Cache, a: std.mem.Allocator) void {
        var it = c.entries.iterator();
        while (it.next()) |entry| {
            a.free(entry.key_ptr.*);
            a.free(entry.value_ptr.values);
        }
        c.entries.clearRetainingCapacity();
    }

    pub fn deinit(c: *Cache, a: std.mem.Allocator) void {
        c.clear(a);
        c.entries.deinit(a);
    }

    pub fn get(c: *Cache, a: std.mem.Allocator, ck: *core.Checkpoint, key: []const u8, group_size: usize) !Tensor {
        if (c.entries.get(key)) |cached| return cached.tensor;
        const raw = try ck.get(key);
        if (raw.dtype != .u32 or !std.mem.endsWith(u8, key, ".weight")) return raw;
        if (group_size != 64) return error.UnsupportedTfq3Residual;
        const module = key[0 .. key.len - ".weight".len];
        var buf: [256]u8 = undefined;
        const scales = try ck.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{module}));
        const biases = try ck.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{module}));
        const g = try geometry(raw, scales, biases);
        const values = try deq.dequantToBf16(a, ck, module, g.rows, g.cols);
        errdefer a.free(values);
        const owned = try a.dupe(u8, key);
        errdefer a.free(owned);
        var tensor = raw;
        tensor.dtype = .bf16;
        tensor.shape[tensor.rank - 1] = g.cols;
        tensor.bytes = std.mem.sliceAsBytes(values);
        try c.entries.put(a, owned, .{ .tensor = tensor, .values = values });
        return tensor;
    }
};

pub fn readTensor(L: anytype, ck: *core.Checkpoint, key: []const u8) !Tensor {
    if (L.w.tfq3) |s| if (L.w.share.world > 1) return L.residuals.get(L.gpa, ck, key, s.residual_group_size);
    return ck.get(key);
}

pub fn clearDecoded(L: anytype) void {
    L.residuals.clear(L.gpa);
}

pub fn stored(L: anytype, ck: *core.Checkpoint, module: []const u8, raw: Tensor, wants: []const @import("cuda_formats.zig").Format) !?@import("cuda_formats.zig").Format {
    if (L.w.tfq3 == null or L.w.share.world == 1 or raw.dtype != .u32) return null;
    for (wants) |want| if (want == .bf16) {
        var buf: [256]u8 = undefined;
        _ = try L.readTensor(ck, try std.fmt.bufPrint(&buf, "{s}.weight", .{module}));
        return .bf16;
    };
    return error.UnreadableFormat;
}
