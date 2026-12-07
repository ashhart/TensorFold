//! Host-memory FP8 E4M3 n-gram tables decoded through a BF16 LUT (per-tensor or 128-row block scales).
const std = @import("std");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const host_pages = @import("../host_pages.zig");
const index = @import("../index.zig");

const quant = core.quant;
const Tensor = core.checkpoint.Tensor;

pub const Error = error{ BadFp8Table, StagingTooSmall, NgramRowOutOfRange, UnexpectedNgramTable };

/// 256-entry E4M3-to-BF16 lookup table for one finite per-tensor scale (matches `cuda_ple_fp8.Lut`).
pub const Lut = struct {
    values: [256]u16,

    /// Builds a BF16 LUT for `scale`; refuses non-finite scales.
    pub fn init(scale: f32) Error!Lut {
        if (!std.math.isFinite(scale)) return error.BadFp8Table;
        var lut: Lut = undefined;
        for (&lut.values, 0..) |*entry, i| {
            const value: f32 = @floatCast(quant.fp8.e4m3(@intCast(i)));
            entry.* = quant.convert.bf16(value * scale);
        }
        return lut;
    }

    /// Decodes one row of E4M3 codes into BF16 `u16` values (unaligned byte destination safe).
    pub fn decodeRowBytes(self: *const Lut, codes: []const u8, out: []u8) void {
        std.debug.assert(codes.len * 2 == out.len);
        for (codes, 0..) |code, i| std.mem.writeInt(u16, out[i * 2 ..][0..2], self.values[code], .little);
    }
};

/// Scale storage for one host n-gram shard: per-tensor FP8 LUT, 128-row FP8 block scales, or raw BF16.
pub const ScaleMode = union(enum) {
    per_tensor: Lut,
    block_128: []const f32,
    bf16_raw: void,
};

/// One mapped FP8 n-gram shard and its validated scaling parameters.
pub const Shard = struct {
    codes: []const u8,
    rows: usize,
    scale: ScaleMode,
};

fn orderUsize(x: usize, y: usize) std.math.Order {
    return std.math.order(x, y);
}

/// FP8 n-gram shards across all PLE heads, gathered directly into BF16 staging bytes on the host.
pub const Rows = struct {
    shards: []const Shard,
    starts: []const usize,
    wide: usize,
    narrow: usize,
    extra: usize,
    dims: usize,

    /// Decoded BF16 bytes for one head row.
    pub fn rowBytes(r: *const Rows) usize {
        return r.dims * 2;
    }

    /// Locates global row `id` as `(shard, row)` in O(1) for regular splits or O(log S) for per-head prime tables.
    pub fn locate(r: *const Rows, id: u32) Error!struct { shard: usize, row: usize } {
        const at: usize = id;
        if (at >= r.starts[r.shards.len]) return error.NgramRowOutOfRange;
        if (r.wide > 0) {
            const cut = r.extra * r.wide;
            if (at < cut) return .{ .shard = at / r.wide, .row = at % r.wide };
            const off = at - cut;
            return .{ .shard = r.extra + off / r.narrow, .row = off % r.narrow };
        }
        const s = std.sort.upperBound(usize, r.starts, at, orderUsize) - 1;
        return .{ .shard = s, .row = at - r.starts[s] };
    }

    /// Decodes each requested row `ids[i]` into `out` as packed BF16 `u16` bytes, in id order (any alignment).
    pub fn gather(r: *const Rows, ids: []const u32, out: []u8) Error!void {
        const rb = r.rowBytes();
        const need = std.math.mul(usize, ids.len, rb) catch return error.StagingTooSmall;
        if (out.len < need) return error.StagingTooSmall;
        for (ids, 0..) |id, i| {
            const at = try r.locate(id);
            const sh = r.shards[at.shard];
            const dst = out[i * rb ..][0..rb];
            switch (sh.scale) {
                .bf16_raw => @memcpy(dst, sh.codes[at.row * rb ..][0..rb]),
                .per_tensor => |*lut| lut.decodeRowBytes(sh.codes[at.row * r.dims ..][0..r.dims], dst),
                .block_128 => |scales| {
                    const src = sh.codes[at.row * r.dims ..][0..r.dims];
                    const blk = at.row / 128;
                    if (blk >= scales.len) return error.BadFp8Table;
                    const s = scales[blk];
                    for (src, 0..) |code, d| {
                        const value: f32 = @floatCast(quant.fp8.e4m3(code));
                        std.mem.writeInt(u16, dst[d * 2 ..][0..2], quant.convert.bf16(value * s), .little);
                    }
                },
            }
        }
    }

    /// Every mapped byte slice a gather reads at runtime so `ck.releaseExcept` keeps them resident.
    pub fn spans(r: *const Rows, a: std.mem.Allocator) ![]const []const u8 {
        var out: std.ArrayList([]const u8) = .empty;
        errdefer out.deinit(a);
        for (r.shards) |s| try out.append(a, s.codes);
        return out.toOwnedSlice(a);
    }

    /// Reads one scalar FP32/BF16/F16 tensor value and validates finiteness.
    fn readScalar(t: Tensor) Error!f32 {
        if (t.rank > t.shape.len) return error.BadFp8Table;
        var elems: usize = 1;
        for (t.shape[0..t.rank]) |d| elems = std.math.mul(usize, elems, d) catch return error.BadFp8Table;
        if (elems != 1) return error.BadFp8Table;
        const v: f32 = switch (t.dtype) {
            .f32 => if (t.bytes.len == 4) std.mem.bytesToValue(f32, t.bytes[0..4]) else return error.BadFp8Table,
            .bf16 => if (t.bytes.len == 2) @bitCast(@as(u32, std.mem.bytesToValue(u16, t.bytes[0..2])) << 16) else return error.BadFp8Table,
            .f16 => if (t.bytes.len == 2) @floatCast(@as(f16, @bitCast(std.mem.bytesToValue(u16, t.bytes[0..2])))) else return error.BadFp8Table,
            else => return error.BadFp8Table,
        };
        if (!std.math.isFinite(v)) return error.BadFp8Table;
        return v;
    }

    /// Validates one FP8 or raw BF16 shard and opens its scaling parameters (refuses dual or mismatched scales).
    pub fn openShard(a: std.mem.Allocator, w: Tensor, rows: usize, dims: usize, scale_tensor: ?Tensor, scale_inv: ?Tensor) !Shard {
        if (w.rank != 2 or w.shape[0] != rows or w.shape[1] != dims) return error.UnexpectedNgramTable;
        if (w.dtype == .bf16) {
            if (scale_tensor != null or scale_inv != null) return error.BadFp8Table;
            const size = std.math.mul(usize, try std.math.mul(usize, rows, dims), 2) catch return error.UnexpectedNgramTable;
            if (w.bytes.len != size) return error.UnexpectedNgramTable;
            return .{ .codes = w.bytes, .rows = rows, .scale = .bf16_raw };
        }
        if (w.dtype != .f8_e4m3) return error.UnexpectedNgramTable;
        const size = std.math.mul(usize, rows, dims) catch return error.UnexpectedNgramTable;
        if (w.bytes.len != size) return error.UnexpectedNgramTable;
        if (scale_tensor != null and scale_inv != null) return error.BadFp8Table;
        if (scale_tensor) |sc| {
            return .{ .codes = w.bytes, .rows = rows, .scale = .{ .per_tensor = try Lut.init(try readScalar(sc)) } };
        }
        if (scale_inv) |si| {
            if (dims != 128 or si.dtype != .f32 or si.rank != 2) return error.BadFp8Table;
            const want_blocks = try std.math.divCeil(usize, rows, 128);
            if (si.shape[0] != want_blocks or si.shape[1] != 1 or si.bytes.len != want_blocks * 4)
                return error.BadFp8Table;
            const vals = try a.alloc(f32, want_blocks);
            errdefer a.free(vals);
            @memcpy(std.mem.sliceAsBytes(vals), si.bytes);
            for (vals) |v| if (!std.math.isFinite(v)) return error.BadFp8Table;
            return .{ .codes = w.bytes, .rows = rows, .scale = .{ .block_128 = vals } };
        }
        return error.BadFp8Table;
    }

    /// Selects a shard's scale: local `weight_scale` / `weight_scale_inv` beat layer-shared `weight_scale`.
    pub fn pickShardScale(local_scale: ?Tensor, local_inv: ?Tensor, shared_scale: ?Tensor) Error!struct { sc: ?Tensor, si: ?Tensor } {
        if (local_scale != null and local_inv != null) return error.BadFp8Table;
        if (local_scale != null) return .{ .sc = local_scale, .si = null };
        if (local_inv != null) return .{ .sc = null, .si = local_inv };
        if (shared_scale != null) return .{ .sc = shared_scale, .si = null };
        return error.BadFp8Table;
    }

    /// Opens host FP8 or raw BF16 (when `allow_bf16`) shards, returning null for MLX tables.
    pub fn tryInit(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, c: *const config.Config, layer: usize, prefix: tensors.Prefix, spelling: []const u8, layout: index.NgramLayout, allow_bf16: bool) !?Rows {
        var lb0: [128]u8 = undefined;
        var nb0: [256]u8 = undefined;
        const stem0 = try tensors.ple.table(&nb0, try prefix.layerName(&lb0, layer), spelling, 0);
        const w0 = try ck.get(try std.fmt.allocPrint(a, "{s}.weight", .{stem0}));
        if (w0.dtype == .bf16) {
            if (!allow_bf16) return error.UnexpectedNgramTable;
            return try init(a, ck, c, layer, prefix, spelling, layout, .bf16);
        }
        if (w0.dtype != .f8_e4m3) return null;
        return try init(a, ck, c, layer, prefix, spelling, layout, .f8_e4m3);
    }

    /// Opens all FP8 or raw BF16 shards of PLE layer `layer` (sharded or per-head) into `a` and advises random reads.
    pub fn init(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, c: *const config.Config, layer: usize, prefix: tensors.Prefix, spelling: []const u8, layout: index.NgramLayout, want_dtype: core.checkpoint.DType) !Rows {
        const heads = try c.ngramHeadCount();
        const dims = c.ple_dim / heads;
        const ref = try config.pleRef(c);
        var total: usize = 0;
        for (ref.sizes) |s| total += @intCast(s);
        const padded = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
        const base = padded / c.ngram_shards;
        const extra = padded % c.ngram_shards;
        const count: usize = if (layout == .per_head) heads else c.ngram_shards;
        const shards = try a.alloc(Shard, count);
        const starts = try a.alloc(usize, count + 1);
        starts[0] = 0;
        var lb: [128]u8 = undefined;
        const layer_stem = try prefix.layerName(&lb, layer);
        const shared_scale_name = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.ngram_embedding.weight_scale", .{layer_stem});
        const shared_scale: ?Tensor = if (ck.has(shared_scale_name)) try ck.get(shared_scale_name) else null;
        if (want_dtype == .bf16 and shared_scale != null) return error.BadFp8Table;
        for (shards, 0..) |*s, i| {
            var nb: [256]u8 = undefined;
            const stem = try a.dupe(u8, try tensors.ple.table(&nb, layer_stem, spelling, i));
            const n: usize = if (layout == .per_head) @intCast(ref.sizes[i]) else base + @intFromBool(i < extra);
            if (layout == .per_head and starts[i] != @as(usize, @intCast(ref.offsets[i]))) return error.UnexpectedNgramTable;
            starts[i + 1] = starts[i] + n;
            const w_name = try std.fmt.allocPrint(a, "{s}.weight", .{stem});
            const w = try ck.get(w_name);
            if (w.dtype != want_dtype) return error.UnexpectedNgramTable;
            try ck.adviseRandom(w_name);
            const sc_name = try std.fmt.allocPrint(a, "{s}.weight_scale", .{stem});
            const si_name = try std.fmt.allocPrint(a, "{s}.weight_scale_inv", .{stem});
            const mlx_sc = try std.fmt.allocPrint(a, "{s}.scales", .{stem});
            const mlx_bi = try std.fmt.allocPrint(a, "{s}.biases", .{stem});
            if (ck.has(mlx_sc) or ck.has(mlx_bi)) return error.BadFp8Table;
            const local_sc: ?Tensor = if (ck.has(sc_name)) try ck.get(sc_name) else null;
            const local_si: ?Tensor = if (ck.has(si_name)) try ck.get(si_name) else null;
            if (want_dtype == .bf16) {
                if (ck.has(try std.fmt.allocPrint(a, "{s}.scales", .{stem})) or ck.has(try std.fmt.allocPrint(a, "{s}.biases", .{stem})))
                    return error.BadFp8Table;
                s.* = try openShard(a, w, n, dims, local_sc, local_si);
            } else {
                const picked = try pickShardScale(local_sc, local_si, shared_scale);
                s.* = try openShard(a, w, n, dims, picked.sc, picked.si);
            }
        }
        const split = @import("tables.zig").Rows.split(starts);
        return .{ .shards = shards, .starts = starts, .wide = split.wide, .narrow = split.narrow, .extra = split.extra, .dims = dims };
    }
};

test "FP8 PLE per-tensor LUT and 128-row block scales decode bit-identically and refuse bad metadata" {
    const a = std.testing.allocator;
    const lut = try Lut.init(0.25);
    // Independent hardcoded E4M3FN -> BF16 goldens at scale 0.25 (zero, -0, subnormal, normal, max, NaN).
    try std.testing.expectEqual(@as(u16, 0x0000), lut.values[0x00]); // +0.0 * 0.25
    try std.testing.expectEqual(@as(u16, 0x8000), lut.values[0x80]); // -0.0 * 0.25
    try std.testing.expectEqual(@as(u16, 0x3A00), lut.values[0x01]); // +2^-9 * 0.25 = +2^-11
    try std.testing.expectEqual(@as(u16, 0xBA00), lut.values[0x81]); // -2^-9 * 0.25 = -2^-11
    try std.testing.expectEqual(@as(u16, 0x3E80), lut.values[0x38]); // +1.0 * 0.25 = +0.25
    try std.testing.expectEqual(@as(u16, 0xBE80), lut.values[0xB8]); // -1.0 * 0.25 = -0.25
    try std.testing.expectEqual(@as(u16, 0x42E0), lut.values[0x7E]); // +448.0 * 0.25 = +112.0
    try std.testing.expectEqual(@as(u16, 0x7FC0), lut.values[0x7F]); // +NaN -> canonical BF16 NaN
    try std.testing.expectEqual(@as(u16, 0x7FC0), lut.values[0xFF]); // -NaN -> canonical BF16 NaN
    for (0..256) |i| {
        const want = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(@intCast(i)))) * 0.25);
        try std.testing.expectEqual(want, lut.values[i]);
    }
    try std.testing.expectError(error.BadFp8Table, Lut.init(std.math.nan(f32)));
    try std.testing.expectError(error.BadFp8Table, Lut.init(std.math.inf(f32)));

    // Per-tensor shard + 128-row block shard gathered in one mixed Rows table
    const dims: usize = 128;
    const rows0: usize = 3;
    const rows1: usize = 130; // crosses one 128-row block boundary
    const c0 = try a.alloc(u8, rows0 * dims);
    defer a.free(c0);
    for (c0, 0..) |*b, idx| b.* = @intCast((idx * 7 + 3) & 0x7e); // finite E4M3 codes
    const c1 = try a.alloc(u8, rows1 * dims);
    defer a.free(c1);
    for (c1, 0..) |*b, idx| b.* = @intCast((idx * 11 + 5) & 0x7e);
    const sc0_val: f32 = 0.25;
    const sc0_t: Tensor = .{ .dtype = .f32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.asBytes(&sc0_val) };
    const w0: Tensor = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ rows0, dims, 1, 1, 1 }, .bytes = c0 };
    const sh0 = try Rows.openShard(a, w0, rows0, dims, sc0_t, null);

    const blk_scales = [_]f32{ 0.5, 1.25 };
    const si1_t: Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ 2, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&blk_scales) };
    const w1: Tensor = .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ rows1, dims, 1, 1, 1 }, .bytes = c1 };
    const sh1 = try Rows.openShard(a, w1, rows1, dims, null, si1_t);
    defer a.free(sh1.scale.block_128);

    const shards = [_]Shard{ sh0, sh1 };
    const starts = [_]usize{ 0, rows0, rows0 + rows1 };
    const r: Rows = .{ .shards = &shards, .starts = &starts, .wide = 0, .narrow = 0, .extra = 0, .dims = dims };
    const ids = [_]u32{ 0, 2, 3, 130, 131 }; // row 131 = shard 1 row 128 (second block, scale 1.25)
    const out = try a.alignedAlloc(u8, .@"2", ids.len * r.rowBytes());
    defer a.free(out);
    try r.gather(&ids, out);
    const u16s = std.mem.bytesAsSlice(u16, out);
    // Verify row 0 (per-tensor 0.25) and row 4 (shard 1 row 128, block 1 scale 1.25)
    for (0..dims) |d| {
        const want0 = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(c0[d]))) * 0.25);
        try std.testing.expectEqual(want0, u16s[d]);
        const want4 = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(c1[128 * dims + d]))) * 1.25);
        try std.testing.expectEqual(want4, u16s[4 * dims + d]);
    }
    try std.testing.expectError(error.NgramRowOutOfRange, r.gather(&.{rows0 + rows1}, out));
    try std.testing.expectError(error.StagingTooSmall, r.gather(&ids, out[0 .. out.len - 2]));
    try std.testing.expectError(error.BadFp8Table, Rows.openShard(a, w0, rows0, dims, null, null));
    try std.testing.expectError(error.BadFp8Table, Rows.openShard(a, w0, rows0, dims, sc0_t, si1_t));
    // Non-finite block scale fails cleanly without leaking `vals` under std.testing.allocator
    const bad_blk = [_]f32{ 0.5, std.math.nan(f32) };
    const bad_si: Tensor = .{ .dtype = .f32, .rank = 2, .shape = .{ 2, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(&bad_blk) };
    try std.testing.expectError(error.BadFp8Table, Rows.openShard(a, w1, rows1, dims, null, bad_si));
    // Local weight_scale_inv overrides layer-shared weight_scale; both local scales are refused
    const picked = try Rows.pickShardScale(null, si1_t, sc0_t);
    try std.testing.expect(picked.sc == null and picked.si != null);
    try std.testing.expectError(error.BadFp8Table, Rows.pickShardScale(sc0_t, si1_t, null));
    // Unaligned (odd-offset) staging buffer gathers cleanly without UB
    const unaligned = try a.alloc(u8, ids.len * r.rowBytes() + 1);
    defer a.free(unaligned);
    try r.gather(&ids, unaligned[1..]);
    try std.testing.expectEqualSlices(u8, out, unaligned[1..]);
    var bad_w = w0;
    bad_w.dtype = .u8;
    try std.testing.expectError(error.UnexpectedNgramTable, Rows.openShard(a, bad_w, rows0, dims, sc0_t, null));
}

test "raw BF16 PLE shards copy exact row bytes and refuse extra scales" {
    const a = std.testing.allocator;
    const dims: usize = 64;
    const n_rows: usize = 3;
    const raw = try a.alloc(u16, n_rows * dims);
    defer a.free(raw);
    for (raw, 0..) |*v, i| v.* = @intCast(0x3f80 ^ (i & 0x7f));
    const w: Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ n_rows, dims, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(raw) };
    const sh = try Rows.openShard(a, w, n_rows, dims, null, null);
    try std.testing.expectEqual(ScaleMode.bf16_raw, sh.scale);
    const sc_val: f32 = 1.0;
    const sc_t: Tensor = .{ .dtype = .f32, .rank = 0, .shape = .{ 1, 1, 1, 1, 1 }, .bytes = std.mem.asBytes(&sc_val) };
    try std.testing.expectError(error.BadFp8Table, Rows.openShard(a, w, n_rows, dims, sc_t, null));
    const shards = [_]Shard{sh};
    const starts = [_]usize{ 0, n_rows };
    const split = @import("tables.zig").Rows.split(&starts);
    const r: Rows = .{ .shards = &shards, .starts = &starts, .wide = split.wide, .narrow = split.narrow, .extra = split.extra, .dims = dims };
    const ids = [_]u32{ 2, 0 };
    const out = try a.alloc(u8, ids.len * r.rowBytes() + 1);
    defer a.free(out);
    try r.gather(&ids, out[1..]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(raw[2 * dims .. 3 * dims]), out[1 .. 1 + dims * 2]);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(raw[0..dims]), out[1 + dims * 2 .. 1 + 2 * dims * 2]);
}
