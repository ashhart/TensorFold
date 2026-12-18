//! Multi-chunk sparse-index state accumulator for byte-identical Qwen4 SSD prompt image parity.
const std = @import("std");
const sss = @import("ssd_sparse_state.zig");

/// Incremental multi-chunk sparse-index state builder producing byte-identical buffers for any chunking split.
pub const ChunkedAccumulator = struct {
    spec: sss.LayerSpec,
    index_rows: std.ArrayList(u8) = .empty,
    pooled_rows: std.ArrayList(u8) = .empty,
    pending_raw: std.ArrayList(u8) = .empty,
    tokens: u32 = 0,

    pub fn deinit(self: *ChunkedAccumulator, a: std.mem.Allocator) void {
        self.index_rows.deinit(a);
        self.pooled_rows.deinit(a);
        self.pending_raw.deinit(a);
    }

    /// Appends a chunk of `chunk_tokens` BF16 index rows and emits complete pooled blocks via fixed-order FP32 mean.
    pub fn appendChunk(
        self: *ChunkedAccumulator,
        a: std.mem.Allocator,
        chunk_index_bf16: []const u8,
        chunk_tokens: u32,
    ) sss.Error!void {
        try self.spec.validate();
        const row_bytes = std.math.mul(usize, self.spec.index_dim, 2) catch return error.DimensionOverflow;
        const need = std.math.mul(usize, chunk_tokens, row_bytes) catch return error.DimensionOverflow;
        if (chunk_index_bf16.len != need) return error.LengthMismatch;
        self.tokens = std.math.add(u32, self.tokens, chunk_tokens) catch return error.DimensionOverflow;
        self.index_rows.appendSlice(a, chunk_index_bf16) catch return error.OutOfMemory;
        self.pending_raw.appendSlice(a, chunk_index_bf16) catch return error.OutOfMemory;

        const block_bytes = std.math.mul(usize, self.spec.index_ratio, row_bytes) catch return error.DimensionOverflow;
        var consumed: usize = 0;
        while (self.pending_raw.items.len - consumed >= block_bytes) {
            const block = self.pending_raw.items[consumed..][0..block_bytes];
            const out_start = self.pooled_rows.items.len;
            self.pooled_rows.resize(a, out_start + row_bytes) catch return error.OutOfMemory;
            poolBlockBf16(block, self.spec.index_ratio, self.spec.index_dim, self.pooled_rows.items[out_start..][0..row_bytes]);
            consumed += block_bytes;
        }
        if (consumed > 0) {
            const rem = self.pending_raw.items.len - consumed;
            std.mem.copyForwards(u8, self.pending_raw.items[0..rem], self.pending_raw.items[consumed..]);
            self.pending_raw.shrinkRetainingCapacity(rem);
        }
    }

    pub fn view(self: *const ChunkedAccumulator) sss.LayerState {
        return .{
            .spec = self.spec,
            .index_bytes = self.index_rows.items,
            .pooled_bytes = self.pooled_rows.items,
        };
    }
};

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Rne(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% (0x7fff + lsb)) >> 16);
}

fn poolBlockBf16(block: []const u8, ratio: u32, dim: u32, out_row: []u8) void {
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(ratio));
    for (0..dim) |d| {
        var acc: f32 = 0.0;
        for (0..ratio) |r| {
            const off = (r * dim + d) * 2;
            const bits = std.mem.readInt(u16, block[off..][0..2], .little);
            acc += bf16ToF32(bits);
        }
        const pooled = f32ToBf16Rne(acc * inv);
        std.mem.writeInt(u16, out_row[d * 2 ..][0..2], pooled, .little);
    }
}
