//! 4 KiB-aligned contiguous MoE expert-row layout and verbatim SHA-256 pack validator.
const std = @import("std");

/// Direct-IO alignment boundary (4 KiB) enforced on every contiguous expert row and pack base offset.
pub const page_align: u64 = 4096;

/// Maximum number of tensor components packed contiguously into one expert row (e.g. gate/up/down and scales).
pub const max_tensors_per_expert: usize = 8;

/// Descriptive storage format tag; bytes are always stored and verified verbatim without re-quantization.
pub const WeightFormat = enum(u8) {
    fp8_e4m3 = 0,
    mxfp4 = 1,
    mxfp8 = 2,
    bf16 = 3,
    tfq = 4,
    exl3 = 5,
};

/// Coordinates identifying one expert inside a multi-layer MoE checkpoint.
pub const ExpertId = struct {
    layer: u16,
    expert: u16,

    pub fn eql(a: ExpertId, b: ExpertId) bool {
        return a.layer == b.layer and a.expert == b.expert;
    }

    pub fn lessThan(a: ExpertId, b: ExpertId) bool {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    }
};

/// Caller specification for one tensor component inside an expert row.
pub const TensorSpec = struct {
    byte_len: u64,
    align_bytes: u32 = 64,
};

/// Resolved byte offset and length of one tensor component inside a 4 KiB-aligned expert row.
pub const TensorSpan = struct {
    offset: u64 = 0,
    byte_len: u64 = 0,
    align_bytes: u32 = 1,
};

/// Input parameters defining a uniform multi-layer contiguous expert-row layout.
pub const LayoutSpec = struct {
    num_layers: u16,
    experts_per_layer: u16,
    format: WeightFormat = .mxfp4,
    base_offset: u64 = 0,
    tensors: []const TensorSpec,
};

pub const LayoutError = error{
    ZeroLayers,
    ZeroExperts,
    EmptyTensorList,
    TooManyTensors,
    ZeroTensorLength,
    InvalidAlignment,
    UnalignedBaseOffset,
    Overflow,
    InvalidExpertId,
    InvalidTensorIndex,
    RowSizeMismatch,
    TensorCountMismatch,
    TensorLengthMismatch,
    PackSizeMismatch,
    NonZeroPadding,
    RowDigestMismatch,
};

/// Checked alignment helper rounding `value` up to a power-of-two `alignment`.
pub fn alignForwardChecked(value: u64, alignment: u64) LayoutError!u64 {
    if (alignment == 0 or (alignment & (alignment - 1)) != 0) return error.InvalidAlignment;
    const mask = alignment - 1;
    const added = std.math.add(u64, value, mask) catch return error.Overflow;
    return added & ~mask;
}

/// Returns true iff both byte offset and transfer length are multiples of 4 KiB.
pub fn isPageAligned(offset: u64, byte_len: u64) bool {
    return (offset & (page_align - 1)) == 0 and (byte_len & (page_align - 1)) == 0;
}

/// Immutable geometry of a 4 KiB-aligned contiguous multi-layer expert pack.
pub const RowLayout = struct {
    num_layers: u16,
    experts_per_layer: u16,
    format: WeightFormat,
    base_offset: u64,
    tensor_count: u8,
    tensor_spans: [max_tensors_per_expert]TensorSpan,
    payload_bytes: u64,
    stride_bytes: u64,
    total_experts: u64,
    total_bytes: u64,

    /// Validates tensor specs and computes checked 4 KiB-aligned row stride and total pack size.
    pub fn init(spec: LayoutSpec) LayoutError!RowLayout {
        if (spec.num_layers == 0) return error.ZeroLayers;
        if (spec.experts_per_layer == 0) return error.ZeroExperts;
        if (spec.tensors.len == 0) return error.EmptyTensorList;
        if (spec.tensors.len > max_tensors_per_expert) return error.TooManyTensors;
        if ((spec.base_offset & (page_align - 1)) != 0) return error.UnalignedBaseOffset;

        var spans: [max_tensors_per_expert]TensorSpan = @splat(.{});
        var cursor: u64 = 0;
        for (spec.tensors, 0..) |t, i| {
            if (t.byte_len == 0) return error.ZeroTensorLength;
            if (t.align_bytes == 0 or (t.align_bytes & (t.align_bytes - 1)) != 0) {
                return error.InvalidAlignment;
            }
            const aligned_off = try alignForwardChecked(cursor, @as(u64, t.align_bytes));
            const next_cursor = std.math.add(u64, aligned_off, t.byte_len) catch return error.Overflow;
            spans[i] = .{
                .offset = aligned_off,
                .byte_len = t.byte_len,
                .align_bytes = t.align_bytes,
            };
            cursor = next_cursor;
        }

        const stride_bytes = try alignForwardChecked(cursor, page_align);
        const total_experts = std.math.mul(
            u64,
            @as(u64, spec.num_layers),
            @as(u64, spec.experts_per_layer),
        ) catch return error.Overflow;
        const total_bytes = std.math.mul(u64, total_experts, stride_bytes) catch return error.Overflow;
        _ = std.math.add(u64, spec.base_offset, total_bytes) catch return error.Overflow;

        return .{
            .num_layers = spec.num_layers,
            .experts_per_layer = spec.experts_per_layer,
            .format = spec.format,
            .base_offset = spec.base_offset,
            .tensor_count = @intCast(spec.tensors.len),
            .tensor_spans = spans,
            .payload_bytes = cursor,
            .stride_bytes = stride_bytes,
            .total_experts = total_experts,
            .total_bytes = total_bytes,
        };
    }

    /// Returns the flat row index `layer * experts_per_layer + expert` after strict bounds validation.
    pub fn flatIndex(self: *const RowLayout, id: ExpertId) LayoutError!usize {
        if (id.layer >= self.num_layers or id.expert >= self.experts_per_layer) {
            return error.InvalidExpertId;
        }
        const idx = @as(u64, id.layer) * @as(u64, self.experts_per_layer) + @as(u64, id.expert);
        return std.math.cast(usize, idx) orelse return error.Overflow;
    }

    /// Inverse mapping from flat expert row index back to `(layer, expert)`.
    pub fn expertFromFlat(self: *const RowLayout, flat: usize) LayoutError!ExpertId {
        if (flat >= self.total_experts) return error.InvalidExpertId;
        const epl: usize = self.experts_per_layer;
        return .{
            .layer = @intCast(flat / epl),
            .expert = @intCast(flat % epl),
        };
    }

    /// Returns the checked 4 KiB-aligned byte offset of `id` within the backing SSD pack.
    pub fn rowOffset(self: *const RowLayout, id: ExpertId) LayoutError!u64 {
        const idx: u64 = @intCast(try self.flatIndex(id));
        const rel = std.math.mul(u64, idx, self.stride_bytes) catch return error.Overflow;
        return std.math.add(u64, self.base_offset, rel) catch return error.Overflow;
    }

    /// Returns the relative byte offset of `id` from the start of the packed expert region.
    pub fn relativeRowOffset(self: *const RowLayout, id: ExpertId) LayoutError!u64 {
        const idx: u64 = @intCast(try self.flatIndex(id));
        return std.math.mul(u64, idx, self.stride_bytes) catch return error.Overflow;
    }

    /// Returns the trailing 4 KiB alignment padding byte count for each expert row.
    pub fn paddingBytes(self: *const RowLayout) u64 {
        return self.stride_bytes - self.payload_bytes;
    }

    /// Extracts one tensor component slice verbatim from a loaded expert row buffer.
    pub fn tensorSlice(self: *const RowLayout, row_bytes: []const u8, tensor_idx: u8) LayoutError![]const u8 {
        if (row_bytes.len != self.stride_bytes) return error.RowSizeMismatch;
        if (tensor_idx >= self.tensor_count) return error.InvalidTensorIndex;
        const span = self.tensor_spans[tensor_idx];
        const start = std.math.cast(usize, span.offset) orelse return error.Overflow;
        const len = std.math.cast(usize, span.byte_len) orelse return error.Overflow;
        const end = std.math.add(usize, start, len) catch return error.Overflow;
        if (end > row_bytes.len) return error.RowSizeMismatch;
        return row_bytes[start..end];
    }

    /// Extracts a bounded variable-length tensor slice (such as ragged EXL3) and verifies its zero span tail.
    pub fn tensorSliceLen(
        self: *const RowLayout,
        row_bytes: []const u8,
        tensor_idx: u8,
        actual_len: u64,
    ) LayoutError![]const u8 {
        const full = try self.tensorSlice(row_bytes, tensor_idx);
        if (actual_len == 0) return error.ZeroTensorLength;
        const len = std.math.cast(usize, actual_len) orelse return error.Overflow;
        if (len > full.len) return error.TensorLengthMismatch;
        for (full[len..]) |b| {
            if (b != 0) return error.NonZeroPadding;
        }
        return full[0..len];
    }

    /// Packs tensor slices verbatim into a zero-padded 4 KiB-aligned row and returns its SHA-256 digest.
    pub fn packRow(
        self: *const RowLayout,
        dst_row: []u8,
        tensors: []const []const u8,
    ) LayoutError![32]u8 {
        if (dst_row.len != self.stride_bytes) return error.RowSizeMismatch;
        if (tensors.len != self.tensor_count) return error.TensorCountMismatch;
        for (tensors, 0..) |src, i| {
            if (src.len != self.tensor_spans[i].byte_len) return error.TensorLengthMismatch;
        }
        @memset(dst_row, 0);
        for (tensors, 0..) |src, i| {
            const span = self.tensor_spans[i];
            const start: usize = @intCast(span.offset);
            @memcpy(dst_row[start .. start + src.len], src);
        }
        return rowDigest(dst_row);
    }

    /// Packs bounded variable-length tensor slices (e.g. ragged EXL3 trellises) with zero-filled span tails.
    pub fn packRowPadded(
        self: *const RowLayout,
        dst_row: []u8,
        tensors: []const []const u8,
    ) LayoutError![32]u8 {
        if (dst_row.len != self.stride_bytes) return error.RowSizeMismatch;
        if (tensors.len != self.tensor_count) return error.TensorCountMismatch;
        for (tensors, 0..) |src, i| {
            if (src.len == 0) return error.ZeroTensorLength;
            if (src.len > self.tensor_spans[i].byte_len) return error.TensorLengthMismatch;
        }
        @memset(dst_row, 0);
        for (tensors, 0..) |src, i| {
            const span = self.tensor_spans[i];
            const start: usize = @intCast(span.offset);
            @memcpy(dst_row[start .. start + src.len], src);
        }
        return rowDigest(dst_row);
    }

    /// Checks that all inter-tensor alignment gaps and trailing 4 KiB padding bytes are strictly zero.
    pub fn verifyZeroPadding(self: *const RowLayout, row_bytes: []const u8) LayoutError!void {
        if (row_bytes.len != self.stride_bytes) return error.RowSizeMismatch;
        var prev_end: usize = 0;
        for (0..self.tensor_count) |i| {
            const span = self.tensor_spans[i];
            const start: usize = @intCast(span.offset);
            const len: usize = @intCast(span.byte_len);
            for (row_bytes[prev_end..start]) |b| {
                if (b != 0) return error.NonZeroPadding;
            }
            prev_end = start + len;
        }
        for (row_bytes[prev_end..]) |b| {
            if (b != 0) return error.NonZeroPadding;
        }
    }

    /// Verifies row byte length, zero padding, and exact SHA-256 digest against the manifest pin.
    pub fn verifyRow(
        self: *const RowLayout,
        row_bytes: []const u8,
        expected_sha256: [32]u8,
    ) LayoutError!void {
        try self.verifyZeroPadding(row_bytes);
        const actual = rowDigest(row_bytes);
        if (!std.mem.eql(u8, &actual, &expected_sha256)) return error.RowDigestMismatch;
    }
};

/// Computes the exact SHA-256 digest of a contiguous aligned expert row buffer.
pub fn rowDigest(row_bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(row_bytes, &out, .{});
    return out;
}

/// Owned per-row SHA-256 manifest pinning every `(layer, expert)` row in an aligned pack.
pub const RowPackManifest = struct {
    allocator: std.mem.Allocator,
    layout: RowLayout,
    digests: [][32]u8,
    populated: []bool,

    pub const Error = LayoutError || std.mem.Allocator.Error || error{UnpopulatedDigest};

    pub fn init(allocator: std.mem.Allocator, layout: RowLayout) Error!RowPackManifest {
        const count = std.math.cast(usize, layout.total_experts) orelse return error.Overflow;
        const digests = try allocator.alloc([32]u8, count);
        errdefer allocator.free(digests);
        @memset(digests, @as([32]u8, @splat(0)));

        const populated = try allocator.alloc(bool, count);
        errdefer allocator.free(populated);
        @memset(populated, false);

        return .{
            .allocator = allocator,
            .layout = layout,
            .digests = digests,
            .populated = populated,
        };
    }

    pub fn deinit(self: *RowPackManifest) void {
        self.allocator.free(self.populated);
        self.allocator.free(self.digests);
        self.* = undefined;
    }

    /// Records the pinned SHA-256 digest for expert `id`.
    pub fn setDigest(self: *RowPackManifest, id: ExpertId, digest: [32]u8) LayoutError!void {
        const idx = try self.layout.flatIndex(id);
        self.digests[idx] = digest;
        self.populated[idx] = true;
    }

    /// Reads the pinned SHA-256 digest for expert `id`, refusing unpopulated entries.
    pub fn getDigest(self: *const RowPackManifest, id: ExpertId) Error![32]u8 {
        const idx = try self.layout.flatIndex(id);
        if (!self.populated[idx]) return error.UnpopulatedDigest;
        return self.digests[idx];
    }

    /// Verifies a single loaded expert row against its pinned manifest digest.
    pub fn verifyExpertRow(self: *const RowPackManifest, id: ExpertId, row_bytes: []const u8) Error!void {
        const expected = try self.getDigest(id);
        try self.layout.verifyRow(row_bytes, expected);
    }

    /// Validates an entire contiguous aligned pack region (exact byte length, zero padding, all row digests).
    pub fn validatePackRegion(self: *const RowPackManifest, pack_region: []const u8) Error!void {
        const expected_len = std.math.cast(usize, self.layout.total_bytes) orelse return error.Overflow;
        if (pack_region.len != expected_len) return error.PackSizeMismatch;
        const stride: usize = @intCast(self.layout.stride_bytes);
        const total: usize = @intCast(self.layout.total_experts);
        for (0..total) |idx| {
            if (!self.populated[idx]) return error.UnpopulatedDigest;
            const start = idx * stride;
            try self.layout.verifyRow(pack_region[start .. start + stride], self.digests[idx]);
        }
    }
};
