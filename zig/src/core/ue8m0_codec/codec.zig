const std = @import("std");

pub const max_row_len = 4096;

// Each row stores a mode byte, then either raw bytes or a base and low-bit-first deltas.
pub const RowEncoding = enum(u8) { const_fill = 0, delta_1bit = 1, delta_2bit = 2, raw = 3 };

pub const Error = error{
    InvalidRowLength,
    BufferTooSmall,
    BufferSizeMismatch,
    Truncated,
    TrailingData,
    UnknownMode,
    InvalidBase,
    InvalidDelta,
    InvalidPadding,
    AliasedBuffers,
    InvalidShape,
    SizeOverflow,
    InvalidRowIndex,
    InvalidRowTable,
};

const Plan = struct { encoding: RowEncoding, base_exp: u8, byte_len: usize };

fn checkLength(n: usize) Error!void {
    if (n == 0 or n > max_row_len) return error.InvalidRowLength;
}

fn rowSize(mode: RowEncoding, n: usize) usize {
    return switch (mode) {
        .const_fill => 2,
        .delta_1bit => 2 + (n + 7) / 8,
        .delta_2bit => 2 + (n + 3) / 4,
        .raw => 1 + n,
    };
}

fn planRow(row: []const u8) Error!Plan {
    try checkLength(row.len);
    var lo: u8 = 254;
    var hi: u8 = 0;
    for (row) |value| {
        if (value == 255) return .{ .encoding = .raw, .base_exp = 0, .byte_len = 1 + row.len };
        lo = @min(lo, value);
        hi = @max(hi, value);
    }
    const mode: RowEncoding = switch (hi - lo) {
        0 => .const_fill,
        1 => .delta_1bit,
        2, 3 => .delta_2bit,
        else => .raw,
    };
    return .{ .encoding = mode, .base_exp = lo, .byte_len = rowSize(mode, row.len) };
}

pub fn encodedSize(row: []const u8) Error!usize {
    return (try planRow(row)).byte_len;
}

fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

// Validation failures leave the destination unchanged; source and written destination must be disjoint.
pub fn encodeRow(row: []const u8, destination: []u8) Error![]u8 {
    const plan = try planRow(row);
    if (destination.len < plan.byte_len) return error.BufferTooSmall;
    const out = destination[0..plan.byte_len];
    if (overlaps(row, out)) return error.AliasedBuffers;
    out[0] = @backingInt(plan.encoding);
    if (plan.encoding == .raw) {
        @memcpy(out[1..], row);
        return out;
    }
    out[1] = plan.base_exp;
    if (plan.encoding == .const_fill) return out;
    @memset(out[2..], 0);
    const bits: usize = if (plan.encoding == .delta_1bit) 1 else 2;
    const per_byte = 8 / bits;
    for (row, 0..) |value, i| {
        const shift: u3 = @intCast((i % per_byte) * bits);
        out[2 + i / per_byte] |= (value - plan.base_exp) << shift;
    }
    return out;
}

fn validate(encoded: []const u8, n: usize) Error!RowEncoding {
    try checkLength(n);
    if (encoded.len == 0) return error.Truncated;
    const mode: RowEncoding = switch (encoded[0]) {
        0 => .const_fill,
        1 => .delta_1bit,
        2 => .delta_2bit,
        3 => .raw,
        else => return error.UnknownMode,
    };
    const expected = rowSize(mode, n);
    if (encoded.len < expected) return error.Truncated;
    if (encoded.len > expected) return error.TrailingData;
    if (mode == .raw) return mode;
    if (encoded[1] == 255) return error.InvalidBase;
    if (mode == .const_fill) return mode;
    const bits: usize = if (mode == .delta_1bit) 1 else 2;
    const per_byte = 8 / bits;
    if (n % per_byte != 0) {
        const used: u3 = @intCast((n % per_byte) * bits);
        if (encoded[encoded.len - 1] >> used != 0) return error.InvalidPadding;
    }
    const mask: u8 = if (bits == 1) 1 else 3;
    for (0..n) |i| {
        const shift: u3 = @intCast((i % per_byte) * bits);
        const delta = (encoded[2 + i / per_byte] >> shift) & mask;
        if (@as(u16, encoded[1]) + delta >= 255) return error.InvalidDelta;
    }
    return mode;
}

// The caller supplies the exact decoded row length; all bytes are validated before any output write.
pub fn decodeRow(encoded: []const u8, destination: []u8) Error!void {
    const mode = try validate(encoded, destination.len);
    if (overlaps(encoded, destination)) return error.AliasedBuffers;
    switch (mode) {
        .raw => @memcpy(destination, encoded[1..]),
        .const_fill => @memset(destination, encoded[1]),
        .delta_1bit, .delta_2bit => {
            const bits: usize = if (mode == .delta_1bit) 1 else 2;
            const per_byte = 8 / bits;
            const mask: u8 = if (bits == 1) 1 else 3;
            for (destination, 0..) |*value, i| {
                const shift: u3 = @intCast((i % per_byte) * bits);
                value.* = encoded[1] + ((encoded[2 + i / per_byte] >> shift) & mask);
            }
        },
    }
}

pub const Telemetry = struct {
    raw_bytes: usize,
    // Payload byte counts and signed savings exclude the separately reported native offset table.
    packed_bytes: usize,
    index_bytes: usize,
    savings_bps: i32,
    mode_histogram: [4]usize,
};

pub const PackedMatrix = struct {
    allocator: std.mem.Allocator,
    data: []const u8,
    // Exclusive endpoints: row i occupies data[row_offsets[i]..row_offsets[i + 1]].
    row_offsets: []const usize,
    row_len: usize,
    telemetry: Telemetry,

    pub fn deinit(self: *PackedMatrix) void {
        self.allocator.free(self.data);
        self.allocator.free(self.row_offsets);
        self.* = undefined;
    }

    pub fn unpackRow(self: *const PackedMatrix, index: usize, destination: []u8) Error!void {
        try checkLength(self.row_len);
        if (destination.len != self.row_len) return error.BufferSizeMismatch;
        if (self.row_offsets.len == 0 or self.row_offsets[0] != 0) return error.InvalidRowTable;
        if (self.row_offsets[self.row_offsets.len - 1] != self.data.len) return error.InvalidRowTable;
        if (index >= self.row_offsets.len - 1) return error.InvalidRowIndex;
        const start = self.row_offsets[index];
        const end = self.row_offsets[index + 1];
        if (start >= end or end > self.data.len) return error.InvalidRowTable;
        // Decoding into the table or another row would invalidate subsequent indexed reads.
        if (overlaps(self.data, destination) or overlaps(std.mem.sliceAsBytes(self.row_offsets), destination))
            return error.AliasedBuffers;
        try decodeRow(self.data[start..end], destination);
    }
};

pub fn packMatrix(allocator: std.mem.Allocator, values: []const u8, row_len: usize) (Error || std.mem.Allocator.Error)!PackedMatrix {
    try checkLength(row_len);
    if (values.len % row_len != 0) return error.InvalidShape;
    const rows = values.len / row_len;
    const entries = std.math.add(usize, rows, 1) catch return error.SizeOverflow;
    const index_bytes = std.math.mul(usize, entries, @sizeOf(usize)) catch return error.SizeOverflow;
    var packed_bytes: usize = 0;
    var histogram: [4]usize = @splat(0);
    for (0..rows) |i| {
        const plan = try planRow(values[i * row_len ..][0..row_len]);
        packed_bytes = std.math.add(usize, packed_bytes, plan.byte_len) catch return error.SizeOverflow;
        histogram[@backingInt(plan.encoding)] += 1;
    }
    const offsets = try allocator.alloc(usize, entries);
    errdefer allocator.free(offsets);
    const data = try allocator.alloc(u8, packed_bytes);
    errdefer allocator.free(data);
    var cursor: usize = 0;
    for (0..rows) |i| {
        offsets[i] = cursor;
        const encoded = try encodeRow(values[i * row_len ..][0..row_len], data[cursor..]);
        cursor += encoded.len;
    }
    offsets[rows] = cursor;
    const saved: i128 = @as(i128, values.len) - @as(i128, packed_bytes);
    const bps = if (values.len == 0) 0 else @divTrunc(saved * 10000, values.len);
    return .{
        .allocator = allocator,
        .data = data,
        .row_offsets = offsets,
        .row_len = row_len,
        .telemetry = .{
            .raw_bytes = values.len,
            .packed_bytes = packed_bytes,
            .index_bytes = index_bytes,
            .savings_bps = @intCast(bps),
            .mode_histogram = histogram,
        },
    };
}

pub fn unpackRow(matrix: *const PackedMatrix, index: usize, destination: []u8) Error!void {
    try matrix.unpackRow(index, destination);
}
