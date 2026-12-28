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

const delta1_lut: [256][8]u8 = blk: {
    @setEvalBranchQuota(4000);
    var table: [256][8]u8 = undefined;
    for (0..256) |b| {
        for (0..8) |j| {
            table[b][j] = @intCast((b >> @intCast(j)) & 1);
        }
    }
    break :blk table;
};

const delta2_lut: [256][4]u8 = blk: {
    @setEvalBranchQuota(4000);
    var table: [256][4]u8 = undefined;
    for (0..256) |b| {
        for (0..4) |j| {
            table[b][j] = @intCast((b >> @intCast(j * 2)) & 3);
        }
    }
    break :blk table;
};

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
    var lo: u8 = 255;
    var hi: u8 = 0;
    var i: usize = 0;
    if (row.len >= 16) {
        const V16 = @Vector(16, u8);
        var vlo: V16 = row[0..16].*;
        var vhi: V16 = vlo;
        i = 16;
        while (i + 16 <= row.len) : (i += 16) {
            const v: V16 = row[i..][0..16].*;
            vlo = @min(vlo, v);
            vhi = @max(vhi, v);
        }
        lo = @reduce(.Min, vlo);
        hi = @reduce(.Max, vhi);
    }
    while (i < row.len) : (i += 1) {
        const value = row[i];
        lo = @min(lo, value);
        hi = @max(hi, value);
    }
    if (hi == 255) return .{ .encoding = .raw, .base_exp = 0, .byte_len = 1 + row.len };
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

fn encodeDelta1(row: []const u8, base_exp: u8, dst: []u8) void {
    const V16 = @Vector(16, u8);
    const V8 = @Vector(8, u8);
    const vbase16: V16 = @splat(base_exp);
    var i: usize = 0;
    var bi: usize = 0;
    while (i + 16 <= row.len) : ({
        i += 16;
        bi += 2;
    }) {
        const v: V16 = row[i..][0..16].*;
        const mask: u16 = @bitCast(v != vbase16);
        std.mem.writeInt(u16, dst[bi..][0..2], mask, .little);
    }
    if (i + 8 <= row.len) {
        const v: V8 = row[i..][0..8].*;
        const vbase8: V8 = @splat(base_exp);
        dst[bi] = @bitCast(v != vbase8);
        i += 8;
        bi += 1;
    }
    if (i < row.len) {
        var byte: u8 = 0;
        var bit: u3 = 0;
        while (i < row.len) : ({
            i += 1;
            bit += 1;
        }) {
            byte |= (row[i] - base_exp) << bit;
        }
        dst[bi] = byte;
    }
}

fn encodeDelta2(row: []const u8, base_exp: u8, dst: []u8) void {
    const V16 = @Vector(16, u8);
    const V4 = @Vector(4, u8);
    const vbase16: V16 = @splat(base_exp);
    const sh2: V4 = @splat(2);
    const sh4: V4 = @splat(4);
    const sh6: V4 = @splat(6);
    var i: usize = 0;
    var bi: usize = 0;
    while (i + 16 <= row.len) : ({
        i += 16;
        bi += 4;
    }) {
        const d: V16 = row[i..][0..16].* - vbase16;
        const d0: V4 = @shuffle(u8, d, undefined, @Vector(4, i32){ 0, 4, 8, 12 });
        const d1: V4 = @shuffle(u8, d, undefined, @Vector(4, i32){ 1, 5, 9, 13 });
        const d2: V4 = @shuffle(u8, d, undefined, @Vector(4, i32){ 2, 6, 10, 14 });
        const d3: V4 = @shuffle(u8, d, undefined, @Vector(4, i32){ 3, 7, 11, 15 });
        dst[bi..][0..4].* = d0 | (d1 << sh2) | (d2 << sh4) | (d3 << sh6);
    }
    while (i + 4 <= row.len) : ({
        i += 4;
        bi += 1;
    }) {
        const b0 = row[i] - base_exp;
        const b1 = row[i + 1] - base_exp;
        const b2 = row[i + 2] - base_exp;
        const b3 = row[i + 3] - base_exp;
        dst[bi] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
    }
    if (i < row.len) {
        var byte: u8 = 0;
        var shift: u3 = 0;
        while (i < row.len) : ({
            i += 1;
            shift += 2;
        }) {
            byte |= (row[i] - base_exp) << shift;
        }
        dst[bi] = byte;
    }
}

fn encodeRowWithPlan(row: []const u8, plan: Plan, destination: []u8) Error![]u8 {
    if (destination.len < plan.byte_len) return error.BufferTooSmall;
    const out = destination[0..plan.byte_len];
    if (overlaps(row, out)) return error.AliasedBuffers;
    out[0] = @backingInt(plan.encoding);
    switch (plan.encoding) {
        .raw => @memcpy(out[1..], row),
        .const_fill => out[1] = plan.base_exp,
        .delta_1bit => {
            out[1] = plan.base_exp;
            encodeDelta1(row, plan.base_exp, out[2..]);
        },
        .delta_2bit => {
            out[1] = plan.base_exp;
            encodeDelta2(row, plan.base_exp, out[2..]);
        },
    }
    return out;
}

// Validation failures leave the destination unchanged; source and written destination must be disjoint.
pub fn encodeRow(row: []const u8, destination: []u8) Error![]u8 {
    return encodeRowWithPlan(row, try planRow(row), destination);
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
    const base = encoded[1];
    if (base == 255) return error.InvalidBase;
    if (mode == .const_fill) return mode;
    const packed_bytes = encoded[2..];
    if (mode == .delta_1bit) {
        if (n & 7 != 0) {
            const used: u3 = @intCast(n & 7);
            if (packed_bytes[packed_bytes.len - 1] >> used != 0) return error.InvalidPadding;
        }
        if (base == 254) {
            for (packed_bytes) |b| {
                if (b != 0) return error.InvalidDelta;
            }
        }
        return mode;
    }
    if (n & 3 != 0) {
        const used: u3 = @intCast((n & 3) * 2);
        if (packed_bytes[packed_bytes.len - 1] >> used != 0) return error.InvalidPadding;
    }
    if (base >= 252) {
        switch (base) {
            254 => for (packed_bytes) |b| {
                if (b != 0) return error.InvalidDelta;
            },
            253 => for (packed_bytes) |b| {
                if ((b & 0xAA) != 0) return error.InvalidDelta;
            },
            252 => for (packed_bytes) |b| {
                if ((b & (b >> 1) & 0x55) != 0) return error.InvalidDelta;
            },
            else => unreachable,
        }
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
        .delta_1bit => {
            const base = encoded[1];
            const vbase8: @Vector(8, u8) = @splat(base);
            const packed_bytes = encoded[2..];
            var i: usize = 0;
            var bi: usize = 0;
            while (i + 16 <= destination.len) : ({
                i += 16;
                bi += 2;
            }) {
                const lo: @Vector(8, u8) = delta1_lut[packed_bytes[bi]];
                const hi: @Vector(8, u8) = delta1_lut[packed_bytes[bi + 1]];
                destination[i..][0..8].* = vbase8 + lo;
                destination[i + 8 ..][0..8].* = vbase8 + hi;
            }
            if (i + 8 <= destination.len) {
                const lo: @Vector(8, u8) = delta1_lut[packed_bytes[bi]];
                destination[i..][0..8].* = vbase8 + lo;
                i += 8;
                bi += 1;
            }
            if (i < destination.len) {
                const b = packed_bytes[bi];
                var bit: u3 = 0;
                while (i < destination.len) : ({
                    i += 1;
                    bit += 1;
                }) {
                    destination[i] = base + ((b >> bit) & 1);
                }
            }
        },
        .delta_2bit => {
            const base = encoded[1];
            const vbase4: @Vector(4, u8) = @splat(base);
            const packed_bytes = encoded[2..];
            var i: usize = 0;
            var bi: usize = 0;
            while (i + 16 <= destination.len) : ({
                i += 16;
                bi += 4;
            }) {
                const v0: @Vector(4, u8) = delta2_lut[packed_bytes[bi]];
                const v1: @Vector(4, u8) = delta2_lut[packed_bytes[bi + 1]];
                const v2: @Vector(4, u8) = delta2_lut[packed_bytes[bi + 2]];
                const v3: @Vector(4, u8) = delta2_lut[packed_bytes[bi + 3]];
                destination[i..][0..4].* = vbase4 + v0;
                destination[i + 4 ..][0..4].* = vbase4 + v1;
                destination[i + 8 ..][0..4].* = vbase4 + v2;
                destination[i + 12 ..][0..4].* = vbase4 + v3;
            }
            while (i + 4 <= destination.len) : ({
                i += 4;
                bi += 1;
            }) {
                const v0: @Vector(4, u8) = delta2_lut[packed_bytes[bi]];
                destination[i..][0..4].* = vbase4 + v0;
            }
            if (i < destination.len) {
                const b = packed_bytes[bi];
                var shift: u3 = 0;
                while (i < destination.len) : ({
                    i += 1;
                    shift += 2;
                }) {
                    destination[i] = base + ((b >> shift) & 3);
                }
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
    var stack_plans: [2048]Plan = undefined;
    for (0..rows) |i| {
        const plan = try planRow(values[i * row_len ..][0..row_len]);
        if (i < stack_plans.len) stack_plans[i] = plan;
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
        const row = values[i * row_len ..][0..row_len];
        const plan = if (i < stack_plans.len) stack_plans[i] else try planRow(row);
        const encoded = try encodeRowWithPlan(row, plan, data[cursor..]);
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
