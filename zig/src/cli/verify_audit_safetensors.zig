//! Streaming zero-GPU safetensors header parser and git-LFS pointer detector for `tensorfold verify`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const max_safetensors_header_bytes: u64 = 64 << 20;

pub const LfsPointer = struct {
    oid_sha256: [64]u8,
    size: u64,
};

pub const SafeDType = enum {
    bool_t,
    u8_t,
    i8_t,
    u16_t,
    i16_t,
    f16_t,
    bf16_t,
    u32_t,
    i32_t,
    f32_t,
    u64_t,
    i64_t,
    f64_t,
    f8_e4m3_t,
    f8_e5m2_t,
    f8_e8m0_t,

    pub fn byteSize(self: SafeDType) u64 {
        return switch (self) {
            .bool_t, .u8_t, .i8_t, .f8_e4m3_t, .f8_e5m2_t, .f8_e8m0_t => 1,
            .u16_t, .i16_t, .f16_t, .bf16_t => 2,
            .u32_t, .i32_t, .f32_t => 4,
            .u64_t, .i64_t, .f64_t => 8,
        };
    }

    pub fn parse(raw: []const u8) ?SafeDType {
        if (std.mem.eql(u8, raw, "BOOL")) return .bool_t;
        if (std.mem.eql(u8, raw, "U8")) return .u8_t;
        if (std.mem.eql(u8, raw, "I8")) return .i8_t;
        if (std.mem.eql(u8, raw, "U16")) return .u16_t;
        if (std.mem.eql(u8, raw, "I16")) return .i16_t;
        if (std.mem.eql(u8, raw, "F16")) return .f16_t;
        if (std.mem.eql(u8, raw, "BF16")) return .bf16_t;
        if (std.mem.eql(u8, raw, "U32")) return .u32_t;
        if (std.mem.eql(u8, raw, "I32")) return .i32_t;
        if (std.mem.eql(u8, raw, "F32")) return .f32_t;
        if (std.mem.eql(u8, raw, "U64")) return .u64_t;
        if (std.mem.eql(u8, raw, "I64")) return .i64_t;
        if (std.mem.eql(u8, raw, "F64")) return .f64_t;
        if (std.mem.eql(u8, raw, "F8_E4M3")) return .f8_e4m3_t;
        if (std.mem.eql(u8, raw, "F8_E5M2")) return .f8_e5m2_t;
        if (std.mem.eql(u8, raw, "F8_E8M0")) return .f8_e8m0_t;
        return null;
    }
};

pub const SafeTensorInfo = struct {
    name: []const u8,
    dtype: SafeDType,
    rank: u8,
    shape: [5]u64 = @splat(1),
    begin: u64,
    end: u64,
};

pub const SafetensorsHeader = struct {
    file_size: u64,
    header_len: u64 = 0,
    data_offset: u64 = 0,
    lfs: ?LfsPointer = null,
    tensors: []SafeTensorInfo = &.{},
    issues: [][]const u8 = &.{},
};

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |ch| if (!((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'))) return false;
    return true;
}

/// Parses a git-LFS pointer text prefix without allocating, returning null for non-LFS payloads.
pub fn parseLfsPointer(prefix: []const u8) ?LfsPointer {
    if (!std.mem.startsWith(u8, prefix, "version https://git-lfs.github.com/spec/v1")) return null;
    var oid: ?[64]u8 = null;
    var size: ?u64 = null;
    var it = std.mem.splitScalar(u8, prefix, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (std.mem.startsWith(u8, line, "oid sha256:")) {
            const hex = line["oid sha256:".len..];
            if (!isLowerHex64(hex)) return null;
            oid = hex[0..64].*;
        } else if (std.mem.startsWith(u8, line, "size ")) {
            size = std.fmt.parseInt(u64, line["size ".len..], 10) catch return null;
        }
    }
    return .{ .oid_sha256 = oid orelse return null, .size = size orelse return null };
}

fn checkOverlap(a: Allocator, tensors: []const SafeTensorInfo, issues: *std.ArrayList([]const u8)) !void {
    const Span = struct { begin: u64, end: u64, name: []const u8 };
    const spans = try a.alloc(Span, tensors.len);
    for (tensors, 0..) |t, i| spans[i] = .{ .begin = t.begin, .end = t.end, .name = t.name };
    std.mem.sort(Span, spans, {}, struct {
        fn less(_: void, x: Span, y: Span) bool {
            return x.begin < y.begin;
        }
    }.less);
    var prev_end: u64 = 0;
    var prev_name: []const u8 = "";
    for (spans) |s| {
        if (s.begin < prev_end) {
            const msg = try std.fmt.allocPrint(
                a,
                "overlapping safetensors ranges: {s} and {s}",
                .{ prev_name, s.name },
            );
            try issues.append(a, msg);
        }
        if (s.end > prev_end) {
            prev_end = s.end;
            prev_name = s.name;
        }
    }
}

/// Streams only the JSON header of a safetensors file (or detects git-LFS pointers) with zero payload allocation.
pub fn readSafetensorsHeader(a: Allocator, io: std.Io, path: []const u8) !SafetensorsHeader {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const file_size: u64 = (try file.stat(io)).size;
    var issues: std.ArrayList([]const u8) = .empty;

    var head_probe: [512]u8 = undefined;
    const probe_len: usize = @intCast(@min(file_size, head_probe.len));
    if (probe_len > 0) {
        const got = try file.readPositionalAll(io, head_probe[0..probe_len], 0);
        if (parseLfsPointer(head_probe[0..got])) |ptr| {
            return .{ .file_size = file_size, .lfs = ptr, .issues = try issues.toOwnedSlice(a) };
        }
    }
    if (file_size < 8) {
        try issues.append(a, "file shorter than 8-byte safetensors header length prefix");
        return .{ .file_size = file_size, .issues = try issues.toOwnedSlice(a) };
    }
    const header_len = std.mem.readInt(u64, head_probe[0..8], .little);
    if (header_len == 0 or header_len > max_safetensors_header_bytes or header_len > file_size - 8) {
        const msg = try std.fmt.allocPrint(
            a,
            "invalid safetensors header_len {d} for file_size {d}",
            .{ header_len, file_size },
        );
        try issues.append(a, msg);
        return .{ .file_size = file_size, .header_len = header_len, .issues = try issues.toOwnedSlice(a) };
    }

    const header_buf = try a.alloc(u8, @intCast(header_len));
    if ((try file.readPositionalAll(io, header_buf, 8)) != header_buf.len) {
        try issues.append(a, "truncated safetensors JSON header");
        return .{ .file_size = file_size, .header_len = header_len, .issues = try issues.toOwnedSlice(a) };
    }
    const parsed = std.json.parseFromSlice(std.json.Value, a, header_buf, .{}) catch {
        try issues.append(a, "malformed safetensors JSON header");
        return .{ .file_size = file_size, .header_len = header_len, .issues = try issues.toOwnedSlice(a) };
    };
    if (parsed.value != .object) {
        try issues.append(a, "safetensors header root is not a JSON object");
        return .{ .file_size = file_size, .header_len = header_len, .issues = try issues.toOwnedSlice(a) };
    }

    const data_offset = 8 + header_len;
    const data_len = file_size - data_offset;
    var tensors: std.ArrayList(SafeTensorInfo) = .empty;
    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        try parseTensorEntry(a, kv.key_ptr.*, kv.value_ptr.*, data_len, &tensors, &issues);
    }
    try checkOverlap(a, tensors.items, &issues);
    return .{
        .file_size = file_size,
        .header_len = header_len,
        .data_offset = data_offset,
        .tensors = try tensors.toOwnedSlice(a),
        .issues = try issues.toOwnedSlice(a),
    };
}

fn parseTensorEntry(
    a: Allocator,
    name: []const u8,
    val: std.json.Value,
    data_len: u64,
    tensors: *std.ArrayList(SafeTensorInfo),
    issues: *std.ArrayList([]const u8),
) !void {
    if (val != .object) {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': header entry is not an object", .{name}));
        return;
    }
    const obj = val.object;
    const dtype_v = obj.get("dtype") orelse {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': missing dtype", .{name}));
        return;
    };
    if (dtype_v != .string) {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': non-string dtype", .{name}));
        return;
    }
    const dtype = SafeDType.parse(dtype_v.string) orelse {
        const msg = try std.fmt.allocPrint(a, "tensor '{s}': unsupported dtype '{s}'", .{ name, dtype_v.string });
        try issues.append(a, msg);
        return;
    };
    const shape_v = obj.get("shape") orelse {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': missing shape", .{name}));
        return;
    };
    const off_v = obj.get("data_offsets") orelse {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': missing data_offsets", .{name}));
        return;
    };
    if (shape_v != .array or off_v != .array or off_v.array.items.len != 2 or shape_v.array.items.len > 5) {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': invalid shape or data_offsets", .{name}));
        return;
    }
    var shape: [5]u64 = @splat(1);
    var elems: u64 = 1;
    for (shape_v.array.items, 0..) |dv, idx| {
        if (dv != .integer or dv.integer < 0) {
            try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': negative shape dim", .{name}));
            return;
        }
        shape[idx] = @intCast(dv.integer);
        elems = std.math.mul(u64, elems, shape[idx]) catch {
            try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': shape overflow", .{name}));
            return;
        };
    }
    const b_v = off_v.array.items[0];
    const e_v = off_v.array.items[1];
    if (b_v != .integer or e_v != .integer or b_v.integer < 0 or e_v.integer < b_v.integer) {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': invalid data_offsets", .{name}));
        return;
    }
    const begin: u64 = @intCast(b_v.integer);
    const end: u64 = @intCast(e_v.integer);
    const expected = std.math.mul(u64, elems, dtype.byteSize()) catch {
        try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': byte size overflow", .{name}));
        return;
    };
    if (end > data_len or (end - begin) != expected) {
        const msg = try std.fmt.allocPrint(
            a,
            "tensor '{s}': byte range [{d},{d}) mismatches expected {d} bytes (data_len={d})",
            .{ name, begin, end, expected, data_len },
        );
        try issues.append(a, msg);
    }
    try tensors.append(a, .{
        .name = try a.dupe(u8, name),
        .dtype = dtype,
        .rank = @intCast(shape_v.array.items.len),
        .shape = shape,
        .begin = begin,
        .end = end,
    });
}
