//! Streaming zero-GPU GGUF v2/v3 header parser, K-quant ne[0]%256 check, and K/V bpw auditor.

const std = @import("std");
const st = @import("verify_audit_safetensors.zig");
const Allocator = std.mem.Allocator;

pub const max_gguf_tensors: u64 = 250_000;
pub const max_gguf_metadata: u64 = 1_000_000;
pub const max_gguf_string_bytes: u64 = 16 << 20;

pub const GgufType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq1_s = 19,
    iq4_nl = 20,
    iq3_s = 21,
    iq2_s = 22,
    iq4_xs = 23,
    i8 = 24,
    i16 = 25,
    i32 = 26,
    i64 = 27,
    f64 = 28,
    iq1_m = 29,
    bf16 = 30,
    tq1_0 = 34,
    tq2_0 = 35,
    mxfp4 = 39,

    pub const BlockSpec = struct { values: u64, bytes: u64, k_quant: bool };

    pub fn spec(self: GgufType) BlockSpec {
        return switch (self) {
            .f32, .i32 => .{ .values = 1, .bytes = 4, .k_quant = false },
            .f16, .bf16, .i16 => .{ .values = 1, .bytes = 2, .k_quant = false },
            .i8 => .{ .values = 1, .bytes = 1, .k_quant = false },
            .i64, .f64 => .{ .values = 1, .bytes = 8, .k_quant = false },
            .q4_0 => .{ .values = 32, .bytes = 18, .k_quant = false },
            .q4_1 => .{ .values = 32, .bytes = 20, .k_quant = false },
            .q5_0 => .{ .values = 32, .bytes = 22, .k_quant = false },
            .q5_1 => .{ .values = 32, .bytes = 24, .k_quant = false },
            .q8_0 => .{ .values = 32, .bytes = 34, .k_quant = false },
            .q8_1 => .{ .values = 32, .bytes = 36, .k_quant = false },
            .iq4_nl => .{ .values = 32, .bytes = 18, .k_quant = false },
            .mxfp4 => .{ .values = 32, .bytes = 17, .k_quant = false },
            .q2_k => .{ .values = 256, .bytes = 84, .k_quant = true },
            .q3_k => .{ .values = 256, .bytes = 110, .k_quant = true },
            .q4_k => .{ .values = 256, .bytes = 144, .k_quant = true },
            .q5_k => .{ .values = 256, .bytes = 176, .k_quant = true },
            .q6_k => .{ .values = 256, .bytes = 210, .k_quant = true },
            .q8_k => .{ .values = 256, .bytes = 292, .k_quant = true },
            .iq2_xxs => .{ .values = 256, .bytes = 66, .k_quant = true },
            .iq2_xs => .{ .values = 256, .bytes = 74, .k_quant = true },
            .iq3_xxs => .{ .values = 256, .bytes = 98, .k_quant = true },
            .iq1_s => .{ .values = 256, .bytes = 50, .k_quant = true },
            .iq3_s => .{ .values = 256, .bytes = 110, .k_quant = true },
            .iq2_s => .{ .values = 256, .bytes = 82, .k_quant = true },
            .iq4_xs => .{ .values = 256, .bytes = 136, .k_quant = true },
            .iq1_m => .{ .values = 256, .bytes = 56, .k_quant = true },
            .tq1_0 => .{ .values = 256, .bytes = 54, .k_quant = true },
            .tq2_0 => .{ .values = 256, .bytes = 66, .k_quant = true },
        };
    }

    pub fn bpw(self: GgufType) f64 {
        const s = self.spec();
        return (@as(f64, @floatFromInt(s.bytes)) * 8.0) / @as(f64, @floatFromInt(s.values));
    }
};

pub const GgufTensorInfo = struct {
    name: []const u8,
    kind: ?GgufType,
    raw_type: u32,
    rank: u8,
    ne: [4]u64 = @splat(1),
    offset: u64,
    byte_len: u64,
    bpw: f64,
    k_quant_misaligned: bool = false,
};

pub const GgufHeader = struct {
    file_size: u64,
    version: u32 = 0,
    alignment: u64 = 32,
    data_offset: u64 = 0,
    architecture: []const u8 = "",
    avg_bpw: f64 = 0.0,
    lfs: ?st.LfsPointer = null,
    tensors: []GgufTensorInfo = &.{},
    issues: [][]const u8 = &.{},
    warnings: [][]const u8 = &.{},
};

/// Bounded streaming positional reader; keeps RAM flat regardless of GGUF file size.
const StreamReader = struct {
    io: std.Io,
    file: std.Io.File,
    file_size: u64,
    pos: u64 = 0,
    buf_off: u64 = 0,
    buf_len: usize = 0,
    buf: [32 << 10]u8 = undefined,

    fn fill(self: *StreamReader) !void {
        if (self.pos >= self.file_size) return error.UnexpectedEof;
        const want: usize = @intCast(@min(self.buf.len, self.file_size - self.pos));
        const got = try self.file.readPositionalAll(self.io, self.buf[0..want], self.pos);
        if (got == 0) return error.UnexpectedEof;
        self.buf_off = self.pos;
        self.buf_len = got;
    }

    fn readExact(self: *StreamReader, dst: []u8) !void {
        var out_i: usize = 0;
        while (out_i < dst.len) {
            if (self.pos < self.buf_off or self.pos >= self.buf_off + self.buf_len) try self.fill();
            const rel: usize = @intCast(self.pos - self.buf_off);
            const take = @min(dst.len - out_i, self.buf_len - rel);
            @memcpy(dst[out_i..][0..take], self.buf[rel..][0..take]);
            self.pos += take;
            out_i += take;
        }
    }

    fn skip(self: *StreamReader, n: u64) !void {
        const next = std.math.add(u64, self.pos, n) catch return error.UnexpectedEof;
        if (next > self.file_size) return error.UnexpectedEof;
        self.pos = next;
    }

    fn readInt(self: *StreamReader, comptime T: type) !T {
        var raw: [@sizeOf(T)]u8 = undefined;
        try self.readExact(&raw);
        return std.mem.readInt(T, &raw, .little);
    }

    fn readString(self: *StreamReader, a: Allocator) ![]u8 {
        const len = try self.readInt(u64);
        if (len > max_gguf_string_bytes or len > self.file_size - self.pos) return error.BadGgufString;
        const out = try a.alloc(u8, @intCast(len));
        try self.readExact(out);
        return out;
    }

    fn skipString(self: *StreamReader) !void {
        const len = try self.readInt(u64);
        if (len > max_gguf_string_bytes) return error.BadGgufString;
        try self.skip(len);
    }

    fn skipValue(self: *StreamReader, vtype: u32, depth: u8) !void {
        if (depth > 8) return error.BadGgufMetadata;
        switch (vtype) {
            0, 1, 7 => try self.skip(1),
            2, 3 => try self.skip(2),
            4, 5, 6 => try self.skip(4),
            8 => try self.skipString(),
            9 => {
                const elem_type = try self.readInt(u32);
                const count = try self.readInt(u64);
                if (count > 100_000_000) return error.BadGgufMetadata;
                const fixed: ?u64 = switch (elem_type) {
                    0, 1, 7 => 1,
                    2, 3 => 2,
                    4, 5, 6 => 4,
                    10, 11, 12 => 8,
                    else => null,
                };
                if (fixed) |sz| {
                    const bytes = std.math.mul(u64, count, sz) catch return error.BadGgufMetadata;
                    try self.skip(bytes);
                } else {
                    for (0..@intCast(count)) |_| try self.skipValue(elem_type, depth + 1);
                }
            },
            10, 11, 12 => try self.skip(8),
            else => return error.BadGgufMetadata,
        }
    }
};

fn isKvProjectionName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "attn_k") != null or
        std.mem.indexOf(u8, name, "attn_v") != null or
        std.mem.indexOf(u8, name, ".k_proj.") != null or
        std.mem.indexOf(u8, name, ".v_proj.") != null or
        std.mem.endsWith(u8, name, ".wk.weight") or
        std.mem.endsWith(u8, name, ".wv.weight");
}

fn checkOverlap(a: Allocator, tensors: []const GgufTensorInfo, issues: *std.ArrayList([]const u8)) !void {
    const Span = struct { begin: u64, end: u64, name: []const u8 };
    const spans = try a.alloc(Span, tensors.len);
    for (tensors, 0..) |t, i| {
        const end = std.math.add(u64, t.offset, t.byte_len) catch blk: {
            const msg = try std.fmt.allocPrint(a, "tensor '{s}': offset + byte_len overflow", .{t.name});
            try issues.append(a, msg);
            break :blk std.math.maxInt(u64);
        };
        spans[i] = .{ .begin = t.offset, .end = end, .name = t.name };
    }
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
                "overlapping GGUF tensor offsets: {s} and {s}",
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

fn finishErr(
    a: Allocator,
    file_size: u64,
    version: u32,
    alignment: u64,
    arch: []const u8,
    tensors: *std.ArrayList(GgufTensorInfo),
    issues: *std.ArrayList([]const u8),
    warnings: *std.ArrayList([]const u8),
) !GgufHeader {
    return .{
        .file_size = file_size,
        .version = version,
        .alignment = alignment,
        .architecture = arch,
        .tensors = try tensors.toOwnedSlice(a),
        .issues = try issues.toOwnedSlice(a),
        .warnings = try warnings.toOwnedSlice(a),
    };
}

/// Streams a GGUF v2/v3 header using a fixed 32 KiB buffer without allocating or reading tensor payloads.
pub fn readGgufHeader(a: Allocator, io: std.Io, path: []const u8) !GgufHeader {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const file_size: u64 = (try file.stat(io)).size;
    var tensors: std.ArrayList(GgufTensorInfo) = .empty;
    var issues: std.ArrayList([]const u8) = .empty;
    var warnings: std.ArrayList([]const u8) = .empty;

    var head_probe: [512]u8 = undefined;
    const probe_len: usize = @intCast(@min(file_size, head_probe.len));
    if (probe_len > 0) {
        const got = try file.readPositionalAll(io, head_probe[0..probe_len], 0);
        if (st.parseLfsPointer(head_probe[0..got])) |ptr| {
            return .{
                .file_size = file_size,
                .lfs = ptr,
                .issues = try issues.toOwnedSlice(a),
                .warnings = try warnings.toOwnedSlice(a),
            };
        }
    }

    var r: StreamReader = .{ .io = io, .file = file, .file_size = file_size };
    var magic: [4]u8 = undefined;
    r.readExact(&magic) catch {
        try issues.append(a, "truncated GGUF magic header");
        return finishErr(a, file_size, 0, 32, "", &tensors, &issues, &warnings);
    };
    if (!std.mem.eql(u8, &magic, "GGUF")) {
        try issues.append(a, "file does not start with GGUF magic bytes");
        return finishErr(a, file_size, 0, 32, "", &tensors, &issues, &warnings);
    }
    const version = try r.readInt(u32);
    if (version != 2 and version != 3) {
        const msg = try std.fmt.allocPrint(a, "unsupported GGUF version {d} (expected 2 or 3)", .{version});
        try issues.append(a, msg);
        return finishErr(a, file_size, version, 32, "", &tensors, &issues, &warnings);
    }
    const n_tensors = try r.readInt(u64);
    const n_kv = try r.readInt(u64);
    if (n_tensors > max_gguf_tensors or n_kv > max_gguf_metadata) {
        try issues.append(a, "GGUF tensor or metadata count exceeds safe audit ceiling");
        return finishErr(a, file_size, version, 32, "", &tensors, &issues, &warnings);
    }

    var alignment: u64 = 32;
    var arch: []const u8 = "";
    for (0..@intCast(n_kv)) |_| {
        const key = r.readString(a) catch {
            try issues.append(a, "corrupt GGUF metadata key");
            return finishErr(a, file_size, version, alignment, arch, &tensors, &issues, &warnings);
        };
        const vtype = r.readInt(u32) catch {
            try issues.append(a, "truncated GGUF metadata value type");
            return finishErr(a, file_size, version, alignment, arch, &tensors, &issues, &warnings);
        };
        if (std.mem.eql(u8, key, "general.alignment") and vtype == 4) {
            const al = try r.readInt(u32);
            if (al == 0 or !std.math.isPowerOfTwo(al)) {
                try issues.append(a, try std.fmt.allocPrint(a, "invalid general.alignment {d}", .{al}));
            } else {
                alignment = al;
            }
        } else if (std.mem.eql(u8, key, "general.architecture") and vtype == 8) {
            arch = try r.readString(a);
        } else {
            r.skipValue(vtype, 0) catch {
                try issues.append(a, try std.fmt.allocPrint(a, "corrupt metadata value for '{s}'", .{key}));
                return finishErr(a, file_size, version, alignment, arch, &tensors, &issues, &warnings);
            };
        }
    }

    var total_bits: f64 = 0.0;
    var total_elems: f64 = 0.0;
    for (0..@intCast(n_tensors)) |_| {
        const name = try r.readString(a);
        const n_dims = try r.readInt(u32);
        if (n_dims == 0 or n_dims > 4) {
            try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': invalid rank {d}", .{ name, n_dims }));
            return finishErr(a, file_size, version, alignment, arch, &tensors, &issues, &warnings);
        }
        var ne: [4]u64 = @splat(1);
        var elems: u64 = 1;
        var elem_overflow = false;
        for (0..n_dims) |d| {
            ne[d] = try r.readInt(u64);
            if (ne[d] == 0) {
                try issues.append(a, try std.fmt.allocPrint(a, "tensor '{s}': zero ne[{d}]", .{ name, d }));
            }
            if (!elem_overflow) {
                elems = std.math.mul(u64, elems, ne[d]) catch blk: {
                    elem_overflow = true;
                    const msg = try std.fmt.allocPrint(a, "tensor '{s}': element count overflow", .{name});
                    try issues.append(a, msg);
                    break :blk 0;
                };
            }
        }
        const raw_type = try r.readInt(u32);
        const offset = try r.readInt(u64);
        const kind = std.enums.fromInt(GgufType, raw_type);
        var byte_len: u64 = 0;
        var byte_overflow = false;
        var bpw: f64 = 0.0;
        var k_misaligned = false;
        if (kind) |k| {
            const sp = k.spec();
            bpw = k.bpw();
            if (sp.k_quant and ne[0] % 256 != 0) {
                k_misaligned = true;
                const msg = try std.fmt.allocPrint(
                    a,
                    "tensor '{s}' ({s}): ne[0]={d} not divisible by 256 for K-quant super-block",
                    .{ name, @tagName(k), ne[0] },
                );
                try issues.append(a, msg);
            } else if (ne[0] % sp.values != 0) {
                const msg = try std.fmt.allocPrint(
                    a,
                    "tensor '{s}' ({s}): ne[0]={d} not divisible by block size {d}",
                    .{ name, @tagName(k), ne[0], sp.values },
                );
                try issues.append(a, msg);
            }
            if (!elem_overflow and sp.values > 0 and elems % sp.values == 0) {
                byte_len = std.math.mul(u64, elems / sp.values, sp.bytes) catch blk: {
                    byte_overflow = true;
                    const msg = try std.fmt.allocPrint(a, "tensor '{s}': byte size overflow", .{name});
                    try issues.append(a, msg);
                    break :blk 0;
                };
            }
            if (isKvProjectionName(name) and bpw < 4.0) {
                const msg = try std.fmt.allocPrint(
                    a,
                    "tensor '{s}' ({s}): K/V projection below 4.0 bpw ({d:.2} bpw)",
                    .{ name, @tagName(k), bpw },
                );
                try warnings.append(a, msg);
            }
            if (!elem_overflow and !byte_overflow) {
                total_bits += @as(f64, @floatFromInt(elems)) * bpw;
                total_elems += @as(f64, @floatFromInt(elems));
            }
        } else {
            const msg = try std.fmt.allocPrint(a, "tensor '{s}': unknown GGUF type id {d}", .{ name, raw_type });
            try issues.append(a, msg);
        }
        if (offset % alignment != 0) {
            const msg = try std.fmt.allocPrint(
                a,
                "tensor '{s}': offset {d} not aligned to {d}",
                .{ name, offset, alignment },
            );
            try issues.append(a, msg);
        }
        try tensors.append(a, .{
            .name = name,
            .kind = kind,
            .raw_type = raw_type,
            .rank = @intCast(n_dims),
            .ne = ne,
            .offset = offset,
            .byte_len = byte_len,
            .bpw = bpw,
            .k_quant_misaligned = k_misaligned,
        });
    }

    const pad = (alignment - (r.pos % alignment)) % alignment;
    const data_offset = r.pos + pad;
    if (data_offset > file_size) {
        try issues.append(a, "GGUF alignment padding exceeds file size");
    } else {
        const avail = file_size - data_offset;
        for (tensors.items) |t| {
            if (t.offset > avail or t.byte_len > avail - t.offset) {
                const msg = try std.fmt.allocPrint(
                    a,
                    "tensor '{s}': range [{d}, +{d}) exceeds GGUF payload ({d} bytes)",
                    .{ t.name, t.offset, t.byte_len, avail },
                );
                try issues.append(a, msg);
            }
        }
    }
    try checkOverlap(a, tensors.items, &issues);
    return .{
        .file_size = file_size,
        .version = version,
        .alignment = alignment,
        .data_offset = data_offset,
        .architecture = arch,
        .avg_bpw = if (total_elems > 0.0) total_bits / total_elems else 0.0,
        .tensors = try tensors.toOwnedSlice(a),
        .issues = try issues.toOwnedSlice(a),
        .warnings = try warnings.toOwnedSlice(a),
    };
}
