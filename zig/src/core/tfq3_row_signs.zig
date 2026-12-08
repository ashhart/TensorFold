//! PWV3's declared row signs; the height refusal is confined to GLM nonmoe.tffpw records.
const std = @import("std");
const f = @import("tfq3_format.zig");

pub const magic: u32 = 0x31535254; // "TRS1", little endian at PWV3 byte 32
pub const limit: u32 = 16384;
pub const Encoding = enum(u32) { unmarked = 0, absolute = 1 };
pub const Error = error{ InvalidTfq3RowSigns, AmbiguousTfq3RowSigns };

pub fn fromTables(bytes: []const u8) Error!Encoding {
    if (bytes.len < 40) return error.InvalidTfq3RowSigns;
    const tag = std.mem.readInt(u32, bytes[32..36], .little);
    const enc = std.mem.readInt(u32, bytes[36..40], .little);
    if (tag == 0 and enc == 0) return .unmarked;
    if (tag == magic and enc == @backingInt(Encoding.absolute)) return .absolute;
    return error.InvalidTfq3RowSigns;
}

pub fn describe(w: *std.Io.Writer, name: []const u8, r: usize, c: usize) !void {
    try w.print("GLM TFQ3 nonmoe tensor {s} ({d}x{d}) exceeds {d} rows and has no ABSOLUTE row-sign declaration (PWV3 TRS1); re-encode from original weights with a TFQ converter that writes the TRS1 ABSOLUTE declaration", .{ name, r, c, limit });
}

pub fn checkGlmNonMoe(enc: Encoding, name: []const u8, r: usize, c: usize, bits: u32) Error!void {
    if (enc == .absolute or r <= limit or !f.validBits(bits)) return;
    if (!@import("builtin").is_test) {
        var buf: [512]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        describe(&w, name, r, c) catch {};
        std.log.err("{s}", .{w.buffered()});
    }
    return error.AmbiguousTfq3RowSigns;
}

pub fn readDirectory(io: std.Io, dir: []const u8) !Encoding {
    var path: [4096]u8 = undefined;
    const p = try std.fmt.bufPrint(&path, "{s}/pw_v3_tables.bin", .{dir});
    const input = std.Io.Dir.cwd().openFile(io, p, .{}) catch |err| return if (err == error.FileNotFound) .unmarked else err;
    defer input.close(io);
    var bytes: [40]u8 = undefined;
    if (try input.readPositionalAll(io, &bytes, 0) != bytes.len) return error.InvalidTfq3RowSigns;
    return fromTables(&bytes);
}

/// Called only by GLM's loaders, before table or weight allocation; routed TFPW and other filenames are untouched.
pub fn glmNonMoeDirectory(io: std.Io, dir: []const u8) !void {
    const r = try firstUndeclared(io, dir) orelse return;
    try checkGlmNonMoe(.unmarked, r.name(), r.rows, r.cols, r.bits);
}

pub const Record = struct {
    name_bytes: [80]u8,
    rows: u32,
    cols: u32,
    bits: u32,

    pub fn name(r: *const Record) []const u8 {
        return r.name_bytes[0 .. std.mem.indexOfScalar(u8, &r.name_bytes, 0) orelse r.name_bytes.len];
    }
};

/// The first nonmoe.tffpw record glmNonMoeDirectory refuses, or null when it refuses none.
pub fn firstUndeclared(io: std.Io, dir: []const u8) !?Record {
    var path: [4096]u8 = undefined;
    const p = try std.fmt.bufPrint(&path, "{s}/nonmoe.tffpw", .{dir});
    const input = std.Io.Dir.cwd().openFile(io, p, .{}) catch |err| return if (err == error.FileNotFound) null else err;
    defer input.close(io);
    var head: [64]u8 = undefined;
    if (try input.readPositionalAll(io, &head, 0) != head.len) return null; // the existing structural validator diagnoses it
    if (std.mem.readInt(u32, head[0..4], .little) != f.magic_nonmoe or std.mem.readInt(u32, head[4..8], .little) != f.format_version) return null;
    if (try readDirectory(io, dir) == .absolute) return null;
    const count = std.mem.readInt(u32, head[8..12], .little);
    const off = std.mem.readInt(u64, head[16..24], .little);
    const end = std.math.add(u64, off, @as(u64, count) * 128) catch return error.InvalidTfq3Shard;
    if (off < head.len or end > try input.length(io)) return error.InvalidTfq3Shard;
    for (0..count) |i| {
        var meta: [128]u8 = undefined;
        if (try input.readPositionalAll(io, &meta, off + i * 128) != meta.len) return error.InvalidTfq3Shard;
        const r: Record = .{ .name_bytes = meta[0..80].*, .rows = std.mem.readInt(u32, meta[80..84], .little), .cols = std.mem.readInt(u32, meta[84..88], .little), .bits = std.mem.readInt(u32, meta[88..92], .little) };
        if (r.rows > limit and f.validBits(r.bits)) return r;
    }
    return null;
}
