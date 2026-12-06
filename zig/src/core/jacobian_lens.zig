//! A Jacobian lens file's header: J.<layer> BF16 [d, d] tensors, its model identity, and the taps it names.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const format = "tensorfold-jacobian-lens-v1";
/// A lens header is a few hundred bytes a layer; this bound refuses a file before it is read.
pub const max_header_bytes: u64 = 16 << 20;

/// What the served model says the lens must match; a zero means that check is not made.
pub const Expect = struct {
    model_id: ?[]const u8 = null,
    revision: ?[]const u8 = null,
    hidden: u32 = 0,
    layers: u32 = 0,
};

pub const Error = error{
    OutOfMemory,
    LensTruncated,
    LensHeaderTooLong,
    LensHeaderMalformed,
    LensMetadataMissing,
    LensMetadataInvalid,
    LensModelMismatch,
    LensRevisionMismatch,
    LensWidthMismatch,
    LensLayerOutOfRange,
    LensLayerDuplicate,
    LensLayerUnsorted,
    LensLayerUnsupported,
    LensTensorNameUnsupported,
    LensDtypeUnsupported,
    LensShapeMismatch,
    LensEmpty,
};

/// A validated lens: its identity, width and the tap layers in the file's order.
pub const Lens = struct {
    arena: std.heap.ArenaAllocator,
    model_id: []const u8,
    revision: []const u8,
    hidden_size: u32,
    layers: []u32,

    pub fn deinit(l: *Lens) void {
        l.arena.deinit();
    }
};

/// Only the safetensors header and the file's size are read: no weight byte is allocated or mapped.
pub fn load(a: Allocator, io: std.Io, path: []const u8, expect: Expect) !Lens {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const size = (try file.stat(io)).size;
    if (size < 8) return error.LensTruncated;
    var first: [8]u8 = undefined;
    if ((try file.readPositionalAll(io, &first, 0)) != first.len) return error.LensTruncated;
    const hlen = std.mem.readInt(u64, &first, .little);
    if (hlen == 0 or hlen > max_header_bytes) return error.LensHeaderTooLong;
    if (hlen > size - 8) return error.LensTruncated;
    const bytes = try a.alloc(u8, @intCast(hlen));
    defer a.free(bytes);
    if ((try file.readPositionalAll(io, bytes, 8)) != bytes.len) return error.LensTruncated;
    return parse(a, bytes, size - 8 - hlen, expect);
}

/// The header's JSON as a lens over `data_len` payload bytes.
pub fn parse(a: Allocator, header: []const u8, data_len: u64, expect: Expect) Error!Lens {
    var arena: std.heap.ArenaAllocator = .init(a);
    errdefer arena.deinit();
    const aa = arena.allocator();
    var parsed = std.json.parseFromSlice(std.json.Value, aa, header, .{ .duplicate_field_behavior = .@"error" }) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        if (e == error.DuplicateField) return error.LensLayerDuplicate;
        return error.LensHeaderMalformed;
    };
    if (parsed.value != .object) return error.LensHeaderMalformed;
    const meta = metadata(parsed.value.object) orelse return error.LensMetadataMissing;
    if (meta != .object) return error.LensMetadataInvalid;
    const fields = meta.object;
    const kind = text(fields.get("format")) orelse return error.LensMetadataInvalid;
    if (!std.mem.eql(u8, kind, format)) return error.LensMetadataInvalid;
    const model_id = text(fields.get("model_id")) orelse return error.LensMetadataInvalid;
    const revision = text(fields.get("revision")) orelse return error.LensMetadataInvalid;
    if (model_id.len == 0 or revision.len == 0) return error.LensMetadataInvalid;
    const hidden = integer(fields.get("hidden_size")) orelse return error.LensMetadataInvalid;
    const width: u32 = std.math.cast(u32, hidden) orelse return error.LensMetadataInvalid;
    if (width == 0) return error.LensMetadataInvalid;
    if (expect.model_id) |want| if (want.len > 0 and !std.mem.eql(u8, want, model_id)) return error.LensModelMismatch;
    if (expect.revision) |want| if (want.len > 0 and !std.mem.eql(u8, want, revision)) return error.LensRevisionMismatch;
    if (expect.hidden != 0 and expect.hidden != width) return error.LensWidthMismatch;
    var layers: std.ArrayList(u32) = .empty;
    var last: ?u32 = null;
    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        const layer = try layerIndex(kv.key_ptr.*);
        if (expect.layers != 0 and layer >= expect.layers) return error.LensLayerOutOfRange;
        if (last) |previous| {
            if (layer == previous) return error.LensLayerDuplicate;
            if (layer < previous) return error.LensLayerUnsorted;
        }
        last = layer;
        try tensor(kv.value_ptr.*, width, expect.hidden, data_len);
        try layers.append(aa, layer);
    }
    if (layers.items.len == 0) return error.LensEmpty;
    return .{ .arena = arena, .model_id = try aa.dupe(u8, model_id), .revision = try aa.dupe(u8, revision), .hidden_size = width, .layers = try layers.toOwnedSlice(aa) };
}

fn metadata(root: std.json.ObjectMap) ?std.json.Value {
    return root.get("__metadata__");
}

fn text(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn integer(v: ?std.json.Value) ?u64 {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(u64, i),
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        .string => |s| std.fmt.parseInt(u64, s, 10) catch null,
        else => null,
    };
}

/// `J.<layer>` with a canonical decimal layer: digits only, no sign, no leading zero.
fn layerIndex(name: []const u8) Error!u32 {
    if (!std.mem.startsWith(u8, name, "J.")) return error.LensTensorNameUnsupported;
    const digits = name[2..];
    if (digits.len == 0) return error.LensLayerUnsupported;
    if (digits.len > 1 and digits[0] == '0') return error.LensLayerUnsupported;
    for (digits) |ch| if (!std.ascii.isDigit(ch)) return error.LensLayerUnsupported;
    return std.fmt.parseInt(u32, digits, 10) catch error.LensLayerUnsupported;
}

/// One J entry: BF16, [d, d], its bytes inside the file's data region.
fn tensor(v: std.json.Value, width: u32, expect: u32, data_len: u64) Error!void {
    if (v != .object) return error.LensShapeMismatch;
    const o = v.object;
    const dtype = text(o.get("dtype")) orelse return error.LensDtypeUnsupported;
    if (!std.mem.eql(u8, dtype, "BF16")) return error.LensDtypeUnsupported;
    const shape = o.get("shape") orelse return error.LensShapeMismatch;
    if (shape != .array or shape.array.items.len != 2) return error.LensShapeMismatch;
    const rows = integer(shape.array.items[0]) orelse return error.LensShapeMismatch;
    const cols = integer(shape.array.items[1]) orelse return error.LensShapeMismatch;
    const d: u64 = width;
    if (rows != d or cols != d) return error.LensShapeMismatch;
    if (expect != 0 and expect != width) return error.LensWidthMismatch;
    const offsets = o.get("data_offsets") orelse return error.LensShapeMismatch;
    if (offsets != .array or offsets.array.items.len != 2) return error.LensShapeMismatch;
    const begin = integer(offsets.array.items[0]) orelse return error.LensShapeMismatch;
    const end = integer(offsets.array.items[1]) orelse return error.LensShapeMismatch;
    const square = std.math.mul(u64, d, d) catch return error.LensShapeMismatch;
    const bytes = std.math.mul(u64, square, 2) catch return error.LensShapeMismatch;
    if (end < begin or end - begin != bytes or end > data_len) return error.LensShapeMismatch;
}

/// The refusal in words, for a startup message; null: the error is not a lens refusal.
pub fn reason(e: anyerror) ?[]const u8 {
    return switch (e) {
        error.LensTruncated => "the file is shorter than its safetensors header",
        error.LensHeaderTooLong => "the safetensors header is larger than a lens may be",
        error.LensHeaderMalformed => "the safetensors header is not a JSON object",
        error.LensMetadataMissing => "the header has no __metadata__",
        error.LensMetadataInvalid => "the header names no valid tensorfold-jacobian-lens-v1 format, model_id, revision or hidden_size",
        error.LensModelMismatch => "the lens was fitted for another model",
        error.LensRevisionMismatch => "the lens was fitted for another model revision",
        error.LensWidthMismatch => "the lens width differs from the served model's hidden size",
        error.LensLayerOutOfRange => "the lens names a layer the served model does not have",
        error.LensLayerDuplicate => "the lens names a layer twice",
        error.LensLayerUnsorted => "the lens layers are not in ascending order",
        error.LensLayerUnsupported => "a tensor name is not J.<layer> with a canonical decimal layer",
        error.LensTensorNameUnsupported => "the lens holds a tensor that is not J.<layer>",
        error.LensDtypeUnsupported => "a J.<layer> tensor is not BF16",
        error.LensShapeMismatch => "a J.<layer> tensor is not a [d, d] matrix whose bytes fit the file",
        error.LensEmpty => "the lens names no layer",
        else => null,
    };
}

test {
    _ = @import("jacobian_lens_test.zig");
}
