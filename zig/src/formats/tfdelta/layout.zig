//! Cuts checkpoint files into the parts a pack can copy, patch or add: tensors, the table before them, and gaps.
const std = @import("std");
const core = @import("core");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Part = struct {
    role: format.Role,
    name: []const u8 = "",
    stride: u8 = 1,
    at: u64,
    len: u64,
    sha256: manifest.Digest = undefined,
};

/// A checkpoint folder read once.
pub const Checkpoint = struct {
    files: manifest.Manifest,
    /// Each file's parts, in order and without a hole; an empty file has none.
    parts: []const []const Part,
    /// Files named as safetensors or GGUF whose table did not read. Each stays one part, so it shares no tensor.
    unreadable: usize,
};

pub fn scan(gpa: Allocator, arena: Allocator, io: Io, dir: Io.Dir) !Checkpoint {
    const buffer = try gpa.alloc(u8, 1 << 20);
    defer gpa.free(buffer);
    const paths = try manifest.paths(arena, io, dir, null);
    const files = try arena.alloc(manifest.File, paths.len);
    const parts = try arena.alloc([]const Part, paths.len);
    var unreadable: usize = 0;
    for (paths, files, parts) |path, *file, *slot| {
        const handle = try dir.openFile(io, path, .{});
        defer handle.close(io);
        const size = try handle.length(io);
        const cuts = try cut(gpa, arena, io, handle, path, size);
        var whole = Sha256.init(.{});
        for (cuts.parts) |*part| part.sha256 = try manifest.digestRange(io, handle, part.at, part.len, buffer, &whole);
        if (try handle.length(io) != size) return error.CheckpointChanged;
        file.* = .{ .path = path, .size = size, .sha256 = whole.finalResult() };
        slot.* = cuts.parts;
        if (cuts.unreadable) unreadable += 1;
    }
    return .{ .files = .{ .files = files }, .parts = parts, .unreadable = unreadable };
}

const Cuts = struct { parts: []Part, unreadable: bool = false };

/// Where the data starts, and the tensors that have bytes in offset order.
const Table = struct { data: u64, tensors: []const Part };

fn cut(gpa: Allocator, arena: Allocator, io: Io, file: Io.File, path: []const u8, size: u64) !Cuts {
    if (size == 0) return .{ .parts = &.{} };
    const is_safetensors = std.ascii.endsWithIgnoreCase(path, ".safetensors");
    const is_gguf = std.ascii.endsWithIgnoreCase(path, ".gguf");
    var table: ?Table = null;
    if (is_safetensors) table = try safetensorsTable(gpa, arena, io, file, size);
    if (is_gguf) table = try ggufTable(gpa, arena, io, file, size);
    if (table) |t| return .{ .parts = try tile(arena, t, size) };
    const parts = try arena.alloc(Part, 1);
    parts[0] = .{ .role = .file, .at = 0, .len = size };
    return .{ .parts = parts, .unreadable = is_safetensors or is_gguf };
}

fn tile(arena: Allocator, table: Table, size: u64) ![]Part {
    var out: std.ArrayList(Part) = .empty;
    try out.append(arena, .{ .role = .header, .at = 0, .len = table.data });
    var at = table.data;
    for (table.tensors) |tensor| {
        if (tensor.at > at) try out.append(arena, .{ .role = .gap, .at = at, .len = tensor.at - at });
        try out.append(arena, tensor);
        at = tensor.at + tensor.len;
    }
    if (size > at) try out.append(arena, .{ .role = .gap, .at = at, .len = size - at });
    return out.items;
}

/// EXL3 checkpoints are safetensors too: each group's trellis, scales and signs are tensors of their own.
fn safetensorsTable(gpa: Allocator, arena: Allocator, io: Io, file: Io.File, size: u64) !?Table {
    if (size < 8) return null;
    var prefix: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &prefix, 0) != prefix.len) return error.CheckpointChanged;
    const table_bytes = core.safetensors.headerSize(std.mem.readInt(u64, &prefix, .little), size) catch return null;
    const data: u64 = 8 + table_bytes;
    const data_bytes = std.math.cast(usize, size - data) orelse return null;
    var scratch_state = std.heap.ArenaAllocator.init(gpa);
    defer scratch_state.deinit();
    const scratch = scratch_state.allocator();
    const text = try scratch.alloc(u8, table_bytes);
    if (try file.readPositionalAll(io, text, 8) != text.len) return error.CheckpointChanged;
    const entries = core.safetensors.parseHeaderOptions(scratch, text, data_bytes, .{ .unsupported = .omit }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    var tensors: std.ArrayList(Part) = .empty;
    for (entries.keys(), entries.values()) |name, entry| {
        if (entry.begin == entry.end) continue;
        if (!validName(name)) return null;
        try tensors.append(arena, .{
            .role = .tensor,
            .name = try arena.dupe(u8, name),
            .stride = @intCast(entry.dtype.size()),
            .at = data + entry.begin,
            .len = entry.end - entry.begin,
        });
    }
    std.mem.sort(Part, tensors.items, {}, struct {
        fn less(_: void, a: Part, b: Part) bool {
            return a.at < b.at;
        }
    }.less);
    return .{ .data = data, .tensors = tensors.items };
}

fn ggufTable(gpa: Allocator, arena: Allocator, io: Io, file: Io.File, size: u64) !?Table {
    const len = std.math.cast(usize, size) orelse return null;
    var map = try Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    var document = core.gguf.Document.parse(gpa, map.memory, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer document.deinit();
    const tensors = try arena.alloc(Part, document.tensors.len);
    for (tensors, document.tensors) |*part, tensor| {
        if (!validName(tensor.name)) return null;
        const block = tensor.kind.block();
        part.* = .{
            .role = .tensor,
            .name = try arena.dupe(u8, tensor.name),
            // A quantized block mixes scales with packed codes, so only plain numbers split by width.
            .stride = if (block.values == 1) @intCast(block.bytes) else 1,
            .at = document.data_offset + tensor.offset,
            .len = tensor.len,
        };
    }
    return .{ .data = document.data_offset, .tensors = tensors };
}

/// Names a pack's 16-bit length can hold.
fn validName(name: []const u8) bool {
    return name.len > 0 and name.len <= std.math.maxInt(u16);
}
