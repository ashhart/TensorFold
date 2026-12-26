//! A checkpoint's fit metadata from config.json and safetensors headers only: no tensor payload is read or mapped.
const std = @import("std");
const Io = std.Io;
const safetensors = @import("safetensors.zig");
const checkpoint_identity = @import("checkpoint_identity.zig");
const fit_receipt = @import("fit_receipt.zig");

pub const Metadata = struct {
    identity: [32]u8,
    model_type: []const u8,
    format: []const u8,
    trained_context: ?u32,
    weight_bytes: u64, // every header entry's bytes, each unique shard once
    shards: u32,
    read_bytes: u64, // config.json plus each shard's 8-byte length and header: the reader's every byte
};

pub const Problem = struct { reason: fit_receipt.Reason, detail: []const u8 };

/// The metadata of `dir`, or null with `problem` naming an invalid checkpoint or an unsupported format.
pub fn read(a: std.mem.Allocator, io: Io, dir: []const u8, problem: *Problem) !?Metadata {
    const config = Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(1 << 26)) catch |e| switch (e) {
        error.OutOfMemory => |x| return x,
        else => return fail(problem, .invalid_checkpoint, "config.json is missing or unreadable"),
    };
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, config, .{}) catch return fail(problem, .invalid_checkpoint, "config.json is not JSON");
    if (root != .object) return fail(problem, .invalid_checkpoint, "config.json is not an object");
    const model_type = switch (root.object.get("model_type") orelse .null) {
        .string => |s| s,
        else => return fail(problem, .invalid_checkpoint, "config.json names no model_type"),
    };
    // the identity hashes the bytes priced here; a config it cannot walk is refused after any shard's fault
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    const unhashable = std.meta.isError(checkpoint_identity.hashJsonValue(&h, root, false));
    const names = checkpoint_identity.shards(a, io, dir, &h) catch |e| switch (e) {
        error.OutOfMemory => |x| return x,
        error.FileNotFound => return if (try hasGguf(io, dir)) fail(problem, .unsupported_format, "GGUF without safetensors") else fail(problem, .invalid_checkpoint, "no safetensors shards"),
        else => return fail(problem, .invalid_checkpoint, "the safetensors index is unreadable"),
    };
    var meta: Metadata = .{ .identity = undefined, .model_type = model_type, .format = "safetensors", .trained_context = trainedContext(root), .weight_bytes = 0, .shards = @intCast(names.len), .read_bytes = config.len };
    for (names) |name| {
        const file = Io.Dir.cwd().openFile(io, try std.fs.path.join(a, &.{ dir, name }), .{}) catch return fail(problem, .invalid_checkpoint, name);
        defer file.close(io);
        const size = try file.length(io);
        var head: [8]u8 = undefined;
        if (size < 8 or try file.readPositionalAll(io, &head, 0) != 8) return fail(problem, .invalid_checkpoint, name);
        const n = std.mem.readInt(u64, &head, .little);
        const length = safetensors.headerSize(n, size) catch return fail(problem, .invalid_checkpoint, name);
        const text = try a.alloc(u8, length);
        if (try file.readPositionalAll(io, text, 8) != text.len) return fail(problem, .invalid_checkpoint, name);
        meta.read_bytes += 8 + text.len;
        checkpoint_identity.hashShard(&h, name, size, text);
        const header = safetensors.parseHeader(a, text, @intCast(size - 8 - text.len)) catch return fail(problem, .invalid_checkpoint, name);
        for (header.values()) |entry| meta.weight_bytes = std.math.add(u64, meta.weight_bytes, entry.end - entry.begin) catch return fail(problem, .invalid_checkpoint, name);
    }
    if (unhashable) return fail(problem, .invalid_checkpoint, "its identity cannot be read");
    meta.identity = h.finalResult();
    return meta;
}

fn fail(problem: *Problem, reason: fit_receipt.Reason, detail: []const u8) ?Metadata {
    problem.* = .{ .reason = reason, .detail = detail };
    return null;
}

/// max_position_embeddings at the top or in text_config; null when the config names none.
fn trainedContext(root: std.json.Value) ?u32 {
    const text = if (root.object.get("text_config")) |t| if (t == .object) t.object.get("max_position_embeddings") else null else null;
    const value = root.object.get("max_position_embeddings") orelse text orelse return null;
    return if (value == .integer) std.math.cast(u32, value.integer) else null;
}

fn hasGguf(io: Io, dir: []const u8) !bool {
    var d = Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return false;
    defer d.close(io);
    var it = d.iterate();
    while (it.next(io) catch return false) |e| if (std.mem.endsWith(u8, e.name, ".gguf")) return true;
    return false;
}
