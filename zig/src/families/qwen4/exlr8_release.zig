//! A Kindling AI EXLR8 release folder (its card's layout) as one checkpoint: dense, vocab, MTP and PLE files.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const cfg = @import("config.zig");
const weights = @import("weights.zig");

/// The card's dense files; MTP and the PLE table are added when the folder holds them.
const dense = [_][]const u8{ "exlr8-dense.safetensors", "exlr8-vocab.safetensors" };

/// A release folder: dense/exlr8-vocab.safetensors is there (a TFQ or plain folder has no dense/).
pub fn is(io: std.Io, dir: []const u8) bool {
    return has(io, dir, "dense/exlr8-vocab.safetensors");
}

/// Only the release marker changes dispatch; plain MLX and TFQ folders retain their existing owner.
pub fn matches(io: std.Io, dir: []const u8, tag: []const u8) bool {
    return std.mem.eql(u8, tag, "qwen4_exp") and is(io, dir);
}

pub fn open(a: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, p: *cfg.Problem) !core.Checkpoint {
    var ck: core.Checkpoint = .{ .gpa = a, .io = io };
    errdefer ck.close();
    const sub = try std.fs.path.join(a, &.{ dir, "dense" });
    defer a.free(sub);
    for (dense) |name| try add(&ck, sub, name, p);
    if (has(io, sub, "exlr8-mtp.safetensors")) try add(&ck, sub, "exlr8-mtp.safetensors", p);
    var fp8 = false;
    for (c.ple[0..c.layers], 0..) |on, layer| {
        if (!on) continue;
        var b: [64]u8 = undefined;
        const side = try std.fmt.bufPrint(&b, "ple/exlr8-ple-L{d:0>3}.json", .{layer});
        if (has(io, dir, side)) {
            try ck.files.ensureUnusedCapacity(a, 1);
            ck.files.appendAssumeCapacity(try table(a, io, dir, side, layer, c, p));
        } else if (!fp8) {
            try shards(a, io, &ck, dir, side, p);
            fp8 = true;
        }
    }
    return ck;
}

fn has(io: std.Io, dir: []const u8, rel: []const u8) bool {
    var b: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&b, "{s}/{s}", .{ dir, rel }) catch return false;
    _ = std.Io.Dir.cwd().statFile(io, path, .{}) catch return false;
    return true;
}

/// One card file: FORMAT.md's `__pad.N` gaps (U8 vectors) leave the index, and a file describing `matrices` is refused.
fn add(ck: *core.Checkpoint, dir: []const u8, name: []const u8, p: *cfg.Problem) !void {
    ck.add(dir, name) catch |e| return if (e == error.FileNotFound) p.reject(name) else e;
    const f = &ck.files.items[ck.files.items.len - 1];
    try plain(ck.gpa, f, name, p);
    var i: usize = 0;
    while (i < f.names.count()) {
        const key = f.names.keys()[i];
        if (!std.mem.startsWith(u8, key, "__pad.")) {
            i += 1;
            continue;
        }
        const e = f.names.values()[i];
        if (e.dtype != .u8 or e.rank != 1) return p.reject(key);
        f.names.orderedRemoveAt(i);
    }
}

/// The file's `format` is an EXLR8 one and no `matrices` (trellis, int4, fp8 records) needs a decoder here.
fn plain(a: std.mem.Allocator, f: *const st.File, name: []const u8, p: *cfg.Problem) !void {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const root = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), f.map.memory[8..f.data], .{}) catch return p.reject(name);
    const meta = if (root == .object) root.object.get("__metadata__") orelse return p.reject(name) else return p.reject(name);
    if (meta != .object or meta.object.get("matrices") != null) return p.reject(name);
    const format = meta.object.get("format") orelse return p.reject(name);
    if (format != .string or (!std.mem.eql(u8, format.string, "exlr8-v2") and !std.mem.eql(u8, format.string, "exlr8-v4"))) return p.reject(name);
}

/// The k4 card's FP8 PLE shards, ple-fp8-NNNNN-of-NNNNN.safetensors at the root, in name order.
fn shards(a: std.mem.Allocator, io: std.Io, ck: *core.Checkpoint, dir: []const u8, side: []const u8, p: *cfg.Problem) !void {
    var names: std.ArrayList([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    var d = try std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true });
    defer d.close(io);
    var it = d.iterate();
    while (try it.next(io)) |e| {
        if (!std.mem.startsWith(u8, e.name, "ple-fp8-") or !std.mem.endsWith(u8, e.name, ".safetensors")) continue;
        try names.ensureUnusedCapacity(a, 1);
        names.appendAssumeCapacity(try a.dupe(u8, e.name));
    }
    if (names.items.len == 0) return p.reject(side);
    std.mem.sort([]u8, names.items, {}, struct {
        fn lt(_: void, x: []u8, y: []u8) bool {
            return std.mem.order(u8, x, y) == .lt;
        }
    }.lt);
    for (names.items) |n| try add(ck, dir, n, p);
}

/// The `g6ple-v1` sidecar's fields; any other key is refused.
const Sidecar = struct {
    format: []const u8,
    layer: usize,
    dtype: []const u8,
    source_dtype: []const u8,
    rows: usize,
    dim: usize,
    row_bytes: usize,
    file: []const u8,
    file_bytes: u64,
    shards: usize,
    shard_rows: []const usize,
    sharded: bool,
    sha256: []const u8,
};

/// The card's BF16 PLE table: its shards back to back in one headerless file, named as the family reads them.
fn table(a: std.mem.Allocator, io: std.Io, dir: []const u8, side: []const u8, layer: usize, c: *const cfg.Config, p: *cfg.Problem) !st.File {
    var arena: std.heap.ArenaAllocator = .init(a);
    errdefer arena.deinit();
    const mem = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(mem, &.{ dir, side }), mem, .limited(1 << 20));
    const s = core.json_typed.parseFromSliceLeaky(Sidecar, mem, text, .{}) catch return p.reject(side);
    const dim = c.ple_dim / ((c.ngram - 1) * c.ngram_heads);
    var rows: usize = 0;
    for (s.shard_rows) |n| rows = try std.math.add(usize, rows, n);
    if (!std.mem.eql(u8, s.format, "g6ple-v1") or s.layer != layer or !std.mem.eql(u8, s.dtype, "bf16") or !s.sharded or
        s.dim != dim or s.row_bytes != 2 * dim or s.shards != c.ngram_parts or s.shard_rows.len != s.shards or rows != s.rows or
        s.file_bytes != @as(u64, rows) * s.row_bytes or std.mem.indexOfScalar(u8, s.file, '/') != null) return p.reject(side);
    const path = try std.fs.path.joinZ(mem, &.{ dir, "ple", s.file });
    var file = try std.Io.Dir.cwd().openFile(io, path, .{});
    errdefer file.close(io);
    if (try file.length(io) != s.file_bytes) return p.reject(side);
    var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = @intCast(s.file_bytes), .protection = .{ .read = true, .write = false }, .populate = false });
    errdefer map.destroy(io);
    var wanted: [32]u8 = undefined;
    if (s.sha256.len != 64) return p.reject(side);
    _ = std.fmt.hexToBytes(&wanted, s.sha256) catch return p.reject(side);
    var actual: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(map.memory, &actual, .{});
    if (!std.mem.eql(u8, &wanted, &actual)) {
        var b: [192]u8 = undefined;
        return p.reject(try std.fmt.bufPrint(&b, "ple/{s}: SHA256 differs from {s}", .{ s.file, side }));
    }
    var names: st.Header = .empty;
    var at: usize = 0;
    for (s.shard_rows, 0..) |n, i| {
        const name = try std.fmt.allocPrint(mem, "{s}layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ weights.Namespace.conditional.prefix(), layer, i });
        var shape: [st.max_rank]usize = @splat(1);
        shape[0] = n;
        shape[1] = dim;
        try names.put(mem, name, .{ .dtype = .bf16, .rank = 2, .shape = shape, .begin = at, .end = at + n * s.row_bytes });
        at += n * s.row_bytes;
    }
    return .{ .path = path, .file = file, .map = map, .data = 0, .names = names, .arena = arena };
}
