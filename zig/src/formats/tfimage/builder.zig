//! Writes a `.tfimage`. The same parts in any order give the same bytes, and a failed build keeps the old file.
const std = @import("std");
const Io = std.Io;
const layout = @import("layout.zig");
const merkle = @import("merkle.zig");
const signature = @import("signature.zig");
const manifests = @import("manifest.zig");
const goldens = @import("golden.zig");
const ChipTarget = @import("target.zig").ChipTarget;

/// Where a payload comes from. The image stores its bytes exactly as they are, never converted or repacked.
pub const Source = union(enum) {
    bytes: []const u8,
    file: struct { dir: Io.Dir, path: []const u8 },
};

pub const Part = struct {
    kind: layout.Kind,
    /// The chip a kernel, schedule or golden suite is for. The other kinds keep `.any`.
    target: ChipTarget = .any,
    name: []const u8,
    source: Source,
};

pub const Input = struct {
    engine: []const u8,
    model: manifests.Model,
    parts: []const Part,
    /// Signs the image's ID. Signing changes no byte the ID covers.
    key: ?signature.Ed25519.KeyPair = null,
};

/// Builds the image at `path` and returns its ID. A file already there is replaced once the new one is complete.
pub fn build(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, path: []const u8, input: Input) !merkle.Digest {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const parts = try admit(a, io, input);
    const entries = try a.alloc(layout.Entry, parts.len);
    var header: layout.Header = .{ .sections = @intCast(parts.len), .file_size = 0, .leaves = 0 };
    for (parts, entries) |part, *entry| {
        const size = try sizeOf(io, part.source);
        if (size == 0) return error.EmptySection;
        header.leaves += merkle.leafCount(size);
        entry.* = .{ .kind = part.kind, .target = part.target, .name = part.name, .size = size, .offset = 0, .first_leaf = 0, .root = undefined };
    }
    var cursor: layout.Cursor = .{ .offset = header.leavesEnd() };
    for (entries) |*entry| {
        const slot = try cursor.place(entry.kind, entry.size);
        entry.offset = slot.offset;
        entry.first_leaf = slot.first_leaf;
    }
    header.file_size = cursor.offset;

    var staged = try dir.createFileAtomic(io, path, .{ .replace = true });
    defer staged.deinit(io);
    const leaves = try a.alloc(merkle.Digest, @intCast(header.leaves));
    const buf = try a.alloc(u8, merkle.leaf_size);
    for (parts, entries) |part, *entry| {
        const own = leaves[@intCast(entry.first_leaf)..][0..@intCast(merkle.leafCount(entry.size))];
        try copy(io, part.source, staged.file, entry.*, own, buf);
        entry.root = merkle.rootOf(own);
    }

    const front = try a.alloc(u8, @intCast(header.leavesEnd()));
    const table_end: usize = @intCast(header.tableEnd());
    const table = front[layout.preamble_size..table_end];
    for (entries, 0..) |entry, i| entry.encode(table[i * layout.entry_size ..][0..layout.entry_size]);
    const raw = header.encode();
    const id = layout.imageId(&raw, table);
    const block: [signature.size]u8 = if (input.key) |key| try signature.sign(&id, key) else @splat(0);
    @memcpy(front[0..layout.id_at], &raw);
    @memcpy(front[layout.id_at..layout.signature_at], &id);
    @memcpy(front[layout.signature_at..layout.preamble_size], &block);
    @memcpy(front[table_end..], std.mem.sliceAsBytes(leaves));
    try staged.file.writePositionalAll(io, front, 0);
    try staged.file.sync(io);
    try staged.replace(io);
    return id;
}

/// Checks and orders the parts and puts the manifest first, so the builder never writes what the reader refuses.
fn admit(a: std.mem.Allocator, io: Io, input: Input) ![]const Part {
    if (input.parts.len >= layout.max_sections) return error.TooManySections;
    const all = try a.alloc(Part, input.parts.len + 1);
    const given = all[1..];
    @memcpy(given, input.parts);
    for (given) |*part| {
        if (part.kind == .manifest) return error.ManifestIsDerived;
        try layout.check(part.kind, part.target, part.name);
        if (part.kind != .golden) continue;
        const suite = switch (part.source) {
            .bytes => |bytes| bytes,
            .file => |file| try file.dir.readFileAlloc(io, file.path, a, .limited(1 << 24)),
        };
        const parsed = try goldens.parse(a, suite);
        parsed.deinit();
        part.source = .{ .bytes = suite };
    }
    std.mem.sort(Part, given, {}, lessThan);

    var targets: std.ArrayList([]const u8) = .empty;
    var last: ChipTarget = .any;
    for (given) |part| {
        if (part.kind != .kernel or part.target.eql(last)) continue;
        last = part.target;
        var buf: [ChipTarget.text_size]u8 = undefined;
        try targets.append(a, try a.dupe(u8, last.text(&buf)));
    }
    const json = try manifests.encode(a, .{
        .schema = manifests.schema_name,
        .engine = input.engine,
        .model = input.model,
        .targets = targets.items,
    });
    const parsed = try manifests.parse(a, json);
    parsed.deinit();
    all[0] = .{ .kind = .manifest, .name = layout.manifest_name, .source = .{ .bytes = json } };
    for (all[0..given.len], given) |one, next| if (!layout.before(one, next)) return error.DuplicateSection;
    return all;
}

fn lessThan(_: void, x: Part, y: Part) bool {
    return layout.before(x, y);
}

fn sizeOf(io: Io, source: Source) !u64 {
    switch (source) {
        .bytes => |bytes| return bytes.len,
        .file => |from| {
            const file = try from.dir.openFile(io, from.path, .{});
            defer file.close(io);
            return file.length(io);
        },
    }
}

/// Copies one payload a leaf at a time, hashing the very bytes it writes.
fn copy(io: Io, source: Source, out: Io.File, entry: layout.Entry, leaves: []merkle.Digest, buf: []u8) !void {
    const file: ?Io.File = switch (source) {
        .bytes => null,
        .file => |from| try from.dir.openFile(io, from.path, .{}),
    };
    defer if (file) |f| f.close(io);
    var done: u64 = 0;
    for (leaves) |*leaf| {
        const len: usize = @intCast(@min(entry.size - done, merkle.leaf_size));
        const chunk = switch (source) {
            .bytes => |bytes| bytes[@intCast(done)..][0..len],
            .file => buf[0..try file.?.readPositionalAll(io, buf[0..len], done)],
        };
        if (chunk.len != len) return error.SourceChanged;
        leaf.* = merkle.leafDigest(chunk);
        try out.writePositionalAll(io, chunk, entry.offset + done);
        done += len;
    }
    if (file) |f| if (try f.length(io) != entry.size) return error.SourceChanged;
}

test "tfimage builder: a file that grew or shrank since it was measured stops the build" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "shard", .data = "sixteen bytes in" });
    const out = try tmp.dir.createFile(io, "out", .{});
    defer out.close(io);
    const source: Source = .{ .file = .{ .dir = tmp.dir, .path = "shard" } };
    var entry: layout.Entry = .{ .kind = .weights, .target = .any, .name = "shard", .size = 16, .offset = 0, .first_leaf = 0, .root = undefined };
    var leaf: [1]merkle.Digest = undefined;
    var buf: [32]u8 = undefined;
    try copy(io, source, out, entry, &leaf, &buf);
    try std.testing.expectEqual(merkle.leafDigest("sixteen bytes in"), leaf[0]);
    for ([_]u64{ 15, 17 }) |measured| {
        entry.size = measured;
        try std.testing.expectError(error.SourceChanged, copy(io, source, out, entry, &leaf, &buf));
    }
}
