//! Opens a `.tfimage` in place. Opening checks everything but the payloads, and reading a payload checks that.
const std = @import("std");
const Io = std.Io;
const layout = @import("layout.zig");
const merkle = @import("merkle.zig");
const signature = @import("signature.zig");
const manifests = @import("manifest.zig");
const goldens = @import("golden.zig");
const ChipTarget = @import("target.zig").ChipTarget;

pub const Error = layout.Error || signature.Error || error{
    OutOfMemory,
    WrongId,
    BadPadding,
    WrongRoot,
    PayloadTampered,
    BadManifest,
};

/// One payload, borrowed from the image.
pub const Section = struct {
    kind: layout.Kind,
    target: ChipTarget,
    name: []const u8,
    /// The stored bytes, which nothing has hashed yet. `read` and `readRange` return them checked.
    unverified: []const u8,
    leaves: []const merkle.Digest,

    pub fn read(s: Section) error{PayloadTampered}![]const u8 {
        try s.checkLeaves(0, s.leaves.len);
        return s.unverified;
    }

    /// `len` bytes from `from`. Only the leaves they touch are hashed, so one tensor does not cost a whole shard.
    pub fn readRange(s: Section, from: usize, len: usize) error{ OutOfRange, PayloadTampered }![]const u8 {
        if (from > s.unverified.len or len > s.unverified.len - from) return error.OutOfRange;
        if (len > 0) try s.checkLeaves(from / merkle.leaf_size, (from + len - 1) / merkle.leaf_size + 1);
        return s.unverified[from..][0..len];
    }

    fn checkLeaves(s: Section, first: usize, end: usize) error{PayloadTampered}!void {
        for (s.leaves[first..end], first..) |want, i| {
            const rest = s.unverified[i * merkle.leaf_size ..];
            const got = merkle.leafDigest(rest[0..@min(rest.len, merkle.leaf_size)]);
            if (!std.mem.eql(u8, &got, &want)) return error.PayloadTampered;
        }
    }

    fn is(s: Section, kind: layout.Kind, target: ChipTarget) bool {
        return s.kind == kind and s.target.eql(target);
    }
};

/// A checked image. It borrows the bytes it was opened over, which have to stay in place and unchanged.
pub const Image = struct {
    id: merkle.Digest,
    /// The key that signed the image. Under `Trust.anyone` that can be any key, or null for none.
    signer: ?[32]u8,
    manifest: std.json.Parsed(manifests.Manifest),
    /// In table order, by kind, then chip, then name.
    sections: []const Section,

    pub fn open(gpa: std.mem.Allocator, bytes: []const u8, trust: signature.Trust) Error!Image {
        const header = try layout.Header.decode(bytes);
        const table = bytes[layout.preamble_size..@intCast(header.tableEnd())];
        const id = layout.imageId(bytes[0..layout.Header.size], table);
        if (!std.mem.eql(u8, &id, bytes[layout.id_at..layout.signature_at])) return error.WrongId;
        const signer = try signature.check(bytes[layout.signature_at..layout.preamble_size], &id, trust);
        const sections = try gpa.alloc(Section, header.sections);
        errdefer gpa.free(sections);
        try readTable(bytes, header, sections);
        const manifest = try manifests.parse(gpa, try sections[0].read());
        errdefer manifest.deinit();
        if (!namesKernels(manifest.value.targets, sections)) return error.BadManifest;
        return .{ .id = id, .signer = signer, .manifest = manifest, .sections = sections };
    }

    pub fn deinit(image: Image, gpa: std.mem.Allocator) void {
        image.manifest.deinit();
        gpa.free(image.sections);
    }

    /// The sections of one kind for one chip, in name order. What every chip shares is under `.any`.
    pub fn group(image: Image, kind: layout.Kind, target: ChipTarget) []const Section {
        var from: usize = 0;
        while (from < image.sections.len and !image.sections[from].is(kind, target)) from += 1;
        var end = from;
        while (end < image.sections.len and image.sections[end].is(kind, target)) end += 1;
        return image.sections[from..end];
    }

    /// The kernels to run on `host`. Their tag is the chip they were built for, on CUDA 8.x maybe an older minor.
    pub fn kernels(image: Image, host: ChipTarget) error{NoKernelsForChip}![]const Section {
        var i = image.sections.len;
        while (i > 0) {
            i -= 1;
            const s = image.sections[i];
            if (s.kind == .kernel and s.target.runsOn(host)) return image.group(.kernel, s.target);
        }
        return error.NoKernelsForChip;
    }

    /// The suite recorded on `host`'s own chip. Null means nothing was recorded there, not that the image passed.
    pub fn golden(image: Image, gpa: std.mem.Allocator, host: ChipTarget) !?std.json.Parsed(goldens.Suite) {
        const found = image.group(.golden, host);
        if (found.len == 0) return null;
        return try goldens.parse(gpa, try found[0].read());
    }

    /// Hashes every payload once, for a host that wants the whole file checked before it loads a weight.
    pub fn verifyAll(image: Image) error{PayloadTampered}!void {
        for (image.sections) |s| _ = try s.read();
    }
};

/// An image file mapped read-only, so weights page in as they are used and are never copied.
pub const Mapped = struct {
    file: Io.File,
    map: Io.File.MemoryMap,
    image: Image,

    pub fn open(gpa: std.mem.Allocator, io: Io, dir: Io.Dir, path: []const u8, trust: signature.Trust) !Mapped {
        const file = try dir.openFile(io, path, .{});
        errdefer file.close(io);
        const len = std.math.cast(usize, try file.length(io)) orelse return error.WrongSize;
        if (len < layout.preamble_size) return error.Truncated;
        var map = try Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        return .{ .file = file, .map = map, .image = try Image.open(gpa, map.memory, trust) };
    }

    pub fn close(m: *Mapped, gpa: std.mem.Allocator, io: Io) void {
        m.image.deinit(gpa);
        m.map.destroy(io);
        m.file.close(io);
        m.* = undefined;
    }
};

/// Fills `out` from the table. Each row has to follow the last in order and sit where the builder would put it.
fn readTable(bytes: []const u8, header: layout.Header, out: []Section) Error!void {
    const table = bytes[layout.preamble_size..];
    const digests = bytes[@intCast(header.tableEnd())..@intCast(header.leavesEnd())];
    const leaves: []const merkle.Digest = std.mem.bytesAsSlice(merkle.Digest, digests);
    var cursor: layout.Cursor = .{ .offset = header.leavesEnd() };
    var last: ?layout.Entry = null;
    for (out, 0..) |*section, i| {
        const entry = try layout.Entry.decode(table[i * layout.entry_size ..][0..layout.entry_size]);
        const ordered = if (last) |prev| layout.before(prev, entry) else entry.kind == .manifest;
        if (!ordered) return error.BadTable;
        const packed_to: usize = @intCast(cursor.offset);
        const slot = try cursor.place(entry.kind, entry.size);
        if (entry.offset != slot.offset or entry.first_leaf != slot.first_leaf) return error.BadTable;
        if (cursor.offset > bytes.len or cursor.leaf > leaves.len) return error.BadTable;
        const start: usize = @intCast(slot.offset);
        if (!std.mem.allEqual(u8, bytes[packed_to..start], 0)) return error.BadPadding;
        section.* = .{
            .kind = entry.kind,
            .target = entry.target,
            .name = entry.name,
            .unverified = bytes[start..@intCast(cursor.offset)],
            .leaves = leaves[@intCast(slot.first_leaf)..@intCast(cursor.leaf)],
        };
        if (!std.mem.eql(u8, &merkle.rootOf(section.leaves), &entry.root)) return error.WrongRoot;
        last = entry;
    }
    if (cursor.offset != bytes.len or cursor.leaf != leaves.len) return error.BadTable;
}

/// Whether `targets` lists the chips the table has kernels for, each once and in table order.
fn namesKernels(targets: []const []const u8, sections: []const Section) bool {
    var named: usize = 0;
    var last: ChipTarget = .any;
    for (sections) |s| {
        if (s.kind != .kernel or s.target.eql(last)) continue;
        last = s.target;
        var buf: [ChipTarget.text_size]u8 = undefined;
        if (named == targets.len or !std.mem.eql(u8, targets[named], last.text(&buf))) return false;
        named += 1;
    }
    return named == targets.len;
}
