//! The v1 bytes: a 192-byte preamble, the section table, the leaf digests, then the payloads in table order.
const std = @import("std");
const merkle = @import("merkle.zig");
const ChipTarget = @import("target.zig").ChipTarget;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic = "TFIMAGE\x00";
pub const version: u32 = 1;

/// The preamble holds the header, then the image ID, then the signature block.
pub const preamble_size = 192;
pub const id_at = 32;
pub const signature_at = 64;

pub const entry_size = 192;
pub const name_size = 128;
pub const max_sections = 1 << 16;
pub const manifest_name = "manifest.json";
pub const golden_name = "golden.json";

pub const Error = error{ Truncated, NotAnImage, UnsupportedVersion, WrongSize, BadTable, BadSection };

/// What a section holds. The numbers are on disk and also set the table's order.
pub const Kind = enum(u32) {
    manifest = 1,
    config = 2,
    tokenizer = 3,
    golden = 4,
    schedule = 5,
    kernel = 6,
    weights = 7,

    /// Weights start on a 64 KiB boundary so a mapped shard is page-aligned on every platform.
    pub fn alignment(kind: Kind) u64 {
        return if (kind == .weights) 1 << 16 else 64;
    }

    /// Whether the section belongs to one chip. The rest is the same model on every chip.
    pub fn perChip(kind: Kind) bool {
        return switch (kind) {
            .golden, .schedule, .kernel => true,
            .manifest, .config, .tokenizer, .weights => false,
        };
    }
};

/// The first 32 bytes, which say how far the table, the leaf digests and the file reach.
pub const Header = struct {
    sections: u32,
    file_size: u64,
    leaves: u64,

    pub const size = 32;

    pub fn encode(h: Header) [size]u8 {
        var raw: [size]u8 = undefined;
        @memcpy(raw[0..8], magic);
        std.mem.writeInt(u32, raw[8..12], version, .little);
        std.mem.writeInt(u32, raw[12..16], h.sections, .little);
        std.mem.writeInt(u64, raw[16..24], h.file_size, .little);
        std.mem.writeInt(u64, raw[24..32], h.leaves, .little);
        return raw;
    }

    /// Reads the header of a whole image, refusing counts that would reach past the end of `bytes`.
    pub fn decode(bytes: []const u8) Error!Header {
        if (bytes.len < preamble_size) return error.Truncated;
        if (!std.mem.eql(u8, bytes[0..8], magic)) return error.NotAnImage;
        if (std.mem.readInt(u32, bytes[8..12], .little) != version) return error.UnsupportedVersion;
        const h: Header = .{
            .sections = std.mem.readInt(u32, bytes[12..16], .little),
            .file_size = std.mem.readInt(u64, bytes[16..24], .little),
            .leaves = std.mem.readInt(u64, bytes[24..32], .little),
        };
        if (h.file_size != bytes.len) return error.WrongSize;
        if (h.sections == 0 or h.sections > max_sections or h.tableEnd() > bytes.len) return error.BadTable;
        if (h.leaves > (bytes.len - h.tableEnd()) / @sizeOf(merkle.Digest)) return error.BadTable;
        return h;
    }

    pub fn tableEnd(h: Header) u64 {
        return preamble_size + @as(u64, h.sections) * entry_size;
    }

    pub fn leavesEnd(h: Header) u64 {
        return h.tableEnd() + h.leaves * @sizeOf(merkle.Digest);
    }
};

/// One row of the section table.
pub const Entry = struct {
    kind: Kind,
    target: ChipTarget,
    name: []const u8,
    offset: u64,
    size: u64,
    first_leaf: u64,
    root: merkle.Digest,

    pub fn encode(e: Entry, raw: *[entry_size]u8) void {
        std.mem.writeInt(u32, raw[0..4], @backingInt(e.kind), .little);
        std.mem.writeInt(u32, raw[4..8], e.target.code(), .little);
        std.mem.writeInt(u64, raw[8..16], e.offset, .little);
        std.mem.writeInt(u64, raw[16..24], e.size, .little);
        std.mem.writeInt(u64, raw[24..32], e.first_leaf, .little);
        @memcpy(raw[32..64], &e.root);
        @memset(raw[64..], 0);
        @memcpy(raw[64..][0..e.name.len], e.name);
    }

    /// Reads one row by itself. Whether it follows the row before it is for the reader to check.
    pub fn decode(raw: *const [entry_size]u8) error{BadSection}!Entry {
        const number = std.mem.readInt(u32, raw[0..4], .little);
        const kind = std.enums.fromInt(Kind, number) orelse return error.BadSection;
        const target = ChipTarget.fromCode(std.mem.readInt(u32, raw[4..8], .little)) catch return error.BadSection;
        const field: []const u8 = raw[64..];
        const name = field[0 .. std.mem.indexOfScalar(u8, field, 0) orelse field.len];
        if (!std.mem.allEqual(u8, field[name.len..], 0)) return error.BadSection;
        try check(kind, target, name);
        return .{
            .kind = kind,
            .target = target,
            .name = name,
            .offset = std.mem.readInt(u64, raw[8..16], .little),
            .size = std.mem.readInt(u64, raw[16..24], .little),
            .first_leaf = std.mem.readInt(u64, raw[24..32], .little),
            .root = raw[32..64].*,
        };
    }
};

/// Packs payloads in table order. The builder writes where this says and the reader refuses any other place.
pub const Cursor = struct {
    offset: u64,
    leaf: u64 = 0,

    pub const Slot = struct { offset: u64, first_leaf: u64 };

    /// Places the next payload and moves to its end. An empty payload has no place.
    pub fn place(c: *Cursor, kind: Kind, size: u64) error{BadTable}!Slot {
        if (size == 0) return error.BadTable;
        const mask = kind.alignment() - 1;
        const padded = std.math.add(u64, c.offset, mask) catch return error.BadTable;
        const slot: Slot = .{ .offset = padded & ~mask, .first_leaf = c.leaf };
        c.offset = std.math.add(u64, slot.offset, size) catch return error.BadTable;
        c.leaf += merkle.leafCount(size);
        return slot;
    }
};

/// Whether `a` goes before `b` in the table. One fixed order means one set of sections has one image.
pub fn before(a: anytype, b: anytype) bool {
    if (a.kind != b.kind) return @backingInt(a.kind) < @backingInt(b.kind);
    if (!a.target.eql(b.target)) return a.target.code() < b.target.code();
    return std.mem.order(u8, a.name, b.name) == .lt;
}

/// Refuses a chip tag on a shared section, a per-chip section without one, and any name `portable` does not allow.
pub fn check(kind: Kind, target: ChipTarget, name: []const u8) error{BadSection}!void {
    if (kind.perChip() == target.eql(.any) or !portable(name)) return error.BadSection;
    const fixed: []const u8 = switch (kind) {
        .manifest => manifest_name,
        .golden => golden_name,
        else => return,
    };
    if (!std.mem.eql(u8, name, fixed)) return error.BadSection;
}

/// Letters, digits, `.`, `_` and `-` in parts joined by `/`. These name a file inside the folder on any system.
pub fn portable(name: []const u8) bool {
    if (name.len > name_size) return false;
    var parts = std.mem.splitScalar(u8, name, '/');
    while (parts.next()) |part| {
        if (part.len == 0 or part[0] == '.' or part[part.len - 1] == '.' or isDevice(part)) return false;
        for (part) |c| if (!std.ascii.isAlphanumeric(c) and std.mem.indexOfScalar(u8, "._-", c) == null) return false;
    }
    return true;
}

/// Windows opens these names as devices, whatever extension follows.
fn isDevice(part: []const u8) bool {
    const stem = part[0 .. std.mem.indexOfScalar(u8, part, '.') orelse part.len];
    for ([_][]const u8{ "CON", "PRN", "AUX", "NUL" }) |device| if (std.ascii.eqlIgnoreCase(stem, device)) return true;
    if (stem.len != 4 or stem[3] < '1' or stem[3] > '9') return false;
    return std.ascii.eqlIgnoreCase(stem[0..3], "COM") or std.ascii.eqlIgnoreCase(stem[0..3], "LPT");
}

/// The content address. The table holds every payload's root, so this names all the bytes but the signature.
pub fn imageId(header: *const [Header.size]u8, table: []const u8) merkle.Digest {
    var h = Sha256.init(.{});
    h.update("tensorfold-image-v1\n");
    h.update(header);
    h.update(table);
    return h.finalResult();
}

test "tfimage layout: a header's counts must fit the file" {
    const good: Header = .{ .sections = 1, .file_size = 1024, .leaves = 20 };
    var bytes: [1024]u8 = @splat(0);
    @memcpy(bytes[0..Header.size], &good.encode());
    try std.testing.expectEqual(good, try Header.decode(&bytes));
    try std.testing.expectEqual(@as(u64, bytes.len), good.leavesEnd());
    try std.testing.expectError(error.Truncated, Header.decode(bytes[0 .. preamble_size - 1]));
    const max = std.math.maxInt(u64);
    const cases = [_]struct { Header, Error }{
        .{ .{ .sections = 1, .file_size = 1025, .leaves = 20 }, error.WrongSize },
        .{ .{ .sections = 0, .file_size = 1024, .leaves = 20 }, error.BadTable },
        .{ .{ .sections = 5, .file_size = 1024, .leaves = 0 }, error.BadTable },
        .{ .{ .sections = std.math.maxInt(u32), .file_size = 1024, .leaves = 0 }, error.BadTable },
        .{ .{ .sections = 1, .file_size = 1024, .leaves = 21 }, error.BadTable },
        .{ .{ .sections = 1, .file_size = 1024, .leaves = max }, error.BadTable },
    };
    for (cases) |case| {
        @memcpy(bytes[0..Header.size], &case[0].encode());
        try std.testing.expectError(case[1], Header.decode(&bytes));
    }
}

test "tfimage layout: payloads pack in order and never past the end of a u64" {
    var c: Cursor = .{ .offset = 193 };
    try std.testing.expectEqual(Cursor.Slot{ .offset = 256, .first_leaf = 0 }, try c.place(.config, 10));
    try std.testing.expectEqual(Cursor.Slot{ .offset = 1 << 16, .first_leaf = 1 }, try c.place(.weights, merkle.leaf_size + 1));
    try std.testing.expectEqual(Cursor{ .offset = (1 << 16) + merkle.leaf_size + 1, .leaf = 3 }, c);
    try std.testing.expectError(error.BadTable, c.place(.weights, 0));
    try std.testing.expectError(error.BadTable, c.place(.weights, std.math.maxInt(u64)));
    var last: Cursor = .{ .offset = std.math.maxInt(u64) - 1 };
    try std.testing.expectError(error.BadTable, last.place(.config, 1));
}

test "tfimage layout: a name is a plain path inside the model folder" {
    const good = [_][]const u8{ "config.json", "model-00001-of-00002.safetensors", "flashnext/roles.fatbin", "COM0.bin", "console.txt", "a" };
    for (good) |name| try std.testing.expect(portable(name));
    const outside = [_][]const u8{ "", "/etc/passwd", "../x", "a/../b", "a//b", "a/", ".hidden", "a/.b", "a.", "a./b" };
    const unsafe = [_][]const u8{ "a b", "a\\b", "C:x", "caf\xc3\xa9", "a\x00", "a\n", "NUL", "con.json", "com1.txt", "x/aux.bin" };
    for (outside ++ unsafe) |name| try std.testing.expect(!portable(name));
    const long: [name_size + 1]u8 = @splat('a');
    try std.testing.expect(portable(long[0..name_size]));
    try std.testing.expect(!portable(&long));
}

test "tfimage layout: chip tags and fixed names go with their kinds" {
    const m5 = try ChipTarget.parse("apple-m5");
    try check(.kernel, m5, "core.metallib");
    try check(.weights, .any, "model.safetensors");
    try check(.golden, m5, golden_name);
    try std.testing.expectError(error.BadSection, check(.kernel, .any, "core.metallib"));
    try std.testing.expectError(error.BadSection, check(.weights, m5, "model.safetensors"));
    try std.testing.expectError(error.BadSection, check(.golden, m5, "other.json"));
    try std.testing.expectError(error.BadSection, check(.manifest, .any, "other.json"));
}
