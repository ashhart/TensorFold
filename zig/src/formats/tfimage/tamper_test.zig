//! A damaged or forged image is refused, and never read out of bounds, whichever bytes changed.
const std = @import("std");
const tfimage = @import("root.zig");
const layout = @import("layout.zig");
const signature = @import("signature.zig");
const fixture = @import("test_fixture.zig");

/// Opens an image and checks every payload, as a careful caller would.
fn admit(gpa: std.mem.Allocator, bytes: []const u8, trust: tfimage.Trust) !void {
    const image = try tfimage.Image.open(gpa, bytes, trust);
    defer image.deinit(gpa);
    try image.verifyAll();
}

/// Makes the ID match an edited header and table again, which takes no key.
fn reseal(bytes: []u8) void {
    const sections = std.mem.readInt(u32, bytes[12..16], .little);
    const end: usize = @intCast(@min(bytes.len, layout.preamble_size + @as(u64, sections) * layout.entry_size));
    const id = layout.imageId(bytes[0..layout.Header.size], bytes[layout.preamble_size..end]);
    @memcpy(bytes[layout.id_at..layout.signature_at], &id);
}

fn row(bytes: []u8, i: usize) *[layout.entry_size]u8 {
    return bytes[layout.preamble_size + i * layout.entry_size ..][0..layout.entry_size];
}

const Field = enum { sections, file_size, leaves, kind, target, offset, size, first_leaf };

/// Writes one header field, or one field of table row `i`.
fn put(bytes: []u8, i: usize, field: Field, value: u64) void {
    const entry = row(bytes, i);
    switch (field) {
        .sections => std.mem.writeInt(u32, bytes[12..16], @truncate(value), .little),
        .file_size => std.mem.writeInt(u64, bytes[16..24], value, .little),
        .leaves => std.mem.writeInt(u64, bytes[24..32], value, .little),
        .kind => std.mem.writeInt(u32, entry[0..4], @truncate(value), .little),
        .target => std.mem.writeInt(u32, entry[4..8], @truncate(value), .little),
        .offset => std.mem.writeInt(u64, entry[8..16], value, .little),
        .size => std.mem.writeInt(u64, entry[16..24], value, .little),
        .first_leaf => std.mem.writeInt(u64, entry[24..32], value, .little),
    }
}

test "tfimage tamper: one changed bit anywhere is refused" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(bytes);
    const image = try tfimage.Image.open(gpa, bytes, .anyone);
    defer image.deinit(gpa);
    const header = try layout.Header.decode(bytes);
    const table_end: usize = @intCast(header.tableEnd());
    const front: usize = @intCast(header.leavesEnd());
    for (0..front) |i| {
        const bit = @as(u8, 0x80) >> @intCast(i % 8);
        bytes[i] ^= bit;
        defer bytes[i] ^= bit;
        const got = admit(gpa, bytes, .anyone);
        if (i < 8) {
            try std.testing.expectError(error.NotAnImage, got);
        } else if (i < 12) {
            try std.testing.expectError(error.UnsupportedVersion, got);
        } else if (i < 32) {
            // a changed count or size either misses the end of the file or gives another ID
            if (got) |_| return error.TamperedImageOpened else |_| {}
        } else if (i < 64) {
            try std.testing.expectError(error.WrongId, got);
        } else if (i < 192) {
            try std.testing.expectError(error.BadSignature, got);
        } else if (i < table_end) {
            try std.testing.expectError(error.WrongId, got);
        } else {
            try std.testing.expectError(error.WrongRoot, got);
        }
    }
    var end = front;
    for (image.sections) |s| {
        const start = @intFromPtr(s.unverified.ptr) - @intFromPtr(bytes.ptr);
        if (start > end) {
            for ([_]usize{ end, (end + start) / 2, start - 1 }) |i| {
                bytes[i] ^= 1;
                defer bytes[i] ^= 1;
                try std.testing.expectError(error.BadPadding, admit(gpa, bytes, .anyone));
            }
        }
        end = start + s.unverified.len;
        for (start..end) |i| {
            bytes[i] ^= 1;
            defer bytes[i] ^= 1;
            try std.testing.expectError(error.PayloadTampered, admit(gpa, bytes, .anyone));
        }
    }
    try admit(gpa, bytes, .anyone);
}

test "tfimage tamper: a cut or extended file is refused, even with its size corrected" {
    const gpa = std.testing.allocator;
    const good = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(good);
    const longer = try gpa.alloc(u8, good.len + 1);
    defer gpa.free(longer);
    @memcpy(longer[0..good.len], good);
    longer[good.len] = 0;
    for ([_]usize{ 0, 1, 191 }) |len| try std.testing.expectError(error.Truncated, admit(gpa, longer[0..len], .anyone));
    for ([_]usize{ 192, 2304, good.len - 1, good.len + 1 }) |len| {
        try std.testing.expectError(error.WrongSize, admit(gpa, longer[0..len], .anyone));
    }
    for ([_]usize{ good.len - 1, good.len + 1 }) |len| {
        put(longer, 0, .file_size, len);
        reseal(longer);
        try std.testing.expectError(error.BadTable, admit(gpa, longer[0..len], .anyone));
    }
}

test "tfimage tamper: a resealed table that breaks a rule is refused" {
    const gpa = std.testing.allocator;
    const good = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(good);
    const bytes = try gpa.dupe(u8, good);
    defer gpa.free(bytes);
    const max = std.math.maxInt(u64);
    // row 0 is the manifest, 1 the config, 5 to 8 the kernels, 9 and 10 the shards
    const cases = [_]struct { usize, Field, u64, anyerror }{
        .{ 0, .sections, 10, error.BadTable },
        .{ 0, .leaves, 10, error.BadTable },
        .{ 0, .leaves, 12, error.BadTable },
        .{ 0, .kind, 2, error.BadTable },
        .{ 1, .kind, 8, error.BadSection },
        .{ 1, .target, fixture.m5.code(), error.BadSection },
        .{ 5, .target, 0, error.BadSection },
        .{ 5, .target, 0x0004_0001, error.BadSection },
        .{ 7, .target, fixture.cuda(80).code(), error.BadTable },
        .{ 8, .target, fixture.cuda(120).code(), error.BadManifest },
        .{ 9, .offset, (1 << 16) + 1, error.BadTable },
        .{ 10, .offset, 1 << 16, error.BadTable },
        .{ 10, .offset, max, error.BadTable },
        .{ 9, .size, 0, error.BadTable },
        .{ 9, .size, 31, error.BadPadding },
        .{ 9, .size, (1 << 16) + 1, error.BadTable },
        .{ 10, .size, 31, error.BadTable },
        .{ 10, .size, 33, error.BadTable },
        .{ 10, .size, max, error.BadTable },
        .{ 10, .first_leaf, 9, error.BadTable },
        .{ 10, .first_leaf, max, error.BadTable },
    };
    for (cases) |case| {
        @memcpy(bytes, good);
        put(bytes, case[0], case[1], case[2]);
        reseal(bytes);
        try std.testing.expectError(case[3], admit(gpa, bytes, .anyone));
    }

    @memcpy(bytes, good);
    @memcpy(row(bytes, 9)[64..68], "../x");
    reseal(bytes);
    try std.testing.expectError(error.BadSection, admit(gpa, bytes, .anyone));
    @memcpy(bytes, good);
    row(bytes, 9)[191] = 'x';
    reseal(bytes);
    try std.testing.expectError(error.BadSection, admit(gpa, bytes, .anyone));
    @memcpy(bytes, good);
    row(bytes, 9)[32] ^= 1;
    reseal(bytes);
    try std.testing.expectError(error.WrongRoot, admit(gpa, bytes, .anyone));
    @memcpy(bytes, good);
    @memcpy(row(bytes, 9), row(good, 10));
    @memcpy(row(bytes, 10), row(good, 9));
    reseal(bytes);
    try std.testing.expectError(error.BadTable, admit(gpa, bytes, .anyone));
}

test "tfimage tamper: random resealed tables never crash the reader" {
    const gpa = std.testing.allocator;
    const good = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(good);
    const bytes = try gpa.dupe(u8, good);
    defer gpa.free(bytes);
    const max = std.math.maxInt(u64);
    const edges = [_]u64{ 0, 1, 2, 11, 63, 64, 65, (1 << 16) - 1, 1 << 16, (1 << 16) + 1, 1 << 31, 1 << 32, max / 192, max / 32, max - 63, max };
    const fields = [_]Field{ .sections, .leaves, .kind, .target, .offset, .size, .first_leaf };
    const table_size = 11 * layout.entry_size;
    var prng = std.Random.DefaultPrng.init(47);
    const r = prng.random();
    var refused: usize = 0;
    for (0..2000) |_| {
        @memcpy(bytes[0 .. layout.preamble_size + table_size], good[0 .. layout.preamble_size + table_size]);
        const edits = 1 + r.uintLessThan(usize, 3);
        for (0..edits) |_| {
            if (r.uintLessThan(u8, 2) == 0) {
                const field = fields[r.uintLessThan(usize, fields.len)];
                put(bytes, r.uintLessThan(usize, 11), field, edges[r.uintLessThan(usize, edges.len)]);
            } else {
                bytes[layout.preamble_size + r.uintLessThan(usize, table_size)] = r.int(u8);
            }
        }
        reseal(bytes);
        if (admit(gpa, bytes, .anyone)) |_| {} else |_| refused += 1;
    }
    try std.testing.expect(refused > 1500);
}

test "tfimage tamper: an edited image needs a listed key to open" {
    const gpa = std.testing.allocator;
    const ours = try fixture.keyPair(0x42);
    const theirs = try fixture.keyPair(0x99);
    const keys = [_]signature.Ed25519.PublicKey{ours.public_key};
    const listed: tfimage.Trust = .{ .signers = &keys };
    const bytes = try fixture.build(gpa, fixture.signedBy(ours));
    defer gpa.free(bytes);
    try admit(gpa, bytes, listed);
    for (layout.signature_at..layout.preamble_size) |i| {
        const bit = @as(u8, 0x80) >> @intCast(i % 8);
        bytes[i] ^= bit;
        defer bytes[i] ^= bit;
        try std.testing.expectError(error.BadSignature, admit(gpa, bytes, .anyone));
    }

    // rename a shard, make the ID match, then sign it with another key
    row(bytes, 10)[64] = 'n';
    reseal(bytes);
    try std.testing.expectError(error.BadSignature, admit(gpa, bytes, listed));
    try std.testing.expectError(error.BadSignature, admit(gpa, bytes, .anyone));
    const block = try signature.sign(bytes[layout.id_at..layout.signature_at], theirs);
    @memcpy(bytes[layout.signature_at..layout.preamble_size], &block);
    try std.testing.expectError(error.UntrustedSigner, admit(gpa, bytes, listed));
    const image = try tfimage.Image.open(gpa, bytes, .anyone);
    defer image.deinit(gpa);
    try std.testing.expectEqual(theirs.public_key.toBytes(), image.signer.?);

    @memset(bytes[layout.signature_at..layout.preamble_size], 0);
    try std.testing.expectError(error.Unsigned, admit(gpa, bytes, listed));
}

test "tfimage tamper: opening cleans up after every failed allocation" {
    const gpa = std.testing.allocator;
    const bytes = try fixture.build(gpa, fixture.unsigned);
    defer gpa.free(bytes);
    try std.testing.checkAllAllocationFailures(gpa, admit, .{ bytes, @as(tfimage.Trust, .anyone) });
}
