//! Embedded EM_CUDA cubin Mercury alias section tests for release_paths.
const std = @import("std");
const paths = @import("release_paths.zig");
const base_test = @import("release_paths_test.zig");
const a = std.testing.allocator;
const root = "/opt/private-build-root";

fn setMachine(bytes: []u8, machine: u16) void {
    std.mem.writeInt(u16, bytes[18..20], machine, .little);
}

fn copyExtent(bytes: []u8, src_idx: usize, dst_idx: usize) void {
    const src = base_test.sectionHeader(bytes, src_idx);
    const dst = base_test.sectionHeader(bytes, dst_idx);
    const off = std.mem.readInt(u64, bytes[src + 24 ..][0..8], .little);
    const len = std.mem.readInt(u64, bytes[src + 32 ..][0..8], .little);
    base_test.sectionExtent(bytes, dst, off, len);
}

test "release paths: embedded EM_CUDA Mercury exact non-exec alias passes and still catches leaks" {
    const base_data = "clean-constant-payload-0123456789";
    for ([_]bool{ false, true }) |merc_first| {
        const specs: [2]base_test.SectionSpec = if (merc_first)
            .{ .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "pad" }, .{ .kind = 1, .flags = 2, .data = base_data } }
        else
            .{ .{ .kind = 1, .flags = 2, .data = base_data }, .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "pad" } };
        const obj = try base_test.elfWithSections(&specs);
        defer a.free(obj);
        setMachine(obj, 190);
        if (merc_first) copyExtent(obj, 3, 2) else copyExtent(obj, 2, 3);
        const embedded = try base_test.compressedElfFatbin(obj);
        defer a.free(embedded);
        try paths.check(a, embedded, root);
        // Top-level ELF with identical Mercury alias must still fail closed.
        try std.testing.expectError(error.BadElf, paths.check(a, obj, root));
    }

    const leaky = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 3, .data = "/opt/private-build-root/kernels/a.cu" },
        .{ .kind = 0x7000_0008, .flags = 0x1000_0003, .data = "pad" },
    });
    defer a.free(leaky);
    setMachine(leaky, 190);
    copyExtent(leaky, 2, 3);
    const leaky_fatbin = try base_test.compressedElfFatbin(leaky);
    defer a.free(leaky_fatbin);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, leaky_fatbin, root));
}

test "release paths: embedded EM_CUDA Mercury alias rejects partial, exec, non-CUDA, and triple overlaps" {
    const obj = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 2, .data = "0123456789abcdef" },
        .{ .kind = 0x7000_007c, .flags = 0x1000_0002, .data = "pad" },
    });
    defer a.free(obj);
    setMachine(obj, 190);
    const h_base = base_test.sectionHeader(obj, 2);
    const h_merc = base_test.sectionHeader(obj, 3);
    const base_off = std.mem.readInt(u64, obj[h_base + 24 ..][0..8], .little);
    const base_len = std.mem.readInt(u64, obj[h_base + 32 ..][0..8], .little);

    // Partial overlap fails closed.
    base_test.sectionExtent(obj, h_merc, base_off + 1, base_len - 1);
    const partial = try base_test.compressedElfFatbin(obj);
    defer a.free(partial);
    try std.testing.expectError(error.BadElf, paths.check(a, partial, root));

    // Exact span but non-EM_CUDA fails closed.
    base_test.sectionExtent(obj, h_merc, base_off, base_len);
    setMachine(obj, 183);
    const non_cuda = try base_test.compressedElfFatbin(obj);
    defer a.free(non_cuda);
    try std.testing.expectError(error.BadElf, paths.check(a, non_cuda, root));

    // Executable base or executable Mercury alias fails closed.
    setMachine(obj, 190);
    std.mem.writeInt(u64, obj[h_base + 8 ..][0..8], 6, .little);
    const exec_base = try base_test.compressedElfFatbin(obj);
    defer a.free(exec_base);
    try std.testing.expectError(error.BadElf, paths.check(a, exec_base, root));

    std.mem.writeInt(u64, obj[h_base + 8 ..][0..8], 2, .little);
    std.mem.writeInt(u64, obj[h_merc + 8 ..][0..8], 0x1000_0006, .little);
    const exec_merc = try base_test.compressedElfFatbin(obj);
    defer a.free(exec_merc);
    try std.testing.expectError(error.BadElf, paths.check(a, exec_merc, root));

    // Triple overlap (base + two Mercury aliases on the same span) fails closed.
    const triple = try base_test.elfWithSections(&.{
        .{ .kind = 1, .flags = 2, .data = "0123456789abcdef" },
        .{ .kind = 0x7000_007c, .flags = 0x1000_0002, .data = "p1" },
        .{ .kind = 0x7000_007d, .flags = 0x1000_0002, .data = "p2" },
    });
    defer a.free(triple);
    setMachine(triple, 190);
    copyExtent(triple, 2, 3);
    copyExtent(triple, 2, 4);
    const triple_fatbin = try base_test.compressedElfFatbin(triple);
    defer a.free(triple_fatbin);
    try std.testing.expectError(error.BadElf, paths.check(a, triple_fatbin, root));
}

const cubin = @import("contract").cubin;
const salt = "\x0c/s.h\x1d";

/// A zstd frame: raw ELF header + c1, a block headed head2 with body2 (len2 decoded), then a raw last byte.
fn crafted(c1: []const u8, head2: []const u8, body2: []const u8, len2: usize, tail: u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x28\xb5\x2f\xfd\xa0");
    var word: [4]u8 = undefined;
    std.mem.writeInt(u32, &word, @intCast(64 + c1.len + len2 + 1), .little);
    try out.appendSlice(a, &word);
    var head: [3]u8 = undefined;
    std.mem.writeInt(u24, &head, @intCast((64 + c1.len) << 3), .little);
    try out.appendSlice(a, &head);
    var elf: [64]u8 = @splat(0);
    @memcpy(elf[0..6], "\x7fELF\x02\x01");
    try out.appendSlice(a, &elf);
    try out.appendSlice(a, c1);
    try out.appendSlice(a, head2);
    try out.appendSlice(a, body2);
    try out.appendSlice(a, "\x09\x00\x00");
    try out.append(a, tail);
    return out.toOwnedSlice(a);
}
/// Clean decoded ELF whose ciphertext spells salt: "\x0c/s." ends block one and "h\x1d\x00" heads a 941-byte raw block.
fn saltedFrame(first: u8, tail: u8) ![]u8 {
    var body: [941]u8 = @splat(0);
    body[0] = first;
    return crafted("\x0c/s.", "h\x1d\x00", &body, body.len, tail);
}
/// A fatbin of kind-2 sm_110 entries with 64-byte entry headers.
fn fatbinOf(payloads: []const []const u8) ![]u8 {
    var len: usize = 16;
    for (payloads) |p| len += 64 + p.len;
    const bytes = try a.alloc(u8, len);
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], 0xba55ed50, .little);
    std.mem.writeInt(u16, bytes[4..6], 1, .little);
    std.mem.writeInt(u16, bytes[6..8], 16, .little);
    std.mem.writeInt(u64, bytes[8..16], len - 16, .little);
    var at: usize = 16;
    for (payloads) |p| {
        std.mem.writeInt(u16, bytes[at..][0..2], 2, .little);
        std.mem.writeInt(u32, bytes[at + 4 ..][0..4], 64, .little);
        std.mem.writeInt(u64, bytes[at + 8 ..][0..8], p.len, .little);
        std.mem.writeInt(u32, bytes[at + 28 ..][0..4], 110, .little);
        @memcpy(bytes[at + 64 ..][0..p.len], p);
        at += 64 + p.len;
    }
    return bytes;
}
fn rodata(prefix: []const u8, fatbin: []const u8, suffix: []const u8) ![]u8 {
    const data = try std.mem.concat(a, u8, &.{ prefix, fatbin, suffix });
    defer a.free(data);
    return base_test.elfWithSections(&.{ .{ .kind = 1, .flags = 0x6, .data = "clean code\x00" }, .{ .kind = 1, .flags = 2, .data = data } });
}
fn expectBoth(want: anyerror, fatbin: []const u8) !void {
    try std.testing.expectError(want, paths.check(a, fatbin, root));
    const obj = try rodata("", fatbin, "");
    defer a.free(obj);
    try std.testing.expectError(want, paths.check(a, obj, root));
}

test "release paths: validated zstd cubin ciphertext may spell a heuristic path standalone and in ELF rodata" {
    const frame = try saltedFrame(0, 0);
    defer a.free(frame);
    const fatbin = try fatbinOf(&.{ frame, frame });
    defer a.free(fatbin);
    try std.testing.expect(std.mem.indexOf(u8, fatbin, salt) != null);
    const images = try cubin.images(a, fatbin);
    defer cubin.freeImages(a, images);
    try std.testing.expectEqual(2, images.len);
    for (images) |image| {
        try std.testing.expect(image.owned and std.mem.startsWith(u8, image.elf, "\x7fELF"));
        try std.testing.expect(std.mem.indexOf(u8, image.elf, "/s.h") == null);
    }
    try paths.check(a, fatbin, root);
    const obj = try rodata("pad\x00", fatbin, "\x00tail");
    defer a.free(obj);
    try std.testing.expect(std.mem.indexOf(u8, obj, salt) != null);
    try paths.check(a, obj, root);
    // The same ciphertext stored as a plain (non-zstd) blob outside a container stays refused.
    const loose = try rodata("", frame, "");
    defer a.free(loose);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, loose, root));
}

test "release paths: zstd cubin exemption still refuses decoded leaks, explicit paths and build roots" {
    // (a) Decoded ELF spells the heuristic path or carries the build root.
    const leaky = try saltedFrame('h', 0);
    defer a.free(leaky);
    const decoded_leak = try fatbinOf(&.{leaky});
    defer a.free(decoded_leak);
    try std.testing.expect(std.mem.indexOf(u8, decoded_leak, salt) != null);
    try expectBoth(error.PrivateBuildPath, decoded_leak);
    const clean = try saltedFrame(0, 0);
    defer a.free(clean);
    const mixed = try fatbinOf(&.{ clean, leaky });
    defer a.free(mixed);
    try expectBoth(error.PrivateBuildPath, mixed);
    // An RLE 't' completes the root only after decoding.
    const rooted_elf = try crafted("\x00/opt/private-build-roo", "\x0a\x00\x00", "t", 1, 0);
    defer a.free(rooted_elf);
    const rooted = try fatbinOf(&.{ clean, rooted_elf });
    defer a.free(rooted);
    try std.testing.expect(std.mem.indexOf(u8, rooted, root) == null);
    try expectBoth(error.PrivateBuildPath, rooted);
    // (b) Ciphertext alone spells an explicit private path or the build root; decoded ELFs stay clean.
    var zeros: [941]u8 = @splat(0);
    const ci = try crafted("\x00/__w/", "h\x1d\x00", &zeros, zeros.len, 0);
    defer a.free(ci);
    // "t\x00\x00" heads a 14-byte compressed block: raw-literals header 0x60, 12 zero literals, zero sequences.
    const block_root = try crafted("\x00/opt/private-build-roo", "t\x00\x00", "\x60\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00", 12, 0);
    defer a.free(block_root);
    for ([_][]const u8{ ci, block_root }) |frame| {
        const fatbin = try fatbinOf(&.{ clean, frame });
        defer a.free(fatbin);
        const images = try cubin.images(a, fatbin);
        defer cubin.freeImages(a, images);
        for (images) |image| {
            try std.testing.expect(std.mem.indexOf(u8, image.elf, root) == null);
            try std.testing.expect(std.mem.indexOf(u8, image.elf, "/__w/h") == null);
        }
        try std.testing.expect(std.mem.indexOf(u8, fatbin, root) != null or std.mem.indexOf(u8, fatbin, "/__w/h\x1d") != null);
        try expectBoth(error.PrivateBuildPath, fatbin);
    }
}

test "release paths: zstd cubin exemption covers only the exact payload span" {
    const frame = try saltedFrame(0, 0);
    defer a.free(frame);
    const fatbin = try fatbinOf(&.{frame});
    defer a.free(fatbin);
    // (c) Fatbin entry header bytes outside the payload.
    const header = try a.dupe(u8, fatbin);
    defer a.free(header);
    @memcpy(header[66..][0..salt.len], salt);
    try expectBoth(error.PrivateBuildPath, header);
    // ELF rodata before or after the container, outside the payload.
    for ([_][2][]const u8{ .{ salt, "" }, .{ "", salt } }) |around| {
        const obj = try rodata(around[0], fatbin, around[1]);
        defer a.free(obj);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
    }
    // A candidate that starts in the payload and ends in rodata crosses the span boundary.
    const slash = try saltedFrame(0, '/');
    defer a.free(slash);
    const crossing = try fatbinOf(&.{slash});
    defer a.free(crossing);
    const inside = try rodata("", crossing, "\x1d");
    defer a.free(inside);
    try paths.check(a, inside, root);
    const across = try rodata("", crossing, "s.h\x1d");
    defer a.free(across);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, across, root));
    // An uncompressed cubin beside a validated zstd payload is never exempted.
    const plain = try base_test.elfWithSections(&.{.{ .kind = 1, .flags = 2, .data = salt }});
    defer a.free(plain);
    const with_plain = try fatbinOf(&.{ frame, plain });
    defer a.free(with_plain);
    try expectBoth(error.PrivateBuildPath, with_plain);
}

test "release paths: malformed salted zstd cubin payloads fail closed before any exemption" {
    const frame = try saltedFrame(0, 0);
    defer a.free(frame);
    // (d) Unterminated frame, a wrong checksum and trailing ciphertext garbage.
    const open = try a.dupe(u8, frame);
    defer a.free(open);
    open[open.len - 4] = 0x08;
    const checked = try std.mem.concat(a, u8, &.{ frame, "\xde\xad\xbe\xef" });
    defer a.free(checked);
    checked[4] |= 4;
    const trailing = try std.mem.concat(a, u8, &.{ frame, "\x01" });
    defer a.free(trailing);
    for ([_][]const u8{ open, checked, trailing }) |bad| {
        try std.testing.expect(std.mem.indexOf(u8, bad, salt) != null);
        const fatbin = try fatbinOf(&.{ frame, bad });
        defer a.free(fatbin);
        try expectBoth(error.BadZstdFatbin, fatbin);
    }
}
