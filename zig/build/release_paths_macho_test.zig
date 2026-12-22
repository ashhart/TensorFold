//! Thin Mach-O 64-bit little-endian code-section exemption tests for release_paths.
const std = @import("std");
const paths = @import("release_paths.zig");
const a = std.testing.allocator;
const root = "/opt/private-build-root";

const SecSpec = struct {
    sectname: []const u8 = "__text",
    segname: []const u8 = "__TEXT",
    offset: u32,
    size: u64,
    flags: u32,
    data: []const u8 = "",
};
const SegSpec = struct {
    name: []const u8 = "__TEXT",
    fileoff: u64 = 0,
    filesize: u64,
    maxprot: u32 = 5,
    initprot: u32 = 5,
    sections: []const SecSpec,
};
const SigSpec = struct { off: u32, len: u32 };

fn cmdsSize(segs: []const SegSpec, has_sig: bool) usize {
    var total: usize = if (has_sig) 16 else 0;
    for (segs) |seg| total += 72 + 80 * seg.sections.len;
    return total;
}
fn putName(dst: []u8, name: []const u8) void {
    @memset(dst, 0);
    const n = @min(dst.len, name.len);
    @memcpy(dst[0..n], name[0..n]);
}
fn buildMachO(total_len: usize, segs: []const SegSpec, sig: ?SigSpec) ![]u8 {
    const bytes = try a.alloc(u8, total_len);
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], 0xfeedfacf, .little);
    std.mem.writeInt(u32, bytes[4..8], 0x0100000c, .little);
    std.mem.writeInt(u32, bytes[12..16], 2, .little);
    std.mem.writeInt(u32, bytes[16..20], @intCast(segs.len + @intFromBool(sig != null)), .little);
    std.mem.writeInt(u32, bytes[20..24], @intCast(cmdsSize(segs, sig != null)), .little);
    var at: usize = 32;
    for (segs) |seg| {
        std.mem.writeInt(u32, bytes[at..][0..4], 0x19, .little);
        std.mem.writeInt(u32, bytes[at + 4 ..][0..4], @intCast(72 + 80 * seg.sections.len), .little);
        putName(bytes[at + 8 ..][0..16], seg.name);
        std.mem.writeInt(u64, bytes[at + 40 ..][0..8], seg.fileoff, .little);
        std.mem.writeInt(u64, bytes[at + 48 ..][0..8], seg.filesize, .little);
        std.mem.writeInt(u32, bytes[at + 56 ..][0..4], seg.maxprot, .little);
        std.mem.writeInt(u32, bytes[at + 60 ..][0..4], seg.initprot, .little);
        std.mem.writeInt(u32, bytes[at + 64 ..][0..4], @intCast(seg.sections.len), .little);
        for (seg.sections, 0..) |sec, i| {
            const sh = at + 72 + i * 80;
            putName(bytes[sh..][0..16], sec.sectname);
            putName(bytes[sh + 16 ..][0..16], sec.segname);
            std.mem.writeInt(u64, bytes[sh + 40 ..][0..8], sec.size, .little);
            std.mem.writeInt(u32, bytes[sh + 48 ..][0..4], sec.offset, .little);
            std.mem.writeInt(u32, bytes[sh + 64 ..][0..4], sec.flags, .little);
            if (sec.data.len > 0) {
                const off: usize = sec.offset;
                if (off + sec.data.len > bytes.len) return error.BadSpec;
                @memcpy(bytes[off..][0..sec.data.len], sec.data);
            }
        }
        at += 72 + 80 * seg.sections.len;
    }
    if (sig) |s| {
        std.mem.writeInt(u32, bytes[at..][0..4], 0x1d, .little);
        std.mem.writeInt(u32, bytes[at + 4 ..][0..4], 16, .little);
        std.mem.writeInt(u32, bytes[at + 8 ..][0..4], s.off, .little);
        std.mem.writeInt(u32, bytes[at + 12 ..][0..4], s.len, .little);
    }
    return bytes;
}

const Edit = struct { at: usize, value: u32 };
fn patched(template: []const u8, edits: []const Edit) ![]u8 {
    const bytes = try a.dupe(u8, template);
    for (edits) |edit| std.mem.writeInt(u32, bytes[edit.at..][0..4], edit.value, .little);
    return bytes;
}

test "release paths: thin Mach-O pure-instruction code exempts noise but never explicit paths or roots" {
    const segs = [_]SegSpec{.{
        .fileoff = 0,
        .filesize = 2048,
        .maxprot = 5,
        .initprot = 5,
        .sections = &.{.{ .offset = 1024, .size = 512, .flags = 0x8000_0000, .data = "\x00\\@y.H\x00C:\\a\\b\x00" }},
    }};
    const clean = try buildMachO(2048, &segs, null);
    defer a.free(clean);
    try paths.check(a, clean, root);

    for ([_][]const u8{ "/Users" ++ "/alice/repo", "/zig/src/foo.zig", root }) |leak| {
        const bytes = try buildMachO(2048, &segs, null);
        defer a.free(bytes);
        @memset(bytes[1024..1536], 0);
        @memcpy(bytes[1024..][0..leak.len], leak);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
        const wide = try std.unicode.utf8ToUtf16LeAlloc(a, leak);
        defer a.free(wide);
        @memset(bytes[1024..1536], 0);
        const wide_bytes = std.mem.sliceAsBytes(wide);
        @memcpy(bytes[1024..][0..wide_bytes.len], wide_bytes);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
    }
}

test "release paths: Mach-O data, cstring, writable and non-executable segments never exempt noise" {
    const noise = "\x00\\@y.H\x00/a/b.h\x00";
    const cases = [_]struct { initprot: u32, maxprot: u32, flags: u32, sectname: []const u8 }{
        .{ .initprot = 5, .maxprot = 5, .flags = 0x2, .sectname = "__cstring" },
        .{ .initprot = 3, .maxprot = 3, .flags = 0x0, .sectname = "__data" },
        .{ .initprot = 5, .maxprot = 5, .flags = 0x0, .sectname = "__const" },
        .{ .initprot = 7, .maxprot = 7, .flags = 0x8000_0000, .sectname = "__text" },
        .{ .initprot = 5, .maxprot = 7, .flags = 0x8000_0000, .sectname = "__text" },
        .{ .initprot = 1, .maxprot = 1, .flags = 0x8000_0000, .sectname = "__text" },
    };
    for (cases) |c| {
        const segs = [_]SegSpec{.{
            .fileoff = 0,
            .filesize = 2048,
            .maxprot = c.maxprot,
            .initprot = c.initprot,
            .sections = &.{.{ .sectname = c.sectname, .offset = 1024, .size = 512, .flags = c.flags, .data = noise }},
        }};
        const bytes = try buildMachO(2048, &segs, null);
        defer a.free(bytes);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
    }
}

test "release paths: Mach-O code sections and code signature combine in sorted order" {
    const sig_noise = "\x00(/e.C\x1f\x00";
    const segs = [_]SegSpec{.{
        .fileoff = 0,
        .filesize = 2048,
        .maxprot = 5,
        .initprot = 5,
        .sections = &.{
            .{ .sectname = "__stubs", .offset = 1536, .size = 256, .flags = 0x8000_0400, .data = "\x00C:\\a\\b\x00" },
            .{ .sectname = "__text", .offset = 1024, .size = 256, .flags = 0x8000_0000, .data = "\x00\\@y.H\x00" },
        },
    }};
    const bytes = try buildMachO(2048, &segs, .{ .off = 512, .len = 128 });
    defer a.free(bytes);
    @memcpy(bytes[528..][0..sig_noise.len], sig_noise);
    try paths.check(a, bytes, root);
    @memcpy(bytes[768..][0..sig_noise.len], sig_noise);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
}

test "release paths: every independently reported malformed Mach-O fixture fails closed" {
    const leak = "\x00/audit/private.h\x00";
    const leak_at = 1056;
    const text = [_]SegSpec{.{
        .fileoff = 0,
        .filesize = 2048,
        .maxprot = 5,
        .initprot = 5,
        .sections = &.{.{ .offset = leak_at, .size = 256, .flags = 0x8000_0000, .data = leak }},
    }};
    const base = try buildMachO(2048, &text, null);
    defer a.free(base);
    try paths.check(a, base, root);
    // Each expectation proves the planted /audit/private.h reaches the heuristic scanner untouched.
    const cases = [_]struct { name: []const u8, bytes: []const u8, edits: []const Edit }{
        .{ .name = "S_CSTRING_LITERALS with PURE_INSTRUCTIONS", .bytes = base, .edits = &.{.{ .at = 32 + 72 + 64, .value = 0x8000_0002 }} },
        .{ .name = "S_4BYTE_LITERALS with PURE_INSTRUCTIONS", .bytes = base, .edits = &.{.{ .at = 32 + 72 + 64, .value = 0x8000_0003 }} },
        .{ .name = "initprot outside maxprot", .bytes = base, .edits = &.{.{ .at = 32 + 56, .value = 1 }} },
        .{ .name = "unknown protection bit", .bytes = base, .edits = &.{.{ .at = 32 + 56, .value = 0x8000_0005 }} },
        .{ .name = "zero cputype", .bytes = base, .edits = &.{.{ .at = 4, .value = 0 }} },
        .{ .name = "zero filetype", .bytes = base, .edits = &.{.{ .at = 12, .value = 0 }} },
        .{ .name = "nine-byte unknown command", .bytes = base, .edits = &.{ .{ .at = 16, .value = 2 }, .{ .at = 20, .value = 161 }, .{ .at = 184, .value = 0x777 }, .{ .at = 188, .value = 9 } } },
    };
    for (cases) |case| {
        const bytes = try patched(case.bytes, case.edits);
        defer a.free(bytes);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
        @memset(bytes[leak_at..][0..leak.len], 0);
        try paths.check(a, bytes, root);
    }
    const sealed = try buildMachO(2048, &text, .{ .off = 1536, .len = 256 });
    defer a.free(sealed);
    try paths.check(a, sealed, root);
    const seventeen = try patched(sealed, &.{ .{ .at = 20, .value = 169 }, .{ .at = 188, .value = 17 } });
    defer a.free(seventeen);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, seventeen, root));
    @memset(seventeen[leak_at..][0..leak.len], 0);
    try paths.check(a, seventeen, root);
}

test "release paths: file-backed segment aliases and non-regular code kinds never exempt" {
    const leak = "\x00/audit/private.h\x00";
    const aliased = struct {
        fn build(prot: u32) ![]u8 {
            return buildMachO(2048, &.{
                .{ .fileoff = 0, .filesize = 2048, .maxprot = 5, .initprot = 5, .sections = &.{.{ .offset = 1056, .size = 256, .flags = 0x8000_0000, .data = leak }} },
                .{ .name = "__DATA", .fileoff = 1056, .filesize = 256, .maxprot = prot, .initprot = prot, .sections = &.{} },
            }, null);
        }
    }.build;
    for ([_]u32{ 3, 1 }) |prot| {
        const bytes = try aliased(prot);
        defer a.free(bytes);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
        @memset(bytes[1056..][0..leak.len], 0);
        try paths.check(a, bytes, root);
    }
    const kinds = [_]u32{ 0x8000_0002, 0x8000_0003 };
    for (kinds) |flags| {
        const bytes = try buildMachO(2048, &.{.{
            .fileoff = 0,
            .filesize = 2048,
            .sections = &.{.{ .offset = 1056, .size = 256, .flags = flags, .data = leak }},
        }}, null);
        defer a.free(bytes);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
        @memset(bytes[1056..][0..leak.len], 0);
        try paths.check(a, bytes, root);
    }
    // Zero-section pagezero and a disjoint writable segment keep the exemption intact.
    const pagezero = [_]SegSpec{
        .{ .fileoff = 0, .filesize = 0, .maxprot = 0, .initprot = 0, .sections = &.{} },
        .{ .fileoff = 0, .filesize = 1312, .maxprot = 5, .initprot = 5, .sections = &.{.{ .offset = 1056, .size = 256, .flags = 0x8000_0000, .data = leak }} },
        .{ .name = "__DATA", .fileoff = 1312, .filesize = 736, .maxprot = 3, .initprot = 3, .sections = &.{} },
    };
    const valid = try buildMachO(2048, &pagezero, null);
    defer a.free(valid);
    try paths.check(a, valid, root);
}

test "release paths: malformed thin Mach-O layouts grant no exemptions" {
    const noise = "\x00\\@y.H\x00";
    const segs = [_]SegSpec{.{
        .fileoff = 0,
        .filesize = 2048,
        .maxprot = 5,
        .initprot = 5,
        .sections = &.{.{ .offset = 1024, .size = 256, .flags = 0x8000_0000, .data = noise }},
    }};
    const base = try buildMachO(2048, &segs, null);
    defer a.free(base);
    try paths.check(a, base, root);
    const edits = [_]struct { at: usize, width: usize, value: u64 }{
        .{ .at = 16, .width = 4, .value = 2 }, // ncmds exceeds command table
        .{ .at = 16, .width = 4, .value = 0 }, // ncmds leaves trailing command bytes
        .{ .at = 20, .width = 4, .value = 2048 }, // sizeofcmds exceeds the file
        .{ .at = 20, .width = 4, .value = 0 }, // sizeofcmds too small for ncmds
        .{ .at = 20, .width = 4, .value = 8 }, // sizeofcmds truncates the segment command
        .{ .at = 32 + 48, .width = 8, .value = 4096 }, // segment filesize out of bounds
        .{ .at = 32 + 40, .width = 8, .value = 2048 }, // segment fileoff out of bounds
        .{ .at = 32 + 64, .width = 4, .value = 0xffffffff }, // nsects does not fit cmdsize
        .{ .at = 36, .width = 4, .value = 4 }, // cmdsize below the header
        .{ .at = 36, .width = 4, .value = 160 }, // cmdsize beyond sizeofcmds
        .{ .at = 32 + 72 + 48, .width = 4, .value = 2000 }, // section offset out of bounds
        .{ .at = 32 + 72 + 48, .width = 4, .value = 32 }, // section overlaps the header
        .{ .at = 32 + 72 + 40, .width = 8, .value = 4096 }, // section size out of bounds
    };
    for (edits) |edit| {
        const bytes = try a.dupe(u8, base);
        defer a.free(bytes);
        switch (edit.width) {
            4 => std.mem.writeInt(u32, bytes[edit.at..][0..4], @intCast(edit.value), .little),
            8 => std.mem.writeInt(u64, bytes[edit.at..][0..8], edit.value, .little),
            else => unreachable,
        }
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes, root));
    }
    const overlap = try buildMachO(2048, &.{.{
        .fileoff = 0,
        .filesize = 2048,
        .maxprot = 5,
        .initprot = 5,
        .sections = &.{
            .{ .offset = 1024, .size = 256, .flags = 0x8000_0000, .data = noise },
            .{ .offset = 1024, .size = 256, .flags = 0x8000_0000 },
        },
    }}, null);
    defer a.free(overlap);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, overlap, root));

    var tiny: [24]u8 = @splat(0);
    std.mem.writeInt(u32, tiny[0..4], 0xfeedfacf, .little);
    @memcpy(tiny[8..][0..noise.len], noise);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &tiny, root));
    var clean_tiny: [24]u8 = @splat(0);
    std.mem.writeInt(u32, clean_tiny[0..4], 0xfeedfacf, .little);
    try paths.check(a, &clean_tiny, root);
}
