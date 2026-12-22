//! Planted source paths must fail even inside compressed CUDA payloads.
const std = @import("std");
const paths = @import("release_paths.zig");
const dispatch_mod = @import("release_paths_dispatch.zig");
const walk = @import("release_paths_walk.zig");
const cubin = @import("contract").cubin;
const a = std.testing.allocator;
const root = "/opt/private-build-root";
test "release paths: an unknown entry kind is lstat'd and dispatched, a failed lstat refuses" {
    var dummy: u8 = 0;
    const ctx = @as(*anyopaque, &dummy);
    try std.testing.expectEqual(dispatch_mod.Decision.file, dispatch_mod.dispatch(.unknown, ctx, fileKind));
    try std.testing.expectEqual(dispatch_mod.Decision.sym_link, dispatch_mod.dispatch(.unknown, ctx, symLinkKind));
    try std.testing.expectEqual(dispatch_mod.Decision.refuse, dispatch_mod.dispatch(.unknown, ctx, failKind));
    try std.testing.expectEqual(dispatch_mod.Decision.file, dispatch_mod.dispatch(.file, ctx, failKind));
    try std.testing.expectEqual(dispatch_mod.Decision.directory, dispatch_mod.dispatch(.directory, ctx, failKind));
    try std.testing.expectEqual(dispatch_mod.Decision.sym_link, dispatch_mod.dispatch(.sym_link, ctx, failKind));
}
fn fileKind(ctx: *anyopaque) ?std.Io.File.Kind {
    _ = ctx;
    return .file;
}
fn symLinkKind(ctx: *anyopaque) ?std.Io.File.Kind {
    _ = ctx;
    return .sym_link;
}
fn failKind(ctx: *anyopaque) ?std.Io.File.Kind {
    _ = ctx;
    return null;
}

test "release paths: a release tree refuses a symlink to a file, a directory, a dangling target, and a symlink root" {
    const io = std.testing.io;
    // A nested file symlink; its first creation probes support, so unsupported platforms skip this test.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDir(io, "bin", .default_dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "bin/real.bin", .data = "clean" });
        // The target resolves from the link folder: real.bin is the regular bin/real.bin file; assert its kind.
        const target = try tmp.dir.statFile(io, "bin/real.bin", .{ .follow_symlinks = false });
        try std.testing.expectEqual(std.Io.File.Kind.file, target.kind);
        tmp.dir.symLink(io, "real.bin", "bin/link.bin", .{}) catch return error.SkipZigTest;
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        try std.testing.expect(walk.checkTreeDir(io, a, root, dir));
    }
    // A nested symlink to a directory; the target resolves from the link folder, so ../realdir points at realdir.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDir(io, "realdir", .default_dir);
        try tmp.dir.createDir(io, "sub", .default_dir);
        const target = try tmp.dir.statFile(io, "realdir", .{ .follow_symlinks = false });
        try std.testing.expectEqual(std.Io.File.Kind.directory, target.kind);
        try tmp.dir.symLink(io, "../realdir", "sub/linkdir", .{ .is_directory = true });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        try std.testing.expect(walk.checkTreeDir(io, a, root, dir));
    }
    // A dangling symlink.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDir(io, "sub", .default_dir);
        try tmp.dir.symLink(io, "does-not-exist", "sub/dangling", .{});
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        try std.testing.expect(walk.checkTreeDir(io, a, root, dir));
    }
    // A symlink given as the tree root.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDir(io, "stagedir", .default_dir);
        try tmp.dir.symLink(io, "stagedir", "rootlink", .{ .is_directory = true });
        const tmp_path = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(tmp_path);
        const link = try std.fs.path.join(a, &.{ tmp_path, "rootlink" });
        defer a.free(link);
        try std.testing.expect(walk.checkTreeDir(io, a, root, link));
    }
}

test "release paths: address-table object-extension words are not paths in raw or UTF16LE bytes" {
    const rows = [_][16]u8{
        .{ 0x5c, 0x2e, 0x6f, 0x00, 0xe0, 0x48, 0x06, 0x03, 0x70, 0x2e, 0x6f, 0x00, 0x10, 0x49, 0x06, 0x03 },
        .{ 0x5c, 0x2e, 0x6f, 0x00, 0x01, 0x00, 0x00, 0x00, 0x48, 0x2e, 0x6f, 0x00, 0x01, 0x00, 0x00, 0x00 },
    };
    for (rows) |row| {
        for (0..2) |alignment| {
            var bytes: [33]u8 = @splat(0);
            @memcpy(bytes[alignment..][0..row.len], &row);
            try paths.check(a, bytes[0 .. alignment + row.len], root);
            for (row, 0..) |byte, i| std.mem.writeInt(u16, bytes[alignment + 2 * i ..][0..2], byte, .little);
            try paths.check(a, bytes[0 .. alignment + 2 * row.len], root);
        }
    }
}

test "release paths: an extension needs a filename but named object and source paths still refuse" {
    for ([_][]const u8{ "\\.o", "/.o", "\\.c", "/.h", "/x/.o" }) |text|
        try paths.check(a, text, root);
    for ([_][]const u8{ "\\a.o", "/x/a.o", "C:\\main.cu" }) |text| {
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, text, root));
        const wide = try std.unicode.utf8ToUtf16LeAlloc(a, text);
        defer a.free(wide);
        for (0..2) |alignment| {
            var bytes: std.ArrayList(u8) = .empty;
            defer bytes.deinit(a);
            if (alignment == 1) try bytes.append(a, 0);
            try bytes.appendSlice(a, std.mem.sliceAsBytes(wide));
            try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes.items, root));
        }
    }
}

test "release paths: build roots and absolute source paths refuse without rejecting runtime paths or URLs" {
    for ([_][]const u8{ "/opt/private-build-root/data.bin", "/home/sample/repo/zig/kernels/cuda/part", "/some/location/source.cu", "D:\\work\\source.cuh", "/ci/zig-cache/o/hash/object" }) |text|
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, text, root));
    for ([_][]const u8{ "/dev/urandom", "/proc/self/maps", "/v1/chat/completions", "https://example.org/repo/zig/src/main.zig", "zig/kernels/cuda/part.cu", "\x00T:\\B\xa9\xe0\x00" }) |text|
        try paths.check(a, text, root);
}

test "release paths: UTF16 roots and foreign home paths refuse at either byte alignment" {
    for ([_][]const u8{ "/opt/例/private/data.bin", "/home/sample/source.cu" }) |text| {
        const wide = try std.unicode.utf8ToUtf16LeAlloc(a, text);
        defer a.free(wide);
        for (0..2) |_| {
            var bytes: std.ArrayList(u8) = .empty;
            defer bytes.deinit(a);
            try bytes.append(a, 0xff);
            try bytes.appendSlice(a, std.mem.sliceAsBytes(wide));
            try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes.items, "/opt/例/private"));
            for (wide) |*unit| unit.* = @byteSwap(unit.*);
        }
    }
}
fn elf(text: []const u8) ![]u8 {
    const bytes = try a.alloc(u8, 64 + text.len);
    @memset(bytes, 0);
    @memcpy(bytes[0..4], "\x7fELF");
    bytes[4] = 2;
    bytes[5] = 1;
    @memcpy(bytes[64..], text);
    return bytes;
}
fn compressedFatbin(text: []const u8) ![]u8 {
    const plain = try elf(text);
    defer a.free(plain);
    return compressedElfFatbin(plain);
}
pub fn compressedElfFatbin(plain: []const u8) ![]u8 {
    var frame: std.ArrayList(u8) = .empty;
    defer frame.deinit(a);
    try frame.appendSlice(a, "\x28\xb5\x2f\xfd\xa0");
    var length: [4]u8 = undefined;
    std.mem.writeInt(u32, &length, @intCast(plain.len), .little);
    try frame.appendSlice(a, &length);
    for (plain, 0..) |byte, i| {
        var head: [3]u8 = undefined;
        std.mem.writeInt(u24, &head, 8 | @as(u24, @intFromBool(i + 1 == plain.len)), .little);
        try frame.appendSlice(a, &head);
        try frame.append(a, byte);
    }
    const bytes = try a.alloc(u8, 80 + frame.items.len);
    @memset(bytes, 0);
    std.mem.writeInt(u32, bytes[0..4], 0xba55ed50, .little);
    std.mem.writeInt(u16, bytes[4..6], 1, .little);
    std.mem.writeInt(u16, bytes[6..8], 16, .little);
    std.mem.writeInt(u64, bytes[8..16], bytes.len - 16, .little);
    std.mem.writeInt(u16, bytes[16..18], 2, .little);
    std.mem.writeInt(u32, bytes[20..24], 64, .little);
    std.mem.writeInt(u64, bytes[24..32], frame.items.len, .little);
    std.mem.writeInt(u32, bytes[44..48], 121, .little);
    @memcpy(bytes[80..], frame.items);
    return bytes;
}

test "release paths: compressed CUDA images are inspected standalone and inside the packaged executable" {
    const bad = try compressedFatbin("/opt/private-build-root/zig/kernels/cuda/unit.cu");
    defer a.free(bad);
    try std.testing.expect(std.mem.indexOf(u8, bad, root) == null);
    const refusal = if (@hasDecl(cubin, "freeImages")) error.PrivateBuildPath else error.UnsupportedImageEncoding;
    try std.testing.expectError(refusal, paths.check(a, bad, root));
    var binary: std.ArrayList(u8) = .empty;
    defer binary.deinit(a);
    const head = try elf("");
    defer a.free(head);
    try binary.appendSlice(a, head);
    try binary.appendSlice(a, bad);
    try std.testing.expectError(refusal, paths.check(a, binary.items, root));
    const clean = try compressedFatbin("zig/kernels/cuda/unit.cu");
    defer a.free(clean);
    if (@hasDecl(cubin, "freeImages")) try paths.check(a, clean, root) else try std.testing.expectError(error.UnsupportedImageEncoding, paths.check(a, clean, root));
}

test "release paths: malformed containers and unauditable compressed ELF sections fail closed" {
    var bad: [16]u8 = @splat(0);
    @memcpy(bad[0..4], "\x50\xed\x55\xba");
    try std.testing.expectError(error.BadFatbin, paths.check(a, &bad, root));
    const object = try elf(&@as([64]u8, @splat(0)));
    defer a.free(object);
    std.mem.writeInt(u64, object[40..48], 64, .little);
    std.mem.writeInt(u16, object[58..60], 64, .little);
    std.mem.writeInt(u16, object[60..62], 1, .little);
    std.mem.writeInt(u64, object[72..80], 0x800, .little);
    try std.testing.expectError(error.UnsupportedCompressedSection, paths.check(a, object, root));
}
fn stringTableElf(text: []const u8) ![]u8 {
    const names = "\x00.shstrtab\x00.strtab\x00";
    const names_at = 64;
    const text_at = names_at + names.len;
    const table_at = std.mem.alignForward(usize, text_at + text.len + 2, 8);
    const bytes = try a.alloc(u8, table_at + 3 * 64);
    @memset(bytes, 0);
    @memcpy(bytes[0..4], "\x7fELF");
    bytes[4] = 2;
    bytes[5] = 1;
    bytes[6] = 1;
    std.mem.writeInt(u16, bytes[16..18], 1, .little);
    std.mem.writeInt(u16, bytes[18..20], 190, .little);
    std.mem.writeInt(u32, bytes[20..24], 1, .little);
    std.mem.writeInt(u16, bytes[52..54], 64, .little);
    std.mem.writeInt(u64, bytes[40..48], table_at, .little);
    std.mem.writeInt(u16, bytes[58..60], 64, .little);
    std.mem.writeInt(u16, bytes[60..62], 3, .little);
    std.mem.writeInt(u16, bytes[62..64], 1, .little);
    @memcpy(bytes[names_at..][0..names.len], names);
    @memcpy(bytes[text_at + 1 ..][0..text.len], text);
    for ([_]usize{ 1, 2 }, [_]usize{ 1, 11 }, [_]usize{ names_at, text_at }, [_]usize{ names.len, text.len + 2 }) |index, name, offset, size| {
        const h = table_at + index * 64;
        std.mem.writeInt(u32, bytes[h..][0..4], @intCast(name), .little);
        std.mem.writeInt(u32, bytes[h + 4 ..][0..4], 3, .little);
        std.mem.writeInt(u64, bytes[h + 24 ..][0..8], offset, .little);
        std.mem.writeInt(u64, bytes[h + 32 ..][0..8], size, .little);
    }
    return bytes;
}

test "release paths: short drive-like machine-code bytes are not a text path" {
    const noise = "\x01r:\\&\x02";
    try paths.check(a, noise, root);
    const container = try compressedFatbin(noise);
    defer a.free(container);
    if (@hasDecl(cubin, "freeImages")) try paths.check(a, container, root) else try std.testing.expectError(error.UnsupportedImageEncoding, paths.check(a, container, root));
}

test "release paths: Windows source paths in ELF string tables still refuse" {
    const clean = try stringTableElf("relative/source.cu");
    defer a.free(clean);
    try paths.check(a, clean, root);
    const object = try stringTableElf("C:\\Users\\x\\build\\y.cu");
    defer a.free(object);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, object, root));
    for ([_][]const u8{ "C:\\Users\\x", "C:/ci/workspace/unit.cubin" }) |text|
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, text, root));
}

test "release paths: single-component drive source paths fall through in raw ELF and UTF16 text" {
    for ([_][]const u8{ "C:\\main.cu", "C:/main.cu", "D:\\private.h", "E:/source.zig" }) |text| {
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, text, root));
        const object = try stringTableElf(text);
        defer a.free(object);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, object, root));
        const wide = try std.unicode.utf8ToUtf16LeAlloc(a, text);
        defer a.free(wide);
        for (0..2) |_| {
            for (0..2) |alignment| {
                var bytes: std.ArrayList(u8) = .empty;
                defer bytes.deinit(a);
                if (alignment == 1) try bytes.append(a, 0xff);
                try bytes.appendSlice(a, std.mem.sliceAsBytes(wide));
                try std.testing.expectError(error.PrivateBuildPath, paths.check(a, bytes.items, root));
            }
            for (wide) |*unit| unit.* = @byteSwap(unit.*);
        }
    }
}

test "release paths: relative root text cannot classify instruction bytes as a private path" {
    const noise = "\x01./.\x02";
    try paths.check(a, noise, "./.");
    const container = try compressedFatbin(noise);
    defer a.free(container);
    try paths.check(a, container, "./.");
    const wide = try std.unicode.utf8ToUtf16LeAlloc(a, "./.");
    defer a.free(wide);
    for (0..2) |_| {
        for (0..2) |alignment| {
            var bytes: std.ArrayList(u8) = .empty;
            defer bytes.deinit(a);
            if (alignment == 1) try bytes.append(a, 0xff);
            try bytes.appendSlice(a, std.mem.sliceAsBytes(wide));
            try paths.check(a, bytes.items, "./.");
        }
        for (wide) |*unit| unit.* = @byteSwap(unit.*);
    }
}

test "release paths: a named absolute build root still refuses in an ELF string table" {
    const object = try stringTableElf(root ++ "/assets/data.bin");
    defer a.free(object);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, object, root));
}

test "release paths: a bare root has no named build directory text" {
    for ([_][]const u8{ "//", "C:\\", "/." }, [_][]const u8{ "\x01//\x02", "\x01C:\\&\x02", "\x01/.\x02" }) |base, noise|
        try paths.check(a, noise, base);
}
fn machO(comptime n: usize, sig_off: u32, sig_len: u32) [n]u8 {
    var bytes: [n]u8 = @splat(0);
    bytes[0..16].* = [16]u8{ 0xcf, 0xfa, 0xed, 0xfe, 0x0c, 0x00, 0x00, 0x01, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00 }; // magic, cputype, cpusubtype, filetype
    std.mem.writeInt(u32, bytes[16..20], 1, .little);
    std.mem.writeInt(u32, bytes[20..24], 16, .little);
    std.mem.writeInt(u32, bytes[32..36], 0x1d, .little);
    std.mem.writeInt(u32, bytes[36..40], 16, .little);
    std.mem.writeInt(u32, bytes[40..44], sig_off, .little);
    std.mem.writeInt(u32, bytes[44..48], sig_len, .little);
    return bytes;
}

test "release paths: a Mach-O code signature's hash bytes skip the path heuristic, but not the build root" {
    const word = "(/e.C\x1f";
    var signed = machO(256, 128, 64);
    @memcpy(signed[160..][0..word.len], word);
    try paths.check(a, &signed, root);
    var outside = machO(256, 128, 64);
    @memcpy(outside[80..][0..word.len], word);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &outside, root));
    var after = machO(256, 128, 64);
    @memcpy(after[200..][0..word.len], word);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &after, root));
    var rooted = machO(256, 128, 64);
    @memcpy(rooted[140..][0..root.len], root);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &rooted, root));
    const wide = try std.unicode.utf8ToUtf16LeAlloc(a, root);
    defer a.free(wide);
    for (0..2) |_| {
        var wide_sig = machO(256, 128, 96);
        @memcpy(wide_sig[129..][0..std.mem.sliceAsBytes(wide).len], std.mem.sliceAsBytes(wide));
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &wide_sig, root));
        for (wide) |*unit| unit.* = @byteSwap(unit.*);
    }
    var plain: [256]u8 = @splat(0);
    @memcpy(plain[160..][0..word.len], word);
    try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &plain, root));
}
pub const SectionSpec = struct { kind: u32, flags: u64, data: []const u8 };
pub fn elfWithSections(specs: []const SectionSpec) ![]u8 {
    const names = "\x00.shstrtab\x00.sec\x00";
    var cursor: usize = 64;
    const names_at = cursor;
    cursor += names.len;
    const offsets = try a.alloc(usize, specs.len);
    defer a.free(offsets);
    for (specs, 0..) |spec, i| {
        offsets[i] = cursor;
        cursor += spec.data.len;
    }
    const table_at = std.mem.alignForward(usize, cursor, 8);
    const count = 2 + specs.len;
    const bytes = try a.alloc(u8, table_at + count * 64);
    @memset(bytes, 0);
    @memcpy(bytes[0..4], "\x7fELF");
    bytes[4] = 2;
    bytes[5] = 1;
    bytes[6] = 1;
    std.mem.writeInt(u16, bytes[16..18], 3, .little);
    std.mem.writeInt(u16, bytes[18..20], 183, .little);
    std.mem.writeInt(u32, bytes[20..24], 1, .little);
    std.mem.writeInt(u64, bytes[40..48], table_at, .little);
    std.mem.writeInt(u16, bytes[52..54], 64, .little);
    std.mem.writeInt(u16, bytes[58..60], 64, .little);
    std.mem.writeInt(u16, bytes[60..62], @intCast(count), .little);
    std.mem.writeInt(u16, bytes[62..64], 1, .little);
    @memcpy(bytes[names_at..][0..names.len], names);
    const shstr = table_at + 64;
    std.mem.writeInt(u32, bytes[shstr..][0..4], 1, .little);
    std.mem.writeInt(u32, bytes[shstr + 4 ..][0..4], 3, .little);
    std.mem.writeInt(u64, bytes[shstr + 24 ..][0..8], names_at, .little);
    std.mem.writeInt(u64, bytes[shstr + 32 ..][0..8], names.len, .little);
    for (specs, 0..) |spec, i| {
        @memcpy(bytes[offsets[i]..][0..spec.data.len], spec.data);
        const h = table_at + (2 + i) * 64;
        std.mem.writeInt(u32, bytes[h..][0..4], 11, .little);
        std.mem.writeInt(u32, bytes[h + 4 ..][0..4], spec.kind, .little);
        std.mem.writeInt(u64, bytes[h + 8 ..][0..8], spec.flags, .little);
        std.mem.writeInt(u64, bytes[h + 24 ..][0..8], offsets[i], .little);
        std.mem.writeInt(u64, bytes[h + 32 ..][0..8], spec.data.len, .little);
    }
    return bytes;
}
fn encoded(text: []const u8, mode: usize) ![]u8 {
    if (mode == 0) return a.dupe(u8, text);
    const bytes = try a.alloc(u8, 2 * text.len);
    for (text, 0..) |c, i| {
        bytes[2 * i + @intFromBool(mode == 2)] = c;
        bytes[2 * i + @intFromBool(mode == 1)] = 0;
    }
    return bytes;
}
pub fn sectionHeader(bytes: []const u8, index: usize) usize {
    return @as(usize, @intCast(std.mem.readInt(u64, bytes[40..48], .little))) + 64 * index;
}
pub fn sectionExtent(bytes: []u8, h: usize, off: u64, len: u64) void {
    std.mem.writeInt(u64, bytes[h + 24 ..][0..8], off, .little);
    std.mem.writeInt(u64, bytes[h + 32 ..][0..8], len, .little);
}
fn expectBadElf(bytes: []const u8) !void {
    try std.testing.expectError(error.BadElf, paths.check(a, bytes, root));
    const container = try compressedElfFatbin(bytes);
    defer a.free(container);
    try std.testing.expectError(error.BadElf, paths.check(a, container, root));
}

test "release paths: only non-writable executable PROGBITS exempts complete heuristic candidates" {
    for ([_][]const u8{ "(/e.C\x1f", "X:\\a\\b\x00", "\x00/\x00\x01\x01.\x00c\x00\x00\x00", "\x00\x00/\x01\x01\x00.\x00c\x00\x00" }) |noise| {
        for ([_]u64{ 0x6, 0x2, 0x7 }) |flags| {
            const obj = try elfWithSections(&.{.{ .kind = 1, .flags = flags, .data = noise }});
            defer a.free(obj);
            if (flags == 0x6) {
                try paths.check(a, obj, root);
                const embedded = try compressedElfFatbin(obj);
                defer a.free(embedded);
                try std.testing.expectError(error.PrivateBuildPath, paths.check(a, embedded, root));
            } else try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
        }
        const obj = try elfWithSections(&.{.{ .kind = 3, .flags = 0x6, .data = noise }});
        defer a.free(obj);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
        const strtab = try stringTableElf(noise);
        defer a.free(strtab);
        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, strtab, root));
    }
}

test "release paths: ELF layouts validate every section in top-level and decoded images" {
    const base = try elfWithSections(&.{
        .{ .kind = 1, .flags = 0x6, .data = "clean code\x00" },
        .{ .kind = 1, .flags = 0x6, .data = "more code\x00" },
    });
    defer a.free(base);
    for (4..64) |len| try expectBadElf(base[0..len]);
    const table = sectionHeader(base, 0);
    for ([_]usize{ 1, 2, 3 }) |index| {
        for ([_][2]u64{ .{ base.len, 1 }, .{ std.math.maxInt(u64) - 2, 8 }, .{ 0, 1 }, .{ table, 16 } }) |bad| {
            const obj = try a.dupe(u8, base);
            defer a.free(obj);
            sectionExtent(obj, sectionHeader(obj, index), bad[0], bad[1]);
            if (index == 3) std.mem.writeInt(u64, obj[sectionHeader(obj, index) + 8 ..][0..8], 2, .little);
            try expectBadElf(obj);
        }
    }
    for ([_]u64{ 0, 1, 63, std.math.maxInt(u64) - 8 }) |at| {
        const obj = try a.dupe(u8, base);
        defer a.free(obj);
        std.mem.writeInt(u64, obj[40..48], at, .little);
        try expectBadElf(obj);
    }
    for ([_][3]u16{ .{ 63, 4, 1 }, .{ 64, 4, 4 }, .{ 65535, 4, 1 } }) |bad| {
        const obj = try a.dupe(u8, base);
        defer a.free(obj);
        for (bad, 0..) |value, i| std.mem.writeInt(u16, obj[58 + 2 * i ..][0..2], value, .little);
        try expectBadElf(obj);
    }
    const reordered = try a.dupe(u8, base);
    defer a.free(reordered);
    const first = base[sectionHeader(base, 2)..][0..64].*;
    @memcpy(reordered[sectionHeader(base, 2)..][0..64], base[sectionHeader(base, 3)..][0..64]);
    @memcpy(reordered[sectionHeader(base, 3)..][0..64], &first);
    try paths.check(a, reordered, root);
    for ([_]u64{ 2, 6 }) |flags| {
        const obj = try a.dupe(u8, base);
        defer a.free(obj);
        const h = sectionHeader(obj, 3);
        std.mem.writeInt(u64, obj[h + 8 ..][0..8], flags, .little);
        sectionExtent(obj, h, std.mem.readInt(u64, obj[sectionHeader(obj, 2) + 24 ..][0..8], .little) + 1, 3);
        try expectBadElf(obj);
    }
    for ([_]u32{ 0, 8, 1 }) |kind| {
        const obj = try a.dupe(u8, base);
        defer a.free(obj);
        const h = sectionHeader(obj, 3);
        std.mem.writeInt(u32, obj[h + 4 ..][0..4], kind, .little);
        sectionExtent(obj, h, std.math.maxInt(u64), if (kind == 1) 0 else std.math.maxInt(u64));
        try paths.check(a, obj, root);
    }
    for ([_]struct { count: u16 = 4, strings: u16 = 1, empty: bool = false, name: u32 = 0, kind: u32 = 1, first: u8 = 0, last: u8 = 0, bad: bool = true }{
        .{ .count = 0 },
        .{ .count = 0, .strings = 0, .bad = false },
        .{ .empty = true, .name = 1 },
        .{ .empty = true, .bad = false },
        .{ .empty = true, .kind = 0, .name = 1, .bad = false },
        .{ .first = 1 },
        .{ .last = 1 },
        .{ .strings = 0, .name = 1 },
        .{ .strings = 0, .bad = false },
        .{ .kind = 0, .name = std.math.maxInt(u32), .bad = false },
    }) |case| {
        const obj = try a.dupe(u8, base);
        defer a.free(obj);
        if (case.count == 0) @memset(obj[40..48], 0);
        for ([_]u16{ case.count, case.strings }, 0..) |value, i| std.mem.writeInt(u16, obj[60 + 2 * i ..][0..2], value, .little);
        if (case.empty) sectionExtent(obj, sectionHeader(obj, 1), 64, 0);
        for (1..4) |i| std.mem.writeInt(u32, obj[sectionHeader(obj, i)..][0..4], if (i == 2) case.name else 0, .little);
        std.mem.writeInt(u32, obj[sectionHeader(obj, 2) + 4 ..][0..4], case.kind, .little);
        obj[64] = case.first;
        obj[79] = case.last;
        const embedded = try compressedElfFatbin(obj);
        defer a.free(embedded);
        for ([_][]const u8{ obj, embedded }) |input| if (case.bad) try std.testing.expectError(error.BadElf, paths.check(a, input, root)) else try paths.check(a, input, root);
    }
}

test "release paths: whole-stream scanning preserves raw and wide boundaries and candidate spans" {
    for ([_][]const u8{ "/home/" ++ "example/file", "/ci/zig-cache/o/hash", "/ci/unit.c", "X:\\a\\b", root }) |leak| {
        for (0..3) |mode| {
            const text = try encoded(leak, mode);
            defer a.free(text);
            for (0..2) |alignment| {
                for (1..text.len) |split| {
                    for (0..3) |variant| {
                        const obj = try elfWithSections(&.{
                            .{ .kind = 1, .flags = 6, .data = &@as([128]u8, @splat(0)) },
                            .{ .kind = 1, .flags = 6, .data = &@as([128]u8, @splat(0)) },
                        });
                        defer a.free(obj);
                        const h = sectionHeader(obj, 2);
                        const off: usize = @intCast(std.mem.readInt(u64, obj[h + 24 ..][0..8], .little));
                        const start = off + 8 + alignment;
                        const pivot = start + split;
                        @memcpy(obj[start..][0..text.len], text);
                        sectionExtent(obj, h, if (variant == 0) pivot else off, if (variant == 0) off + 128 - pivot else pivot - off);
                        if (variant == 2) sectionExtent(obj, sectionHeader(obj, 3), pivot, off + 256 - pivot);
                        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
                        var signed = machO(512, if (variant == 0) @intCast(144 + alignment + split) else 128, if (variant == 0) @intCast(256 - alignment - split) else @intCast(16 + alignment + split));
                        @memcpy(signed[144 + alignment ..][0..text.len], text);
                        try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &signed, root));
                    }
                }
            }
        }
    }
}

test "release paths: private paths and build roots are rejected inside code and signatures" {
    for ([_][]const u8{
        "/users/" ++ "example/proj", "/home/" ++ "example/x",          "/root/project",           "/build/job",         "/workspace/job",        "/workspaces/job",
        "/__w/1/s/foo",              "/agent/_work/1/s/foo",           "/ci/zig/src/file",        "/ci/zig/build/file", "/ci/zig/kernels/file",  "/ci/zig-cache/object",
        "/ci/.zig-cache/object",     "C:\\" ++ "Users\\example\\proj", "D:/home/" ++ "example/x", "C:\\__w\\1\\s\\foo", "C:/Users/example/proj", "D:\\home\\example\\x",
        root,
    }) |leak| {
        for (0..3) |mode| {
            const text = try encoded(leak, mode);
            defer a.free(text);
            for (0..2) |alignment| {
                var payload: [128]u8 = @splat(0);
                @memcpy(payload[2 + alignment ..][0..text.len], text);
                const obj = try elfWithSections(&.{.{ .kind = 1, .flags = 6, .data = &payload }});
                defer a.free(obj);
                try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
                var signed = machO(512, 128, 256);
                @memcpy(signed[144 + alignment ..][0..text.len], text);
                try std.testing.expectError(error.PrivateBuildPath, paths.check(a, &signed, root));
            }
        }
    }
}

test "release paths: exemptions contain complete raw spans from every wide view" {
    for ([_][]const u8{ "/a.c", "X:\\a\\b" }) |noise| {
        for (0..3) |mode| {
            const text = try encoded(noise, mode);
            defer a.free(text);
            for (0..2) |alignment| {
                const obj = try elfWithSections(&.{.{ .kind = 1, .flags = 6, .data = &@as([128]u8, @splat(0)) }});
                defer a.free(obj);
                const h = sectionHeader(obj, 2);
                const off: usize = @intCast(std.mem.readInt(u64, obj[h + 24 ..][0..8], .little));
                const start = off + 8 + alignment;
                @memcpy(obj[start..][0..text.len], text);
                sectionExtent(obj, h, start, text.len);
                // Opposite byte order at the other alignment also sees this text, shifted by one raw byte.
                if (mode != 0) try std.testing.expectError(error.PrivateBuildPath, paths.check(a, obj, root));
                const guard: usize = @intFromBool(mode != 0);
                sectionExtent(obj, h, start - guard, text.len + 2 * guard);
                try paths.check(a, obj, root);
                var signed = machO(512, @intCast(144 + alignment - guard), @intCast(text.len + 2 * guard));
                @memcpy(signed[144 + alignment ..][0..text.len], text);
                try paths.check(a, &signed, root);
            }
        }
    }
}

comptime {
    _ = @import("release_paths_cuda_test.zig");
    _ = @import("release_paths_macho_test.zig");
}
