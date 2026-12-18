//! The decoder against what 0.6.6 decoded (LFM2's picture goldens and the edge pictures), and against damaged bytes.

const std = @import("std");
const picture = @import("picture.zig");

const Case = struct {
    name: []const u8,
    url: []const u8,
    problem: ?[]const u8 = null,
    width: usize = 0,
    height: usize = 0,
    rgb: []const u8 = "",
};

const Golden = struct { cases: []const Case };

const prefix = ";base64,";

fn goldens(arena: std.mem.Allocator) !Golden {
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/lfm2/images.json", arena, .limited(1 << 22));
    return std.json.parseFromSliceLeaky(Golden, arena, text, .{ .ignore_unknown_fields = true });
}

/// A golden's bytes when its URL is a plain base64 data URL; the URL refusals are the caller's to test.
fn payload(arena: std.mem.Allocator, url: []const u8) !?[]u8 {
    if (!std.mem.startsWith(u8, url, "data:")) return null;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return null;
    const media = url[5..comma];
    if (!std.mem.endsWith(u8, media, prefix[0 .. prefix.len - 1]) or std.mem.count(u8, media, ";") != 1) return null;
    const b64 = std.base64.standard.Decoder;
    const out = try arena.alloc(u8, b64.calcSizeForSlice(url[comma + 1 ..]) catch return null);
    b64.decode(out, url[comma + 1 ..]) catch return null;
    return out;
}

/// JPEG cases need the pinned library: required if TENSORFOLD_LIBTURBOJPEG names one, else the test reports a skip.
fn jpegReady(a: std.mem.Allocator) !bool {
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;
    if (picture.jpeg.available(std.testing.io, a)) return true;
    if (@import("sys").getenv(picture.jpeg.env) != null) return error.PinnedLibraryDidNotLoad;
    return false;
}

fn sha256(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

test "every picture 0.6.6 decoded decodes to the same RGB bytes, and its refusals read the same" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = std.testing.allocator;
    const golden = try goldens(arena);
    const jpeg = try jpegReady(a);
    var checked: [2]usize = .{ 0, 0 }; // decoded, refused
    for (golden.cases) |case| {
        errdefer std.debug.print("case {s}\n", .{case.name});
        const bytes = (try payload(arena, case.url)) orelse continue; // not a base64 picture: the caller's refusal
        if (bytes.len == 0) continue;
        if (picture.sniff(bytes) == .jpeg and !jpeg) continue;
        var rgb = picture.decode(std.testing.io, a, bytes) catch |err| {
            try std.testing.expectEqualStrings(case.problem orelse @errorName(err), picture.problem(err));
            checked[1] += 1;
            continue;
        };
        defer rgb.deinit(a);
        try std.testing.expect(case.problem == null);
        try std.testing.expectEqual(case.width, rgb.width);
        try std.testing.expectEqual(case.height, rgb.height);
        try std.testing.expectEqualStrings(case.rgb, &sha256(rgb.pixels));
        checked[0] += 1;
    }
    try std.testing.expect(checked[0] >= @as(usize, if (jpeg) 29 else 19) and checked[1] >= 4);
    if (!jpeg) return error.SkipZigTest;
}

const Edge = struct { name: []const u8, b64: []const u8, width: usize = 0, height: usize = 0, rgb: ?[]const u8 = null, problem: ?[]const u8 = null };

/// Where this decoder parts from 0.6.6 on purpose: a CMYK JPEG is refused by name; a two-picture MPO gives its first.
const departures = [_]struct { name: []const u8, outcome: []const u8 }{
    .{ .name = "jpeg_cmyk", .outcome = "CMYK JPEG images are unsupported here; send an RGB or grayscale JPEG, or a PNG" },
    .{ .name = "jpeg_mpo_two", .outcome = "40x30 89ec4fbf73b19a585760f7293a178a3f02c38fe177491362e1d84fd3fdd5be70" },
};

test "edge pictures (zig/tests/fixtures/picture/edges.json) get 0.6.6's outcome, but for the named departures" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = std.testing.allocator;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/picture/edges.json", arena, .limited(1 << 22));
    const cases = (try std.json.parseFromSliceLeaky(struct { cases: []const Edge }, arena, text, .{ .ignore_unknown_fields = true })).cases;
    const jpeg = try jpegReady(a);
    var checked: usize = 0;
    for (cases) |c| {
        errdefer std.debug.print("case {s}\n", .{c.name});
        const b64 = std.base64.standard.Decoder;
        const bytes = try arena.alloc(u8, try b64.calcSizeForSlice(c.b64));
        try b64.decode(bytes, c.b64);
        const ours = if (picture.decode(std.testing.io, a, bytes)) |got| blk: {
            var rgb = got;
            defer rgb.deinit(a);
            break :blk try std.fmt.allocPrint(arena, "{d}x{d} {s}", .{ rgb.width, rgb.height, &sha256(rgb.pixels) });
        } else |err| blk: {
            if (!jpeg and (err == error.NoJpegLibrary or err == error.JpegLibraryVersion)) break :blk null;
            break :blk picture.problem(err);
        };
        const got = ours orelse continue; // a JPEG that needs the library this host lacks
        var want = if (c.rgb) |h| try std.fmt.allocPrint(arena, "{d}x{d} {s}", .{ c.width, c.height, h }) else c.problem.?;
        for (departures) |d| if (std.mem.eql(u8, d.name, c.name)) {
            want = d.outcome;
        };
        try std.testing.expectEqualStrings(want, got);
        checked += 1;
    }
    try std.testing.expect(checked >= @as(usize, if (jpeg) 76 else 50));
    if (!jpeg) return error.SkipZigTest;
}

/// Small JPEGs built by hand: 8-bit, one quantization table of ones, one-code Huffman tables (DC 0, then end of block).
const crafted = struct {
    const soi = "\xff\xd8";
    const eoi = "\xff\xd9";
    const junk = "\x00"; // a stray byte before a marker: libjpeg's "extraneous bytes" warning
    const dqt = "\xff\xdb\x00\x43\x00" ++ @as([64]u8, @splat(1));
    const dht = "\xff\xc4\x00\x14\x00\x01" ++ @as([15]u8, @splat(0)) ++ "\x00" ++ "\xff\xc4\x00\x14\x10\x01" ++ @as([15]u8, @splat(0)) ++ "\x00";
    const gray8 = "\xff\xc0\x00\x0b\x08\x00\x08\x00\x08\x01\x01\x11\x00";
    const gray16 = "\xff\xc0\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00";
    const progressive16 = "\xff\xc2\x00\x0b\x08\x00\x10\x00\x10\x01\x01\x11\x00";
    const rgb8 = "\xff\xc0\x00\x11\x08\x00\x08\x00\x08\x03\x01\x11\x00\x02\x11\x00\x03\x11\x00";
    const scan_gray = "\xff\xda\x00\x08\x01\x01\x00\x00\x3f\x00";
    const scan_dc = "\xff\xda\x00\x08\x01\x01\x00\x00\x00\x00"; // a progressive first scan: DC only
    const scan_rgb = "\xff\xda\x00\x0c\x03\x01\x00\x02\x00\x03\x00\x00\x3f\x00";

    /// libjpeg stops on a fatal error after a warning, and TurboJPEG reports it as a warning: no pixel is written.
    const unfinished = [_][]const u8{
        soi ++ gray8 ++ junk ++ scan_gray ++ eoi, // no quantization table, refused only as the pixels start
        soi ++ rgb8 ++ junk ++ scan_rgb ++ eoi,
        soi ++ dqt ++ progressive16 ++ dht ++ scan_dc ++ gray16 ++ eoi, // the scan ends at once at a second frame
        soi ++ dqt ++ junk ++ progressive16 ++ dht ++ scan_dc ++ "\x0f" ++ gray16 ++ eoi,
    };

    /// Warned, but libjpeg finishes every row: these still decode, all mid-gray (each block's DC is 0).
    const finished = [_][]const u8{
        soi ++ dqt ++ junk ++ gray16 ++ dht ++ scan_gray ++ "\x00" ++ eoi,
        soi ++ dqt ++ gray16 ++ dht ++ scan_gray ++ eoi, // the scan is empty: its blocks read as zeros
        soi ++ dqt ++ gray16 ++ dht ++ scan_gray ++ gray16 ++ eoi, // a second frame only after the last row
        soi ++ dqt ++ gray16 ++ dht ++ "\xff\xdd\x00\x04\x00\x01" ++ scan_gray ++ "\x00\xff\xd3\x00" ++ eoi, // a wrong restart
    };
};

test "a JPEG libjpeg gives up on after a warning is refused, never returned with pixels it did not write" {
    const a = std.testing.allocator;
    if (!try jpegReady(a)) return error.SkipZigTest;
    var decoded: usize = 0;
    for (crafted.unfinished, 0..) |bytes, i| {
        var rgb = picture.decode(std.testing.io, a, bytes) catch |err| {
            try std.testing.expectEqual(error.Invalid, err);
            continue;
        };
        defer rgb.deinit(a);
        // a safe build paints new memory 0xaa: the bytes the decoder left as it found them
        const painted = std.mem.count(u8, rgb.pixels, "\xaa");
        std.debug.print("case {d}: {d}x{d} decoded, {d} of {d} bytes unwritten\n", .{ i, rgb.width, rgb.height, painted, rgb.pixels.len });
        decoded += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), decoded);
}

test "warned JPEGs libjpeg finishes still decode, every pixel written" {
    const a = std.testing.allocator;
    if (!try jpegReady(a)) return error.SkipZigTest;
    for (crafted.finished, 0..) |bytes, i| {
        errdefer std.debug.print("case {d}\n", .{i});
        var rgb = try picture.decode(std.testing.io, a, bytes);
        defer rgb.deinit(a);
        try std.testing.expectEqual(@as(usize, 16), rgb.width);
        try std.testing.expectEqual(@as(usize, 16), rgb.height);
        for (rgb.pixels) |v| try std.testing.expectEqual(@as(u8, 128), v);
    }
}

test "PNG tRNS keys compare their low bytes, except mode 1 keeps the whole key" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/picture/trns.json", a, .limited(1 << 16));
    const cases = (try std.json.parseFromSliceLeaky(struct { cases: []const Edge }, a, text, .{ .ignore_unknown_fields = true })).cases;
    try std.testing.expectEqual(@as(usize, 5), cases.len);
    for (cases) |c| {
        errdefer std.debug.print("case {s}\n", .{c.name});
        const b64 = std.base64.standard.Decoder;
        const bytes = try a.alloc(u8, try b64.calcSizeForSlice(c.b64));
        try b64.decode(bytes, c.b64);
        var rgb = try picture.decode(std.testing.io, std.testing.allocator, bytes);
        defer rgb.deinit(std.testing.allocator);
        try std.testing.expectEqual(c.width, rgb.width);
        try std.testing.expectEqual(c.height, rgb.height);
        try std.testing.expectEqualStrings(c.rgb.?, &sha256(rgb.pixels));
    }
}

/// WebP cases need the pinned libwebp: required if TENSORFOLD_LIBWEBP names one, else the test reports a skip.
fn webpReady(a: std.mem.Allocator) !bool {
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;
    if (picture.webp.available(std.testing.io, a)) return true;
    if (@import("sys").getenv(picture.webp.env) != null) return error.PinnedLibraryDidNotLoad;
    return false;
}

test "WebP pictures (zig/tests/fixtures/picture/webp.json) decode to Pillow's RGB bytes, and its refusals read the same" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = std.testing.allocator;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/picture/webp.json", arena, .limited(1 << 22));
    const cases = (try std.json.parseFromSliceLeaky(struct { cases: []const Edge }, arena, text, .{ .ignore_unknown_fields = true })).cases;
    const ready = try webpReady(a);
    var checked: usize = 0;
    for (cases) |c| {
        errdefer std.debug.print("case {s}\n", .{c.name});
        const b64 = std.base64.standard.Decoder;
        const bytes = try arena.alloc(u8, try b64.calcSizeForSlice(c.b64));
        try b64.decode(bytes, c.b64);
        try std.testing.expectEqual(picture.Format.webp, picture.sniff(bytes));
        const got = if (picture.decode(std.testing.io, a, bytes)) |d| blk: {
            var rgb = d;
            defer rgb.deinit(a);
            break :blk try std.fmt.allocPrint(arena, "{d}x{d} {s}", .{ rgb.width, rgb.height, &sha256(rgb.pixels) });
        } else |err| blk: {
            if (!ready and (err == error.NoWebpLibrary or err == error.WebpLibraryVersion)) continue;
            break :blk picture.problem(err);
        };
        const want = if (c.rgb) |h| try std.fmt.allocPrint(arena, "{d}x{d} {s}", .{ c.width, c.height, h }) else c.problem.?;
        try std.testing.expectEqualStrings(want, got);
        checked += 1;
    }
    try std.testing.expect(checked >= @as(usize, if (ready) 8 else 2)); // without the library: the files refused before it loads
    if (!ready) return error.SkipZigTest;
}

test "damaged and cut pictures are refused or decoded, never trapped" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const a = std.testing.allocator;
    const golden = try goldens(arena);
    const jpeg = try jpegReady(a);
    var prng = std.Random.DefaultPrng.init(0x70696374);
    const r = prng.random();
    var outcomes: [2]usize = .{ 0, 0 };
    for (golden.cases) |case| {
        if (case.problem != null or case.width * case.height > 40_000) continue;
        const clean = (try payload(arena, case.url)) orelse continue;
        if (picture.sniff(clean) == .jpeg and !jpeg) continue;
        for (0..80) |i| {
            const v = try a.dupe(u8, clean);
            defer a.free(v);
            var bytes = v;
            if (i % 4 == 0) {
                bytes = v[0..r.uintLessThan(usize, v.len)];
            } else for (0..1 + r.uintLessThan(usize, 4)) |_| {
                v[r.uintLessThan(usize, if (r.boolean()) @min(v.len, 600) else v.len)] = r.int(u8);
            }
            if (i % 2 == 1 and picture.sniff(bytes) == .png) refreshCrcs(bytes);
            var rgb = picture.decode(std.testing.io, a, bytes) catch {
                outcomes[0] += 1;
                continue;
            };
            rgb.deinit(a);
            outcomes[1] += 1;
        }
    }
    try std.testing.expect(outcomes[0] > 0 and outcomes[1] > 0);
    if (!jpeg) return error.SkipZigTest;
}

/// Each whole chunk's CRC rewritten, so a damaged body reaches the decoder past its checksum.
fn refreshCrcs(png: []u8) void {
    var at: usize = 8;
    while (png.len >= at + 12) {
        const len = std.mem.readInt(u32, png[at..][0..4], .big);
        if (len > png.len - at - 12) return;
        std.mem.writeInt(u32, png[at + 8 + len ..][0..4], std.hash.Crc32.hash(png[at + 4 .. at + 8 + len]), .big);
        at += 12 + len;
    }
}

test "sizes are judged as 0.6.6 judged them" {
    try picture.fits(8192, 2048);
    try std.testing.expectError(error.Oversized, picture.fits(8193, 1));
    try std.testing.expectError(error.Invalid, picture.fits(0, 5)); // Pillow's open found no image
    try std.testing.expectError(error.Oversized, picture.fits(4097, 4096));
    try std.testing.expectError(error.Invalid, picture.fits(9000, 10000)); // Pillow's bomb bound first
    try std.testing.expectError(error.Invalid, picture.fits(0, 100_000_000));
}

test "explicit decode limits admit a large source while retaining defaults and the absolute bomb bound" {
    const larger: picture.Limits = .{ .pixels = 32 << 20 };
    try std.testing.expectError(error.Oversized, picture.fits(5184, 3456));
    try larger.fits(5184, 3456);
    try std.testing.expectError(error.Oversized, larger.fits(8193, 1));
    try std.testing.expectError(error.Oversized, larger.fits(8192, 4097));
    try std.testing.expectError(error.Invalid, larger.fits(std.math.maxInt(u64), 2));
    try std.testing.expectError(error.Invalid, (picture.Limits{ .side = 100000, .pixels = 100000000 }).fits(9000, 10000));
    try std.testing.expectError(error.Invalid, (picture.Limits{ .pixels = 0 }).fits(1, 1));
}

test "caller decode limits reach every admitted image header before pixel allocation" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const golden = try goldens(arena);
    var checked: usize = 0;
    for (golden.cases) |case| {
        if (case.problem != null or case.width * case.height <= 1) continue;
        const bytes = (try payload(arena, case.url)) orelse continue;
        const format = picture.sniff(bytes);
        if (format == .jpeg and !picture.jpeg.available(std.testing.io, arena)) continue;
        if (format == .webp and !picture.webp.available(std.testing.io, arena)) continue;
        if (format == .unknown) continue;
        try std.testing.expectError(error.Oversized, picture.decodeWithLimits(std.testing.io, std.testing.allocator, bytes, .{ .pixels = 1 }));
        checked += 1;
    }
    try std.testing.expect(checked > 0);
}

test "alpha over white keeps opaque values and whitens clear ones" {
    for (0..256) |c| try std.testing.expectEqual(@as(u8, @intCast(c)), picture.overWhite(@intCast(c), 255));
    try std.testing.expectEqual(@as(u8, 255), picture.overWhite(0, 0));
    try std.testing.expectEqual(@as(u8, 132), picture.overWhite(10, 128));
}

test "orientations transpose as Pillow's do" {
    const a = std.testing.allocator;
    var px: [18]u8 = undefined; // 3 x 2, each pixel its index: 0 1 2 / 3 4 5
    for (0..6) |i| @memset(px[i * 3 ..][0..3], @intCast(i));
    const want = [_][]const u8{
        &.{ 2, 1, 0, 5, 4, 3 }, &.{ 5, 4, 3, 2, 1, 0 }, &.{ 3, 4, 5, 0, 1, 2 }, &.{ 0, 3, 1, 4, 2, 5 },
        &.{ 3, 0, 4, 1, 5, 2 }, &.{ 5, 2, 4, 1, 3, 0 }, &.{ 2, 5, 1, 4, 0, 3 },
    };
    for (want, 2..) |w, o| {
        var out = try picture.finish(a, .{ .width = 3, .height = 2, .channels = 3, .data = &px, .orientation = @intCast(o) });
        defer out.deinit(a);
        for (w, 0..) |v, i| try std.testing.expectEqual(v, out.pixels[i * 3]);
    }
}

/// The per-pixel map `finish` ran before its identity path: orientation, then alpha over white.
fn finishReference(a: std.mem.Allocator, s: picture.Samples) !picture.Rgb {
    const w, const h = picture.orientedSize(s);
    const out = try a.alloc(u8, w * h * 3);
    for (0..h) |y| for (0..w) |x| {
        const sx, const sy = picture.orientedFrom(s, x, y);
        const px = s.data[(sy * s.width + sx) * s.channels ..][0..s.channels];
        const alpha: u8 = if (s.channels == 4) px[3] else 255;
        for (out[(y * w + x) * 3 ..][0..3], px[0..3]) |*c, v| c.* = picture.overWhite(v, alpha);
    };
    return .{ .width = w, .height = h, .pixels = out };
}

test "an unwarped RGB picture's bytes are the output, and every u8, size and alpha matches the pixel map" {
    const a = std.testing.allocator;
    const sizes = [_][2]usize{ .{ 0, 0 }, .{ 1, 1 }, .{ 2, 3 }, .{ 7, 5 } };
    for (sizes) |wh| {
        const w, const h = wh;
        for ([_]usize{ 3, 4 }) |channels| {
            const data = try a.alloc(u8, w * h * channels);
            defer a.free(data);
            for (data, 0..) |*b, i| b.* = @intCast((i * 37 + i / 3) % 256);
            for ([_]u32{ 0, 1, 9, 10 }) |orientation| {
                const s: picture.Samples = .{ .width = w, .height = h, .channels = channels, .data = data, .orientation = orientation };
                var got = try picture.finish(a, s);
                defer got.deinit(a);
                var want = try finishReference(a, s);
                defer want.deinit(a);
                try std.testing.expectEqual(want.width, got.width);
                try std.testing.expectEqual(want.height, got.height);
                try std.testing.expect(std.mem.eql(u8, want.pixels, got.pixels));
                if (channels == 3) try std.testing.expectEqualSlices(u8, data, got.pixels);
                // every byte's value is reachable: a planted one-bit change must fail this comparison
                if (got.pixels.len > 0) {
                    got.pixels[got.pixels.len / 2] ^= 1;
                    try std.testing.expect(!std.mem.eql(u8, want.pixels, got.pixels));
                }
            }
        }
    }
    // all 256 values through the opaque path, one tile each, beside the pixel map's own arithmetic
    var all: [256 * 3]u8 = undefined;
    for (0..256) |v| for (0..3) |c| {
        all[v * 3 + c] = @intCast(v);
    };
    const s: picture.Samples = .{ .width = 16, .height = 16, .channels = 3, .data = &all, .orientation = 1 };
    var got = try picture.finish(a, s);
    defer got.deinit(a);
    var want = try finishReference(a, s);
    defer want.deinit(a);
    try std.testing.expect(std.mem.eql(u8, want.pixels, got.pixels));
}

test "issue #7873 dimensions and A4 600 dpi scans fit raised limits while defaults refuse them" {
    try std.testing.expectError(error.Oversized, picture.fits(4576, 3900));
    try (picture.Limits{ .pixels = 20_000_000 }).fits(4576, 3900);
    try (picture.Limits{ .pixels = 32 << 20 }).fits(4576, 3900);
    try std.testing.expectError(error.Oversized, picture.fits(4960, 7016));
    try (picture.Limits{ .pixels = 40_000_000 }).fits(4960, 7016);
}

test "sys.picture_limits scopes nest, restore defaults, reach picture.decode and keep bomb_pixels" {
    const pl = @import("sys").picture_limits;
    try std.testing.expectEqual(picture.Limits{}, picture.effectiveLimits());
    {
        const outer = pl.enter(.{ .side = 16384, .pixels = 40_000_000 });
        defer outer.deinit();
        try std.testing.expectEqual(picture.Limits{ .side = 16384, .pixels = 40_000_000 }, picture.effectiveLimits());
        {
            const inner = pl.enter(.{ .side = 2048, .pixels = 2_000_000 });
            defer inner.deinit();
            try std.testing.expectEqual(picture.Limits{ .side = 2048, .pixels = 2_000_000 }, picture.effectiveLimits());
        }
        try std.testing.expectEqual(picture.Limits{ .side = 16384, .pixels = 40_000_000 }, picture.effectiveLimits());
    }
    try std.testing.expectEqual(picture.Limits{}, picture.effectiveLimits());

    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const golden = try goldens(arena);
    const png_bytes = for (golden.cases) |case| {
        if (case.problem != null or case.width * case.height <= 1) continue;
        const bytes = (try payload(arena, case.url)) orelse continue;
        if (picture.sniff(bytes) == .png) break bytes;
    } else return error.TestUnexpectedResult;
    {
        const tight = pl.enter(.{ .side = 1, .pixels = 1 });
        defer tight.deinit();
        try std.testing.expectError(error.Oversized, picture.decode(std.testing.io, std.testing.allocator, png_bytes));
    }
    var decoded = try picture.decode(std.testing.io, std.testing.allocator, png_bytes);
    decoded.deinit(std.testing.allocator);

    const past_bomb = pl.enter(.{ .side = 100_000, .pixels = 100_000_000 });
    defer past_bomb.deinit();
    try std.testing.expectError(error.Invalid, picture.effectiveLimits().fits(9000, 10000));
}

test "picture.effectiveLimitsWithDefaults preserves family defaults unless fields are explicitly set" {
    const pl = @import("sys").picture_limits;
    const family: picture.Limits = .{ .side = 8192, .pixels = 32 << 20 };
    try std.testing.expectEqual(family, picture.effectiveLimitsWithDefaults(family));
    {
        const unset = pl.enter(.{ .side = 8192, .pixels = 16 << 20, .side_set = false, .pixels_set = false });
        defer unset.deinit();
        try std.testing.expectEqual(family, picture.effectiveLimitsWithDefaults(family));
    }
    {
        const only_side = pl.enter(.{ .side = 256, .pixels = 16 << 20, .side_set = true, .pixels_set = false });
        defer only_side.deinit();
        try std.testing.expectEqual(picture.Limits{ .side = 256, .pixels = 32 << 20 }, picture.effectiveLimitsWithDefaults(family));
    }
    {
        const only_px = pl.enter(.{ .side = 8192, .pixels = 40_000_000, .side_set = false, .pixels_set = true });
        defer only_px.deinit();
        try std.testing.expectEqual(picture.Limits{ .side = 8192, .pixels = 40_000_000 }, picture.effectiveLimitsWithDefaults(family));
    }
    const png = try picture.test_png.solid(std.testing.allocator, 4576, 3900);
    defer std.testing.allocator.free(png);
    try std.testing.expectError(error.Oversized, picture.decode(std.testing.io, std.testing.allocator, png));
    const raised = pl.enter(.{ .side = 8192, .pixels = 20_000_000, .pixels_set = true });
    defer raised.deinit();
    var rgb = try picture.decode(std.testing.io, std.testing.allocator, png);
    defer rgb.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 4576), rgb.width);
    try std.testing.expectEqual(@as(usize, 3900), rgb.height);
}

test "picture.headerSize parses PNG, JPEG SOF0/SOF2 and WebP variants and rejects malformed headers" {
    // Valid JPEG SOF0 (320x240) and SOF2 (640x480) after fill bytes, standalone markers and APP0
    const sof0 = [_]u8{ 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 0xF0, 0x01, 0x40, 1, 1, 0x11, 0 };
    try std.testing.expectEqual(@as(?[2]u32, .{ 320, 240 }), picture.headerSize(&sof0));
    const sof2 = [_]u8{ 0xFF, 0xD8, 0xFF, 0xFF, 0xD0, 0xFF, 0x01, 0xFF, 0xE0, 0x00, 0x04, 0, 0, 0xFF, 0xFF, 0xC2, 0x00, 0x0B, 8, 0x01, 0xE0, 0x02, 0x80, 1, 1, 0x11, 0 };
    try std.testing.expectEqual(@as(?[2]u32, .{ 640, 480 }), picture.headerSize(&sof2));
    for ([_][]const u8{
        &[_]u8{ 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x00, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 1, 0, 1, 1, 1, 0x11, 0 },
        &[_]u8{ 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x01, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 1, 0, 1, 1, 1, 0x11, 0 },
        &[_]u8{ 0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x20, 0, 0 },
        &[_]u8{ 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x06, 8, 0x00, 0x10, 0x00 },
        &[_]u8{ 0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 8, 0x00, 0x00, 0x00, 0x10, 1, 1, 0x11, 0 },
        &[_]u8{ 0xFF, 0xD8, 0x00, 0xFF, 0xC0, 0x00, 0x0B, 8, 0, 1, 0, 1, 1, 1, 0x11, 0 },
    }) |bad_jpg| try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(bad_jpg));

    // WebP VP8X (24-bit width/height - 1), VP8 (14-bit masked) and VP8L (packed 14-bit) plus short/zero refusals
    var vp8x = [_]u8{ 'R', 'I', 'F', 'F', 22, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', 'X', 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    std.mem.writeInt(u24, vp8x[24..27], 70000 - 1, .little);
    std.mem.writeInt(u24, vp8x[27..30], 40000 - 1, .little);
    try std.testing.expectEqual(@as(?[2]u32, .{ 70000, 40000 }), picture.headerSize(&vp8x));
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(vp8x[0..29]));

    var vp8 = [_]u8{ 'R', 'I', 'F', 'F', 22, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', ' ', 10, 0, 0, 0, 0, 0, 0, 0x9d, 0x01, 0x2a, 0, 0, 0, 0 };
    std.mem.writeInt(u16, vp8[26..28], 0xC000 | 320, .little);
    std.mem.writeInt(u16, vp8[28..30], 0x4000 | 240, .little);
    try std.testing.expectEqual(@as(?[2]u32, .{ 320, 240 }), picture.headerSize(&vp8));
    std.mem.writeInt(u16, vp8[26..28], 0xC000, .little);
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(&vp8));
    std.mem.writeInt(u16, vp8[26..28], 320, .little);
    vp8[23] = 0x00;
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(&vp8));

    var vp8l = [_]u8{ 'R', 'I', 'F', 'F', 22, 0, 0, 0, 'W', 'E', 'B', 'P', 'V', 'P', '8', 'L', 10, 0, 0, 0, 0x2f, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    std.mem.writeInt(u32, vp8l[21..25], (400 - 1) | ((300 - 1) << 14), .little);
    try std.testing.expectEqual(@as(?[2]u32, .{ 400, 300 }), picture.headerSize(&vp8l));
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(vp8l[0..29]));
    vp8l[20] = 0x00;
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(&vp8l));

    // PNG IHDR valid, zero dimension and truncated (< 24 bytes)
    var png = [_]u8{ 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 0, 0, 0, 13, 'I', 'H', 'D', 'R', 0, 0, 0, 123, 0, 0, 1, 200 };
    try std.testing.expectEqual(@as(?[2]u32, .{ 123, 456 }), picture.headerSize(&png));
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(png[0..23]));
    std.mem.writeInt(u32, png[16..20], 0, .big);
    try std.testing.expectEqual(@as(?[2]u32, null), picture.headerSize(&png));
}

test "security: PNG text that no keyword keeps holds no memory after its chunk, and kept text outlives later chunks" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const png = picture.test_png;
    const megabyte = try png.zeros(a, (1 << 20) - 4096);
    const turned = try png.stored(a, "<x tiff:Orientation=\"6\"/>");
    // text Pillow never counted: an empty keyword, and international chunks whose language tag is not UTF-8
    const ztxt = try std.mem.concat(a, u8, &.{ "\x00\x00", megabyte });
    const itxt = try std.mem.concat(a, u8, &.{ "note\x00\x01\x00\xff\x00\x00", megabyte });
    const uncounted = [_]struct { *const [4]u8, []const u8 }{
        .{ "zTXt", ztxt },
        .{ "iTXt", itxt },
        .{ "iTXt", try std.mem.concat(a, u8, &.{ "XML:com.adobe.xmp\x00\x01\x00\xff\x00\x00", megabyte }) },
    };
    const room = try gpa.alloc(u8, 64 << 20);
    defer gpa.free(room);
    for (uncounted) |c| {
        const bodies = try a.alloc([]const u8, 200);
        @memset(bodies, c[1]);
        var limited: std.heap.FixedBufferAllocator = .init(room);
        const rgb = try picture.decode(std.testing.io, limited.allocator(), try png.extended(a, 2, 1, c[0], bodies));
        try std.testing.expectEqual(@as(usize, 2), rgb.width);
    }
    // XMP a chunk sets turns the picture, whichever chunk carries it and whatever inflates after it
    const kept = [_]struct { *const [4]u8, []const u8, []const u8 }{
        .{ "zTXt", try std.mem.concat(a, u8, &.{ "XML:com.adobe.xmp\x00\x00", turned }), ztxt },
        .{ "iTXt", try std.mem.concat(a, u8, &.{ "XML:com.adobe.xmp\x00\x01\x00en\x00\x00", turned }), itxt },
        .{ "iTXt", try std.mem.concat(a, u8, &.{ "XML:com.adobe.xmp\x00\x01\x00\xff\x00\x00", turned }), itxt },
    };
    for (kept) |c| {
        const rgb = try picture.decode(std.testing.io, a, try png.extended(a, 2, 1, c[0], &.{ c[1], c[2], c[2] }));
        try std.testing.expectEqual(@as(usize, 1), rgb.width);
        try std.testing.expectEqual(@as(usize, 2), rgb.height);
    }
}

test "GIF, BMP and TIFF decoders match Pillow's pixels" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const files = [_][]const u8{
        "zig/tests/fixtures/picture/gif/palette.gif",
        "zig/tests/fixtures/picture/bmp/palette.bmp",
        "zig/tests/fixtures/picture/tiff/palette.tiff",
    };
    for (files) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, arena, .limited(1 << 20));
        var rgb = try picture.decode(std.testing.io, std.testing.allocator, bytes);
        defer rgb.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 8), rgb.width);
        try std.testing.expectEqual(@as(usize, 8), rgb.height);
        try std.testing.expectEqualSlices(u8, &.{ 255, 0, 0 }, rgb.pixels[0..3]);
        try std.testing.expectEqualSlices(u8, &.{ 0, 255, 0 }, rgb.pixels[3..6]);
        try std.testing.expectEqualSlices(u8, &.{ 0, 0, 255 }, rgb.pixels[6..9]);
        try std.testing.expectEqualSlices(u8, &.{ 10, 20, 30 }, rgb.pixels[(7 * 8 + 7) * 3 ..][0..3]);
    }
}

test "a larger GIF's LZW stream matches Pillow" {
    var arena_state = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/picture/gif/gradient.gif", arena, .limited(1 << 20));
    var rgb = try picture.decode(std.testing.io, std.testing.allocator, bytes);
    defer rgb.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 96), rgb.width);
    try std.testing.expectEqual(@as(usize, 96), rgb.height);
    try std.testing.expectEqualStrings("09556052250faffdb54f51d0a768beec959ab5d489b73d2a3a5f454ec9096123", &sha256(rgb.pixels));
}
