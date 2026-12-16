//! The picture goldens in zig/tests/fixtures/lfm2/images.json: RGB, refusals, tiles, patches and ids.

const std = @import("std");
const image = @import("image.zig");
const core = @import("core");
const tokenizer = core.tokenizer;
const jpeg = core.picture.jpeg;

/// JPEG cases need the pinned libjpeg-turbo: required if TENSORFOLD_LIBTURBOJPEG names one, else the test skips.
fn jpegReady() !bool {
    const level = std.testing.log_level;
    std.testing.log_level = .err;
    defer std.testing.log_level = level;
    if (jpeg.available(std.testing.io, std.testing.allocator)) return true;
    if (@import("sys").getenv(jpeg.env) != null) return error.PinnedLibraryDidNotLoad;
    return false;
}

const Case = struct {
    name: []const u8,
    url: []const u8,
    problem: ?[]const u8 = null,
    width: usize = 0,
    height: usize = 0,
    rgb: []const u8 = "",
    tiles: ?[]const [2]usize = null,
    patches: []const []const u8 = &.{},
    ids: []const [2]u32 = &.{},
};

const Golden = struct {
    marks: struct { image: u32, start: u32, end: u32, thumbnail: u32, tiles: [image.max_grid][image.max_grid]u32 },
    cases: []const Case,
};

fn sha256(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn goldens(arena: std.mem.Allocator) !Golden {
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/lfm2/images.json", arena, .limited(1 << 22));
    return std.json.parseFromSliceLeaky(Golden, arena, text, .{});
}

test "pictures match tensorfold's loader and the LFM2-VL processor" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const golden = try goldens(arena.allocator());
    const marks = try marksFromTokenizer(arena.allocator(), golden);
    const a = std.testing.allocator;
    const with_jpeg = try jpegReady();
    for (golden.cases) |case| {
        errdefer std.debug.print("case {s}\n", .{case.name});
        if (!with_jpeg and std.mem.startsWith(u8, case.url, "data:image/jpeg")) continue;
        var problem: []const u8 = "";
        var rgb = (try image.load(std.testing.io, a, case.url, &problem)) orelse {
            try std.testing.expectEqualStrings(case.problem orelse "", problem);
            continue;
        };
        defer rgb.deinit(a);
        try std.testing.expect(case.problem == null);
        try std.testing.expectEqual(case.width, rgb.width);
        try std.testing.expectEqual(case.height, rgb.height);
        try std.testing.expectEqualStrings(case.rgb, &sha256(rgb.pixels));
        const tiles = case.tiles orelse continue;
        var pic = try image.prepare(a, rgb);
        defer pic.deinit(a);
        try std.testing.expectEqual(tiles.len, pic.tiles.len);
        var at: usize = 0;
        for (tiles, pic.tiles, case.patches) |want, got, digest| {
            try std.testing.expectEqual(want, [2]usize{ got.h, got.w });
            const n = got.h * got.w * image.patch_width;
            try std.testing.expectEqualStrings(digest, &sha256(std.mem.sliceAsBytes(pic.patches[at..][0..n])));
            at += n;
        }
        try std.testing.expectEqual(at, pic.patches.len);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(a);
        try pic.appendIds(a, &ids, &marks);
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(a);
        for (case.ids) |run| try want.appendNTimes(a, run[0], run[1]);
        try std.testing.expectEqualSlices(u32, want.items, ids.items);
        try std.testing.expectEqual(std.mem.count(u32, ids.items, &.{marks.image}), pic.tokens());
    }
    if (!with_jpeg) return error.SkipZigTest;
}

test "truncated and corrupted pictures are refused or prepared, never trapped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const golden = try goldens(arena.allocator());
    const a = std.testing.allocator;
    const with_jpeg = try jpegReady();
    const b64 = std.base64.standard;
    var prng = std.Random.DefaultPrng.init(0x4c464d32);
    const r = prng.random();
    var outcomes: [2]usize = .{ 0, 0 }; // refused, prepared
    for (golden.cases) |case| {
        const comma = std.mem.indexOf(u8, case.url, ";base64,") orelse continue;
        if (case.problem != null or case.width * case.height > 40_000) continue;
        if (!with_jpeg and std.mem.startsWith(u8, case.url, "data:image/jpeg")) continue;
        const payload = case.url[comma + 8 ..];
        const clean = try arena.allocator().alloc(u8, try b64.Decoder.calcSizeForSlice(payload));
        try b64.Decoder.decode(clean, payload);
        for (0..120) |i| {
            const bytes = try a.dupe(u8, clean);
            defer a.free(bytes);
            var v = bytes;
            if (i % 4 == 0) {
                v = bytes[0..r.uintLessThan(usize, bytes.len)];
            } else for (0..1 + r.uintLessThan(usize, 4)) |_| {
                v[r.uintLessThan(usize, if (r.boolean()) @min(v.len, 600) else v.len)] = r.int(u8);
            }
            if (i % 2 == 1 and std.mem.startsWith(u8, v, "\x89PNG")) refreshCrcs(v);
            const prefix = "data:image/x;base64,";
            const url = try a.alloc(u8, prefix.len + b64.Encoder.calcSize(v.len));
            defer a.free(url);
            @memcpy(url[0..prefix.len], prefix);
            _ = b64.Encoder.encode(url[prefix.len..], v);
            var problem: []const u8 = "";
            var rgb = (try image.load(std.testing.io, a, url, &problem)) orelse {
                outcomes[0] += 1;
                continue;
            };
            defer rgb.deinit(a);
            var pic = image.prepare(a, rgb) catch |err| switch (err) {
                error.TileTooLarge => {
                    outcomes[0] += 1;
                    continue;
                },
                else => return err,
            };
            pic.deinit(a);
            outcomes[1] += 1;
        }
    }
    const least: usize = if (with_jpeg) 3000 else 2000;
    try std.testing.expect(outcomes[0] + outcomes[1] >= least and outcomes[0] > 0 and outcomes[1] > 0);
    if (!with_jpeg) return error.SkipZigTest;
}

/// Rewrites each whole chunk's CRC, so a corruption reaches the decoder past the checksum.
fn refreshCrcs(png: []u8) void {
    var at: usize = 8;
    while (png.len >= at + 12) {
        const len = std.mem.readInt(u32, png[at..][0..4], .big);
        if (len > png.len - at - 12) return;
        std.mem.writeInt(u32, png[at + 8 + len ..][0..4], std.hash.Crc32.hash(png[at + 4 .. at + 8 + len]), .big);
        at += 12 + len;
    }
}

/// The marks as `Marks.resolve` finds them in a tokenizer holding the goldens' ids under their names.
fn marksFromTokenizer(arena: std.mem.Allocator, golden: Golden) !image.Marks {
    var json: std.Io.Writer.Allocating = .init(arena);
    const w = &json.writer;
    const m = golden.marks;
    try w.print("{{\"model\": {{\"type\": \"BPE\", \"merges\": [], \"vocab\": {{\"<image>\": {d}, \"<|image_start|>\": {d}, \"<|image_end|>\": {d}, \"<|img_thumbnail|>\": {d}", .{ m.image, m.start, m.end, m.thumbnail });
    for (m.tiles, 1..) |row, r| for (row, 1..) |id, c| try w.print(", \"<|img_row_{d}_col_{d}|>\": {d}", .{ r, c, id });
    try w.writeAll("}}}");
    var t = try tokenizer.parse(arena, json.written());
    defer t.deinit();
    const marks = image.Marks.resolve(&t) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(m.tiles, marks.tiles);
    try std.testing.expectEqual(m.thumbnail, marks.thumbnail);
    return marks;
}

test "LFM2 loadWithLimits enforces lowered, default and raised byte and decoded pixel limits" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pl = @import("sys").picture_limits;
    const pic = core.picture;
    const b64 = std.base64.standard.Encoder;

    const sq = try pic.test_png.solid(a, 512, 512);
    const sq_b64 = try a.alloc(u8, b64.calcSize(sq.len));
    _ = b64.encode(sq_b64, sq);
    const sq_url = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{sq_b64});

    var problem: []const u8 = "";
    var used: usize = 0;
    try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithLimits(std.testing.io, a, sq_url, .{ .each = 16, .total = 20 << 20 }, &used, &problem));
    try std.testing.expectEqualStrings("image data URL exceeds the encoded byte limit of 16 bytes", problem);

    {
        const low_side = pl.enter(.{ .side = 256, .pixels = pic.max_pixels, .side_set = true });
        defer low_side.deinit();
        try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithLimits(std.testing.io, a, sq_url, .{}, &used, &problem));
        try std.testing.expect(std.mem.indexOf(u8, problem, "256 pixels a side") != null);
    }

    const scan = try pic.test_png.solid(a, 4576, 3900);
    const scan_b64 = try a.alloc(u8, b64.calcSize(scan.len));
    _ = b64.encode(scan_b64, scan);
    const scan_url = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{scan_b64});
    try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithLimits(std.testing.io, a, scan_url, .{}, &used, &problem));
    try std.testing.expectEqualStrings(pic.problem(error.Oversized), problem);
    {
        const raised = pl.enter(.{ .side = 8192, .pixels = 20_000_000, .pixels_set = true });
        defer raised.deinit();
        const rgb = (try image.loadWithLimits(std.testing.io, a, scan_url, .{}, &used, &problem)).?;
        try std.testing.expectEqual(@as(usize, 4576), rgb.width);
        try std.testing.expectEqual(@as(usize, 3900), rgb.height);
        try std.testing.expectEqual(scan.len, used);
    }

    const big_used_limit: image.ByteLimits = .{ .each = 12 << 20, .total = 24 << 20 };
    var used_big: usize = 22 << 20;
    const pad_raw = try a.alloc(u8, 3 << 20);
    @memset(pad_raw, 0);
    const pad_b64 = try a.alloc(u8, b64.calcSize(pad_raw.len));
    _ = b64.encode(pad_b64, pad_raw);
    const pad_url = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{pad_b64});
    try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithLimits(std.testing.io, a, pad_url, big_used_limit, &used_big, &problem));
    try std.testing.expectEqualStrings("image data URL exceeds the encoded byte limit of 2 MB", problem);
}

test "LFM2 loadWithBudget enforces 3x7 MiB aggregate boundary and preflights strict headers before decode" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const b64 = std.base64.standard.Encoder;

    const png_7m = try core.picture.test_png.padded(a, 16, 16, 7 << 20);
    const enc_7m = try a.alloc(u8, b64.calcSize(png_7m.len));
    _ = b64.encode(enc_7m, png_7m);
    const url_7m = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{enc_7m});

    // Default 20 MiB aggregate refuses the third 7 MiB picture; raised 24 MiB aggregate admits all three
    var problem: []const u8 = "";
    var def_b: image.RequestBudget = .{};
    for (0..2) |_| try std.testing.expect((try image.loadWithBudget(std.testing.io, a, url_7m, &def_b, &problem)) != null);
    try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithBudget(std.testing.io, a, url_7m, &def_b, &problem));
    try std.testing.expectEqualStrings("the request's images exceed 20 MB encoded", problem);

    var hi_b: image.RequestBudget = .{ .bytes = .{ .each = 12 << 20, .total = 24 << 20 } };
    for (0..3) |_| try std.testing.expect((try image.loadWithBudget(std.testing.io, a, url_7m, &hi_b, &problem)) != null);
    try std.testing.expectEqual(3 * png_7m.len, hi_b.used_bytes);

    // Header-only 4000x4000 PNG (no IDAT, undecodable) must fail strict preflight before picture.decode
    var hdr = [_]u8{
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
        0,    0,   0,   13,  'I',  'H',  'D',  'R',
        0,    0,   0,   0,   0,    0,    0,    0,
        8,    2,   0,   0,   0,    0,    0,    0,
        0,
    };
    std.mem.writeInt(u32, hdr[16..20], 4000, .big);
    std.mem.writeInt(u32, hdr[20..24], 4000, .big);
    std.mem.writeInt(u32, hdr[29..33], std.hash.Crc32.hash(hdr[12..29]), .big);
    var hdr_b64: [b64.calcSize(33)]u8 = undefined;
    _ = b64.encode(&hdr_b64, &hdr);
    const hdr_url = try std.fmt.allocPrint(a, "data:image/png;base64,{s}", .{hdr_b64});
    var strict_b: image.RequestBudget = .{ .max_pixels = 32 << 20, .used_pixels = 20 << 20 };
    try std.testing.expectEqual(@as(?image.Rgb, null), try image.loadWithBudget(std.testing.io, a, hdr_url, &strict_b, &problem));
    try std.testing.expectEqualStrings("the request's images exceed 32 MiPixels decoded", problem);
}

test "LFM2 prepare enforces the 1024-patch per-tile bound on thin pictures in both orientations" {
    const a = std.testing.allocator;
    const px_8k = try a.alloc(u8, 8192 * 16 * 3);
    defer a.free(px_8k);
    @memset(px_8k, 128);
    for ([_][2]usize{ .{ 8192, 16 }, .{ 16, 8192 } }) |wh| {
        var pic = try image.prepare(a, .{ .width = wh[0], .height = wh[1], .pixels = px_8k });
        defer pic.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), pic.tiles.len);
        try std.testing.expectEqual(image.max_patches, pic.tiles[0].h * pic.tiles[0].w);
    }
    const px_9k = try a.alloc(u8, 9216 * 16 * 3);
    defer a.free(px_9k);
    @memset(px_9k, 128);
    for ([_][2]usize{ .{ 9216, 16 }, .{ 16, 9216 } }) |wh| {
        try std.testing.expectError(error.TileTooLarge, image.prepare(std.testing.failing_allocator, .{ .width = wh[0], .height = wh[1], .pixels = px_9k }));
    }
}
