//! PNG to RGBA from the PNG specification (chunks, zlib, filters, Adam7), each layout widened as Pillow's mode for it.

const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("picture.zig");
const tags = @import("tags.zig");

pub const signature = "\x89PNG\r\n\x1a\n";

const Header = struct { width: u32, height: u32, depth: u8, color: u8, interlaced: bool };

/// Adam7's passes as (first column, first row, column step, row step); a plain image is one pass over every pixel.
const adam7 = [7][4]u8{ .{ 0, 0, 8, 8 }, .{ 4, 0, 8, 8 }, .{ 0, 4, 4, 8 }, .{ 2, 0, 4, 4 }, .{ 0, 2, 2, 4 }, .{ 1, 0, 2, 2 }, .{ 0, 1, 1, 2 } };
const whole = [1][4]u8{.{ 0, 0, 1, 1 }};

/// Pillow's bounds on text: one compressed chunk's 1 MiB, and 64 MiB in all.
const text_chunk_most = 1 << 20;
const text_most = 64 << 20;
/// inflate's reused room: the window, then a value's 1 MiB with space to grow in.
const scratch_len = std.compress.flate.max_window_len + 4 * text_chunk_most;

/// What the chunks around the image data said, as Pillow's PngStream kept it.
const Info = struct {
    hdr: ?Header = null,
    palette: []const u8 = &.{},
    trns: ?[]const u8 = null,
    exif: ?[]const u8 = null,
    exif_text: bool = false, // a compressed or international text chunk named "exif": Pillow failed reading it
    profile: ?[]const u8 = null, // the "Raw profile type exif" text
    xmp: ?[]const u8 = null,
    frames: ?u32 = null, // acTL's frame count while it is valid
    frame_box: bool = false, // an fcTL came before the image data
    text: usize = 0,
    scratch: []u8 = &.{}, // where one text value inflates: a value no keyword keeps holds no memory after its chunk
    xmp_slot: []u8 = &.{}, // the inflated XMP an international chunk sets before its language tags are checked
};

const Chunk = struct { kind: *const [4]u8, body: []const u8, next: usize };

/// The chunk at `at`, its checksum checked; null at IEND, whose body and checksum Pillow never read.
fn chunk(data: []const u8, at: usize) error{Invalid}!?Chunk {
    if (data.len - at < 8) return error.Invalid;
    const len = std.mem.readInt(u32, data[at..][0..4], .big);
    const kind = data[at + 4 ..][0..4];
    for (kind) |c| if (!std.ascii.isAlphanumeric(c) and c != '_') return error.Invalid;
    if (std.mem.eql(u8, kind, "IEND")) return null;
    if (len > data.len - at - 8 or data.len - at - 8 - len < 4) return error.Invalid;
    const crc = std.mem.readInt(u32, data[at + 8 + len ..][0..4], .big);
    if (std.hash.Crc32.hash(data[at + 4 .. at + 8 + len]) != crc) return error.Invalid;
    return .{ .kind = kind, .body = data[at + 8 ..][0..len], .next = at + 12 + len };
}

pub fn decode(a: Allocator, data: []const u8) picture.Error!picture.Samples {
    return decodeWithLimits(a, data, .{});
}

pub fn decodeWithLimits(a: Allocator, data: []const u8, limits: picture.Limits) picture.Error!picture.Samples {
    if (data.len < signature.len or !std.mem.eql(u8, data[0..signature.len], signature)) return error.Invalid;
    var arena_state = std.heap.ArenaAllocator.init(a);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var info: Info = .{};
    // the header chunks, up to the first image data (0.6.6's Image.open)
    var at: usize = signature.len;
    const first = while (true) {
        // the image data's own checksum is read later, by verify
        if (data.len - at >= 8 and std.mem.eql(u8, data[at + 4 ..][0..4], "IDAT")) break at;
        const c = (try chunk(data, at)) orelse return error.Invalid;
        if (std.mem.eql(u8, c.kind, "fdAT")) return error.Invalid; // frame data before any image data
        try header(arena, &info, c);
        if (info.hdr) |h| try limits.fits(h.width, h.height);
        at = c.next;
    };
    const h = info.hdr orelse return error.Invalid;
    const bits = bitsPerPixel(h);
    if (bits == 0) return error.Invalid; // no mode: Pillow's open identified no image
    const frames = if (info.frames) |n| @as(u64, n) + @intFromBool(!info.frame_box) else 1;
    if (frames != 1) return error.Animated;
    // every chunk to IEND checked (verify), the consecutive image data gathered
    var idat: std.ArrayList(u8) = .empty;
    at = first;
    var after: ?usize = null;
    while (try chunk(data, at)) |c| : (at = c.next) {
        if (after == null and std.mem.eql(u8, c.kind, "IDAT")) {
            try idat.appendSlice(arena, c.body);
        } else if (after == null) after = at;
    }
    const rgba = try pixels(a, arena, h, bits, &info, idat.items);
    errdefer a.free(rgba);
    // the chunks after the image data (load_end), then the orientation the tags give
    if (after) |from| {
        at = from;
        while (try chunk(data, at)) |c| : (at = c.next) try trailer(arena, &info, c);
    }
    if (info.exif_text) return error.Invalid; // Pillow's EXIF reader raised on a decoded text string
    const exif = info.exif orelse if (info.profile) |p| try profileBytes(arena, p) else null;
    const o = try tags.orientation(exif, info.xmp, .refuse);
    return .{ .width = h.width, .height = h.height, .channels = 4, .data = rgba, .orientation = o };
}

/// A chunk before the image data, as Pillow's handler took it; the mode is the one the header said so far.
fn header(arena: Allocator, info: *Info, c: Chunk) picture.Error!void {
    const k = c.kind;
    const b = c.body;
    if (std.mem.eql(u8, k, "IHDR")) {
        if (b.len < 13) return error.Invalid;
        if (b[11] != 0) return error.Invalid; // an unknown filter method
        const width = std.mem.readInt(u32, b[0..4], .big);
        const h: Header = .{ .width = width, .height = std.mem.readInt(u32, b[4..8], .big), .depth = b[8], .color = b[9], .interlaced = b[12] != 0 };
        // an unknown depth and colour pair keeps the mode an earlier header gave; interlacing, once set, stays
        const was = info.hdr orelse h;
        const mode = if (bitsPerPixel(h) != 0) h else was;
        info.hdr = .{ .width = h.width, .height = h.height, .depth = mode.depth, .color = mode.color, .interlaced = h.interlaced or was.interlaced };
    } else if (std.mem.eql(u8, k, "PLTE")) {
        if (info.hdr) |h| if (h.color == 3) {
            info.palette = b;
        };
    } else if (std.mem.eql(u8, k, "acTL")) {
        if (b.len < 8) return error.Invalid;
        if (info.frames != null) {
            info.frames = null; // a second acTL: Pillow kept the default image alone
        } else {
            const n = std.mem.readInt(u32, b[0..4], .big);
            if (n != 0 and n <= 0x80000000) info.frames = n;
        }
    } else if (std.mem.eql(u8, k, "fcTL")) {
        try frameControl(info, b);
    } else try trailer(arena, info, c);
}

/// The default image's frame control: Pillow drew the image data into its box, so only the whole image is accepted.
fn frameControl(info: *Info, b: []const u8) error{Invalid}!void {
    if (b.len < 26) return error.Invalid;
    const h = info.hdr orelse return error.Invalid;
    if (info.frame_box or std.mem.readInt(u32, b[0..4], .big) != 0) return error.Invalid;
    const w = std.mem.readInt(u32, b[4..8], .big);
    const ht = std.mem.readInt(u32, b[8..12], .big);
    const x = std.mem.readInt(u32, b[12..16], .big);
    const y = std.mem.readInt(u32, b[16..20], .big);
    if (x != 0 or y != 0 or w != h.width or ht != h.height) return error.Invalid;
    info.frame_box = true;
}

/// A chunk Pillow handled the same before and after the image data: transparency, EXIF and text.
fn trailer(arena: Allocator, info: *Info, c: Chunk) picture.Error!void {
    const k = c.kind;
    const b = c.body;
    if (std.mem.eql(u8, k, "tRNS")) {
        const h = info.hdr orelse return;
        switch (h.color) {
            0 => if (b.len < 2) return error.Invalid,
            2 => if (b.len < 6) return error.Invalid,
            3 => {},
            else => return,
        }
        info.trns = b;
    } else if (std.mem.eql(u8, k, "eXIf")) {
        info.exif = b;
        info.exif_text = false;
    } else if (std.mem.eql(u8, k, "tEXt")) {
        const key, const value = splitKey(b);
        if (key.len > 0) try text(arena, info, key, value, value.len, false);
    } else if (std.mem.eql(u8, k, "zTXt")) {
        const key, const rest = splitKey(b);
        if (rest.len > 0 and rest[0] != 0) return error.Invalid; // an unknown compression method
        const value = (try inflate(arena, info, if (rest.len > 0) rest[1..] else rest)) orelse "";
        if (key.len > 0) try text(arena, info, key, value, value.len, true);
    } else if (std.mem.eql(u8, k, "iTXt")) {
        const key = b[0 .. std.mem.indexOfScalar(u8, b, 0) orelse return];
        const r = b[key.len + 1 ..];
        if (r.len < 2) return;
        const lang_end = std.mem.indexOfScalar(u8, r[2..], 0) orelse return;
        const tk_end = std.mem.indexOfScalarPos(u8, r[2..], lang_end + 1, 0) orelse return;
        var value = r[2..][tk_end + 1 ..];
        if (r[0] != 0) {
            if (r[1] != 0) return;
            value = (try inflate(arena, info, value)) orelse return;
            // this XMP is kept whether or not the chunk is counted, so it has one slot that each later one replaces
            if (std.mem.eql(u8, key, "XML:com.adobe.xmp")) {
                if (info.xmp_slot.len == 0) info.xmp_slot = try arena.alloc(u8, text_chunk_most);
                @memcpy(info.xmp_slot[0..value.len], value);
                value = info.xmp_slot[0..value.len];
            }
        }
        if (std.mem.eql(u8, key, "XML:com.adobe.xmp")) info.xmp = value;
        if (!std.unicode.utf8ValidateSlice(r[2..][0..lang_end]) or !std.unicode.utf8ValidateSlice(r[2..][lang_end + 1 .. tk_end])) return;
        const chars = std.unicode.utf8CountCodepoints(value) catch return;
        try text(arena, info, key, value, chars, true);
    }
}

/// A text chunk's keyword and value at its first zero byte (the whole chunk is the keyword without one).
fn splitKey(b: []const u8) struct { []const u8, []const u8 } {
    const z = std.mem.indexOfScalar(u8, b, 0) orelse return .{ b, "" };
    return .{ b[0..z], b[z + 1 ..] };
}

/// One text value under Pillow's 64 MiB bound; the keywords the orientation is read from are kept.
fn text(arena: Allocator, info: *Info, key: []const u8, value: []const u8, chars: usize, decoded: bool) picture.Error!void {
    info.text += chars;
    if (info.text > text_most) return error.Invalid;
    const slot = if (std.mem.eql(u8, key, "exif"))
        &info.exif
    else if (std.mem.eql(u8, key, "Raw profile type exif"))
        &info.profile
    else if (std.mem.eql(u8, key, "XML:com.adobe.xmp"))
        &info.xmp
    else
        return;
    // a decoded value may lie in inflate's scratch, which the next chunk reuses: a kept one is copied, already counted
    slot.* = if (decoded and value.ptr != info.xmp_slot.ptr) try arena.dupe(u8, value) else value;
    if (slot == &info.exif) info.exif_text = decoded; // Pillow kept a text string there, which its EXIF reader refused
}

/// A zlib text body, good until the next one; null when it does not inflate (Pillow kept no text), Invalid past 1 MiB.
fn inflate(arena: Allocator, info: *Info, body: []const u8) picture.Error!?[]const u8 {
    if (info.scratch.len == 0) info.scratch = try arena.alloc(u8, scratch_len);
    var room: std.heap.FixedBufferAllocator = .init(info.scratch);
    var in: std.Io.Reader = .fixed(body);
    const window = try room.allocator().alloc(u8, std.compress.flate.max_window_len);
    var z: std.compress.flate.Decompress = .init(&in, .zlib, window);
    return z.reader.allocRemaining(room.allocator(), .limited(text_chunk_most)) catch |err| switch (err) {
        error.StreamTooLong => error.Invalid,
        error.OutOfMemory => error.OutOfMemory,
        else => null,
    };
}

/// "Raw profile type exif": hex after the first three lines, whitespace ignored, as bytes.fromhex read it.
fn profileBytes(arena: Allocator, p: []const u8) picture.Error![]const u8 {
    var lines = std.mem.splitScalar(u8, p, '\n');
    for (0..3) |_| _ = lines.next() orelse return "";
    const hex = lines.rest();
    var out: std.ArrayList(u8) = .empty;
    var hi: ?u8 = null;
    for (hex) |ch| {
        if (ch == '\n') continue;
        if (std.ascii.isWhitespace(ch)) {
            if (hi != null) return error.Invalid;
            continue;
        }
        const v = std.fmt.charToDigit(ch, 16) catch return error.Invalid;
        if (hi) |x| {
            try out.append(arena, x << 4 | v);
            hi = null;
        } else hi = v;
    }
    if (hi != null) return error.Invalid;
    return out.items;
}

/// Bits a pixel for the depth and colour pairs Pillow opens; 0 for any other pair.
fn bitsPerPixel(h: Header) usize {
    const ok = switch (h.color) {
        0 => h.depth == 1 or h.depth == 2 or h.depth == 4 or h.depth == 8 or h.depth == 16,
        3 => h.depth == 1 or h.depth == 2 or h.depth == 4 or h.depth == 8,
        2, 4, 6 => h.depth == 8 or h.depth == 16,
        else => false,
    };
    const channels: usize = switch (h.color) {
        0, 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        else => 0,
    };
    return if (ok) channels * h.depth else 0;
}

fn passSize(h: Header, p: [4]u8) [2]usize {
    const w: usize = h.width;
    const ht: usize = h.height;
    return .{ (w + p[2] - 1 - p[0]) / p[2], (ht + p[3] - 1 - p[1]) / p[3] };
}

/// The image data inflated, each row unfiltered and widened to RGBA in its place.
fn pixels(a: Allocator, arena: Allocator, h: Header, bits: usize, info: *const Info, idat: []const u8) picture.Error![]u8 {
    if (idat.len == 0) return error.Invalid;
    if (info.palette.len / 3 > 256) return error.Invalid; // Pillow's putpalette refused more than 256 entries
    const passes: []const [4]u8 = if (h.interlaced) &adam7 else &whole;
    var size: usize = 0;
    for (passes) |p| {
        const pw, const ph = passSize(h, p);
        if (pw > 0 and ph > 0) size += ph * (1 + (pw * bits + 7) / 8);
    }
    const raw = try arena.alloc(u8, size);
    var in: std.Io.Reader = .fixed(idat);
    var z: std.compress.flate.Decompress = .init(&in, .zlib, &.{});
    var out: std.Io.Writer = .fixed(raw);
    z.reader.streamExact(&out, size) catch return error.Invalid;
    const width: usize = h.width;
    const rgba = try a.alloc(u8, width * @as(usize, h.height) * 4);
    errdefer a.free(rgba);
    const keys = Keys.of(h, info.trns);
    var rest = raw;
    for (passes) |p| {
        const pw, const ph = passSize(h, p);
        if (pw == 0 or ph == 0) continue;
        const stride = (pw * bits + 7) / 8;
        const packed_rgba = h.color == 6 and h.depth == 8 and p[2] == 1;
        var prev: ?[]const u8 = null;
        for (0..ph) |y| {
            const row = rest[1..][0..stride];
            try unfilter(rest[0], row, prev, @max(1, bits / 8));
            const dst = rgba[((p[1] + y * p[3]) * width + p[0]) * 4 ..];
            if (packed_rgba) {
                @memcpy(dst[0..stride], row);
            } else {
                for (0..pw) |x| widen(h, row, x, info, keys, dst[x * p[2] * 4 ..][0..4]);
            }
            prev = row;
            rest = rest[1 + stride ..];
        }
    }
    return rgba;
}

/// Dispatch once per row. Only Average and Paeth need both neighboring rows and left bytes.
fn unfilter(kind: u8, row: []u8, prev: ?[]const u8, bpp: usize) error{Invalid}!void {
    switch (kind) {
        0 => {},
        1 => for (row[bpp..], 0..) |*v, i| {
            v.* +%= row[i];
        },
        2 => if (prev) |above| {
            for (row, above) |*v, up| v.* +%= up;
        },
        inline 3, 4 => |filter| {
            const above = prev orelse {
                for (row[bpp..], 0..) |*v, i| {
                    v.* +%= if (filter == 3) row[i] >> 1 else row[i];
                }
                return;
            };
            for (row[0..bpp], above[0..bpp]) |*v, up| {
                v.* +%= if (filter == 3) up >> 1 else up;
            }
            for (row[bpp..], above[bpp..], 0..) |*v, up, i| {
                const left = row[i];
                v.* +%= if (filter == 3) @intCast((@as(u16, left) + up) >> 1) else paeth(left, up, above[i]);
            }
        },
        else => return error.Invalid,
    }
}

/// The predictor nearest to left + up - corner, ties in that order.
fn paeth(left: u8, up: u8, corner: u8) u8 {
    const p = @as(i16, left) + up - corner;
    const dl = @abs(p - left);
    const du = @abs(p - up);
    const dc = @abs(p - corner);
    if (dl <= du and dl <= dc) return left;
    return if (du <= dc) up else corner;
}

/// The transparency tRNS gave for a gray or RGB image, compared as Pillow did: with the 8-bit values of its mode.
const Keys = struct {
    gray: ?u16 = null,
    rgb: ?[3]u16 = null,

    fn of(h: Header, trns: ?[]const u8) Keys {
        const t = trns orelse return .{};
        const k = struct {
            fn at(b: []const u8, i: usize) u16 {
                return std.mem.readInt(u16, b[2 * i ..][0..2], .big);
            }
        }.at;
        return switch (h.color) {
            0 => if (t.len < 2) .{} else .{ .gray = if (h.depth == 1) @as(u16, if (k(t, 0) != 0) 255 else 0) else k(t, 0) & 0xff },
            2 => if (t.len < 6) .{} else .{ .rgb = .{ k(t, 0) & 0xff, k(t, 1) & 0xff, k(t, 2) & 0xff } },
            else => .{},
        };
    }
};

/// Pixel `x` of an unfiltered row as Pillow's mode for the layout holds it, as RGBA.
fn widen(h: Header, row: []const u8, x: usize, info: *const Info, keys: Keys, px: *[4]u8) void {
    switch (h.color) {
        0 => {
            const s = sample(row, x, h.depth);
            const v: u8 = switch (h.depth) {
                1 => if (s != 0) 255 else 0, // mode 1
                2 => @intCast(s * 85), // L;2
                4 => @intCast(s * 17), // L;4
                8 => @intCast(s),
                else => @intCast(@min(s, 255)), // I;16 to RGB clips
            };
            px.* = .{ v, v, v, if (keys.gray != null and keys.gray.? == v) 0 else 255 };
        },
        2 => {
            for (px[0..3], 0..) |*c, i| c.* = high(row, 3 * x + i, h.depth);
            const keyed = if (keys.rgb) |k| k[0] == px[0] and k[1] == px[1] and k[2] == px[2] else false;
            px[3] = if (keyed) 0 else 255;
        },
        3 => {
            const i = sample(row, x, h.depth);
            const p = info.palette;
            px.* = if (3 * @as(usize, i) + 3 <= p.len) .{ p[3 * i], p[3 * i + 1], p[3 * i + 2], 255 } else .{ 0, 0, 0, 255 };
            if (info.trns) |t| if (i < t.len) {
                px[3] = t[i];
            };
        },
        4 => {
            const v = high(row, 2 * x, h.depth);
            px.* = .{ v, v, v, high(row, 2 * x + 1, h.depth) };
        },
        else => for (px, 0..) |*c, i| {
            c.* = high(row, 4 * x + i, h.depth);
        },
    }
}

/// Sample `i` of a row at `depth` bits, most significant bits first.
fn sample(row: []const u8, i: usize, depth: u8) u16 {
    return switch (depth) {
        16 => std.mem.readInt(u16, row[2 * i ..][0..2], .big),
        8 => row[i],
        else => blk: {
            const bit = i * depth;
            const shift: u3 = @intCast(8 - depth - bit % 8);
            break :blk (row[bit / 8] >> shift) & ((@as(u8, 1) << @intCast(depth)) - 1);
        },
    };
}

/// An 8- or 16-bit channel as 8 bits: a 16-bit one's high byte.
fn high(row: []const u8, i: usize, depth: u8) u8 {
    return if (depth == 16) row[2 * i] else row[i];
}

test "PNG preserves filtered RGBA8 rows and Adam7 scatter order" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const whole_idat = "789c636264626651631297f466d2d62b60b2779eca141cc1c4e0aea18e8eb10a020019220921";
    const adam7_idat = "789c6362646266619aca141cc1e4cda4adc7c4382138c87b4275cdd4098b9731a931894b1630" ++
        "d93b3331f405f8813013a3a7b6b69aa7bd83b767706881677ad654cfea7a0001cb1147";
    var expected_bytes: [60]u8 = undefined;
    const expected = try std.fmt.hexToBytes(&expected_bytes, "01020304260217194b022b2e70023f4395025358" ++
        "01492b2b26493f404b4953557049676a95497b7f01905352269067674b907b7c70908f919590a3a6");
    inline for (.{ whole_idat, adam7_idat }, .{ false, true }) |hex, interlaced| {
        var compressed: [hex.len / 2]u8 = undefined;
        const h: Header = .{ .width = 5, .height = 3, .depth = 8, .color = 6, .interlaced = interlaced };
        const rgba = try pixels(a, arena.allocator(), h, 32, &.{}, try std.fmt.hexToBytes(&compressed, hex));
        defer a.free(rgba);
        try std.testing.expectEqualSlices(u8, expected, rgba);
    }
}

test "PNG row filters match the scalar predictors at both row boundaries" {
    const testing = std.testing;
    var encoded: [64]u8 = undefined;
    var above: [64]u8 = undefined;
    for (&encoded, &above, 0..) |*v, *up, i| {
        v.* = @truncate(173 * i + 241);
        up.* = @truncate(71 * i + 159);
    }
    for ([_]usize{ 1, 2, 3, 4, 6, 8 }) |bpp| {
        for ([_]usize{ bpp, bpp * 7 }) |len| {
            for ([_]?[]const u8{ null, above[0..len] }) |prev| {
                for (0..5) |kind| {
                    var expected = encoded;
                    var actual = encoded;
                    for (expected[0..len], 0..) |*v, i| {
                        const left = if (i >= bpp) expected[i - bpp] else 0;
                        const up = if (prev) |p| p[i] else 0;
                        const corner = if (prev != null and i >= bpp) prev.?[i - bpp] else 0;
                        v.* +%= switch (kind) {
                            1 => left,
                            2 => up,
                            3 => @intCast((@as(u16, left) + up) >> 1),
                            4 => paeth(left, up, corner),
                            else => 0,
                        };
                    }
                    try unfilter(@intCast(kind), actual[0..len], prev, bpp);
                    try testing.expectEqualSlices(u8, &expected, &actual);
                }
            }
        }
    }
}

fn rejectShortPng(input: []const u8) !void {
    try std.testing.expectError(error.Invalid, decodeWithLimits(std.testing.allocator, input, .{}));
}

test "security: png.decodeWithLimits rejects short and non-PNG inputs without underflow panic" {
    const isolate = @import("sys").isolate;
    const inputs = [_][]const u8{ "", "PNG", "\x89PNG\r\n\x1a", "NOTAPNG!\x00\x00\x00\x00IEND" };
    for (inputs) |input| {
        const outcome = try isolate.run(rejectShortPng, .{input});
        try std.testing.expectEqual(isolate.Outcome.passed, outcome);
    }
}
