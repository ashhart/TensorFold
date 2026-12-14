//! Configurable --vision decoded and encoded image limits, parsed beside cli.zig.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture_limits = @import("sys").picture_limits;
const cli = @import("cli.zig");
const images = @import("images.zig");

pub const default_side: u64 = picture_limits.default_side;
pub const default_pixels: u64 = picture_limits.default_pixels;
pub const default_image_bytes: usize = images.max_image_bytes;
pub const max_side_cap: u64 = 65536;
pub const max_pixels_cap: u64 = picture_limits.bomb_pixels;
pub const max_image_bytes_cap: usize = 64 << 20;

pub const flags = [_]cli.Flag{
    .{ .name = "--vision-max-side", .native = true },
    .{ .name = "--vision-max-pixels", .native = true },
    .{ .name = "--vision-max-image-bytes", .native = true },
};

pub const help_text =
    "vision image limits (with --vision; defaults: 8192 px/side, 16777216 pixels (16 MiP), 10485760 bytes (10 MiB); per-request 20 MiB encoded, 32 MiP strict decoded):\n" ++
    "  --vision-max-side PX         Max decoded image width or height in pixels (1 to 65536, default 8192)\n" ++
    "  --vision-max-pixels PX       Max decoded pixels per image (1 to 89478485, default 16777216)\n" ++
    "  --vision-max-image-bytes N   Max encoded bytes per image (1 to 67108864, default 10485760)\n";

pub const Limits = struct {
    max_side: u64 = default_side,
    max_pixels: u64 = default_pixels,
    max_image_bytes: usize = default_image_bytes,
    side_set: bool = false,
    pixels_set: bool = false,
    image_bytes_set: bool = false,

    pub fn sideExplicit(l: Limits) bool {
        return l.side_set or l.max_side != default_side;
    }

    pub fn pixelsExplicit(l: Limits) bool {
        return l.pixels_set or l.max_pixels != default_pixels;
    }

    pub fn pictureLimits(l: Limits) @import("core").picture.Limits {
        return .{ .side = l.max_side, .pixels = l.max_pixels };
    }

    pub fn resolvePictureLimits(l: Limits, defaults: @import("core").picture.Limits) @import("core").picture.Limits {
        return .{
            .side = if (l.sideExplicit()) l.max_side else defaults.side,
            .pixels = if (l.pixelsExplicit()) l.max_pixels else defaults.pixels,
        };
    }

    pub fn byteLimits(l: Limits) images.ByteLimits {
        return .{ .each = l.max_image_bytes, .total = @max(images.max_request_bytes, l.max_image_bytes *| 2) };
    }

    pub fn requestPixels(l: Limits) u64 {
        return @max(images.max_request_pixels, l.max_pixels *| 2);
    }

    pub fn imageLimits(l: Limits, byte_override: ?images.ByteLimits) images.ImageLimits {
        return .{
            .bytes = byte_override orelse l.byteLimits(),
            .picture = l.pictureLimits(),
            .side_set = l.sideExplicit(),
            .pixels_set = l.pixelsExplicit(),
            .request_pixels = l.requestPixels(),
        };
    }

    pub fn imageLimitsFor(l: Limits, byte_override: ?images.ByteLimits, pic_override: ?@import("core").picture.Limits) images.ImageLimits {
        var out = l.imageLimits(byte_override);
        if (pic_override) |p| {
            out.picture = p;
            out.side_set = true;
            out.pixels_set = true;
            out.request_pixels = @max(out.request_pixels, p.pixels);
        }
        return out;
    }

    pub fn bodyLimit(l: Limits, base: usize) usize {
        if (l.max_image_bytes <= default_image_bytes) return base;
        const total = l.byteLimits().total;
        const encoded = 4 * ((total + 2) / 3);
        return @max(base, encoded +| (4 << 20));
    }
};

/// True when `name` is one of the vision image limit flags and `value` is in bounds; false otherwise.
pub fn apply(a: Allocator, out: *Limits, name: []const u8, value: []const u8, u: *cli.Usage) error{ Usage, OutOfMemory }!bool {
    if (std.mem.eql(u8, name, "--vision-max-side")) {
        const n = try cli.int(u, a, name, value);
        if (n < 1 or @as(u64, @intCast(n)) > max_side_cap)
            return cli.fail(u, a, "argument --vision-max-side: expected 1 to 65536 pixels: '{s}'", .{value});
        out.max_side = @intCast(n);
        out.side_set = true;
        return true;
    }
    if (std.mem.eql(u8, name, "--vision-max-pixels")) {
        const n = try cli.int(u, a, name, value);
        if (n < 1 or @as(u64, @intCast(n)) > max_pixels_cap)
            return cli.fail(u, a, "argument --vision-max-pixels: expected 1 to 89478485 pixels: '{s}'", .{value});
        out.max_pixels = @intCast(n);
        out.pixels_set = true;
        return true;
    }
    if (std.mem.eql(u8, name, "--vision-max-image-bytes")) {
        const n = try cli.int(u, a, name, value);
        if (n < 1 or @as(u64, @intCast(n)) > max_image_bytes_cap)
            return cli.fail(u, a, "argument --vision-max-image-bytes: expected 1 to 67108864 bytes: '{s}'", .{value});
        out.max_image_bytes = @intCast(n);
        out.image_bytes_set = true;
        return true;
    }
    return false;
}

/// Refuses any explicitly given vision image limit flag when `--vision` is absent.
pub fn requireVision(u: *cli.Usage, a: Allocator, out: cli.Args) error{ Usage, OutOfMemory }!void {
    if (out.vision) return;
    if (out.vision_limits.side_set) return cli.fail(u, a, "--vision-max-side needs --vision", .{});
    if (out.vision_limits.pixels_set) return cli.fail(u, a, "--vision-max-pixels needs --vision", .{});
    if (out.vision_limits.image_bytes_set) return cli.fail(u, a, "--vision-max-image-bytes needs --vision", .{});
}

/// Formats a per-image pixel ceiling: whole MiP as "{d} megapixels", otherwise exact "{d} pixels".
pub fn formatPixels(a: Allocator, pixels: u64) error{OutOfMemory}![]const u8 {
    const mp: u64 = 1 << 20;
    if (pixels % mp == 0) return std.fmt.allocPrint(a, "{d} megapixels", .{pixels / mp});
    return std.fmt.allocPrint(a, "{d} pixels", .{pixels});
}

/// Formats a per-request strict decoded pixel ceiling: whole MiP as "{d} MiPixels", else "{d} pixels".
pub fn formatRequestPixels(a: Allocator, pixels: u64) error{OutOfMemory}![]const u8 {
    const mp: u64 = 1 << 20;
    if (pixels % mp == 0) return std.fmt.allocPrint(a, "{d} MiPixels", .{pixels / mp});
    return std.fmt.allocPrint(a, "{d} pixels", .{pixels});
}

/// Thread-scoped limits derived from `l`, inferring explicitness when values differ from the generic defaults.
pub fn scopedImageLimits(l: images.ImageLimits) picture_limits.Limits {
    return .{ .side = l.picture.side, .pixels = l.picture.pixels, .side_set = l.side_set or l.picture.side != default_side, .pixels_set = l.pixels_set or l.picture.pixels != default_pixels };
}

/// Resolves `l` against a family's default decoded ceilings once for both preparation and refusal formatting.
pub fn resolveImageLimits(l: images.ImageLimits, defaults: @import("engine_api").PictureLimits) images.ImageLimits {
    const sc = scopedImageLimits(l);
    const side = sc.resolveSide(defaults.side);
    const pixels = sc.resolvePixels(defaults.pixels);
    const request_pixels = if (sc.pixels_set) @max(images.max_request_pixels, pixels *| 2) else l.request_pixels;
    return .{ .bytes = l.bytes, .picture = .{ .side = side, .pixels = pixels }, .side_set = sc.side_set, .pixels_set = sc.pixels_set, .request_pixels = request_pixels };
}

/// Exact thread-scoped view of already-resolved `l`, preserving its explicitness bits verbatim.
pub fn scopeOf(l: images.ImageLimits) picture_limits.Limits {
    return .{ .side = l.picture.side, .pixels = l.picture.pixels, .side_set = l.side_set, .pixels_set = l.pixels_set };
}

fn isBase64Digit(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z') or (c >= '0' and c <= '9') or c == '+' or c == '/';
}

/// Returns a data URL's decoded byte count within `max` without allocating, rejecting malformed base64 payloads.
pub fn dataUrlByteLen(url: []const u8, max: usize) ?usize {
    if (!std.ascii.startsWithIgnoreCase(url, "data:")) return null;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return null;
    const header = url[5..comma];
    const payload = url[comma + 1 ..];
    if (header.len > 256) return null;
    var it = std.mem.splitScalar(u8, header, ';');
    _ = it.next();
    const enc = it.next();
    if (it.next() != null or (enc != null and !std.ascii.eqlIgnoreCase(enc.?, "base64"))) return null;
    if (enc != null) {
        if (payload.len == 0 or payload.len % 4 != 0) return null;
        const pad: usize = if (payload[payload.len - 1] == '=') (if (payload[payload.len - 2] == '=') 2 else 1) else 0;
        const decoded = (payload.len / 4) * 3 - pad;
        if (decoded > max) return null;
        for (payload[0 .. payload.len - pad]) |c| if (!isBase64Digit(c)) return null;
        if (pad > 0) {
            var tail: [3]u8 = undefined;
            std.base64.standard.Decoder.decode(tail[0 .. 3 - pad], payload[payload.len - 4 ..]) catch return null;
        }
        return decoded;
    }
    if (payload.len > max *| 3) return null;
    var decoded: usize = 0;
    var i: usize = 0;
    while (i < payload.len) : (i += 1) {
        if (payload[i] == '%' and i + 2 < payload.len) {
            _ = std.fmt.parseInt(u8, payload[i + 1 .. i + 3], 16) catch return null;
            i += 2;
        }
        if (decoded >= max) return null;
        decoded += 1;
    }
    return if (decoded == 0) null else decoded;
}

test "vision image limits CLI: limit pins: defaults, bounds, invalid inputs, capabilities and help" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};

    for ([_][]const []const u8{ &.{"m"}, &.{ "m", "--vision" } }) |argv| {
        const d = (try cli.parse(a, argv, &u)).vision_limits;
        try std.testing.expectEqual(@as(u64, 8192), d.max_side);
        try std.testing.expectEqual(@as(u64, 16 << 20), d.max_pixels);
        try std.testing.expectEqual(@as(usize, 10 << 20), d.max_image_bytes);
        try std.testing.expect(!d.side_set and !d.pixels_set and !d.image_bytes_set);
        try std.testing.expect(d.byteLimits().isChat());
        try std.testing.expectEqual(@as(u64, 32 << 20), d.requestPixels());
        try std.testing.expectEqual(@as(usize, 32 << 20), d.bodyLimit(32 << 20));
    }

    for ([_][]const u8{ "1", "8192", "16384", "65536" }) |v| {
        const want = try std.fmt.parseInt(u64, v, 10);
        const eq = try std.fmt.allocPrint(a, "--vision-max-side={s}", .{v});
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", "--vision-max-side", v }, &u)).vision_limits.max_side);
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", eq }, &u)).vision_limits.max_side);
    }
    for ([_][]const u8{ "1", "16777216", "20000000", "40000000", "89478485" }) |v| {
        const want = try std.fmt.parseInt(u64, v, 10);
        const eq = try std.fmt.allocPrint(a, "--vision-max-pixels={s}", .{v});
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", "--vision-max-pixels", v }, &u)).vision_limits.max_pixels);
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", eq }, &u)).vision_limits.max_pixels);
    }
    for ([_][]const u8{ "1", "10485760", "26214400", "67108864" }) |v| {
        const want = try std.fmt.parseInt(usize, v, 10);
        const eq = try std.fmt.allocPrint(a, "--vision-max-image-bytes={s}", .{v});
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", "--vision-max-image-bytes", v }, &u)).vision_limits.max_image_bytes);
        try std.testing.expectEqual(want, (try cli.parse(a, &.{ "m", "--vision", eq }, &u)).vision_limits.max_image_bytes);
    }

    const bad_cases = [_]struct { flag: []const u8, bad: []const []const u8 }{
        .{ .flag = "--vision-max-side", .bad = &.{ "", "0", "-1", "65537", "99999999999999999999", "1.5", "abc" } },
        .{ .flag = "--vision-max-pixels", .bad = &.{ "", "0", "-1", "89478486", "99999999999999999999", "16m" } },
        .{ .flag = "--vision-max-image-bytes", .bad = &.{ "", "0", "-1", "67108865", "99999999999999999999", "10MB" } },
    };
    for (bad_cases) |c| {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--vision", c.flag }, &u));
        try std.testing.expect(std.mem.indexOf(u8, u.message, c.flag) != null);
        for (c.bad) |v| {
            try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", "--vision", c.flag, v }, &u));
            try std.testing.expect(std.mem.indexOf(u8, u.message, c.flag) != null);
        }
    }

    var cap_out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer cap_out.deinit();
    try @import("cli_capabilities.zig").capabilities(&cap_out.writer, .{ .version = "test" });
    for (flags) |f| {
        const key = try std.fmt.allocPrint(a, "\"{s}\":", .{f.name});
        try std.testing.expect(std.mem.indexOf(u8, cap_out.written(), key) != null);
        try std.testing.expect(std.mem.indexOf(u8, help_text, f.name) != null);
    }
    for ([_][]const u8{ "8192", "16777216", "10485760" }) |def| {
        try std.testing.expect(std.mem.indexOf(u8, help_text, def) != null);
    }
}

test "vision image limits CLI: flag deps: vision limit flags require --vision even at defaults" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var u: cli.Usage = .{};
    const cases = [_]struct { flag: []const u8, val: []const u8, want: []const u8 }{
        .{ .flag = "--vision-max-side", .val = "8192", .want = "--vision-max-side needs --vision" },
        .{ .flag = "--vision-max-pixels", .val = "16777216", .want = "--vision-max-pixels needs --vision" },
        .{ .flag = "--vision-max-image-bytes", .val = "10485760", .want = "--vision-max-image-bytes needs --vision" },
    };
    for (cases) |c| {
        try std.testing.expectError(error.Usage, cli.parse(a, &.{ "m", c.flag, c.val }, &u));
        try std.testing.expectEqualStrings(c.want, u.message);
    }
}

test "serve --config: vision image limits accept hyphen and underscore TOML keys, CLI override and line errors" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cli_config = @import("cli_config.zig");
    var u: cli.Usage = .{};
    const found: cli_config.Found = .{ .flag = "--config", .path = "serve.toml", .at = 0, .width = 0, .model = false };

    const hyphen =
        \\model = "m"
        \\vision = true
        \\vision-max-side = 16384
        \\vision-max-pixels = 40000000
        \\vision-max-image-bytes = 20971520
    ;
    const h_exp = try cli_config.merge(a, &.{}, found, hyphen, &u);
    const h_args = try cli.parse(a, h_exp.argv, &u);
    try std.testing.expectEqual(@as(u64, 16384), h_args.vision_limits.max_side);
    try std.testing.expectEqual(@as(u64, 40_000_000), h_args.vision_limits.max_pixels);
    try std.testing.expectEqual(@as(usize, 20_971_520), h_args.vision_limits.max_image_bytes);

    const under =
        \\model = "m"
        \\vision = true
        \\vision_max_side = 12288
        \\vision_max_pixels = 25000000
        \\vision_max_image_bytes = 15728640
    ;
    const u_exp = try cli_config.merge(a, &.{ "--vision-max-pixels", "30000000" }, found, under, &u);
    const u_args = try cli.parse(a, u_exp.argv, &u);
    try std.testing.expectEqual(@as(u64, 12288), u_args.vision_limits.max_side);
    try std.testing.expectEqual(@as(u64, 30_000_000), u_args.vision_limits.max_pixels);
    try std.testing.expectEqual(@as(usize, 15_728_640), u_args.vision_limits.max_image_bytes);

    const bad =
        \\model = "m"
        \\vision = true
        \\vision_max_side = 0
    ;
    try std.testing.expectError(error.Usage, cli_config.merge(a, &.{}, found, bad, &u));
    try std.testing.expect(std.mem.indexOf(u8, u.message, "line 3") != null);
}

test "vision image limits CLI: dataUrlByteLen validates base64 alphabet, padding and maxInt bounds" {
    try std.testing.expectEqual(@as(?usize, 3), dataUrlByteLen("data:image/png;base64,TWFu", 16));
    try std.testing.expectEqual(@as(?usize, 2), dataUrlByteLen("data:image/png;base64,TWE=", 16));
    try std.testing.expectEqual(@as(?usize, 1), dataUrlByteLen("data:image/png;base64,TQ==", 16));
    try std.testing.expectEqual(@as(?usize, 3), dataUrlByteLen("data:image/png;base64,TWFu", std.math.maxInt(usize)));
    try std.testing.expectEqual(@as(?usize, 2), dataUrlByteLen("data:text/plain,a%20", std.math.maxInt(usize)));
    try std.testing.expectEqual(@as(?usize, null), dataUrlByteLen("data:image/png;base64,TWFu", 2));
    for ([_][]const u8{
        "data:image/png;base64,",
        "data:image/png;base64,abc",
        "data:image/png;base64,!!!!",
        "data:image/png;base64,    ",
        "data:image/png;base64,==AA",
        "data:image/png;base64,A=AA",
        "data:image/png;base64,====",
        "data:image/png;base64,A===",
        "data:image/png;base64,A=A=",
        "data:image/png;base64,TR==",
        "data:image/png;base64,TWF=",
    }) |malformed| try std.testing.expectEqual(@as(?usize, null), dataUrlByteLen(malformed, 1024));
}
