//! Configurable --vision decoded and encoded image limits, parsed beside cli.zig.
const std = @import("std");
const Allocator = std.mem.Allocator;
const picture = @import("core").picture;
const cli = @import("cli.zig");
const images = @import("images.zig");

pub const default_side: u64 = picture.max_side;
pub const default_pixels: u64 = picture.max_pixels;
pub const default_image_bytes: usize = images.max_image_bytes;
pub const max_side_cap: u64 = 65536;
pub const max_pixels_cap: u64 = picture.bomb_pixels;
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

    pub fn pictureLimits(l: Limits) picture.Limits {
        return .{ .side = l.max_side, .pixels = l.max_pixels };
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
            .request_pixels = l.requestPixels(),
        };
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
