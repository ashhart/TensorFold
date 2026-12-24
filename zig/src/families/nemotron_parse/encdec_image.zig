//! v1.2/2.0's image processor contract: shrink-only thumbnail, centred white padding, CLIP normalization.
const std = @import("std");
const fields = @import("config_fields");
const encdec = @import("encdec.zig");
const Reader = fields.Reader;
const Size = encdec.Size;
const Error = encdec.Error;
const say = encdec.say;

/// OPENAI_CLIP_MEAN and OPENAI_CLIP_STD as transformers writes them.
pub const mean = [3]f64{ 0.48145466, 0.4578275, 0.40821073 };
pub const deviation = [3]f64{ 0.26862954, 0.26130258, 0.27577711 };

/// The resized content and its white margins on the padded page.
pub const Placement = struct { content: Size, top: usize, left: usize, bottom: usize, right: usize };

/// thumbnail's size in Python's float64: height clamps first, then width, int() truncating; never enlarges.
pub fn thumbnail(h: usize, w: usize, to: Size) error{ImageTooSmall}!Size {
    if (h == 0 or w == 0) return error.ImageTooSmall;
    const aspect = @as(f64, @floatFromInt(w)) / @as(f64, @floatFromInt(h));
    var out: Size = .{ .h = h, .w = w };
    if (out.h > to.h) out = .{ .h = to.h, .w = truncate(@as(f64, @floatFromInt(to.h)) * aspect) };
    if (out.w > to.w) out = .{ .h = truncate(@as(f64, @floatFromInt(to.w)) / aspect), .w = to.w };
    if (out.h == 0 or out.w == 0) return error.ImageTooSmall;
    return out;
}

fn truncate(x: f64) usize {
    return @intFromFloat(@trunc(x)); // positive and below the page side here
}

/// pad_image: the page's spare rows and columns split with the odd one at the bottom and the right.
pub fn place(h: usize, w: usize, to: Size) error{ImageTooSmall}!Placement {
    const content = try thumbnail(h, w, to);
    const dh = to.h - content.h;
    const dw = to.w - content.w;
    return .{ .content = content, .top = dh / 2, .left = dw / 2, .bottom = dh - dh / 2, .right = dw - dw / 2 };
}

/// Admit preprocessor_config.json; any switch that changes the pixels from transformers' defaults is refused.
pub fn validate(a: std.mem.Allocator, bytes: []const u8, p: *fields.Problem) Error!void {
    const doc = std.json.parseFromSlice(std.json.Value, a, bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return say(p, error.BadEncDecConfig, "preprocessor_config.json is not JSON", .{}),
    };
    defer doc.deinit();
    if (doc.value != .object) return say(p, error.BadEncDecConfig, "preprocessor_config.json is not an object", .{});
    const r: Reader = .{ .object = doc.value.object, .source = "preprocessor_config.json", .problem = p };
    const switches = [_]struct { []const u8, bool }{
        .{ "do_rescale", true },     .{ "do_normalize", true }, .{ "do_thumbnail", true },    .{ "do_pad", true },
        .{ "do_convert_rgb", true }, .{ "do_resize", false },   .{ "do_center_crop", false }, .{ "do_align_long_axis", false },
    };
    for (switches) |s| {
        const v = (r.optionalFlag(s[0], .refused) catch return error.BadEncDecConfig) orelse s[1];
        if (v != s[1]) return say(p, error.UnsupportedEncDecConfig, "preprocessor_config.json: {s} changes the pixels", .{s[0]});
    }
    const scale = (r.optionalFloat("rescale_factor", .refused) catch return error.BadEncDecConfig) orelse 1.0 / 255.0;
    const resample = (r.optionalInt(u32, "resample", .refused, .{}) catch return error.BadEncDecConfig) orelse 2;
    if (scale != 1.0 / 255.0 or resample != 2) return say(p, error.UnsupportedEncDecConfig, "preprocessor_config.json: rescale or resample", .{});
    try floats(r, "image_mean", &mean);
    try floats(r, "image_std", &deviation);
    const size: Reader = .{ .object = r.requiredObject("size") catch return error.BadEncDecConfig, .source = "preprocessor_config.json size", .problem = p };
    const h = size.requiredInt(usize, "height", fields.positive_u32) catch return error.BadEncDecConfig;
    const w = size.requiredInt(usize, "width", fields.positive_u32) catch return error.BadEncDecConfig;
    if (h != encdec.page.h or w != encdec.page.w) return say(p, error.UnsupportedEncDecConfig, "preprocessor_config.json: size is not 2048x1664", .{});
    const final = (r.optional("final_size", .absent) catch return error.BadEncDecConfig) orelse return;
    if (final != .array or final.array.items.len != 2 or final.array.items[0] != .integer or final.array.items[1] != .integer or
        final.array.items[0].integer != h or final.array.items[1].integer != w)
        return say(p, error.UnsupportedEncDecConfig, "preprocessor_config.json: final_size disagrees with size", .{});
}

fn floats(r: Reader, key: []const u8, want: []const f64) Error!void {
    const v = (r.optional(key, .absent) catch return error.BadEncDecConfig) orelse return;
    if (v != .array or v.array.items.len != want.len) return say(r.problem, error.BadEncDecConfig, "{s}: {s}", .{ r.source, key });
    for (v.array.items, want) |x, expect| {
        const got = fields.float(x, r.at(key), r.problem) catch return error.BadEncDecConfig;
        if (got != expect) return say(r.problem, error.UnsupportedEncDecConfig, "{s}: {s} is not CLIP's", .{ r.source, key });
    }
}
