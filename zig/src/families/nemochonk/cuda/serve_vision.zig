//! Pixtral image decode, resize, CLIP normalization, and token-budget staging for NemoChonk CUDA serve.
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");

const A = std.mem.Allocator;

const vis_patch: u32 = 14;
const vis_merge: u32 = 2;
const vis_step: u32 = vis_patch * vis_merge;
const vis_patch_width: usize = 3 * vis_patch * vis_patch;
const clip_mean = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
const clip_std = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

fn roundUpStep(n: u32) !u32 {
    const bumped = std.math.add(u32, n, vis_step - 1) catch return error.ImageTokensExceeded;
    return (bumped / vis_step) * vis_step;
}

fn pixtralTargetSize(height: u32, width: u32, longest_edge: u32) ![2]u32 {
    if (longest_edge < vis_step or height == 0 or width == 0) return error.ImageTooSmall;
    var h: u32 = height;
    var w: u32 = width;
    const long = @max(h, w);
    if (long > longest_edge) {
        const ratio = @as(f64, @floatFromInt(long)) / @as(f64, @floatFromInt(longest_edge));
        h = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(h)) / ratio))));
        w = @max(1, @as(u32, @intFromFloat(@floor(@as(f64, @floatFromInt(w)) / ratio))));
    }
    return .{ try roundUpStep(h), try roundUpStep(w) };
}

pub fn prepareImage(io: std.Io, a: A, bytes: []const u8, max_tokens: u32, vis_max_size: u32, vis_max_tokens: u32, markers: [3]u32) anyerror!api.PreparedImage {
    const pic = core.picture;
    const cap = @min(max_tokens, vis_max_tokens);
    if (cap == 0) return error.ImageTokensExceeded;
    var rgb = try pic.decode(io, a, bytes);
    defer rgb.deinit(a);
    const limits = pic.effectiveLimits();
    try limits.fits(rgb.width, rgb.height);
    if (rgb.pixels.len != rgb.width * rgb.height * 3) return error.Invalid;

    const h_u32 = std.math.cast(u32, rgb.height) orelse return error.ImageTokensExceeded;
    const w_u32 = std.math.cast(u32, rgb.width) orelse return error.ImageTokensExceeded;
    var edge = (vis_max_size / vis_step) * vis_step;
    if (edge < vis_step) return error.ImageTooSmall;
    var size = try pixtralTargetSize(h_u32, w_u32, edge);
    var gh = size[0] / vis_patch;
    var gw = size[1] / vis_patch;
    var mh = gh / vis_merge;
    var mw = gw / vis_merge;
    if (@as(u64, mh) * mw > cap) {
        while (@as(u64, mh) * mw > cap and edge > vis_step) {
            edge -= vis_step;
            size = try pixtralTargetSize(h_u32, w_u32, edge);
            gh = size[0] / vis_patch;
            gw = size[1] / vis_patch;
            mh = gh / vis_merge;
            mw = gw / vis_merge;
        }
        if (@as(u64, mh) * mw > cap) return error.ImageTokensExceeded;
    }
    const total_tok: u32 = @intCast(@as(u64, mh) * mw);
    const resized = try pic.resample.resize(a, .torch, .of(rgb.pixels, rgb.width, rgb.height), size[1], size[0]);
    defer a.free(resized);
    const lut = pic.normalize.table(.fused, 1.0 / 255.0, clip_mean, clip_std);
    const pixels = try a.alloc(f32, @as(usize, gh) * gw * vis_patch_width);
    for (0..gh) |py| for (0..gw) |px| for (0..3) |ch| for (0..vis_patch) |y| for (0..vis_patch) |x| {
        const v = resized[((py * vis_patch + y) * size[1] + px * vis_patch + x) * 3 + ch];
        pixels[(py * gw + px) * vis_patch_width + (ch * vis_patch + y) * vis_patch + x] = lut[ch][v];
    };
    const pieces = try a.alloc(api.Piece, mh);
    const brk = try a.dupe(u32, &.{markers[1]});
    const end = try a.dupe(u32, &.{markers[2]});
    for (0..mh) |r| {
        pieces[r] = .{
            .pixels = if (r == 0) pixels else &.{},
            .gh = if (r == 0) gh else 0,
            .gw = if (r == 0) gw else 0,
            .tokens = mw,
            .after = if (r + 1 < mh) brk else end,
        };
    }
    const bhash = pic.identity.ofBytes(0x4d355631, bytes);
    return .{
        .pixels = &.{},
        .gh = gh,
        .gw = gw,
        .tokens = total_tok,
        .hash = pic.identity.withGrid(bhash, .{ gh, gw }),
        .pieces = pieces,
    };
}

pub fn explainImage(err: anyerror) ?[]const u8 {
    return switch (err) {
        error.ImageTooSmall => "NemoChonk CUDA vision needs each image side to be at least 1 pixel",
        error.ImageTokensExceeded => "NemoChonk CUDA vision: image exceeds the per-image token budget (--vision-image-tokens)",
        else => core.picture.decoderProblem(err),
    };
}

test "pixtralTargetSize refuses u32 rounding overflow and zero sides" {
    try std.testing.expectError(error.ImageTooSmall, pixtralTargetSize(0, 64, 1024));
    try std.testing.expectError(error.ImageTooSmall, pixtralTargetSize(64, 64, vis_step - 1));
    try std.testing.expectError(error.ImageTokensExceeded, pixtralTargetSize(std.math.maxInt(u32), 64, std.math.maxInt(u32)));
    try std.testing.expectEqual([2]u32{ 28, 56 }, try pixtralTargetSize(28, 56, 1024));
}
