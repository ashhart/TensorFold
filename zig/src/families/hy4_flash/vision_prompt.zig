//! Where a prompt's pictures sit: their placeholders, each slot's 3D position, and what a kept state shares.
const std = @import("std");
const vcfg = @import("vision_config.zig");

pub const PlaceholderPlan = struct {
    runs: [64]vcfg.Run = undefined,
    count: usize = 0,
    total_patches: usize = 0,
    skip_imgs: usize = 0,
    skip_feat_rows: usize = 0,
    enc_feat_rows: usize = 0,
};

/// Validates image runs, markers, non-overlap, and patch budget against `ids` without needing a GPU.
pub fn validatePlaceholders(
    c: vcfg.Config,
    max_images: u32,
    ids: []const u32,
    images: anytype,
    resumed_at: usize,
) !PlaceholderPlan {
    if (images.len == 0 or images.len > max_images or images.len > 64) return error.BadImageCount;
    var plan: PlaceholderPlan = .{ .count = images.len };
    var prev_end: usize = 0;
    for (images, 0..) |im, i| {
        const r: vcfg.Run = .{ .at = im.at, .gh = im.gh, .gw = im.gw };
        if (r.gh == 0 or r.gw == 0 or r.gh % vcfg.merge != 0 or r.gw % vcfg.merge != 0) return error.BadImageGrid;
        if (im.tokens != r.tokens() or im.pixels.len != r.patchesCount() * vcfg.patch_width) return error.BadImagePatches;
        if (r.at == 0 or r.at <= prev_end or r.at + r.tokens() >= ids.len) return error.BadImagePlaceholders;
        if (ids[r.at - 1] != c.image_start or ids[r.at + r.tokens()] != c.image_end) return error.BadImagePlaceholders;
        for (ids[r.at..][0..r.tokens()]) |tok| if (tok != c.image_token) return error.BadImagePlaceholders;
        prev_end = r.at + r.tokens();
        plan.total_patches += r.patchesCount();
        plan.runs[i] = r;
        if (plan.skip_imgs == i and prev_end <= resumed_at) {
            plan.skip_imgs += 1;
            plan.skip_feat_rows += r.tokens();
        } else {
            plan.enc_feat_rows += r.tokens();
        }
    }
    if (plan.total_patches > vcfg.max_patches) return error.BadImageGrid;
    return plan;
}

/// Refuses stray `image_token` outside validated runs and any `video_token` in the prompt.
pub fn checkLayoutTokens(c: vcfg.Config, ids: []const u32, src: []const i32) !void {
    for (ids, 0..) |tok, at| {
        if (tok == c.video_token) return error.Hy4VideoUnsupported;
        if (tok == c.image_token and (at >= src.len or src[at] < 0)) return error.BadImagePlaceholders;
    }
}

const Picture = struct { at: u32, tokens: u32, gh: u32, gw: u32, hash: u64 };

/// A conversation's pictures. Slots past the last one count on from it, `delta` away from their own number.
pub const Placed = struct {
    pictures: []Picture,
    /// The picture row at each slot up to the last picture's end, -1 on text.
    src: []i32,
    /// Time, height and width planes over the same slots.
    pos3: []i32,
    delta: i32,

    pub fn init(a: std.mem.Allocator, runs: []const vcfg.Run, images: anytype) !Placed {
        const last = runs[runs.len - 1];
        const n = last.at + last.tokens();
        const pictures = try a.alloc(Picture, images.len);
        errdefer a.free(pictures);
        for (pictures, images) |*p, im| p.* = of(im);
        const src = try a.alloc(i32, n);
        errdefer a.free(src);
        const pos3 = try a.alloc(i32, 3 * n);
        errdefer a.free(pos3);
        return .{ .pictures = pictures, .src = src, .pos3 = pos3, .delta = try vcfg.layout(n, runs, src, pos3) };
    }

    pub fn deinit(self: *Placed, a: std.mem.Allocator) void {
        a.free(self.pictures);
        a.free(self.src);
        a.free(self.pos3);
        self.* = undefined;
    }

    pub fn position(self: *const Placed, slot: u32) [3]i32 {
        const n = self.src.len;
        if (slot >= n) return @splat(@as(i32, @intCast(slot)) + self.delta);
        return .{ self.pos3[slot], self.pos3[n + slot], self.pos3[2 * n + slot] };
    }

    /// Whether any of `rows` slots from `first` holds a picture's row.
    pub fn touches(self: *const Placed, first: usize, rows: usize) bool {
        if (first >= self.src.len) return false;
        for (self.src[first..@min(first + rows, self.src.len)]) |x| if (x >= 0) return true;
        return false;
    }
};

fn of(im: anytype) Picture {
    return .{ .at = im.at, .tokens = im.tokens, .gh = im.gh, .gw = im.gw, .hash = im.hash };
}

/// The slots a kept state shares with a prompt holding `images`: two pictures of one size have the same token ids.
pub fn shared(kept: ?*const Placed, images: anytype) usize {
    const had: []const Picture = if (kept) |k| k.pictures else &.{};
    for (0..@max(had.len, images.len)) |i| {
        if (i >= had.len) return images[i].at;
        if (i >= images.len) return had[i].at;
        if (!std.meta.eql(had[i], of(images[i]))) return @min(had[i].at, images[i].at);
    }
    return std.math.maxInt(usize);
}

test "Hy4 pictures: an image token on text or after the last picture is refused" {
    const c: vcfg.Config = .{};
    const src = [_]i32{ -1, 0, 1 };
    try checkLayoutTokens(c, &.{ 5, c.image_token, c.image_token, 5 }, &src);
    try std.testing.expectError(error.BadImagePlaceholders, checkLayoutTokens(c, &.{ c.image_token, c.image_token }, &src));
    try std.testing.expectError(error.BadImagePlaceholders, checkLayoutTokens(c, &.{ 5, 5, 5, c.image_token }, &src));
}

const TestImage = struct { at: u32, tokens: u32 = 6, gh: u32 = 4, gw: u32 = 4, hash: u64 };

test "Hy4 pictures: slots inside one take rows and columns, and later text counts on from its longer side" {
    const a = std.testing.allocator;
    const images = [_]TestImage{.{ .at = 3, .hash = 1 }};
    var p = try Placed.init(a, &.{.{ .at = 3, .gh = 4, .gw = 4 }}, &images);
    defer p.deinit(a);
    try std.testing.expectEqual([3]i32{ 2, 2, 2 }, p.position(2));
    try std.testing.expectEqual([3]i32{ 3, 3, 5 }, p.position(5)); // the first row's end marker
    try std.testing.expectEqual([3]i32{ 3, 4, 3 }, p.position(6));
    try std.testing.expectEqual([3]i32{ 6, 6, 6 }, p.position(9)); // two rows of three: three positions, six slots
    try std.testing.expectEqual([3]i32{ 97, 97, 97 }, p.position(100));
    try std.testing.expect(p.touches(0, 4) and p.touches(8, 1) and !p.touches(0, 3) and !p.touches(9, 50));
}

test "Hy4 pictures: another picture of the same size ends what a kept state shares" {
    const a = std.testing.allocator;
    const runs = [_]vcfg.Run{ .{ .at = 3, .gh = 4, .gw = 4 }, .{ .at = 20, .gh = 4, .gw = 4 } };
    const first = [_]TestImage{ .{ .at = 3, .hash = 1 }, .{ .at = 20, .hash = 2 } };
    const other = [_]TestImage{ .{ .at = 3, .hash = 1 }, .{ .at = 20, .hash = 3 } };
    const none: []const TestImage = &.{};
    var p = try Placed.init(a, &runs, &first);
    defer p.deinit(a);
    const all: usize = std.math.maxInt(usize);
    try std.testing.expectEqual(all, shared(&p, &first));
    try std.testing.expectEqual(@as(usize, 20), shared(&p, &other));
    try std.testing.expectEqual(@as(usize, 20), shared(&p, first[0..1]));
    try std.testing.expectEqual(@as(usize, 3), shared(&p, none));
    try std.testing.expectEqual(@as(usize, 3), shared(null, &first));
    try std.testing.expectEqual(all, shared(null, none));
}
