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

const ResumePic = struct { at: u32, tokens: u32, gh: u32, gw: u32, pixels: []const f32, hash: u64 };

test "Hy4 pictures: resume boundaries, manual layout, shared prefix and malformed markers" {
    const t = std.testing;
    const a = t.allocator;
    const c: vcfg.Config = .{};
    const px = try a.alloc(f32, 16 * vcfg.patch_width);
    defer a.free(px);
    @memset(px, 0);
    const pic1 = ResumePic{ .at = 3, .tokens = 6, .gh = 4, .gw = 4, .pixels = px, .hash = 11 };
    const pic2 = ResumePic{ .at = 12, .tokens = 4, .gh = 2, .gw = 6, .pixels = px[0 .. 12 * vcfg.patch_width], .hash = 22 };
    const images = [_]ResumePic{ pic1, pic2 };
    const runs = [_]vcfg.Run{ .{ .at = 3, .gh = 4, .gw = 4 }, .{ .at = 12, .gh = 2, .gw = 6 } };
    try t.expectEqual(@as(u32, 6), runs[0].tokens());
    try t.expectEqual(@as(u32, 4), runs[1].tokens());
    try t.expectEqual(@as(u32, 9), pic1.at + pic1.tokens);
    try t.expectEqual(@as(u32, 16), pic2.at + pic2.tokens);
    try t.expectEqual(@as(usize, 28), runs[0].patchesCount() + runs[1].patchesCount());

    var ids: [19]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(1000 + i);
    ids[2] = c.image_start;
    for (ids[3..9]) |*id| id.* = c.image_token;
    ids[9] = c.image_end;
    ids[11] = c.image_start;
    for (ids[12..16]) |*id| id.* = c.image_token;
    ids[16] = c.image_end;

    // Manual layout oracle for the two pictures (no vcfg.layout call).
    const want_src = [_]i32{ -1, -1, -1, 0, 1, 2, 3, 4, 5, -1, -1, -1, 6, 7, 8, 9 };
    const want_t = [_]i32{ 0, 1, 2, 3, 3, 3, 3, 3, 3, 6, 7, 8, 9, 9, 9, 9 };
    const want_h = [_]i32{ 0, 1, 2, 3, 3, 3, 4, 4, 4, 6, 7, 8, 9, 9, 9, 9 };
    const want_w = [_]i32{ 0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const initial_plan = try validatePlaceholders(c, 16, &ids, &images, 0);
    var placed = try Placed.init(a, initial_plan.runs[0..initial_plan.count], &images);
    defer placed.deinit(a);
    try t.expectEqualSlices(i32, &want_src, placed.src);
    try t.expectEqualSlices(i32, &want_t, placed.pos3[0..16]);
    try t.expectEqualSlices(i32, &want_h, placed.pos3[16..32]);
    try t.expectEqualSlices(i32, &want_w, placed.pos3[32..48]);
    try t.expectEqual(@as(i32, -3), placed.delta);
    for (0..19) |slot| {
        const got = placed.position(@intCast(slot));
        if (slot < 16) {
            try t.expectEqual([3]i32{ want_t[slot], want_h[slot], want_w[slot] }, got);
        } else {
            const v: i32 = @intCast(slot - 3);
            try t.expectEqual([3]i32{ v, v, v }, got);
        }
    }
    try t.expectEqual([3]i32{ 97, 97, 97 }, placed.position(100));

    // Sweep resumed_at through both exclusive ends (9 and 16).
    var at: usize = 0;
    while (at <= 18) : (at += 1) {
        const plan = try validatePlaceholders(c, 16, &ids, &images, at);
        const skip_imgs: usize = if (at < 9) 0 else if (at < 16) 1 else 2;
        const skip_rows: usize = if (at < 9) 0 else if (at < 16) 6 else 10;
        try t.expectEqual(skip_imgs, plan.skip_imgs);
        try t.expectEqual(skip_rows, plan.skip_feat_rows);
        try t.expectEqual(@as(usize, 10) - skip_rows, plan.enc_feat_rows);
        try t.expectEqual(@as(usize, 2), plan.count);
        try t.expectEqual(@as(usize, 28), plan.total_patches);
        try t.expectEqual(@as(usize, 2) - skip_imgs, 2 - plan.skip_imgs);
        // Every remaining source feature row maps to its manual slot and 3D position.
        var seen_rows: usize = 0;
        for (placed.src, 0..) |src_row, slot| {
            if (src_row < 0 or src_row < @as(i32, @intCast(plan.skip_feat_rows))) continue;
            seen_rows += 1;
            try t.expect(src_row >= @as(i32, @intCast(skip_rows)));
            try t.expectEqual([3]i32{ want_t[slot], want_h[slot], want_w[slot] }, placed.position(@intCast(slot)));
        }
        try t.expectEqual(@as(usize, 10) - skip_rows, seen_rows);
    }
    // Touch edges, crossing spans and zero rows.
    try t.expect(!placed.touches(0, 3));
    try t.expect(!placed.touches(2, 1));
    try t.expect(placed.touches(3, 1));
    try t.expect(placed.touches(8, 1));
    try t.expect(!placed.touches(9, 1));
    try t.expect(!placed.touches(11, 1));
    try t.expect(placed.touches(12, 1));
    try t.expect(placed.touches(15, 1));
    try t.expect(!placed.touches(16, 1));
    try t.expect(!placed.touches(3, 0));
    try t.expect(!placed.touches(0, 0));
    try t.expect(!placed.touches(100, 0));
    try t.expect(placed.touches(0, 4));
    try t.expect(placed.touches(9, 4));
    try t.expect(!placed.touches(9, 3));
    try t.expect(placed.touches(13, 5));
    try t.expect(placed.touches(8, 2));
    try t.expect(!placed.touches(9, 2));

    // Hash only, equal-count grid swap, and a one-slot start shift end sharing at the first changed slot.
    var hash_changed = images;
    hash_changed[1].hash += 1;
    try t.expectEqual(@as(usize, 12), shared(&placed, &hash_changed));
    const swapped = ResumePic{ .at = 12, .tokens = 4, .gh = 4, .gw = 2, .pixels = px[0 .. 8 * vcfg.patch_width], .hash = 22 };
    try t.expectEqual(@as(u32, 4), vcfg.tokensForGrid(swapped.gh, swapped.gw));
    const grid_changed = [_]ResumePic{ pic1, swapped };
    try t.expectEqual(@as(usize, 12), shared(&placed, &grid_changed));
    const swapped_ids = [_]u32{ 1000, 1001, c.image_start, c.image_token, c.image_token, c.image_token, c.image_token, c.image_token, c.image_token, c.image_end, 1010, c.image_start };
    var swapped_plan_ids: [18]u32 = undefined;
    @memcpy(swapped_plan_ids[0..12], &swapped_ids);
    for (swapped_plan_ids[12..16]) |*id| id.* = c.image_token;
    swapped_plan_ids[16] = c.image_end;
    swapped_plan_ids[17] = 1017;
    _ = try validatePlaceholders(c, 16, &swapped_plan_ids, &grid_changed, 0);

    var shifted_ids: [20]u32 = undefined;
    for (&shifted_ids, 0..) |*id, i| id.* = @intCast(2000 + i);
    shifted_ids[2] = c.image_start;
    for (shifted_ids[3..9]) |*id| id.* = c.image_token;
    shifted_ids[9] = c.image_end;
    shifted_ids[12] = c.image_start;
    for (shifted_ids[13..17]) |*id| id.* = c.image_token;
    shifted_ids[17] = c.image_end;
    const shifted_pic2 = ResumePic{ .at = 13, .tokens = 4, .gh = 2, .gw = 6, .pixels = px[0 .. 12 * vcfg.patch_width], .hash = 22 };
    const shifted_images = [_]ResumePic{ pic1, shifted_pic2 };
    const shifted_plan = try validatePlaceholders(c, 16, &shifted_ids, &shifted_images, 0);
    var shifted = try Placed.init(a, shifted_plan.runs[0..shifted_plan.count], &shifted_images);
    defer shifted.deinit(a);
    try t.expectEqual(@as(usize, 2), shifted_plan.count);
    try t.expectEqual(@as(usize, 12), shared(&placed, &shifted_images));
    try t.expectEqual(@as(i32, -1), shifted.src[12]);
    try t.expectEqual(@as(i32, 6), placed.src[12]);

    // A corrupt marker is refused even when every picture is wholly reused.
    var bad = ids;
    bad[2] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &bad, &images, 18));
    bad = ids;
    bad[9] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &bad, &images, 18));
    bad = ids;
    bad[11] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &bad, &images, 18));
    bad = ids;
    bad[16] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &bad, &images, 18));
    // Validated placement runs drive a distinct-row partial-resume selection oracle.
    const resume_plan = try validatePlaceholders(c, 16, &ids, &images, 9);
    try t.expectEqual(@as(usize, 1), resume_plan.skip_imgs);
    try t.expectEqual(@as(usize, 6), resume_plan.skip_feat_rows);
    var resumed = try Placed.init(a, resume_plan.runs[0..resume_plan.count], &images);
    defer resumed.deinit(a);
    var features: [10]u16 = undefined;
    for (&features, 0..) |*v, i| v.* = @intCast(1000 + i);
    var selected: [10]u16 = undefined;
    var selected_n: usize = 0;
    for (resumed.src) |src_row| {
        if (src_row < 0 or src_row < @as(i32, @intCast(resume_plan.skip_feat_rows))) continue;
        selected[selected_n] = features[@intCast(src_row - @as(i32, @intCast(resume_plan.skip_feat_rows)))];
        selected_n += 1;
    }
    try t.expectEqual(@as(usize, 4), selected_n);
    try t.expectEqualSlices(u16, features[0..4], selected[0..4]);
    try t.expectEqual(@as(i32, 6), resumed.src[12]);
    try t.expect(resumed.touches(12, 1));
    // Declared token count and pixel-slice mismatches are refused even when wholly reused.
    var bad_count = images;
    bad_count[0].tokens += 1;
    try t.expectError(error.BadImagePatches, validatePlaceholders(c, 16, &ids, &bad_count, 18));
    var bad_pixels = images;
    bad_pixels[1] = .{ .at = pic2.at, .tokens = pic2.tokens, .gh = pic2.gh, .gw = pic2.gw, .pixels = px[0 .. 11 * vcfg.patch_width], .hash = pic2.hash };
    try t.expectError(error.BadImagePatches, validatePlaceholders(c, 16, &ids, &bad_pixels, 18));
    // A replaced interior placeholder is refused with both edge markers intact, reused or not.
    var interior = ids;
    interior[6] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &interior, &images, 18));
    interior = ids;
    interior[14] = 1500;
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, &interior, &images, 18));
    // Empty and out-of-range caller contracts.
    var no_buf: [1]ResumePic = undefined;
    const no_pics: []const ResumePic = no_buf[0..0];
    try t.expectError(error.BadImageCount, validatePlaceholders(c, 16, &ids, no_pics, 0));
    try t.expectError(error.BadImageCount, validatePlaceholders(c, 0, &ids, &images, 0));
    try t.expectError(error.BadImageCount, validatePlaceholders(c, 1, &ids, &images, 0));
    try t.expectError(error.BadImagePlaceholders, validatePlaceholders(c, 16, ids[0..9], &images, 0));
    try t.expectEqual(std.math.maxInt(usize), shared(null, no_pics));
}
