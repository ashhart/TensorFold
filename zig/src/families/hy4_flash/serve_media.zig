//! Pictures in a served prompt: their rows from the tower, and where a chunk swaps them for its placeholders.
const std = @import("std");
const lanes = @import("lanes");
const ihc = @import("ihc.zig");
const serve = @import("serve_metal.zig");
const vision_prompt = @import("vision_prompt.zig");

pub const Pictures = struct {
    placed: vision_prompt.Placed,
    /// The pictures' rows from row `first` on, until the prompt is read.
    rows: []u16 = &.{},
    first: usize = 0,

    pub fn deinit(self: *Pictures, a: std.mem.Allocator) void {
        self.placed.deinit(a);
        a.free(self.rows);
        self.* = undefined;
    }
};

pub fn drop(self: *serve.Metal, c: *serve.Cache) void {
    if (c.pictures) |*p| p.deinit(self.gpa);
    c.pictures = null;
}

/// `c`'s pictures for a prompt that keeps its first `reused` slots; those wholly inside them are not read again.
pub fn begin(self: *serve.Metal, c: *serve.Cache, s: *lanes.Stream, reused: u32) !void {
    drop(self, c);
    if (s.images.len == 0) return;
    const v = self.vision orelse return error.NoHy4Vision;
    const plan = try vision_prompt.validatePlaceholders(v.c, v.limits.max_images, s.prompt(), s.images, reused);
    const runs = plan.runs[0..plan.count];
    c.pictures = .{ .placed = try .init(self.gpa, runs, s.images), .first = plan.skip_feat_rows };
    const p = &c.pictures.?;
    try vision_prompt.checkLayoutTokens(v.c, s.prompt(), p.placed.src);
    const wide = v.c.out_hidden;
    p.rows = try self.gpa.alloc(u16, plan.enc_feat_rows * wide);
    var at: usize = 0;
    for (s.images[plan.skip_imgs..], runs[plan.skip_imgs..]) |im, run| {
        const n = run.tokens() * wide;
        try v.encode(self.queue, im.pixels, run.gh, run.gw, p.rows[at..][0..n]);
        at += n;
    }
}

/// The prompt is read: only the positions are still needed.
pub fn finish(self: *serve.Metal, c: *serve.Cache) void {
    if (c.pictures) |*p| {
        self.gpa.free(p.rows);
        p.rows = &.{};
    }
}

/// Picture rows over the embedded placeholders of `n` slots from `start`, in every hidden stream.
pub fn splice(self: *serve.Metal, p: *const Pictures, start: usize, n: usize) !void {
    const wide = self.vision.?.c.out_hidden;
    const x = self.frame.streams[0];
    const all = x.buffer.slice(u16, x.offset / 2 + n * ihc.streams * wide)[x.offset / 2 ..];
    for (0..n) |r| {
        if (start + r >= p.placed.src.len) return;
        const src = p.placed.src[start + r];
        if (src < 0) continue;
        const row = @as(usize, @intCast(src)) - p.first;
        if ((row + 1) * wide > p.rows.len) return error.BadImagePlaceholders;
        for (0..ihc.streams) |k| @memcpy(all[(r * ihc.streams + k) * wide ..][0..wide], p.rows[row * wide ..][0..wide]);
    }
}
