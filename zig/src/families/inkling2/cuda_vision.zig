//! Inkling 2 Mini CUDA vision owner: image prep, stream encoding, and prompt-chunk row splicing.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const config = @import("config.zig");
const image = @import("image.zig");
const vision = @import("vision.zig");
const vc = @import("cuda_vision_contract.zig");

pub const Prepared = struct {
    pixels: []f32,
    gh: u32,
    gw: u32,
    tokens: u32,
    hash: u64,
};

pub const ImageRows = struct {
    rows: u64,
    spans: []const vision.Span,
};

/// Encoded BF16 image rows for one request's prompt fill, freed once prefill completes or releases.
pub const Encoded = struct {
    gpa: std.mem.Allocator,
    buf: ?cuda.DeviceBuffer = null,
    spans: []vision.Span = &.{},

    pub fn deinit(self: *Encoded) void {
        if (self.buf) |*b| b.free();
        if (self.spans.len > 0) self.gpa.free(self.spans);
        self.* = .{ .gpa = self.gpa };
    }

    pub fn view(self: *const Encoded) ?ImageRows {
        const b = self.buf orelse return null;
        if (self.spans.len == 0) return null;
        return .{ .rows = b.ptr, .spans = self.spans };
    }
};

/// Validate all prompt images and build splice spans for those ending after prompt position `first`.
pub fn planSpans(
    plan: vc.Plan,
    images: []const lanes.stream.Image,
    prompt_len: usize,
    first: usize,
    gpa: std.mem.Allocator,
) !struct { spans: []vision.Span, total_tokens: u32 } {
    if (images.len == 0) return .{ .spans = &.{}, .total_tokens = 0 };
    const check_spans = try gpa.alloc(vc.Span, images.len);
    defer gpa.free(check_spans);
    for (images, check_spans) |im, *sp| {
        try vc.picture(plan, im.gh, im.gw, im.tokens, im.pixels.len);
        sp.* = .{ .at = im.at, .tokens = im.tokens };
    }
    _ = try vc.placement(plan, check_spans, prompt_len);
    var out: std.ArrayList(vision.Span) = .empty;
    errdefer out.deinit(gpa);
    var row: u32 = 0;
    for (images) |im| {
        if (@as(usize, im.at) + im.tokens <= first) continue;
        try out.append(gpa, .{ .at = im.at, .n = im.tokens, .row = row });
        row += im.tokens;
    }
    return .{ .spans = try out.toOwnedSlice(gpa), .total_tokens = row };
}

/// CUDA vision tower wrapper offered to the native server via cuda_vision_offer.
pub const Vision = struct {
    pub const template_wraps = true;
    pub const part_type = "image";

    gpa: std.mem.Allocator,
    io: std.Io,
    d: *const cuda.Driver,
    tower: *vision.Tower,
    plan: vc.Plan,
    marks: struct { open: u32 = 200005, image: u32 = image.image_token, close: u32 = 200010 } = .{},
    mark_ids: [1]u32 = .{image.image_token},
    limits: vc.Request,

    pub fn init(
        gpa: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        dir: []const u8,
        c: *const config.Config,
        lim: vc.Request,
    ) !*Vision {
        const plan = (try vc.admit(c, lim)) orelse return error.Inkling2VisionTextOnly;
        const tower = try vision.Tower.load(gpa, io, d, dir, c.vision, plan.image_tokens);
        errdefer tower.deinit();
        const v = try gpa.create(Vision);
        v.* = .{
            .gpa = gpa,
            .io = io,
            .d = d,
            .tower = tower,
            .plan = plan,
            .marks = .{ .image = c.image_token },
            .mark_ids = .{c.image_token},
            .limits = .{ .image_tokens = plan.image_tokens, .max_images = plan.max_images },
        };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn prepare(v: *Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !Prepared {
        const cap = @min(max_tokens, v.limits.image_tokens);
        if (cap == 0) return error.Inkling2VisionTokens;
        const p = try image.prepare(v.io, a, bytes, cap);
        return .{
            .pixels = p.pixels,
            .gh = p.rows,
            .gw = p.cols,
            .tokens = p.tokens(),
            .hash = core.picture.identity.withGrid(
                core.picture.identity.ofBytes(0x1c2d, bytes),
                .{ p.rows, p.cols },
            ),
        };
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return vc.problem(err) orelse image.explain(err);
    }

    /// Encode prompt images ending after `first` into a lane-owned BF16 device buffer.
    pub fn encodeStream(
        v: *Vision,
        s: cuda.Stream,
        images: []const lanes.stream.Image,
        prompt_len: usize,
        first: usize,
    ) !Encoded {
        const planned = try planSpans(v.plan, images, prompt_len, first, v.gpa);
        errdefer if (planned.spans.len > 0) v.gpa.free(planned.spans);
        if (planned.total_tokens == 0) return .{ .gpa = v.gpa };
        const row_bytes: usize = @as(usize, v.tower.hidden) * 2;
        var buf = try cuda.DeviceBuffer.alloc(v.d, @as(usize, planned.total_tokens) * row_bytes);
        errdefer {
            s.synchronize() catch {}; // an earlier image's encode may still be writing `buf`
            buf.free();
        }
        var row: usize = 0;
        for (images) |im| {
            if (@as(usize, im.at) + im.tokens <= first) continue;
            const p: image.Prepared = .{ .pixels = @constCast(im.pixels), .rows = im.gh, .cols = im.gw };
            try v.tower.encode(s, p, buf.ptr + row * row_bytes);
            row += im.tokens;
        }
        return .{ .gpa = v.gpa, .buf = buf, .spans = planned.spans };
    }
};
