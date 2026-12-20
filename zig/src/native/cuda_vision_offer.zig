//! What a CUDA family with an image tower offers the server: its processor, image token, markers and limits.
const std = @import("std");
const api = @import("engine_api");
const qwen35 = @import("qwen35");
const nemotron = @import("nemotron");
const Allocator = std.mem.Allocator;

/// Info.vision for a family's tower (Nemotron Omni's, Qwen's, Flash Next's or GLM's); `open` caps Omni's video counts.
pub fn offer(v: anytype, open: ?api.VisionOpen) ?api.Vision {
    const x = v orelse return null;
    const T = @typeInfo(@TypeOf(x)).pointer.child;
    const prepare = struct {
        fn f(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            const t: *T = @ptrCast(@alignCast(ctx));
            const p = try t.prepare(a, bytes, max_tokens);
            return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
        }
    }.f;
    if (comptime T == qwen35.native.vision.Vision) {
        // the template writes Qwen's vision_start and vision_end around the image token itself
        const image = x.shared.image_token;
        return .{ .ctx = x, .prepare = prepare, .image_token = image, .markers = &x.markers, .image_tokens = x.limits.image_tokens, .max_images = x.limits.max_images, .image_share = if (open) |o| o.image_share else .request, .explain = T.explain };
    }
    // a template that writes each image's begin and end itself: the server expands the image token alone
    const wrap: ?[2]u32 = if (@hasDecl(T, "template_wraps")) null else .{ x.marks.open, x.marks.close };
    var out: api.Vision = .{ .ctx = x, .prepare = prepare, .image_token = x.marks.image, .markers = &x.mark_ids, .wrap = wrap, .image_tokens = x.limits.image_tokens, .max_images = x.limits.max_images, .image_share = if (open) |o| o.image_share else .request, .explain = T.explain };
    if (comptime @hasDecl(T, "part_type")) out.part_type = T.part_type; // the template's name for an image part
    if (comptime T == nemotron.native.vision.Vision) {
        // video: the checkpoint's temporal projection, and a reserved token for the template's `<video>`
        if (x.cfg.video_temporal == 2 and x.marks.video != null) if (open) |o| {
            out.video = .{
                .prepare = omniVideo,
                .video_token = x.marks.video.?,
                .video_text = "<video>",
                .group_open = x.marks.open,
                .group_close = x.marks.close,
                .markers = &x.mark_ids,
                .video_tokens = @min(o.video_tokens, x.limits.video_tokens),
                .max_videos = @min(o.max_videos, 16),
                .max_frames = @min(o.max_frames, 256),
            };
        };
        return out;
    }
    if (comptime @hasDecl(T, "prepareVideo")) if (x.video_ids) |*vm| {
        const has_sep = comptime @typeInfo(@TypeOf(vm.*)).array.len == 4;
        out.video = .{
            .prepare = Video(T).prepare,
            .video_token = vm[1],
            .group_open = if (has_sep) vm[0] else x.marks.open,
            .group_close = if (has_sep) vm[3] else x.marks.close,
            .group_separator = if (has_sep) vm[2] else null,
            .markers = vm,
            .video_tokens = x.limits.video_tokens,
            .max_videos = x.limits.max_videos,
            .max_frames = x.limits.max_frames,
        };
        // Qwen's groups: "<t seconds>" before the group's vision_start
        if (comptime @hasDecl(T, "video_time_first")) out.video.?.time_first = vm[1];
        if (comptime @hasDecl(T, "video_groups_replace_markers")) out.video.?.groups_replace_markers = true;
    };
    return out;
}

/// A tower's video prepare behind the server's VideoSource: its frames decoded into the family's sink.
fn Video(comptime T: type) type {
    return struct {
        src: api.VideoSource,

        fn decode(c: *anyopaque, indices: []const u32, sink: *T.video.Sink) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(c));
            const into = struct {
                fn take(s: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                    const g: *T.video.Sink = @ptrCast(@alignCast(s));
                    try g.take(k, rgb, w, h, stride);
                }
            }.take;
            try self.src.decode(self.src.ctx, indices, .{ .ctx = sink, .take = into });
        }

        fn prepare(ctx: *anyopaque, a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
            const t: *T = @ptrCast(@alignCast(ctx));
            var ad: @This() = .{ .src = src };
            const s: T.video.Source = .{ .frames = src.frames, .rate_num = src.rate_num, .rate_den = src.rate_den, .width = src.width, .height = src.height, .ctx = &ad, .decode = decode };
            const p = try t.prepareVideo(a, s, max_tokens, max_frames);
            const groups = try a.alloc(api.PreparedImage, p.groups.len);
            for (groups, p.groups) |*g, q| g.* = .{ .pixels = q.pixels, .gh = q.gh, .gw = q.gw, .tokens = q.tokens, .hash = q.hash };
            const labels: []const []const u8 = if (comptime @hasField(@TypeOf(p), "labels")) p.labels else &.{};
            return .{ .groups = groups, .times = p.times, .labels = labels };
        }
    };
}

/// The server's decoder behind the tower's video source.
const Decoding = struct {
    src: api.VideoSource,

    fn decode(ctx: *anyopaque, indices: []const u32, sink: nemotron.native.vision.video.Sink) anyerror!void {
        const d: *Decoding = @ptrCast(@alignCast(ctx));
        return d.src.decode(d.src.ctx, indices, .{ .ctx = sink.ctx, .take = sink.take });
    }
};

/// Nemotron Omni's video prepare: groups of frames as images, each with its time and the words before it.
fn omniVideo(ctx: *anyopaque, a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
    const t: *nemotron.native.vision.Vision = @ptrCast(@alignCast(ctx));
    var d: Decoding = .{ .src = src };
    const p = try t.prepareVideo(a, .{
        .frames = src.frames,
        .rate_num = src.rate_num,
        .rate_den = src.rate_den,
        .width = src.width,
        .height = src.height,
        .ctx = &d,
        .decode = Decoding.decode,
    }, max_tokens, max_frames);
    defer a.free(p.groups);
    errdefer {
        for (p.groups, p.labels) |g, label| {
            a.free(g.pixels);
            a.free(label);
        }
        a.free(p.times);
        a.free(p.labels);
    }
    const groups = try a.alloc(api.PreparedImage, p.groups.len);
    for (groups, p.groups) |*o, g| o.* = .{ .pixels = g.pixels, .gh = g.gh, .gw = g.gw, .tokens = g.tokens, .hash = g.hash };
    return .{ .groups = groups, .times = p.times, .labels = p.labels };
}

/// The device bytes a family's tower takes beside its text weights on this rank, 0 without --vision.
pub fn weightBytes(comptime F: type, a: Allocator, io: std.Io, o: api.Open) !u64 {
    if (comptime @hasDecl(F, "visionBytes")) if (o.vision != null) return F.visionBytes(a, io, o.dir, o.rank, o.tp); // its holder's rank
    return 0;
}

test "a tower whose template writes its own markers gets no wrapper; other towers get theirs" {
    const Marks = struct { open: u32 = 1, image: u32 = 2, close: u32 = 3 };
    const Limits = struct { image_tokens: u32 = 4, max_images: u32 = 2 };
    const Plain = struct {
        marks: Marks = .{},
        mark_ids: [3]u32 = .{ 1, 2, 3 },
        limits: Limits = .{},
        fn prepare(_: *@This(), _: Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    const Wraps = struct {
        pub const template_wraps = true;
        pub const part_type = "image";
        marks: Marks = .{},
        mark_ids: [3]u32 = .{ 1, 2, 3 },
        limits: Limits = .{},
        fn prepare(_: *@This(), _: Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var plain: Plain = .{};
    var own: Wraps = .{};
    try std.testing.expectEqualStrings("image_url", offer(@as(?*Plain, &plain), null).?.part_type);
    try std.testing.expectEqualStrings("image", offer(@as(?*Wraps, &own), null).?.part_type);
    try std.testing.expectEqual([2]u32{ 1, 3 }, offer(@as(?*Plain, &plain), null).?.wrap.?);
    try std.testing.expect(offer(@as(?*Wraps, &own), null).?.wrap == null);
    try std.testing.expectEqual(@as(u32, 2), offer(@as(?*Wraps, &own), null).?.image_token);
}

test "a Qwen tower's video groups write each pair's time before the group, in place of the template's markers" {
    const Pair = struct { pixels: []f32, gh: u32, gw: u32, tokens: u32, hash: u64 };
    const Qwen = struct {
        pub const template_wraps = true;
        pub const video_time_first = true;
        pub const video_groups_replace_markers = true;
        pub const video = struct {
            pub const Sink = struct {
                pub fn take(_: *Sink, _: usize, _: []const u8, _: u32, _: u32, _: usize) !void {}
            };
            pub const Source = struct { frames: u64, rate_num: u64, rate_den: u64, width: u32, height: u32, ctx: *anyopaque, decode: *const fn (*anyopaque, []const u32, *Sink) anyerror!void };
        };
        marks: struct { open: u32 = 1, image: u32 = 2, close: u32 = 3 } = .{},
        mark_ids: [3]u32 = .{ 1, 2, 3 },
        video_ids: ?[3]u32 = .{ 1, 9, 3 },
        limits: struct { image_tokens: u32 = 4, max_images: u32 = 2, video_tokens: u32 = 64, max_videos: u32 = 1, max_frames: u32 = 8 } = .{},
        fn prepare(_: *@This(), _: Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn prepareVideo(_: *const @This(), _: Allocator, _: video.Source, _: u32, _: u32) !struct { groups: []Pair, times: []f64 } {
            return error.Unused;
        }
        fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var q: Qwen = .{};
    const v = offer(@as(?*Qwen, &q), .{}).?.video.?;
    try std.testing.expectEqual(@as(?u32, 9), v.time_first);
    try std.testing.expect(v.groups_replace_markers);
    try std.testing.expectEqual(@as(u32, 9), v.video_token);
    try std.testing.expectEqual(@as(u32, 64), v.video_tokens);
    q.video_ids = null;
    try std.testing.expect(offer(@as(?*Qwen, &q), .{}).?.video == null);
}

test "actual offer prepares bounded video and plans mixed rows through the shared Vision owner" {
    const Vision = nemotron.native.vision.Vision;
    const Span = @typeInfo(@FieldType(Vision, "spans")).pointer.child;
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: nemotron.native.vision.Vision = undefined;
    v.gpa = a;
    v.spans = &.{};
    v.encoder = null;
    defer v.end();
    v.cfg = .{ .hidden = 1280, .layers = 32, .heads = 16, .ffn = 5120, .eps = 1e-6, .patch = 16, .prefix = 10, .side = 128, .projector_hidden = 20480, .text_hidden = 4096, .final_norm = false, .mean = .{ 0.5, 0.5, 0.5 }, .std = .{ 0.25, 0.25, 0.25 }, .min_patches = 1024, .max_patches = 13312, .max_model_len = 16384, .image_token = 18, .video_temporal = 2 };
    v.marks = .{ .image = 18, .open = 19, .close = 20, .video = 30 };
    v.mark_ids = v.marks.markers();
    v.limits = .{ .image_tokens = 256, .video_tokens = 512, .max_images = 1 };
    const held = offer(@as(?*nemotron.native.vision.Vision, &v), .{ .image_tokens = 256, .video_tokens = 512, .max_frames = 257, .max_videos = 17 }).?;
    try std.testing.expectEqualStrings("image_url", held.part_type);
    try std.testing.expectEqual(@as(u32, 256), held.video.?.max_frames);
    try std.testing.expectEqual(@as(u32, 16), held.video.?.max_videos);
    try std.testing.expectEqual(@as(u32, 512), held.video.?.video_tokens);
    const Fake = struct {
        fn decode(_: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
            const pixels: [64 * 64 * 3]u8 = @splat(1);
            for (indices, 0..) |_, i| try sink.take(sink.ctx, i, &pixels, 64, 64, 64 * 3);
        }
        fn encode(_: *anyopaque, _: @FieldType(nemotron.Engine, "stream"), _: []const api.Image, _: []const Span, _: *const @FieldType(Vision, "rows")) anyerror!void {}
    };
    var dummy: u8 = 0;
    const prepared = try held.video.?.prepare(held.ctx, a, .{ .frames = 30, .rate_num = 30, .rate_den = 1, .width = 64, .height = 64, .ctx = &dummy, .decode = Fake.decode }, 512, 256);
    try std.testing.expectEqual(@as(usize, 1), prepared.groups.len);
    const group = prepared.groups[0];
    try std.testing.expectEqual(@as(u32, 256), group.tokens);
    try std.testing.expect(prepared.labels.len == 1 and prepared.times.len == 1);
    v.rows = .{ .d = undefined, .buf = undefined, .hidden = 4096, .limit = try nemotron.native.vision.reservation(v.limits, true) };
    v.tower.c.text_hidden = 1;
    const images = [_]@import("engine_api").Image{
        .{ .pixels = group.pixels, .gh = group.gh, .gw = group.gw, .tokens = group.tokens, .at = 10 },
        .{ .pixels = group.pixels, .gh = group.gh, .gw = group.gw, .tokens = group.tokens, .at = 400 },
    };
    v.encoder = .{ .ctx = &dummy, .encode = Fake.encode };
    try v.begin(undefined, &images, 0);
    try std.testing.expectEqual(@as(usize, 2), v.spans.len);
    try std.testing.expectEqual(@as(u32, 256), v.spans[1].row);
    try v.begin(undefined, &images, 300);
    try std.testing.expectEqual(@as(usize, 1), v.spans.len);
    try std.testing.expectEqual(@as(u32, 1), v.spans[0].image);
    try std.testing.expectEqual(@as(u32, 0), v.spans[0].row);
    v.encoder = null;
    for ([_]usize{ 0, 300 }) |from| {
        try std.testing.expectError(error.RowShape, v.begin(undefined, &images, from));
        try std.testing.expectEqual(@as(usize, 0), v.spans.len);
    }
    try std.testing.expect(offer(@as(?*nemotron.native.vision.Vision, null), null) == null);
}

fn allocationVideo(a: Allocator) !void {
    var v: nemotron.native.vision.Vision = undefined;
    v.cfg = .{ .hidden = 1280, .layers = 32, .heads = 16, .ffn = 5120, .eps = 1e-6, .patch = 1, .prefix = 10, .side = 128, .projector_hidden = 20480, .text_hidden = 4096, .final_norm = false, .mean = .{ 0.5, 0.5, 0.5 }, .std = .{ 0.25, 0.25, 0.25 }, .min_patches = 4, .max_patches = 13312, .max_model_len = 16384, .image_token = 18, .video_temporal = 2, .video_target_patches = 4 };
    const Fake = struct {
        fn decode(_: *anyopaque, indices: []const u32, sink: api.FrameSink) anyerror!void {
            const pixels: [4 * 4 * 3]u8 = @splat(1);
            for (indices, 0..) |_, i| try sink.take(sink.ctx, i, &pixels, 4, 4, 12);
        }
    };
    var dummy: u8 = 0;
    const p = try omniVideo(&v, a, .{ .frames = 30, .rate_num = 30, .rate_den = 1, .width = 4, .height = 4, .ctx = &dummy, .decode = Fake.decode }, 512, 256);
    defer {
        for (p.groups, p.labels) |g, label| {
            a.free(g.pixels);
            a.free(label);
        }
        a.free(p.groups);
        a.free(p.times);
        a.free(p.labels);
    }
    try std.testing.expectEqual(@as(usize, 1), p.groups.len);
}
test "offer conversion unwinds every allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, allocationVideo, .{});
}

test "actual Qwen offer keeps its image_url type and template-owned markers" {
    var q: qwen35.native.vision.Vision = undefined;
    q.shared.image_token = 57;
    q.markers = .{ 56, 57, 58 };
    q.limits = .{ .image_tokens = 64, .max_images = 2 };
    const held = offer(@as(?*qwen35.native.vision.Vision, &q), null).?;
    try std.testing.expectEqualStrings("image_url", held.part_type);
    try std.testing.expectEqual(@as(u32, 57), held.image_token);
    try std.testing.expectEqualSlices(u32, &q.markers, held.markers);
    try std.testing.expect(held.wrap == null and held.video == null);
}

/// Info.audio for a family's audio encoder (Nemotron 3.5 Transcribe's): its WAV prepare, locator and limits.
pub fn audio(x: ?*nemotron.audio.Audio) ?api.AudioOffer {
    const a = x orelse return null;
    if (a.encoder == null) return null;
    const prepare = struct {
        fn f(ctx: *anyopaque, al: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedAudio {
            _ = ctx;
            var p = try nemotron.audio.prepare(al, bytes);
            if (p.rows > max_tokens) {
                p.deinit(al);
                return error.AudioTooLong;
            }
            return .{ .samples = p.samples, .tokens = p.rows, .hash = p.hash };
        }
    }.f;
    return .{ .ctx = a, .prepare = prepare, .locator = "<|audio|>", .audio_tokens = a.rows.limit, .max_audios = nemotron.audio.max_clips };
}

test "Muse-Glimmer vision offer exposes 4-marker video groups, time_first, separator, and labels" {
    const FakeMedia = struct {
        pub const part_type = "image_url";
        pub const video_time_first = true;
        pub const video = struct {
            pub const Sink = struct {
                pub fn take(_: *Sink, _: usize, _: []const u8, _: u32, _: u32, _: usize) !void {}
            };
            pub const Source = struct { frames: u64, rate_num: u64, rate_den: u64, width: u32, height: u32, ctx: *anyopaque, decode: *const fn (*anyopaque, []const u32, *Sink) anyerror!void };
        };
        marks: struct { open: u32 = 200080, image: u32 = 200092, close: u32 = 200081 } = .{},
        mark_ids: [3]u32 = .{ 200080, 200092, 200081 },
        video_ids: ?[4]u32 = .{ 200082, 200091, 200087, 200083 },
        limits: struct { image_tokens: u32 = 4096, max_images: u32 = 4, video_tokens: u32 = 16384, max_videos: u32 = 2, max_frames: u32 = 256 } = .{},
        fn prepare(_: *@This(), _: Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn prepareVideo(_: *const @This(), a: Allocator, _: video.Source, _: u32, _: u32) !struct { groups: []api.PreparedImage, times: []f64, labels: []const []const u8 } {
            const g = try a.alloc(api.PreparedImage, 1);
            g[0] = .{ .pixels = &.{}, .gh = 4, .gw = 4, .tokens = 1, .hash = 1 };
            const ts = try a.alloc(f64, 1);
            ts[0] = 0.0;
            const lbl = try a.alloc([]const u8, 1);
            lbl[0] = "Time: 0.0s";
            return .{ .groups = g, .times = ts, .labels = lbl };
        }
        fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var fm: FakeMedia = .{};
    const held = offer(@as(?*FakeMedia, &fm), .{}).?;
    try std.testing.expectEqualStrings("image_url", held.part_type);
    try std.testing.expectEqual([2]u32{ 200080, 200081 }, held.wrap.?);
    const v = held.video.?;
    try std.testing.expectEqual(@as(u32, 200082), v.group_open);
    try std.testing.expectEqual(@as(u32, 200091), v.video_token);
    try std.testing.expectEqual(@as(?u32, 200091), v.time_first);
    try std.testing.expectEqual(@as(?u32, 200087), v.group_separator);
    try std.testing.expectEqual(@as(u32, 200083), v.group_close);
    try std.testing.expectEqualSlices(u32, &.{ 200082, 200091, 200087, 200083 }, v.markers);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prep = try v.prepare(held.ctx, arena.allocator(), .{ .frames = 1, .rate_num = 1, .rate_den = 1, .width = 56, .height = 56, .ctx = &fm, .decode = struct {
        fn d(_: *anyopaque, _: []const u32, _: api.FrameSink) anyerror!void {}
    }.d }, 16384, 256);
    try std.testing.expectEqual(@as(usize, 1), prep.groups.len);
    try std.testing.expectEqual(@as(usize, 1), prep.labels.len);
    try std.testing.expectEqualStrings("Time: 0.0s", prep.labels[0]);
}

test "Legacy 3-marker vision offer keeps group_separator null and labels empty" {
    const FakeLegacy = struct {
        pub const part_type = "image_url";
        pub const video = struct {
            pub const Sink = struct {
                pub fn take(_: *Sink, _: usize, _: []const u8, _: u32, _: u32, _: usize) !void {}
            };
            pub const Source = struct { frames: u64, rate_num: u64, rate_den: u64, width: u32, height: u32, ctx: *anyopaque, decode: *const fn (*anyopaque, []const u32, *Sink) anyerror!void };
        };
        marks: struct { open: u32 = 10, image: u32 = 11, close: u32 = 12 } = .{},
        mark_ids: [3]u32 = .{ 10, 11, 12 },
        video_ids: ?[3]u32 = .{ 10, 13, 12 },
        limits: struct { image_tokens: u32 = 1024, max_images: u32 = 2, video_tokens: u32 = 2048, max_videos: u32 = 1, max_frames: u32 = 32 } = .{},
        fn prepare(_: *@This(), _: Allocator, _: []const u8, _: u32) !api.PreparedImage {
            return error.Unused;
        }
        pub fn prepareVideo(_: *const @This(), a: Allocator, _: video.Source, _: u32, _: u32) !struct { groups: []api.PreparedImage, times: []f64 } {
            const g = try a.alloc(api.PreparedImage, 1);
            g[0] = .{ .pixels = &.{}, .gh = 4, .gw = 4, .tokens = 1, .hash = 7 };
            const ts = try a.alloc(f64, 1);
            ts[0] = 0.5;
            return .{ .groups = g, .times = ts };
        }
        fn explain(_: anyerror) ?[]const u8 {
            return null;
        }
    };
    var fm: FakeLegacy = .{};
    const held = offer(@as(?*FakeLegacy, &fm), .{}).?;
    const v = held.video.?;
    try std.testing.expectEqual(@as(u32, 10), v.group_open);
    try std.testing.expectEqual(@as(u32, 13), v.video_token);
    try std.testing.expectEqual(@as(?u32, null), v.group_separator);
    try std.testing.expectEqual(@as(u32, 12), v.group_close);
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const prep = try v.prepare(held.ctx, arena.allocator(), .{ .frames = 1, .rate_num = 1, .rate_den = 1, .width = 56, .height = 56, .ctx = &fm, .decode = struct {
        fn d(_: *anyopaque, _: []const u32, _: api.FrameSink) anyerror!void {}
    }.d }, 2048, 32);
    try std.testing.expectEqual(@as(usize, 1), prep.groups.len);
    try std.testing.expectEqual(@as(usize, 0), prep.labels.len);
}
