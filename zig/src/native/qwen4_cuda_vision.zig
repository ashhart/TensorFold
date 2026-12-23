//! Clef-2's single CUDA lane borrows image and frame-pair rows from the shared BF16 Qwen-VL tower.
const std = @import("std");
const cuda = @import("cuda");
const Api = @import("engine_api");
const L = @import("lanes");
const F = @import("qwen4").family;
const G = F.cuda_gpu.Gpu(cuda);
const E = F.engine.Engine(G);
const D = F.cuda_draw.Drawer(cuda, L, G.Storage);
const Adapter = F.lanes_adapter.Adapter(E, D, L);
const qwen = @import("qwen35").vision.shared;
const vl = @import("core").qwen_vl;
const Allocator = std.mem.Allocator;

pub const Vision = struct {
    pub const template_wraps = true;
    pub const video_time_first = true;
    pub const video = vl.video;
    pub const explain = vl.geometry.problem;

    a: Allocator,
    io: std.Io,
    storage: *G.Storage,
    tower: *qwen.Tower,
    settings: qwen.Settings,
    opts: Api.VisionOpen,
    limits: qwen.media.Limits,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    video_ids: ?[3]u32,
    rows: cuda.DeviceBuffer,
    spans: []E.State.VisionSpan,
    pos3: []i32 = &.{},
    rope3: ?cuda.DeviceBuffer = null,

    fn check(settings: qwen.Settings, hidden: usize, slots: usize, o: Api.VisionOpen, p: *F.Problem) !qwen.media.Limits {
        const c = settings.tower;
        if (slots != 1) return p.reject("Clef-2: --vision requires one lane");
        if (c.depth != 27 or c.hidden != 1152 or c.heads != 16 or c.intermediate != 4304 or c.out_hidden != 2048 or hidden != c.out_hidden)
            return p.reject("Clef-2: unsupported CUDA vision tower geometry");
        if (c.vision_start != 248053 or c.vision_end != 248054 or c.image_token != 248056 or c.video_token != 248057)
            return p.reject("Clef-2: unsupported vision marker ids");
        var l: qwen.media.Limits = .{ .image_tokens = o.image_tokens, .max_images = o.max_images };
        if (settings.processor.video_max_pixels != null and o.max_videos > 0 and o.video_tokens > 0 and o.max_frames >= 2) {
            l.video_tokens = o.video_tokens;
            l.max_videos = o.max_videos;
            l.max_frames = o.max_frames;
        }
        qwen.media.checkLimits(l) catch return p.reject("Clef-2: unsupported image or video limits");
        return l;
    }

    pub fn planBytes(a: Allocator, io: std.Io, dir: []const u8, hidden: usize, slots: usize, o: Api.VisionOpen, p: *F.Problem) !u64 {
        const settings = try qwen.Settings.readWithVideo(a, io, dir, true) orelse return p.reject("Clef-2: --vision requires vision_config");
        const c = settings.tower;
        const l = try check(settings, hidden, slots, o, p);
        return qwen.Tower.weightBytes(c) + qwen.Tower.scratchBytes(c, qwen.max_patches) + qwen.media.maxRows(l) * hidden * 2;
    }

    pub fn open(a: Allocator, io: std.Io, storage: *G.Storage, dir: []const u8, hidden: usize, slots: usize, o: Api.VisionOpen, p: *F.Problem) !*Vision {
        const settings = try qwen.Settings.readWithVideo(a, io, dir, true) orelse return p.reject("Clef-2: --vision requires vision_config");
        const c = settings.tower;
        const l = try check(settings, hidden, slots, o, p);
        try storage.enter();
        const v = try a.create(Vision);
        errdefer a.destroy(v);
        const tower = try qwen.Tower.load(a, io, storage.driver, storage.stream, dir, c);
        errdefer tower.deinit();
        const spans = try a.alloc(E.State.VisionSpan, qwen.media.maxRuns(l));
        errdefer a.free(spans);
        const rows = try storage.allocate(qwen.media.maxRows(l) * hidden * 2);
        v.* = .{
            .a = a,
            .io = io,
            .storage = storage,
            .tower = tower,
            .settings = settings,
            .opts = o,
            .limits = l,
            .marks = .{ .open = c.vision_start, .image = c.image_token, .close = c.vision_end },
            .mark_ids = .{ c.vision_start, c.image_token, c.vision_end },
            .video_ids = if (l.max_videos != 0) .{ c.vision_start, c.video_token.?, c.vision_end } else null,
            .rows = rows,
            .spans = spans,
        };
        return v;
    }

    pub fn deinitDrained(v: *Vision) void {
        if (v.rope3) |*r3| r3.free();
        v.a.free(v.pos3);
        v.a.free(v.spans);
        v.rows.free();
        v.tower.deinit();
        v.a.destroy(v);
    }

    pub fn offer(v: *Vision) Api.Vision {
        return @import("cuda_vision_offer.zig").offer(@as(?*Vision, v), v.opts).?;
    }

    pub fn prepare(v: *const Vision, a: Allocator, bytes: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        if (max_tokens == 0 or max_tokens > v.limits.image_tokens) return error.BadImageLimits;
        return v.settings.prepare(v.io, a, bytes, max_tokens);
    }

    pub fn prepareVideo(v: *const Vision, a: Allocator, src: video.Source, max_tokens: u32, max_frames: u32) !video.Prepared {
        if (max_tokens > v.limits.video_tokens or max_frames > v.limits.max_frames) return error.BadVideoLimits;
        const indices = try video.sample(a, src, max_frames);
        defer a.free(indices);
        const pairs = (indices.len + 1) / 2;
        const per_pair = qwen.max_patches / (qwen.merge * qwen.merge);
        const budget = try videoBudget(max_tokens, pairs, per_pair);
        const clip = try video.prepare(a, src, v.settings.processor, budget, max_frames);
        // smartResize keeps at least one merged patch along each side, even on very wide frames.
        if (clip.groups.len != pairs) return error.BadVideo;
        for (clip.groups) |group| if (group.tokens > budget / pairs) return error.VideoTooLarge;
        return clip;
    }

    pub fn hook(v: *Vision) Adapter.VisionHook {
        return .{ .ctx = v, .encode = encodeSlot, .release = releaseSlot };
    }

    fn releaseSlot(ctx: *anyopaque, slot: usize) void {
        if (slot != 0) return;
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (v.rope3) |*r3| {
            v.storage.drain() catch {};
            r3.free();
            v.rope3 = null;
        }
        v.a.free(v.pos3);
        v.pos3 = &.{};
    }

    fn encodeSlot(ctx: *anyopaque, s: *L.Stream, slot: usize, from: usize) anyerror!E.State.Vision {
        if (slot != 0) return error.Qwen4NoStreamSlot;
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (v.pos3.len != 0) return error.Qwen4VisionSlotBusy;
        const tower = v.tower;
        var plan = try qwen.media.placeholders(v.a, tower.c, s.prompt(), s.images, v.limits);
        defer plan.deinit();
        const last = s.images[s.images.len - 1];
        const end = last.at + last.tokens;
        const pos3 = try v.a.alloc(i32, 3 * @as(usize, end));
        errdefer v.a.free(pos3);
        interleave(plan.pos, pos3);
        const axes_host = try v.a.alloc(i32, 3 * @as(usize, end));
        defer v.a.free(axes_host);
        const full_n = plan.pos.len / 3;
        for (0..3) |ax| @memcpy(axes_host[ax * end ..][0..end], plan.pos[ax * full_n ..][0..end]);
        try v.storage.enter();
        var rope3 = try cuda.DeviceBuffer.fromHost(v.storage.driver, std.mem.sliceAsBytes(axes_host));
        errdefer rope3.free();
        var row: u32 = 0;
        var span_count: usize = 0;
        for (s.images) |im| {
            if (@as(usize, im.at) + im.tokens <= from) continue;
            const out = v.rows.ptr + row * tower.c.out_hidden * 2;
            try tower.encode(im.pixels, &.{.{ .h = im.gh, .w = im.gw }}, out);
            v.spans[span_count] = .{ .at = im.at, .n = im.tokens, .row = row };
            span_count += 1;
            row += im.tokens;
        }
        v.pos3 = pos3;
        v.rope3 = rope3;
        return .{
            .rows = v.rows,
            .spans = v.spans[0..span_count],
            .pos3 = pos3,
            .rope3 = rope3,
            .frame_end = end,
            .delta = plan.delta,
        };
    }
};

/// Each temporal pair uses one tower call and the same resized grid, with at least one token.
fn videoBudget(max_tokens: u32, pairs: usize, per_pair: usize) !u32 {
    if (pairs == 0 or pairs > max_tokens) return error.VideoTooLarge;
    return @intCast(@min(max_tokens, pairs * per_pair));
}

test "Clef-2 CUDA vision: video budgets cover every frame pair and cap each tower call" {
    try std.testing.expectError(error.VideoTooLarge, videoBudget(0, 1, 4096));
    try std.testing.expectError(error.VideoTooLarge, videoBudget(1, 2, 4096));
    try std.testing.expectEqual(@as(u32, 2), try videoBudget(2, 2, 4096));
    try std.testing.expectEqual(@as(u32, 8192), try videoBudget(16384, 2, 4096));
}

/// The shared plan stores three full axes. Qwen4 takes one triple per token through the final image.
fn interleave(axes: []const i32, triples: []i32) void {
    const n = axes.len / 3;
    for (0..triples.len / 3) |i| triples[3 * i ..][0..3].* = .{ axes[i], axes[n + i], axes[2 * n + i] };
}

test "Clef-2 CUDA vision: image triples stride over the text suffix of every axis" {
    const axes = [_]i32{ 0, 1, 1, 1, 1, 3, 4, 0, 1, 1, 2, 2, 3, 4, 0, 1, 2, 1, 2, 3, 4 };
    var triples: [15]i32 = undefined;
    interleave(&axes, &triples);
    try std.testing.expectEqualSlices(i32, &.{ 0, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 2, 2 }, &triples);
}
