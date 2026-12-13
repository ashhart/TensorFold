//! Flash Next's images and videos (--vision): the shared Qwen-VL tower's rows for a request's prompt pass, its frame.
const std = @import("std");
const mtl = @import("metal");
const api = @import("engine_api");
const tf = @import("tensorfold");
const fx = tf.flashnext_engine;
const vl = tf.qwen_vl;
const vp = tf.flashnext_replay.vis_prompt;
const Tower = tf.qwen_vl_tower.Tower;
const Allocator = std.mem.Allocator;

/// Vision tower prefixes tried in order: standard `vision_tower.` first, then `model.vision_tower.` for MLX exports.
const tower_prefixes = [_][]const u8{ tf.qwen_vl_tower.weights.prefix, "model.vision_tower." };

pub const Vision = struct {
    gpa: Allocator,
    c: vl.Config,
    tower: *Tower,
    prep: vp.Prep, // fn_attn_prep_mrope
    capacity: u32, // image tokens one request holds (--vision-image-tokens)
    max_images: u32, // and images (--vision-max-images)
    markers: [3]u32, // vision_start, image_pad, vision_end: text that spells one stays text
    video_markers: [3]u32, // vision_start, video_pad, vision_end
    video: api.VisionOpen, // the video limits the server was started with

    /// Buffers to keep resident with the engine's.
    pub fn buffers(v: *const Vision) [2]mtl.Buffer {
        return v.tower.buffers();
    }

    pub fn deinit(v: *Vision) void {
        v.prep.deinit();
        v.tower.deinit();
        v.gpa.destroy(v);
    }
};

/// The checkpoint's tower for the replay engine's width under its rope, for `o.image_tokens` image tokens a request.
pub fn open(gpa: Allocator, io: std.Io, eng: *fx.Engine, dir: []const u8, o: api.VisionOpen, a: Allocator, why: *[]const u8) !*Vision {
    if (eng.r.tp != null) {
        why.* = "--vision: images are not read across a Flash Next pair yet; serve on one Mac, or leave --vision out";
        return error.VisionOnPair;
    }
    const c = try configuration(io, dir, a, why);
    if (c.out_hidden != eng.r.shape.hidden or eng.r.shape.hc_count != 4) {
        why.* = "--vision: the image tower's output width or the text's M-RoPE sections do not match Flash Next's";
        return error.VisionShape;
    }
    const v = try gpa.create(Vision);
    errdefer gpa.destroy(v);
    const videos = c.video_token != null;
    v.* = .{ .gpa = gpa, .c = c, .tower = undefined, .prep = undefined, .capacity = try std.math.add(u32, o.image_tokens, if (videos) o.video_tokens else 0), .max_images = o.max_images, .markers = .{ c.vision_start, c.image_token, c.vision_end }, .video_markers = .{ c.vision_start, c.video_token orelse 0, c.vision_end }, .video = o };
    const planned = try plan(a, c, o);
    const Factory = struct {
        run: *tf.flashnext_replay.Run,
        pub fn buffer(f: @This(), n: usize, options: usize) !mtl.Buffer {
            return f.run.allocateOptions(n, options);
        }
    };
    const Build = struct {
        gpa: Allocator,
        io: std.Io,
        eng: *fx.Engine,
        dir: []const u8,
        c: vl.Config,
        largest: u32,
        fn load(it: @This()) !*Tower {
            return Tower.loadWithPrefixes(it.gpa, it.io, it.eng.r.device, it.dir, it.c, it.largest, Factory{ .run = it.eng.r }, &tower_prefixes);
        }
    };
    v.tower = try memory.loadTower(*Tower, eng.r, try planned.memory.tower(), Build{
        .gpa = gpa,
        .io = io,
        .eng = eng,
        .dir = dir,
        .c = c,
        .largest = planned.largest,
    }, Build.load);
    errdefer v.tower.deinit();
    v.prep = try vp.Prep.initForShape(eng.r.device, gpa, eng.r.shape, eng.r.rotary_pipe != null);
    std.log.info("flash next: image tower loaded ({d:.2} GiB with scratch for {d} tokens a pass; {d} image and {d} video tokens a request)", .{ @as(f64, @floatFromInt(v.tower.bytes)) / (1 << 30), planned.largest, o.image_tokens, if (videos) o.video_tokens else 0 });
    return v;
}

const memory = tf.flashnext_replay.vision_memory;

fn configuration(io: std.Io, dir: []const u8, a: Allocator, why: *[]const u8) !vl.Config {
    const read = struct {
        fn f(al: Allocator, i: std.Io, d: []const u8, name: []const u8) ?[]const u8 {
            const path = std.fs.path.join(al, &.{ d, name }) catch return null;
            return std.Io.Dir.cwd().readFileAlloc(i, path, al, .limited(16 << 20)) catch null;
        }
    }.f;
    const config = read(a, io, dir, "config.json") orelse return error.NoConfig;
    const c = (vl.Config.parse(a, config, read(a, io, dir, "preprocessor_config.json"), read(a, io, dir, "processor_config.json")) catch |err| {
        why.* = "--vision: this checkpoint's vision_config or image processor names a tower the native engine does not read";
        return err;
    }) orelse {
        why.* = try std.fmt.allocPrint(a, "--vision: {s} has no image tower (its config.json names no vision_config)", .{dir});
        return error.NoVisionTower;
    };
    const mc = try tf.flashnext_config.parse(a, config);
    const sh = tf.flashnext_shape.matchConfig(&mc) catch {
        why.* = "--vision: the image tower's output width or the text's M-RoPE sections do not match Flash Next's";
        return error.VisionShape;
    };
    if (c.out_hidden != sh.hidden or sh.hc_count != 4 or !mc.mrope_interleaved or !std.mem.eql(usize, &mc.mrope_section, &sh.mrope_section) or mc.rotary_dim != sh.rotary_dim) {
        why.* = "--vision: the image tower's output width or the text's M-RoPE sections do not match Flash Next's";
        return error.VisionShape;
    }
    return c;
}

const Planned = struct { memory: memory.Plan, largest: u32 };

fn plan(a: Allocator, c: vl.Config, o: api.VisionOpen) !Planned {
    const videos = c.video_token != null;
    const per = @as(u64, c.factor()) * c.factor();
    const image_most = @min(@as(u64, o.image_tokens), c.max_pixels / per);
    const pair_most = if (videos) @min(@as(u64, o.video_tokens), c.max_pixels / (vl.video.min_frames * per)) else 0;
    const largest: u32 = @intCast(@max(image_most, pair_most));
    if (largest == 0) return error.ImageTooLarge;
    const tower = try tf.qwen_vl_tower.tower.memoryPlan(a, c, largest);
    const total = try std.math.add(u64, o.image_tokens, if (videos) o.video_tokens else 0);
    const row: u64 = @as(u64, c.out_hidden) * 2;
    return .{ .largest = largest, .memory = .{
        .source = tower.source,
        .weights = tower.weights,
        .scratch = tower.scratch,
        .rows = try std.math.mul(u64, total, 4 * row),
        .temporary = try std.math.mul(u64, largest, row),
    } };
}

pub fn budgetSettings(io: std.Io, dir: []const u8, vision: ?api.VisionOpen, paired: bool, a: Allocator, why: *[]const u8, settings: anytype) !@TypeOf(settings) {
    const o = vision orelse return settings;
    if (paired) {
        why.* = "--vision: images are not read across a Flash Next pair yet; serve on one Mac, or leave --vision out";
        return error.VisionOnPair;
    }
    const c = try configuration(io, dir, a, why);
    const p = try plan(a, c, o);
    return memory.withPlan(settings, p.memory);
}

/// The request's images through the tower (not those ending by `from`), framed standard (`standard`) or shifted.
pub fn build(v: *Vision, eng: *fx.Engine, a: Allocator, images: []const api.Image, prompt_len: usize, from: usize, standard: bool) !*vp.VisPrompt {
    if (images.len == 0) return error.BadImageSpans;
    if (eng.r.shape.hc_count != 4) return error.VisionShape;
    const merge = v.c.merge;
    var total: usize = 0;
    var uncached_total: usize = 0;
    var uncached_most: usize = 0;
    const spans = try a.alloc(vp.Span, images.len);
    for (images, spans, 0..) |img, *s, i| {
        if (img.gh % merge != 0 or img.gw % merge != 0 or img.tokens * merge * merge != img.gh * img.gw) return error.ImageGrid;
        if (@as(usize, img.at) + img.tokens > prompt_len or (i > 0 and img.at < spans[i - 1].at + spans[i - 1].n)) return error.ImageOutOfPrompt;
        const cached = @as(usize, img.at) + img.tokens <= from;
        s.* = .{ .at = img.at, .n = img.tokens, .mh = img.gh / merge, .mw = img.gw / merge, .row = if (cached) 0 else @intCast(uncached_total) };
        total += img.tokens;
        if (!cached) {
            uncached_total += img.tokens;
            uncached_most = @max(uncached_most, img.tokens);
        }
    }
    if (total > v.capacity) return error.ImageTooLarge;
    var rows: ?mtl.Buffer = null;
    errdefer if (rows) |b| b.deinit();
    if (uncached_total > 0) {
        const row: usize = @as(usize, v.c.out_hidden) * 2;
        const storage = try memory.outputs(mtl.Buffer, eng.r, uncached_total, uncached_most, row, mtl.ResourceOptions.shared);
        rows = storage.rows;
        const out = storage.temporary;
        defer out.deinit();
        const t0 = @import("sys").machAbsoluteTime();
        for (images, spans) |img, s| { // one image a pass: the tower's host-written tables are one image's
            if (s.at + s.n <= from) continue; // a restored state holds its rows
            try v.tower.image(eng.r.queue, img.pixels, img.gh, img.gw, .{ .buf = out });
            const src = out.contents();
            const dst = rows.?.contents();
            for (0..s.n) |k| for (0..4) |stream| @memcpy(dst[((s.row + k) * 4 + stream) * row ..][0..row], src[k * row ..][0..row]);
        }
        std.log.info("flash next vision: {d} images, {d} tokens through the tower in {d:.1} ms", .{ images.len, uncached_total, @as(f64, @floatFromInt(@import("sys").machAbsoluteTime() - t0)) / 24e3 });
    }
    const p = try a.create(vp.VisPrompt);
    const last = spans[spans.len - 1];
    const pos3 = if (standard) try vp.standardFrame(a, spans) else try vp.frame(a, spans);
    p.* = .{ .rows = rows, .spans = spans, .pos3 = pos3, .frame_end = last.at + last.n, .delta = if (standard) @intCast(-vp.shiftOf(spans)) else 0, .prep = v.prep.prep };
    return p;
}

/// An image request's cache words: the server's image-keyed ones, the frame (vis_prompt.frameKey) in the first.
pub fn key(a: Allocator, r: *const api.Request) ![]const u32 {
    const f = vp.frameKey(r.images);
    if (f == 0) return r.cacheKey();
    const k = try a.dupe(u32, r.cacheKey());
    k[0] = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(f, std.mem.asBytes(&k[0])) & 0x7fff_ffff));
    return k;
}

/// The engine's prompt pass is over: its image rows go.
pub fn release(eng: *fx.Engine, p: ?*vp.VisPrompt) void {
    eng.m.vis = null;
    if (p) |q| if (q.rows) |b| b.deinit();
}

/// Info.vision for a host: images, and videos when the checkpoint names a video token.
pub fn offer(v: *Vision, ctx: *anyopaque, prepare_image: @FieldType(api.Vision, "prepare"), prepare_video: @FieldType(api.VideoOffer, "prepare")) api.Vision {
    var o: api.Vision = .{ .ctx = ctx, .prepare = prepare_image, .image_token = v.c.image_token, .markers = &v.markers, .image_tokens = v.video.image_tokens, .max_images = v.max_images, .image_share = v.video.image_share, .explain = vl.geometry.problem };
    if (v.c.video_token) |t| o.video = .{ .prepare = prepare_video, .video_token = t, .group_open = v.c.vision_start, .group_close = v.c.vision_end, .time_first = t, .markers = &v.video_markers, .video_tokens = v.video.video_tokens, .max_videos = v.video.max_videos, .max_frames = v.video.max_frames };
    return o;
}

/// Info.vision's prepares, on the HTTP thread, for a host holding the tower in `vis` and its reader in `io`.
pub fn Prepare(comptime Host: type) type {
    return struct {
        /// The tower's patches for an image's bytes.
        pub fn image(ctx: *anyopaque, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
            const h: *Host = @ptrCast(@alignCast(ctx));
            return prepare(h.vis.?, h.io, a, bytes, max_tokens);
        }
        pub fn video(ctx: *anyopaque, a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
            const h: *Host = @ptrCast(@alignCast(ctx));
            return prepareVideo(h.vis.?, a, src, max_tokens, max_frames);
        }
    };
}

/// Info.vision's video prepare: a decoded video's frames to the tower's pairs (core/qwen_vl video), on the HTTP thread.
pub fn prepareVideo(v: *const Vision, a: Allocator, src: api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!api.PreparedVideo {
    const Adapter = struct {
        src: api.VideoSource,
        fn decode(c: *anyopaque, indices: []const u32, sink: *vl.video.Sink) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(c));
            const into = struct {
                fn take(s: *anyopaque, k: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
                    const g: *vl.video.Sink = @ptrCast(@alignCast(s));
                    try g.take(k, rgb, w, h, stride);
                }
            }.take;
            try self.src.decode(self.src.ctx, indices, .{ .ctx = sink, .take = into });
        }
    };
    var ad: Adapter = .{ .src = src };
    const s: vl.video.Source = .{ .frames = src.frames, .rate_num = src.rate_num, .rate_den = src.rate_den, .width = src.width, .height = src.height, .ctx = &ad, .decode = Adapter.decode };
    const p = try vl.video.prepare(a, s, v.c, max_tokens, max_frames);
    const groups = try a.alloc(api.PreparedImage, p.groups.len);
    for (groups, p.groups) |*g, q| g.* = .{ .pixels = q.pixels, .gh = q.gh, .gw = q.gw, .tokens = q.tokens, .hash = q.hash };
    return .{ .groups = groups, .times = p.times };
}

/// Info.vision's prepare: an image's bytes to the tower's patches (core/qwen_vl geometry), on the HTTP thread.
pub fn prepare(v: *const Vision, io: std.Io, a: Allocator, bytes: []const u8, max_tokens: u32) anyerror!api.PreparedImage {
    const p = try vl.geometry.prepare(io, a, bytes, v.c, max_tokens);
    return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
}

test "flashnext_images configuration accepts 35B and refuses mismatched out_hidden or missing vision_config" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    for ([_][]const u8{
        "zig/src/families/flashnext/fixtures/qwen4_35b_4bit_config.json",
        "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_config.json",
    }) |fixture_path| {
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, fixture_path, a, .limited(1 << 24));
        defer a.free(cfg_bytes);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(dir);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = cfg_bytes });
        var why: []const u8 = "";
        const c = try configuration(io, dir, arena.allocator(), &why);
        try std.testing.expectEqual(@as(u32, 2048), c.out_hidden);
        try std.testing.expectEqual(@as(?u32, 248057), c.video_token);
        const bad_hidden = try std.mem.replaceOwned(u8, a, cfg_bytes, "\"out_hidden_size\": 2048", "\"out_hidden_size\": 2560");
        defer a.free(bad_hidden);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = bad_hidden });
        why = "";
        try std.testing.expectError(error.VisionShape, configuration(io, dir, arena.allocator(), &why));
        try std.testing.expect(std.mem.indexOf(u8, why, "--vision:") != null);
        const no_vis = try std.mem.replaceOwned(u8, a, cfg_bytes, "\"vision_config\":", "\"vision_ignored\":");
        defer a.free(no_vis);
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = no_vis });
        why = "";
        try std.testing.expectError(error.NoVisionTower, configuration(io, dir, arena.allocator(), &why));
        try std.testing.expect(std.mem.indexOf(u8, why, "vision_config") != null);
    }
}

test "flashnext_images plan prices 35B rows at 4096 bytes and preserves 64-token video fallback" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, "zig/src/families/flashnext/fixtures/qwen4_35b_8bit_config.json", a, .limited(1 << 24));
    defer a.free(cfg_bytes);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const c = (try vl.Config.parse(arena.allocator(), cfg_bytes, null, null)).?;
    const row: u64 = 2048 * 2;
    const p_def = try plan(arena.allocator(), c, .{});
    const def_total = @as(u64, (api.VisionOpen{}).image_tokens) + (api.VisionOpen{}).video_tokens;
    try std.testing.expectEqual(def_total * 4 * row, p_def.memory.rows);
    try std.testing.expectEqual(@as(u64, p_def.largest) * row, p_def.memory.temporary);
    const p_vid = try plan(arena.allocator(), c, .{ .image_tokens = 0, .video_tokens = 64 });
    try std.testing.expectEqual(@as(u32, 64), p_vid.largest);
    try std.testing.expectEqual(@as(u64, 64) * 4 * row, p_vid.memory.rows);
    try std.testing.expectEqual(@as(u64, 64) * row, p_vid.memory.temporary);
}

test "flashnext_images build guards empty spans, hc_count and skips Metal allocations on cached turns" {
    const a = std.testing.allocator;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var v: Vision = undefined;
    v.c = .{
        .depth = 1,
        .hidden = 4,
        .heads = 1,
        .intermediate = 8,
        .out_hidden = 2048,
        .patch = 16,
        .temporal = 2,
        .merge = 2,
        .positions = 4,
        .image_token = 248056,
        .vision_start = 248053,
        .vision_end = 248054,
        .min_pixels = 16,
        .max_pixels = 1024,
        .rescale = 1,
        .mean = @splat(0),
        .std = @splat(1),
    };
    v.capacity = 32;
    v.prep = .{ .lib = undefined, .prep = undefined };
    var run: tf.flashnext_replay.Run = undefined;
    run.shape = tf.flashnext_shape.qwen4_35b;
    var model: tf.flashnext_replay.Model = undefined;
    var eng: fx.Engine = undefined;
    eng.r = &run;
    eng.m = &model;
    try std.testing.expectError(error.BadImageSpans, build(&v, &eng, arena.allocator(), &.{}, 32, 0, true));
    const imgs = [_]api.Image{
        .{ .pixels = &.{}, .gh = 4, .gw = 6, .at = 3, .tokens = 6 },
        .{ .pixels = &.{}, .gh = 4, .gw = 4, .at = 12, .tokens = 4 },
    };
    run.shape.hc_count = 2;
    try std.testing.expectError(error.VisionShape, build(&v, &eng, arena.allocator(), &imgs, 32, 20, true));
    run.shape = tf.flashnext_shape.qwen4_35b;
    // All spans end by from=20: neither tower nor Metal buffer allocation runs.
    for ([_]bool{ true, false }) |standard| {
        const p = try build(&v, &eng, arena.allocator(), &imgs, 32, 20, standard);
        try std.testing.expect(p.rows == null);
        try std.testing.expectEqual(@as(usize, 2), p.spans.len);
        try std.testing.expectEqual(@as(u32, 16), p.frame_end);
        try std.testing.expectEqual(@as(i32, if (standard) -5 else 0), p.delta);
        eng.m.vis = p;
        release(&eng, p);
        try std.testing.expect(eng.m.vis == null);
    }
}
