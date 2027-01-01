//! Qwen4 Metal vision (--vision): shared Qwen-VL tower, image and frame-pair rows, 3D M-RoPE.
const std = @import("std");
const M = @import("metal");
const Api = @import("engine_api");
const tf = @import("tensorfold");
const L = tf.lanes;
const F = @import("qwen4").family;
const vl = tf.qwen_vl;
const Tower = tf.qwen_vl_tower.Tower;
const Ref = tf.qwen_vl_tower.weights.Ref;
const ClefVision = F.metal_gpu.ClefVision(M, Tower, Ref);

const G = F.metal_gpu.Gpu(M);
const E = F.engine.Engine(G);
const D = F.metal_draw.Drawer(M, L, G.Storage);
const Adapter = F.lanes_adapter.Adapter(E, D, L);
const VisionSpan = E.State.VisionSpan;
const StateVision = E.State.Vision;

const SlotBuf = struct {
    rows: M.Buffer,
    spans: std.ArrayList(VisionSpan) = .empty,
    pos3: []i32 = &.{},
};

pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    queue: M.Queue,
    c: vl.Config,
    tower: *Tower,
    clef: ?ClefVision = null,
    slots: []SlotBuf,
    capacity: u32,
    limits: Api.VisionOpen,
    markers: [3]u32,
    video_markers: ?[3]u32,

    const Layout = struct { c: vl.Config, largest: u32, capacity: u32, video_markers: ?[3]u32 = null };

    fn readFile(al: std.mem.Allocator, i: std.Io, d: []const u8, name: []const u8) ?[]const u8 {
        const path = std.fs.path.join(al, &.{ d, name }) catch return null;
        return std.Io.Dir.cwd().readFileAlloc(i, path, al, .limited(16 << 20)) catch null;
    }

    fn loadConfig(a: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, o: Api.VisionOpen, p: *F.Problem) !Layout {
        const cfg_json = readFile(a, io, dir, "config.json") orelse return p.reject("--vision: missing config.json");
        const c = (vl.Config.parse(a, cfg_json, readFile(a, io, dir, "preprocessor_config.json"), readFile(a, io, dir, "processor_config.json")) catch {
            return p.reject("--vision: unsupported vision_config or processor config");
        }) orelse return p.reject("--vision: checkpoint has no vision_config");
        if (c.out_hidden != hidden) return p.reject("--vision: vision out_hidden_size does not match model hidden_size");
        const largest: u32 = @intCast(@min(@as(u64, o.image_tokens), c.max_pixels / (@as(u64, c.factor()) * c.factor())));
        if (largest == 0) return p.reject("--vision: image token budget too small");
        var layout = Layout{ .c = c, .largest = largest, .capacity = o.image_tokens };
        // A verified UTQ pack can carry the same video processor without a Clef decision head.
        const joint = try std.fs.path.join(a, &.{ dir, "joint_head_config.json" });
        const clef = if (std.Io.Dir.cwd().access(io, joint, .{})) true else |err| switch (err) {
            error.FileNotFound => false,
            else => return err,
        };
        if (!clef) {
            const manifest = try std.fs.path.join(a, &.{ dir, "utq_config.json" });
            std.Io.Dir.cwd().access(io, manifest, .{}) catch |err| return if (err == error.FileNotFound) layout else err;
            if (o.max_videos == 0 or o.video_tokens == 0 or o.max_frames < 2 or c.video_token == null) return layout;
        }
        const video = readFile(a, io, dir, "video_preprocessor_config.json");
        if (!clef and video == null) return layout;
        if (c.temporal != 2 or c.patch != 16 or c.merge != 2 or c.vision_start != 248053 or
            c.vision_end != 248054 or c.image_token != 248056 or c.video_token != 248057)
            return p.reject(if (clef) "Clef-2: unsupported vision geometry or markers" else "Qwen4: unsupported vision geometry or markers");
        if (clef and (o.image_tokens > 4096 or o.max_images == 0 or o.max_images > 64))
            return p.reject("Clef-2: unsupported image limits");
        if (o.max_videos == 0 or o.video_tokens == 0 or o.max_frames < 2) return layout;
        layout.c.videoProcessor(a, video orelse return layout) catch return p.reject(if (clef) "Clef-2: unsupported video processor" else "Qwen4: unsupported video processor");
        if (layout.c.video_max_pixels == null) return layout;
        if (o.video_tokens > 262144 or o.max_videos > 16 or o.max_frames > vl.video.max_frames)
            return p.reject(if (clef) "Clef-2: unsupported video limits" else "Qwen4: unsupported video limits");
        layout.capacity = try std.math.add(u32, o.image_tokens, o.video_tokens);
        layout.largest = @max(largest, @min(o.video_tokens, pair_limit));
        layout.video_markers = .{ c.vision_start, c.video_token.?, c.vision_end };
        return layout;
    }

    pub fn planBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, hidden: usize, slot_count: usize, o: Api.VisionOpen, p: *F.Problem) !u64 {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const parsed = try loadConfig(a, io, dir, hidden, o, p);
        const tower_bytes = try tf.qwen_vl_tower.tower.planBytes(a, parsed.c, parsed.largest);
        const row_bytes = try std.math.mul(usize, try std.math.mul(usize, slot_count, parsed.capacity), hidden * 2);
        return try std.math.add(usize, tower_bytes, row_bytes);
    }

    pub fn open(
        gpa: std.mem.Allocator,
        io: std.Io,
        device: M.Device,
        queue: M.Queue,
        dir: []const u8,
        hidden: usize,
        slot_count: usize,
        o: Api.VisionOpen,
        p: *F.Problem,
        clef: bool,
    ) !*Vision {
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const parsed = try loadConfig(arena.allocator(), io, dir, hidden, o, p);
        const c = parsed.c;
        const largest = parsed.largest;

        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const prefixes = [_][]const u8{ "model.visual.", tf.qwen_vl_tower.weights.prefix };
        const tower = try Tower.loadWithPrefixes(gpa, io, device, dir, c, largest, device, &prefixes);
        errdefer tower.deinit();

        const slots = try gpa.alloc(SlotBuf, slot_count);
        errdefer gpa.free(slots);
        const row_bytes = @as(usize, parsed.capacity) * hidden * 2;
        var made: usize = 0;
        errdefer for (slots[0..made]) |*sb| sb.rows.deinit();
        for (slots) |*sb| {
            sb.* = .{ .rows = try device.buffer(row_bytes, M.ResourceOptions.shared) };
            made += 1;
        }
        v.* = .{
            .gpa = gpa,
            .io = io,
            .queue = queue,
            .c = c,
            .tower = tower,
            .clef = if (clef) try ClefVision.load(device, tower) else null,
            .slots = slots,
            .capacity = parsed.capacity,
            .limits = o,
            .markers = .{ c.vision_start, c.image_token, c.vision_end },
            .video_markers = parsed.video_markers,
        };
        const total_gib = @as(f64, @floatFromInt(tower.bytes + slot_count * row_bytes)) / (1 << 30);
        std.log.info("Qwen4 vision: tower loaded ({d:.2} GiB with {d} image and {d} video tokens/req, {d} slots)", .{ total_gib, o.image_tokens, parsed.capacity - o.image_tokens, slot_count });
        return v;
    }

    pub fn deinitDrained(v: *Vision) void {
        for (v.slots) |*sb| {
            if (sb.pos3.len > 0) v.gpa.free(sb.pos3);
            sb.spans.deinit(v.gpa);
            sb.rows.deinit();
        }
        v.gpa.free(v.slots);
        if (v.clef) |*k| k.deinit();
        v.tower.deinit();
        v.gpa.destroy(v);
    }

    pub fn offer(v: *Vision) Api.Vision {
        return .{
            .ctx = v,
            .prepare = prepareImage,
            .image_token = v.c.image_token,
            .markers = &v.markers,
            .image_tokens = v.limits.image_tokens,
            .max_images = v.limits.max_images,
            .image_share = v.limits.image_share,
            .explain = vl.geometry.problem,
            .video = if (v.video_markers) |*m| .{
                .prepare = prepareVideo,
                .video_token = m[1],
                .time_first = m[1],
                .group_open = m[0],
                .group_close = m[2],
                .markers = m,
                .video_tokens = v.limits.video_tokens,
                .max_videos = v.limits.max_videos,
                .max_frames = v.limits.max_frames,
            } else null,
        };
    }

    pub fn hook(v: *Vision) Adapter.VisionHook {
        return .{ .ctx = v, .encode = encodeSlot, .release = releaseSlot };
    }

    fn prepareImage(ctx: *anyopaque, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) anyerror!Api.PreparedImage {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (v.clef != null and (max_tokens == 0 or max_tokens > v.limits.image_tokens)) return error.BadImageLimits;
        const p = try vl.geometry.prepare(v.io, a, bytes, v.c, max_tokens);
        return .{ .pixels = p.pixels, .gh = p.gh, .gw = p.gw, .tokens = p.tokens, .hash = p.hash };
    }

    // A frame pair and an image each fit one 16,384-patch tower invocation.
    const pair_limit: u32 = 4096;
    const Decode = struct {
        src: Api.VideoSource,

        fn take(ctx: *anyopaque, i: usize, rgb: []const u8, w: u32, h: u32, stride: usize) anyerror!void {
            const sink: *vl.video.Sink = @ptrCast(@alignCast(ctx));
            try sink.take(i, rgb, w, h, stride);
        }

        fn decode(ctx: *anyopaque, indices: []const u32, sink: *vl.video.Sink) anyerror!void {
            const d: *Decode = @ptrCast(@alignCast(ctx));
            try d.src.decode(d.src.ctx, indices, .{ .ctx = sink, .take = take });
        }
    };

    fn prepareVideo(ctx: *anyopaque, a: std.mem.Allocator, src: Api.VideoSource, max_tokens: u32, max_frames: u32) anyerror!Api.PreparedVideo {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (v.video_markers == null or max_tokens > v.limits.video_tokens or max_frames > v.limits.max_frames)
            return error.BadVideoLimits;
        var d = Decode{ .src = src };
        const source = vl.video.Source{ .frames = src.frames, .rate_num = src.rate_num, .rate_den = src.rate_den, .width = src.width, .height = src.height, .ctx = &d, .decode = Decode.decode };
        const indices = try vl.video.sample(a, source, max_frames);
        defer a.free(indices);
        const pairs = (indices.len + 1) / 2;
        if (pairs == 0 or pairs > max_tokens) return error.VideoTooLarge;
        const budget: u32 = @intCast(@min(max_tokens, pairs * pair_limit));
        const clip = try vl.video.prepare(a, source, v.c, budget, max_frames);
        if (clip.groups.len != pairs) return error.BadVideo;
        const groups = try a.alloc(Api.PreparedImage, pairs);
        for (groups, clip.groups) |*g, q| {
            if (q.tokens > budget / pairs) return error.VideoTooLarge;
            g.* = .{ .pixels = q.pixels, .gh = q.gh, .gw = q.gw, .tokens = q.tokens, .hash = q.hash };
        }
        return .{ .groups = groups, .times = clip.times };
    }

    fn checkMedia(v: *const Vision, ids: []const u32, images: []const Api.Image) !void {
        if (v.video_markers == null and v.clef == null) return;
        const video = v.video_markers orelse [3]u32{ v.c.vision_start, v.c.video_token.?, v.c.vision_end };
        var cursor: usize = 0;
        var pictures: usize = 0;
        var groups: usize = 0;
        var image_rows: usize = 0;
        var video_rows: usize = 0;
        for (images) |img| {
            const end = @as(usize, img.at) + img.tokens;
            if (img.tokens == 0 or img.at <= cursor or end >= ids.len or
                ids[img.at - 1] != video[0] or ids[end] != video[2]) return error.BadImagePlaceholders;
            for (ids[cursor..img.at]) |id| if (id == v.c.image_token or id == video[1]) return error.BadImagePlaceholders;
            const mark = ids[img.at];
            if (mark == video[1]) {
                if (v.video_markers == null) return error.BadImagePlaceholders;
                groups += 1;
                video_rows += img.tokens;
            } else if (mark == v.c.image_token) {
                pictures += 1;
                image_rows += img.tokens;
            } else return error.BadImagePlaceholders;
            for (ids[img.at..end]) |id| if (id != mark) return error.BadImagePlaceholders;
            cursor = end;
        }
        for (ids[cursor..]) |id| if (id == v.c.image_token or id == video[1]) return error.BadImagePlaceholders;
        if (pictures > v.limits.max_images or (groups != 0 and groups > v.limits.max_videos * ((v.limits.max_frames + 1) / 2))) return error.BadImageCount;
        if (image_rows > v.limits.image_tokens or video_rows > v.limits.video_tokens) return error.ImageTooLarge;
    }

    fn releaseSlot(ctx: *anyopaque, slot_idx: usize) void {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (slot_idx >= v.slots.len) return;
        const sb = &v.slots[slot_idx];
        if (sb.pos3.len > 0) {
            v.gpa.free(sb.pos3);
            sb.pos3 = &.{};
        }
        sb.spans.clearRetainingCapacity();
    }

    fn encodeSlot(ctx: *anyopaque, s: *L.Stream, slot_idx: usize, from: usize) anyerror!StateVision {
        const v: *Vision = @ptrCast(@alignCast(ctx));
        if (slot_idx >= v.slots.len) return error.Qwen4NoStreamSlot;
        releaseSlot(ctx, slot_idx);
        try v.checkMedia(s.prompt(), s.images);
        const sb = &v.slots[slot_idx];
        const merge = v.c.merge;
        const width: usize = v.c.out_hidden;
        var row: u32 = 0;
        var end: usize = 0;
        for (s.images) |img| {
            if (img.gh % merge != 0 or img.gw % merge != 0) return error.ImageGrid;
            const mh = img.gh / merge;
            const mw = img.gw / merge;
            if (img.tokens == 0 or img.tokens != mh * mw) return error.ImageGrid;
            if (@as(usize, img.at) + img.tokens > s.prompt_len or img.at < end) return error.ImageOutOfPrompt;
            if (@as(usize, img.at) + img.tokens > from) {
                if (row + img.tokens > v.capacity) return error.ImageTooLarge;
                const out: Ref = .{ .buf = sb.rows, .off = @as(usize, row) * width * 2 };
                if (v.clef) |*k| {
                    try k.image(v.tower, v.queue, img.pixels, img.gh, img.gw, out);
                } else try v.tower.image(v.queue, img.pixels, img.gh, img.gw, out);
                try sb.spans.append(v.gpa, .{ .at = img.at, .n = img.tokens, .row = row });
                row += img.tokens;
            }
            end = @as(usize, img.at) + img.tokens;
        }
        if (end == 0 or end > std.math.maxInt(i32)) return error.ImageOutOfPrompt;
        const pos3 = try v.gpa.alloc(i32, end * 3);
        errdefer v.gpa.free(pos3);
        var cur: i64 = 0;
        var pos: usize = 0;
        for (s.images) |img| {
            const mh: i64 = @intCast(img.gh / merge);
            const mw: i64 = @intCast(img.gw / merge);
            while (pos < img.at) : (pos += 1) {
                @memset(pos3[pos * 3 ..][0..3], @intCast(cur));
                cur += 1;
            }
            for (0..img.tokens) |k| {
                const r_idx: i64 = @intCast(k / @as(usize, @intCast(mw)));
                const c_idx: i64 = @intCast(k % @as(usize, @intCast(mw)));
                pos3[(pos + k) * 3 ..][0..3].* = .{ @intCast(cur), @intCast(cur + r_idx), @intCast(cur + c_idx) };
            }
            pos += img.tokens;
            cur += @max(mh, mw);
        }
        sb.pos3 = pos3;
        return .{
            .rows = sb.rows,
            .spans = sb.spans.items,
            .pos3 = pos3,
            .frame_end = @intCast(end),
            .delta = @intCast(cur - @as(i64, @intCast(end))),
        };
    }
};

test "Clef-2 image-only admission checks markers and budgets without changing ordinary Qwen4" {
    const t = std.testing;
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    const config = try std.mem.replaceOwned(u8, a, vl.config.sample_config, "5120", "2048");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "preprocessor_config.json", .data = vl.config.sample_preprocessor });
    var p: F.Problem = .{};
    const large: Api.VisionOpen = .{ .max_videos = 0, .image_tokens = 4097 };
    const ordinary = try Vision.loadConfig(a, t.io, path, 2048, large, &p);
    try t.expectEqual(large.image_tokens, ordinary.capacity);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "utq_config.json", .data = "{}" });
    const media: Api.VisionOpen = .{ .image_tokens = 256, .max_videos = 1, .video_tokens = 512, .max_frames = 4 };
    try t.expect((try Vision.loadConfig(a, t.io, path, 2048, media, &p)).video_markers == null);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "video_preprocessor_config.json", .data = "{\"size\":{\"longest_edge\":25165824}}" });
    const utq = try Vision.loadConfig(a, t.io, path, 2048, media, &p);
    try t.expectEqual(768, utq.capacity);
    try t.expectEqual(248057, utq.video_markers.?[1]);
    try tmp.dir.deleteFile(t.io, "utq_config.json");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "joint_head_config.json", .data = "{}" });
    try t.expectError(error.UnsupportedQwen4, Vision.loadConfig(a, t.io, path, 2048, large, &p));
    try t.expectError(error.UnsupportedQwen4, Vision.loadConfig(a, t.io, path, 2048, .{ .max_images = 65 }, &p));
    const opts: Api.VisionOpen = .{ .max_videos = 0, .max_images = 64 };
    const clef = try Vision.loadConfig(a, t.io, path, 2048, opts, &p);
    try t.expect(clef.video_markers == null);
    const bad = try std.mem.replaceOwned(u8, a, config, "248056", "248055");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = bad });
    try t.expectError(error.UnsupportedQwen4, Vision.loadConfig(a, t.io, path, 2048, opts, &p));
    try t.expectError(error.UnsupportedQwen4, Vision.loadConfig(a, t.io, path, 2048, .{}, &p));
    var v: Vision = undefined;
    v.c = clef.c;
    v.clef = .{};
    v.limits = opts;
    v.video_markers = null;
    const image = [_]Api.Image{.{ .at = 1, .gh = 2, .gw = 2, .tokens = 1, .pixels = &.{} }};
    try v.checkMedia(&.{ 248053, 248056, 248054 }, &image);
    try t.expectError(error.BadImagePlaceholders, v.checkMedia(&.{ 248053, 248057, 248054 }, &image));
    try t.expectError(error.BadImagePlaceholders, v.checkMedia(&.{ 248053, 248056, 248054, 248057 }, &image));
    try t.expectError(error.BadImageLimits, Vision.prepareImage(&v, a, "", 4097));
}

test "Clef-2 Metal advertises timestamped frame pairs only with the video processor" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var v: Vision = undefined;
    v.c = (try vl.Config.parse(a, vl.config.sample_config, vl.config.sample_preprocessor, null)).?;
    try v.c.videoProcessor(a, "{\"size\":{\"shortest_edge\":4096,\"longest_edge\":25165824}}");
    v.limits = .{};
    v.markers = .{ 248053, 248056, 248054 };
    v.video_markers = null;
    try std.testing.expect(v.offer().video == null);
    v.video_markers = .{ 248053, 248057, 248054 };
    const offer = v.offer();
    const video = offer.video.?;
    try std.testing.expectEqual(v.limits.image_tokens, offer.image_tokens);
    try std.testing.expectEqual(@as(?u32, 248057), video.time_first);
    try std.testing.expectEqualSlices(u32, &v.video_markers.?, video.markers);
    try std.testing.expect(!video.groups_replace_markers);
    const Fake = struct {
        fn decode(_: *anyopaque, indices: []const u32, sink: Api.FrameSink) anyerror!void {
            for (indices, 0..) |idx, i| {
                const pixels: [64 * 64 * 3]u8 = @splat(if (idx < 2) 0 else 255);
                try sink.take(sink.ctx, i, &pixels, 64, 64, 64 * 3);
            }
        }
    };
    var dummy: u8 = 0;
    const src = Api.VideoSource{ .frames = 4, .rate_num = 2, .rate_den = 1, .width = 64, .height = 64, .ctx = &dummy, .decode = Fake.decode };
    try std.testing.expectError(error.VideoTooLarge, video.prepare(offer.ctx, a, src, 1, 4));
    const clip = try video.prepare(offer.ctx, a, src, video.video_tokens, video.max_frames);
    try std.testing.expectEqualSlices(f64, &.{ 0.25, 1.25 }, clip.times);
    try std.testing.expectEqual(@as(usize, 2), clip.groups.len);
    try std.testing.expectEqual(@as(u32, 4), clip.groups[0].tokens);
    try std.testing.expect(clip.groups[0].hash != clip.groups[1].hash);
    const ids = [_]u32{ 248053, 248056, 248054, 3, 248053, 248057, 248057, 248054 };
    const imgs = [_]Api.Image{
        .{ .at = 1, .gh = 2, .gw = 2, .tokens = 1, .pixels = &.{} },
        .{ .at = 5, .gh = 2, .gw = 4, .tokens = 2, .pixels = &.{} },
    };
    try v.checkMedia(&ids, &imgs);
    try std.testing.expectError(error.BadImagePlaceholders, v.checkMedia(&ids, imgs[0..1]));
    v.limits.video_tokens = 1;
    try std.testing.expectError(error.ImageTooLarge, v.checkMedia(&ids, &imgs));
}
