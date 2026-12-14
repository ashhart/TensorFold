//! Ling-3.2's pictures and video on the server: the Qwen tower on rank 0, its rows sent to the other rank and spliced.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const shared = @import("qwen_vision");
const lv = @import("vision_rope.zig");

const vl = core.qwen_vl;
pub const Limits = shared.media.Limits;
pub const Media = shared.media.Media;
pub const Run = shared.media.Run;

pub const hw_pairs = lv.hw_pairs;

/// The newline id the processor writes after each picture: tokenizer.json's byte-level "\n" ("Ċ").
pub fn newline(text: []const u8) ?u32 {
    const at = std.mem.indexOf(u8, text, "\"\u{10a}\":") orelse return null;
    var it = std.mem.tokenizeAny(u8, text[at + 5 ..], " ,}\n");
    return std.fmt.parseInt(u32, it.next() orelse return null, 10) catch null;
}

fn read(a: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name }), a, .limited(1 << 26));
}

fn id(o: std.json.Value, k: []const u8) !u32 {
    if (o != .object) return error.UnsupportedQwenVision;
    const v = o.object.get(k) orelse return error.UnsupportedQwenVision;
    return if (v == .integer and v.integer >= 0) @intCast(v.integer) else error.UnsupportedQwenVision;
}

/// The checkpoint's processor (config.json, preprocessor_config.json) and the shared tower's settings for Ling.
const Settings = struct { vc: vl.Config, tower: shared.Config, root: std.json.Value };

fn settings(ar: std.mem.Allocator, io: std.Io, dir: []const u8) !Settings {
    const config = try read(ar, io, dir, "config.json");
    const pre = read(ar, io, dir, "preprocessor_config.json") catch return error.NoVisionTower;
    const vc = (try vl.Config.parse(ar, config, pre, null)) orelse return error.NoVisionTower;
    if (vc.patch != shared.patch or vc.temporal != shared.temporal or vc.merge != shared.merge)
        return error.UnsupportedQwenVision;
    const root = try std.json.parseFromSliceLeaky(std.json.Value, ar, config, .{});
    const text = if (root == .object) root.object.get("text_config") orelse root else root;
    return .{ .vc = vc, .tower = lv.tower(shared.Config, vc, try id(text, "hidden_size")), .root = root };
}

pub const Vision = struct {
    pub const template_wraps = true; // the template writes vision_start and vision_end around the image token
    pub const part_type = "image";
    pub const video_part_type = "video"; // the template refuses any part type but image, video and text
    pub const video_time_first = true; // "<t seconds>" before each pair's vision_start
    pub const video = vl.video;
    a: std.mem.Allocator,
    io: std.Io,
    tower: ?*shared.Tower,
    module: ?cuda.Module,
    processor: vl.Config,
    encoder: shared.media.Encoder,
    limits: Limits,
    marks: struct { open: u32, image: u32, close: u32 },
    mark_ids: [3]u32,
    video_ids: ?[3]u32, // video_start, video_pad, video_end
    after_image: ?u32, // the newline after each picture's vision_end

    /// The processor from `dir`'s files, the tower from `dir`/vision on rank 0; other ranks only splice rows.
    pub fn load(
        a: std.mem.Allocator,
        io: std.Io,
        d: *const cuda.Driver,
        s: cuda.Stream,
        dir: []const u8,
        limits: Limits,
        rank: usize,
    ) !*Vision {
        try shared.media.checkLimits(limits);
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const ar = arena.allocator();
        const t0 = try settings(ar, io, dir);
        const vc = t0.vc;
        const c = t0.tower;
        const vs = try id(t0.root, "video_start_token_id");
        const ve = try id(t0.root, "video_end_token_id");
        const nl = newline(try read(ar, io, dir, "tokenizer.json")) orelse return error.UnsupportedQwenVision;
        const self = try a.create(Vision);
        errdefer a.destroy(self);
        const tdir = try std.fs.path.join(ar, &.{ dir, "vision" });
        const t = if (rank == 0) try shared.Tower.load(a, io, d, s, tdir, c) else null;
        errdefer if (t) |x| x.deinit();
        var module: ?cuda.Module = if (t == null) try cuda.Module.load(d, cuda.kernels.qwen_vision) else null;
        errdefer if (module) |*m| m.unload();
        const splice_fn = try (if (t) |x| &x.mod else &module.?).function("tf_qv_splice");
        const vid: ?[3]u32 = if (vc.video_token != null and limits.max_videos > 0) .{ vs, vc.video_token.?, ve } else null;
        self.* = .{
            .a = a,
            .io = io,
            .tower = t,
            .module = module,
            .processor = vc,
            .limits = limits,
            .marks = .{ .open = vc.vision_start, .image = vc.image_token, .close = vc.vision_end },
            .mark_ids = .{ vc.vision_start, vc.image_token, vc.vision_end },
            .video_ids = vid,
            .after_image = nl,
            .encoder = .{ .ctx = self, .config = c, .driver = d, .stream = s, .splice = splice_fn, .encode = encode },
        };
        return self;
    }

    fn encode(ptr: *anyopaque, pixels: []const f32, grids: []const shared.Grid, out: u64) anyerror!void {
        const self: *Vision = @ptrCast(@alignCast(ptr));
        try (self.tower orelse return error.FollowerCannotEncode).encode(pixels, grids, out);
    }

    pub fn deinit(v: *Vision) void {
        if (v.tower) |t| t.deinit();
        if (v.module) |*m| m.unload();
        v.a.destroy(v);
    }

    pub fn prepare(v: *Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !vl.geometry.Prepared {
        if (max_tokens == 0 or max_tokens > v.limits.image_tokens) return error.BadImageLimits;
        return vl.geometry.prepare(v.io, a, bytes, v.processor, @min(max_tokens, shared.max_patches / 4));
    }

    /// A clip's frames as pairs, sampled and sized as the checkpoint's video reader does, each pair in one tower call.
    pub fn prepareVideo(v: *const Vision, a: std.mem.Allocator, s: video.Source, max_tokens: u32, max_frames: u32) !video.Prepared {
        const p = try lv.clipPlan(video.Plan, a, s, max_tokens, @min(max_frames, lv.video_frames), shared.max_patches / 4);
        return video.preparePlan(a, s, v.processor, p);
    }

    pub fn explain(err: anyerror) ?[]const u8 {
        return switch (err) {
            error.BadImageLimits, error.BadImageCount => "image or video count or rows exceed the configured limits",
            error.QwenVideoUnsupported => "videos are off on this server",
            error.BadImageGrid, error.BadImagePatches, error.BadImagePlaceholders => "image rows do not match the prompt",
            error.NoVisionTower => "--vision: this Ling checkpoint has no vision/ tower or preprocessor_config.json",
            error.UnsupportedQwenVision => "unsupported Ling vision configuration",
            else => vl.geometry.problem(err),
        };
    }
};

/// Device bytes a sequence's pictures take at most: the rows, and the plan's source rows and positions.
pub fn seqBytes(l: Limits, hidden: usize, capacity: usize) u64 {
    return shared.media.maxRows(l) * hidden * 2 + 16 * capacity;
}

/// What the tower takes beyond its arena: its kernels, cuBLASLt's handle and the kernels cuBLASLt loads.
pub const driver_bytes: u64 = 384 << 20;

/// The tower's bytes on rank 0 (weights, one call's scratch, its kernels and cuBLASLt's); 0 elsewhere or without one.
pub fn visionBytes(a: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, _: u32) !u64 {
    if (rank != 0) return 0;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const s = settings(arena.allocator(), io, dir) catch |err| return if (err == error.OutOfMemory) err else 0;
    return shared.Tower.weightBytes(s.tower) + shared.Tower.scratchBytes(s.tower, shared.max_patches) + driver_bytes;
}

/// Host bytes rank 0 holds for the largest request the server admits, in the memory the GPU shares; 0 on other ranks.
pub fn requestBytes(o: anytype, rank: u32) u64 {
    if (rank != 0) return 0;
    const rows = @as(u64, o.image_tokens) + o.video_tokens;
    const patches = shared.merge * shared.merge;
    return rows * patches * shared.patch_width * 4 + shared.max_patches * (shared.patch_width * 2 + 40);
}

/// Rank 0 at a prompt's opening: the tower encodes its pictures, the plan and rows go to the other rank.
pub fn begin(e: anytype, kind: u32, ids: []const u32, images: []const lanes.stream.Image) !void {
    const v = e.vision orelse return error.BadImageCount;
    var m = try Media.init(v.a, v.encoder, ids, images, v.limits, 0);
    errdefer m.deinit();
    const words = try v.a.alloc(u32, 3 * m.plan.runs.len);
    defer v.a.free(words);
    for (m.plan.runs, 0..) |r, i| words[3 * i ..][0..3].* = .{ r.at, r.gh, r.gw };
    try e.sendOn(e.slot, .{ .kind = kind, .a = ids.len }, words);
    if (e.link) |l| try l.rows(m.features.ptr, m.plan.rows * m.width * 2);
    take(e, m);
}

/// The other rank's side of `begin`: the plan from rank 0's words, its rows from rank 0's broadcast.
pub fn follow(e: anytype, n: usize, words: []const u32) !void {
    const v = e.vision orelse return error.BadImageCount;
    if (words.len == 0 or words.len % 3 != 0) return error.BadImageCount;
    const runs = try v.a.alloc(Run, words.len / 3);
    defer v.a.free(runs);
    for (runs, 0..) |*r, i| r.* = .{ .at = words[3 * i], .gh = words[3 * i + 1], .gw = words[3 * i + 2] };
    var m = try Media.allocate(try shared.media.Plan.init(v.a, n, runs, v.limits), v.encoder);
    errdefer m.deinit();
    if (e.link) |l| try l.rows(m.features.ptr, m.plan.rows * m.width * 2);
    take(e, m);
}

/// The sequence takes the plan: its positions while the prompt runs, its delta after (backbone and MTP layer).
fn take(e: anytype, m: Media) void {
    clear(e);
    e.cur.media = m;
    const p = &e.cur.media.?;
    for ([_]?*@TypeOf(e.cur.st){ &e.cur.st, if (e.cur.hd) |*h| h else null }) |x| if (x) |st| {
        st.rope3 = p.rope.ptr;
        st.rope3_n = p.plan.src.len;
        st.rope_shift = p.plan.delta;
    };
}

/// The prompt's rows into `x` (embedding rows `at` .. `at + rows`), when the sequence holds pictures.
pub fn splice(e: anytype, x: u64, at: usize, rows: usize) !void {
    if (e.cur.media) |*m| try m.view().inject(e.stream, x, at, rows, 1);
}

/// The prompt pass is done: the rows are freed; later tokens keep the delta.
pub fn done(e: anytype) !void {
    var m = e.cur.media orelse return;
    try e.stream.synchronize();
    m.deinit();
    e.cur.media = null;
    e.cur.st.rope3 = 0;
    if (e.cur.hd) |*h| h.rope3 = 0;
}

/// A fresh sequence: no pictures, the plain rope.
pub fn clear(e: anytype) void {
    if (e.cur.media) |*m| {
        cuda.completion.drain(e.d, e.stream, "a Ling picture prompt's rows did not drain");
        m.deinit();
    }
    e.cur.media = null;
    for ([_]?*@TypeOf(e.cur.st){ &e.cur.st, if (e.cur.hd) |*h| h else null }) |x| if (x) |st| {
        st.rope3 = 0;
        st.rope_shift = 0;
    };
}

test "Ling pictures: the shared plan's positions equal get_rope_index's, and the newline id reads from the vocab" {
    const a = std.testing.allocator;
    const img: u32 = 157157;
    var ids: [5 + 64 + 3]u32 = @splat(7);
    for (ids[5..69]) |*x| x.* = img;
    var p: [3][ids.len]i32 = undefined;
    const delta = try lv.positions(&ids, img, 156909, &.{.{ .h = 16, .w = 16 }}, 2, .{ &p[0], &p[1], &p[2] });
    var plan = try shared.media.Plan.init(a, ids.len, &.{.{ .at = 5, .gh = 16, .gw = 16 }}, .{});
    defer plan.deinit();
    try std.testing.expectEqual(delta, plan.delta);
    for (0..3) |k| try std.testing.expectEqualSlices(i32, &p[k], plan.pos[k * ids.len ..][0..ids.len]);
    for (0..32) |i| {
        const want: u2 = if (i < hw_pairs) 1 + @as(u2, @intCast(i & 1)) else 0; // the kernel's rule
        try std.testing.expectEqual(want, @backingInt(lv.axis(i, .{ 8, 12, 12 })));
    }
    try std.testing.expectEqual(@as(?u32, 198), newline("{\"model\":{\"vocab\":{\"!\":0,\"\u{10a}\": 198,\"x\":1}}}"));
    try std.testing.expectEqual(@as(?u32, null), newline("{}"));
}

test "Ling pictures: rank 0 counts the largest request's pixels and the tower's driver bytes; other ranks none" {
    const lim = .{ .image_tokens = @as(u32, 4096), .video_tokens = @as(u32, 16384) };
    const bytes = requestBytes(lim, 0);
    try std.testing.expectEqual(@as(u64, 20480 * 4 * shared.patch_width * 4 + shared.max_patches * (shared.patch_width * 2 + 40)), bytes);
    try std.testing.expect(bytes > 20480 * 4 * shared.patch_width * 4); // the pixels in fp32 come first
    try std.testing.expectEqual(@as(u64, 0), requestBytes(lim, 1));
    try std.testing.expect(requestBytes(.{ .image_tokens = @as(u32, 1024), .video_tokens = @as(u32, 0) }, 0) < bytes);
    try std.testing.expectEqual(@as(u64, 0), try visionBytes(std.testing.allocator, std.testing.io, "/missing", 1, 2));
}
