//! The engine API's video capability, against a fake host that records what it was handed and returns one clip.
const std = @import("std");
const api = @import("engine_api.zig");
const t = std.testing;
const a = t.allocator;

/// The bytes a fake host appends, so the caller can tell its own list from an untouched one.
const clip = "CLIP";

/// The bounds the tests start from: 1280x720, frames 1, 9, ..., 121 and 4..24 fps.
const bounds: api.VideoInfo = .{
    .max_width = 1280,
    .max_height = 720,
    .min_frames = 9,
    .max_frames = 121,
    .frame_stride = 8,
    .frame_offset = 1,
    .min_fps = 4,
    .max_fps = 24,
    .max_pixel_frames = 1280 * 720 * 121,
    .max_prompt_tokens = 256,
    .max_negative_tokens = 128,
    .progress = true,
    .loras = true,
    .image_to_video = true,
};

/// What a fake host's entry does when it is reached.
const Mode = enum { ok, busy, invalid };

/// One fake video host: `serve` says whether it has the entry at all, `mode` what that entry answers.
const Stub = struct {
    serve: bool = true,
    mode: Mode = .ok,
    limits: ?api.VideoInfo = bounds,
    /// Every field the entry was handed, as the caller passed it.
    seen: Seen = .{},
    /// How many times `cancel` ran, and the last id it named.
    cancel_calls: usize = 0,
    cancel_id: ?api.Id = null,
    /// The id currently being served; a paused request keeps it set until `advance`.
    active_id: ?api.Id = null,
    /// Frames to render before returning in flight; zero renders the whole request at once.
    hold_after: u32 = 0,
    /// The paused request and how many frames landed before the pause.
    held: ?Held = null,
    /// Whether a matching `cancel` arrived while the request was active.
    cancelled: bool = false,
    /// The table `engine` hands out: `serve` decides whether it carries the video entry.
    vtable: api.Engine.VTable = undefined,

    pub const Seen = struct {
        calls: usize = 0,
        id: api.Id = 0,
        prompt: []const u32 = &.{},
        negative: []const u32 = &.{},
        width: u16 = 0,
        height: u16 = 0,
        frames: u32 = 0,
        fps: f32 = 0,
        seed: u64 = 0,
        observer: bool = false,
        first_frame: bool = false,
        loras: usize = 0,
    };

    /// A request paused by `hold_after`, waiting for an outside cancel or `advance`.
    const Held = struct { id: api.Id, request: *const api.VideoRequest, sink: api.Sink, done: u32 };

    fn engine(s: *Stub) api.Engine {
        s.vtable = .{
            .info = info,
            .submit = submit,
            .cancel = cancel,
            .status = status,
            .memory = memory,
            .submit_video = if (s.serve) submitVideo else null,
        };
        return .{ .ctx = s, .vtable = &s.vtable };
    }

    fn info(ctx: *anyopaque) api.Info {
        const s: *Stub = @ptrCast(@alignCast(ctx));
        return .{ .text_generation = false, .video = s.limits };
    }

    fn submitVideo(ctx: *anyopaque, id: api.Id, request: *const api.VideoRequest, sink: api.Sink) api.VideoSubmitError!void {
        const s: *Stub = @ptrCast(@alignCast(ctx));
        s.seen = .{
            .calls = s.seen.calls + 1,
            .id = id,
            .prompt = request.prompt,
            .negative = request.negative,
            .width = request.width,
            .height = request.height,
            .frames = request.frames,
            .fps = request.fps,
            .seed = request.seed,
            .observer = request.observer != null,
            .first_frame = request.first_frame != null,
            .loras = request.loras.len,
        };
        switch (s.mode) {
            .ok => {},
            .busy => return error.Busy,
            .invalid => return error.InvalidRequest,
        }
        s.active_id = id;
        s.cancelled = false;
        var done: u32 = 0;
        while (done < request.frames) {
            done += 1; // frame `done` lands before the observer hears about it
            if (!request.report(done) or s.cancelled) {
                finish(s, id, request, sink, done, .cancelled);
                return;
            }
            if (s.hold_after == done) {
                s.held = .{ .id = id, .request = request, .sink = sink, .done = done };
                return;
            }
        }
        request.clip.appendSlice(request.alloc, clip) catch {
            s.active_id = null;
            return error.Busy; // no room: the caller may come back
        };
        finish(s, id, request, sink, request.frames, .stop);
    }

    /// Continue a request paused by `hold_after`, after a cancel that may have arrived meanwhile.
    fn advance(s: *Stub) void {
        const h = s.held orelse return;
        s.held = null;
        var done = h.done;
        if (s.cancelled) {
            finish(s, h.id, h.request, h.sink, done, .cancelled);
            return;
        }
        while (done < h.request.frames) {
            done += 1;
            if (!h.request.report(done) or s.cancelled) {
                finish(s, h.id, h.request, h.sink, done, .cancelled);
                return;
            }
        }
        h.request.clip.appendSlice(h.request.alloc, clip) catch {
            finish(s, h.id, h.request, h.sink, done, .cancelled);
            return;
        };
        finish(s, h.id, h.request, h.sink, h.request.frames, .stop);
    }

    /// Write the result and send `finished`; the request is no longer active.
    fn finish(s: *Stub, id: api.Id, request: *const api.VideoRequest, sink: api.Sink, frames: u32, reason: api.Reason) void {
        request.result.* = .{ .bytes = if (reason == .stop) clip.len else 0, .frames = frames, .reason = reason };
        s.active_id = null;
        s.cancelled = false;
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = reason } });
    }

    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        unreachable;
    }
    fn cancel(ctx: *anyopaque, id: api.Id) void {
        const s: *Stub = @ptrCast(@alignCast(ctx));
        s.cancel_calls += 1;
        s.cancel_id = id;
        if (s.active_id) |active| {
            if (active == id) s.cancelled = true;
        }
    }
    fn status(_: *anyopaque, _: *api.Status, _: []u32) void {}
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

/// The caller's end of the sink: one `finished` a clip, with the reason the engine stated.
const Record = struct {
    events: usize = 0,
    id: api.Id = 0,
    reason: api.Reason = .stop,

    fn sink(r: *Record) api.Sink {
        return .{ .ctx = r, .event = event };
    }

    fn event(ctx: *anyopaque, id: api.Id, e: *const api.Event) void {
        const r: *Record = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .finished => |f| {
                r.events += 1;
                r.id = id;
                r.reason = f.reason;
            },
            else => {},
        }
    }
};

/// One caller-owned request: its prompt ids, its result, and the list its clip lands in.
const Case = struct {
    prompt: [3]u32 = .{ 11, 12, 13 },
    negative: [2]u32 = .{ 7, 8 },
    result: api.VideoResult = .{},
    list: std.ArrayList(u8) = .empty,

    fn request(c: *Case) api.VideoRequest {
        return .{
            .prompt = &c.prompt,
            .negative = &c.negative,
            .width = 1280,
            .height = 720,
            .frames = 121,
            .fps = 24,
            .seed = 42,
            .result = &c.result,
            .clip = &c.list,
            .alloc = a,
        };
    }
};

/// An observer that keeps every frame running.
fn allow(_: *anyopaque, _: api.VideoProgress) bool {
    return true;
}

test "the video entry is reached with exactly the caller's fields" {
    var stub = Stub{};
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    try engine.submitVideo(9, &request, record.sink());
    defer case.list.deinit(a);
    try t.expectEqual(@as(usize, 1), stub.seen.calls);
    try t.expectEqual(@as(api.Id, 9), stub.seen.id);
    try t.expectEqualSlices(u32, &.{ 11, 12, 13 }, stub.seen.prompt);
    try t.expectEqualSlices(u32, &.{ 7, 8 }, stub.seen.negative);
    try t.expectEqual(@as(u16, 1280), stub.seen.width);
    try t.expectEqual(@as(u16, 720), stub.seen.height);
    try t.expectEqual(@as(u32, 121), stub.seen.frames);
    try t.expectEqual(@as(f32, 24), stub.seen.fps);
    try t.expectEqual(@as(u64, 42), stub.seen.seed);
    try t.expectEqualSlices(u8, clip, case.list.items);
    try t.expectEqual(@as(usize, clip.len), case.result.bytes);
    try t.expectEqual(@as(u32, 121), case.result.frames);
    try t.expectEqual(api.Reason.stop, case.result.reason);
    try t.expectEqual(@as(usize, 1), record.events);
    try t.expectEqual(api.Reason.stop, record.reason);
}

test "the limits admit each boundary and refuse one step past it" {
    var case = Case{};
    var request = case.request();
    try bounds.admit(&request); // 121 frames at 1280x720 is exactly the pixel-frame budget

    request.frames = 9;
    try bounds.admit(&request);
    request.frames = 8;
    try t.expectError(error.FrameCount, bounds.admit(&request));
    request.frames = 122;
    try t.expectError(error.FrameCount, bounds.admit(&request));
    request.frames = 10;
    try t.expectError(error.FrameCount, bounds.admit(&request)); // inside the min/max but between strides
    request.frames = 121;

    request.width = 0;
    try t.expectError(error.Width, bounds.admit(&request));
    request.width = 1281;
    try t.expectError(error.Width, bounds.admit(&request));
    request.width = 1280;

    request.height = 0;
    try t.expectError(error.Height, bounds.admit(&request));
    request.height = 721;
    try t.expectError(error.Height, bounds.admit(&request));
    request.height = 720;

    request.fps = 4;
    try bounds.admit(&request);
    request.fps = 3.9;
    try t.expectError(error.Fps, bounds.admit(&request));
    request.fps = 24.1;
    try t.expectError(error.Fps, bounds.admit(&request));
    request.fps = 0;
    try t.expectError(error.Fps, bounds.admit(&request));
    request.fps = std.math.nan(f32);
    try t.expectError(error.Fps, bounds.admit(&request));
    request.fps = std.math.inf(f32);
    try t.expectError(error.Fps, bounds.admit(&request));
    request.fps = 24;

    request.observer = .{ .ctx = &case, .publish = allow };
    try bounds.admit(&request);
    var closed = bounds;
    closed.progress = false;
    try t.expectError(error.Observer, closed.admit(&request));
    request.observer = null;

    var picks = [_]api.LoraPick{.{ .name = "style" }};
    request.loras = &picks;
    try bounds.admit(&request);
    var no_loras = bounds;
    no_loras.loras = false;
    try t.expectError(error.Loras, no_loras.admit(&request));
    request.loras = &.{};

    request.first_frame = "png";
    try bounds.admit(&request);
    var text_only = bounds;
    text_only.image_to_video = false;
    try t.expectError(error.ImageToVideo, text_only.admit(&request));
    request.first_frame = null;

    var long: [256]u32 = @splat(0);
    request.prompt = &long;
    try bounds.admit(&request);
    var longer: [257]u32 = @splat(0);
    request.prompt = &longer;
    try t.expectError(error.PromptTokens, bounds.admit(&request));

    request.prompt = &long;
    var neg: [128]u32 = @splat(0);
    request.negative = &neg;
    try bounds.admit(&request);
    var neg_more: [129]u32 = @splat(0);
    request.negative = &neg_more;
    try t.expectError(error.NegativeTokens, bounds.admit(&request));
    request.negative = &.{};

    var broken = bounds;
    broken.frame_stride = 0;
    try t.expectError(error.Limits, broken.admit(&request));
    broken = bounds;
    broken.frame_offset = 200;
    try t.expectError(error.Limits, broken.admit(&request));
    broken = bounds;
    broken.min_fps = std.math.nan(f32);
    try t.expectError(error.Limits, broken.admit(&request));

    broken = bounds;
    broken.min_frames = 2;
    broken.max_frames = 2;
    broken.frame_stride = 2;
    broken.frame_offset = 1;
    try t.expect(!broken.usable());
    try t.expectError(error.Limits, broken.admit(&request));
}

test "the pixel-frame budget counts width times height times frames and admits the last one" {
    const small: api.VideoInfo = .{
        .max_width = 64,
        .max_height = 64,
        .min_frames = 1,
        .max_frames = 100,
        .frame_stride = 1,
        .frame_offset = 0,
        .min_fps = 1,
        .max_fps = 30,
        .max_pixel_frames = 64 * 64 * 60,
        .max_prompt_tokens = 16,
        .max_negative_tokens = 16,
    };
    var case = Case{};
    var request = case.request();
    request.width = 64;
    request.height = 64;
    request.frames = 60;
    request.fps = 30;
    try small.admit(&request);
    request.frames = 61;
    try t.expectError(error.PixelFrames, small.admit(&request));
}

test "an engine without the video entry is unsupported and advertises nothing" {
    var stub = Stub{ .serve = false };
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    try t.expect(engine.info().video == null);
    try t.expect(!engine.info().capability(.video));
    try t.expectError(error.Unsupported, engine.submitVideo(1, &request, record.sink()));
    try t.expectEqual(@as(usize, 0), stub.seen.calls);
    try t.expectEqual(@as(usize, 0), case.list.items.len);
    try t.expectEqual(@as(usize, 0), record.events);
    try t.expect(!(api.Info{}).capability(.video));
}

test "an engine with the video entry advertises the limits it states" {
    var stub = Stub{};
    const engine = stub.engine();
    try t.expect(engine.info().capability(.video));
    try t.expectEqual(bounds, engine.info().video.?);
}

test "an engine error comes back to the caller unchanged" {
    inline for (.{ Mode.busy, Mode.invalid }) |mode| {
        var stub = Stub{ .mode = mode };
        var case = Case{};
        var record = Record{};
        const engine = stub.engine();
        var request = case.request();
        const want: api.VideoSubmitError = switch (mode) {
            .busy => error.Busy,
            .invalid => error.InvalidRequest,
            .ok => unreachable,
        };
        try t.expectError(want, engine.submitVideo(3, &request, record.sink()));
        try t.expectEqual(@as(usize, 0), case.list.items.len);
        try t.expectEqual(@as(usize, 0), record.events);
    }
}

test "a request outside the limits is refused before the engine is reached" {
    var stub = Stub{};
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    request.width = 0;
    try t.expectError(error.InvalidRequest, engine.submitVideo(1, &request, record.sink()));
    request.width = 1280;
    request.frames = 10;
    try t.expectError(error.InvalidRequest, engine.submitVideo(1, &request, record.sink()));
    request.frames = 121;
    var neg: [129]u32 = @splat(0);
    request.negative = &neg;
    try t.expectError(error.InvalidRequest, engine.submitVideo(1, &request, record.sink()));
    request.negative = &.{};
    try t.expectEqual(@as(usize, 0), stub.seen.calls);
    try t.expectEqual(@as(usize, 0), record.events);
}

/// An observer that remembers every progress report of a full run.
const Trail = struct {
    seen: [16]u32 = @splat(0),
    calls: u32 = 0,
    total: u32 = 0,

    fn publish(ctx: *anyopaque, p: api.VideoProgress) bool {
        const w: *Trail = @ptrCast(@alignCast(ctx));
        if (w.calls < w.seen.len) w.seen[w.calls] = p.frames;
        w.calls += 1;
        w.total = p.total;
        return true;
    }
};

test "progress counts landed frames once each, and a finished clip reports them all" {
    var stub = Stub{};
    var case = Case{};
    var record = Record{};
    var trail = Trail{};
    const engine = stub.engine();
    var request = case.request();
    request.frames = 9;
    request.observer = .{ .ctx = &trail, .publish = Trail.publish };
    try engine.submitVideo(4, &request, record.sink());
    defer case.list.deinit(a);
    try t.expectEqual(@as(u32, 9), trail.calls);
    try t.expectEqual(@as(u32, 9), trail.total);
    for (trail.seen[0..9], 0..) |got, i| try t.expectEqual(@as(u32, @intCast(i + 1)), got);
    try t.expectEqual(@as(u32, 9), case.result.frames);
    try t.expectEqual(api.Reason.stop, case.result.reason);
    try t.expectEqualSlices(u8, clip, case.list.items);
    try t.expectEqual(@as(usize, 1), record.events);
}

/// An observer that stops after two landed frames and remembers the last progress it saw.
const Watch = struct {
    calls: u32 = 0,
    last: api.VideoProgress = .{ .frames = 0, .total = 0 },

    fn publish(ctx: *anyopaque, p: api.VideoProgress) bool {
        const w: *Watch = @ptrCast(@alignCast(ctx));
        w.calls += 1;
        w.last = p;
        return p.frames < 2;
    }
};

test "an observer's false ends after the frame that landed, cancelled" {
    var stub = Stub{};
    var case = Case{};
    var record = Record{};
    var watch = Watch{};
    const engine = stub.engine();
    var request = case.request();
    request.observer = .{ .ctx = &watch, .publish = Watch.publish };
    try engine.submitVideo(7, &request, record.sink());
    try t.expectEqual(@as(u32, 2), watch.calls);
    try t.expectEqual(@as(u32, 2), watch.last.frames);
    try t.expectEqual(@as(u32, 121), watch.last.total);
    try t.expectEqual(@as(u32, 2), case.result.frames);
    try t.expectEqual(api.Reason.cancelled, case.result.reason);
    try t.expectEqual(@as(usize, 0), case.list.items.len);
    try t.expectEqual(@as(usize, 1), record.events);
    try t.expectEqual(@as(api.Id, 7), record.id);
    try t.expectEqual(api.Reason.cancelled, record.reason);
}

test "Engine.cancel from outside stops the active request at its boundary" {
    var stub = Stub{ .hold_after = 2 };
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    request.frames = 9;
    try engine.submitVideo(5, &request, record.sink());
    try t.expectEqual(@as(usize, 0), record.events); // still in flight
    engine.cancel(5);
    try t.expectEqual(@as(usize, 1), stub.cancel_calls);
    try t.expectEqual(@as(?api.Id, 5), stub.cancel_id);
    stub.advance();
    try t.expectEqual(@as(u32, 2), case.result.frames);
    try t.expectEqual(api.Reason.cancelled, case.result.reason);
    try t.expectEqual(@as(usize, 0), case.list.items.len);
    try t.expectEqual(@as(usize, 1), record.events);
    try t.expectEqual(api.Reason.cancelled, record.reason);
}

test "an unknown cancel id leaves the active request running" {
    var stub = Stub{ .hold_after = 2 };
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    request.frames = 9;
    try engine.submitVideo(5, &request, record.sink());
    engine.cancel(6);
    try t.expectEqual(@as(usize, 1), stub.cancel_calls);
    try t.expectEqual(@as(?api.Id, 6), stub.cancel_id);
    stub.advance();
    defer case.list.deinit(a);
    try t.expectEqual(@as(u32, 9), case.result.frames);
    try t.expectEqual(api.Reason.stop, case.result.reason);
    try t.expectEqualSlices(u8, clip, case.list.items);
    try t.expectEqual(@as(usize, 1), record.events);
    try t.expectEqual(api.Reason.stop, record.reason);
}

test "unusable limits are not advertised and the video entry is unsupported" {
    var bad = bounds;
    bad.min_frames = 2;
    bad.max_frames = 2;
    bad.frame_stride = 2;
    bad.frame_offset = 1;
    try t.expect(!bad.usable());
    try t.expect(bad.advertised(false) == null);
    try t.expect(bad.advertised(true) == null);
    var usable = bad;
    usable.frame_offset = 0;
    try t.expect(usable.usable());
    try t.expect(usable.advertised(true) != null);

    var stub = Stub{ .limits = bad };
    var case = Case{};
    var record = Record{};
    const engine = stub.engine();
    var request = case.request();
    try t.expect(engine.info().video == null);
    try t.expect(!engine.info().capability(.video));
    try t.expectError(error.Unsupported, engine.submitVideo(1, &request, record.sink()));
    try t.expectEqual(@as(usize, 0), stub.seen.calls);
    try t.expectEqual(@as(usize, 0), record.events);
}

test "a legal lattice whose first frame exceeds the pixel budget is unusable" {
    var tight = bounds;
    tight.min_frames = 2;
    tight.max_frames = 2;
    tight.frame_stride = 1;
    tight.frame_offset = 0;
    tight.max_pixel_frames = 2; // 1x1 at two frames fits exactly
    var case = Case{};
    var request = case.request();
    request.width = 1;
    request.height = 1;
    request.frames = 2;
    try t.expect(tight.usable());
    try tight.admit(&request);
    tight.max_pixel_frames = 1; // the first legal frame no longer fits at 1x1
    try t.expect(!tight.usable());
    try t.expect(tight.advertised(true) == null);
    try t.expectError(error.Limits, tight.admit(&request));
    var stub = Stub{ .limits = tight };
    var record = Record{};
    const engine = stub.engine();
    try t.expect(engine.info().video == null);
    try t.expect(!engine.info().capability(.video));
    try t.expectError(error.Unsupported, engine.submitVideo(1, &request, record.sink()));
    try t.expectEqual(@as(usize, 0), stub.seen.calls);
    try t.expectEqual(@as(usize, 0), record.events);
}
