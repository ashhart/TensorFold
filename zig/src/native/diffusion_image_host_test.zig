//! Qwen-Image-2.1 and Ideogram 4.6 serving host cancellation contracts without a GPU.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const id46 = @import("ideogram46");
const qwen_host = @import("qwen_image_host.zig");
const id46_host = @import("ideogram46_host.zig");

test {
    _ = qwen_host;
    _ = id46_host;
}

const SinkBox = struct {
    events: usize = 0,
    reason: ?api.Reason = null,
    message: []const u8 = "unset",

    fn onEvent(ctx: *anyopaque, _: api.Id, event: *const api.Event) void {
        const box: *SinkBox = @ptrCast(@alignCast(ctx));
        if (event.* == .finished) {
            box.events += 1;
            box.reason = event.finished.reason;
            box.message = event.finished.message;
        }
    }

    fn sink(box: *SinkBox) api.Sink {
        return .{ .ctx = box, .event = onEvent };
    }
};

fn dummyQwenHost() qwen_host.Host {
    return .{
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .driver = undefined,
        .ctx = undefined,
        .encoder = undefined,
        .model = undefined,
        .vae = undefined,
        .tokenizer = undefined,
        .before = &.{},
        .after = &.{},
        .empty = &.{},
        .precision = .bf16,
    };
}

fn dummyIdeogramHost() id46_host.Host {
    return .{
        .gpa = std.testing.allocator,
        .io = std.testing.io,
        .driver = undefined,
        .ctx = undefined,
        .encoder = undefined,
        .model = undefined,
        .vae = undefined,
        .tokenizer = undefined,
        .before = &.{},
        .after_t2i = &.{},
        .after_edit = &.{},
        .precision = .bf16,
    };
}

test "qwen_image host: cancel after dequeue stops denoising promptly and keeps engine healthy" {
    var result: api.ImageResult = .{};
    var png: std.ArrayList(u8) = .empty;
    var box: SinkBox = .{};
    const req: api.ImageRequest = .{
        .prompt = &.{1},
        .width = 64,
        .height = 64,
        .steps = 12,
        .guidance = 1.0,
        .seed = 42,
        .result = &result,
        .png = &png,
        .alloc = std.testing.allocator,
    };
    var h = dummyQwenHost();
    const slot = h.queue.admit(7) orelse return error.NotAdmitted;
    h.jobs[slot] = .{ .id = 7, .request = &req, .sink = box.sink() };
    h.cancelled[slot] = false;
    try std.testing.expectEqual(slot, h.queue.next().?);

    var ran: usize = 0;
    const Step = struct {
        host: *qwen_host.Host,
        ran: *usize,
        pub fn run(st: @This(), step_idx: usize) !void {
            st.ran.* += 1;
            if (step_idx == 1) qwen_host.Host.vtable.cancel(st.host, 7);
        }
    };
    const outcome = h.runDenoiseSteps(slot, req.steps, Step{ .host = &h, .ran = &ran });
    try std.testing.expectError(error.Cancelled, outcome);
    try std.testing.expectEqual(@as(usize, 2), ran);

    h.complete(slot, outcome);
    try std.testing.expectEqual(api.Reason.cancelled, result.reason);
    try std.testing.expectEqual(@as(usize, 0), result.bytes);
    try std.testing.expectEqual(@as(usize, 0), png.items.len);
    try std.testing.expectEqual(@as(usize, 1), box.events);
    try std.testing.expectEqual(@as(?api.Reason, .cancelled), box.reason);
    try std.testing.expectEqualStrings("", box.message);
    try std.testing.expect(!h.broken);
    try std.testing.expectEqual(@as(usize, 0), h.queue.held());

    // Draining mid-pass also cancels cleanly without marking the engine broken.
    var result2: api.ImageResult = .{};
    var box2: SinkBox = .{};
    const req2: api.ImageRequest = .{
        .prompt = &.{1},
        .width = 64,
        .height = 64,
        .steps = 8,
        .guidance = 1.0,
        .seed = 9,
        .result = &result2,
        .png = &png,
        .alloc = std.testing.allocator,
    };
    const slot2 = h.queue.admit(8) orelse return error.NotAdmitted;
    h.jobs[slot2] = .{ .id = 8, .request = &req2, .sink = box2.sink() };
    h.cancelled[slot2] = false;
    try std.testing.expectEqual(slot2, h.queue.next().?);
    h.closing = true;
    const outcome2 = h.checkStop(slot2);
    try std.testing.expectError(error.Cancelled, outcome2);
    h.complete(slot2, outcome2);
    try std.testing.expectEqual(api.Reason.cancelled, result2.reason);
    try std.testing.expect(!h.broken);
    try std.testing.expectEqual(@as(usize, 0), h.queue.held());
}

test "ideogram46 host: cancel after dequeue stops diffusion loop promptly and keeps engine healthy" {
    var result: api.ImageResult = .{};
    var png: std.ArrayList(u8) = .empty;
    var box: SinkBox = .{};
    const req: api.ImageRequest = .{
        .prompt = &.{1},
        .width = 64,
        .height = 64,
        .steps = 12,
        .guidance = 1.0,
        .seed = 42,
        .result = &result,
        .png = &png,
        .alloc = std.testing.allocator,
    };
    var h = dummyIdeogramHost();
    const slot = h.queue.admit(9) orelse return error.NotAdmitted;
    h.jobs[slot] = .{ .id = 9, .request = &req, .sink = box.sink() };
    h.cancelled[slot] = false;
    try std.testing.expectEqual(slot, h.queue.next().?);

    var cancel_ctx: id46_host.Host.CancelCtx = .{ .host = &h, .slot = slot };
    var ran: usize = 0;
    const Step = struct {
        host: *id46_host.Host,
        ran: *usize,
        pub fn run(st: @This(), step_idx: usize) !void {
            st.ran.* += 1;
            if (step_idx == 1) id46_host.Host.vtable.cancel(st.host, 9);
        }
    };
    const outcome = id46.Model.runStepLoop(req.steps, cancel_ctx.handle(), Step{ .host = &h, .ran = &ran });
    try std.testing.expectError(error.Cancelled, outcome);
    try std.testing.expectEqual(@as(usize, 2), ran);

    // Pre-cancelled runDiffusionCancelable exits before any CUDA upload or launch.
    const dummy_drv: cuda.Driver = undefined;
    const m = try id46.Model.initHeapShell(std.testing.allocator, &dummy_drv);
    defer std.testing.allocator.destroy(m);
    m.prepared_cond = 1;
    m.prepared_l = 2;
    const z0: [id46.config.in_channels]f32 = @splat(0.0);
    var zf: [id46.config.in_channels]f32 = @splat(0.0);
    const t_pairs = [_][2]f32{.{ 1.0, 0.5 }};
    try std.testing.expectError(
        error.Cancelled,
        m.runDiffusionCancelable(&z0, &t_pairs, 1, 2, null, &zf, null, cancel_ctx.handle()),
    );

    h.complete(slot, outcome);
    try std.testing.expectEqual(api.Reason.cancelled, result.reason);
    try std.testing.expectEqual(@as(usize, 0), result.bytes);
    try std.testing.expectEqual(@as(usize, 0), png.items.len);
    try std.testing.expectEqual(@as(usize, 1), box.events);
    try std.testing.expectEqual(@as(?api.Reason, .cancelled), box.reason);
    try std.testing.expectEqualStrings("", box.message);
    try std.testing.expect(!h.broken);
    try std.testing.expectEqual(@as(usize, 0), h.queue.held());

    // The freed slot accepts the next picture immediately.
    const next_slot = h.queue.admit(10) orelse return error.NotAdmitted;
    try std.testing.expectEqual(slot, next_slot);
}

test "ideogram46 host: invalid reference decoding never breaks subsequent submissions" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const pa = arena.allocator();
    const raw = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/tests/fixtures/picture/edges.json", pa, .limited(4 << 20));
    const Edge = struct { name: []const u8, b64: []const u8 };
    const edges = try std.json.parseFromSliceLeaky(struct { cases: []const Edge }, pa, raw, .{ .ignore_unknown_fields = true });
    var cmyk: []const u8 = &.{};
    for (edges.cases) |edge| if (std.mem.eql(u8, edge.name, "jpeg_cmyk")) {
        const bytes = try pa.alloc(u8, try std.base64.standard.Decoder.calcSizeForSlice(edge.b64));
        try std.base64.standard.Decoder.decode(bytes, edge.b64);
        cmyk = bytes;
    };
    try std.testing.expect(cmyk.len > 0);
    for ([_][]const u8{ cmyk, "bad image", "\x89PNG\r\n\x1a\n", "GIF89a", "\xff\xd8\xff" }) |bytes| {
        try std.testing.expectError(error.InvalidReferenceImage, id46_host.decodeReference(std.testing.io, a, bytes));
        try expectReferenceRecovery(error.InvalidReferenceImage, "InvalidReferenceImage");
    }
}

fn decodeReferenceOutcome(a: std.mem.Allocator, bytes: []const u8) !void {
    var rgb = try id46_host.decodeReference(std.testing.io, a, bytes);
    defer rgb.deinit(a);
}

test "ideogram46 host: reference decode allocation failures preserve OutOfMemory and engine admission" {
    const a = std.testing.allocator;
    const b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC";
    var bytes: [69]u8 = undefined;
    try std.base64.standard.Decoder.decode(&bytes, b64);
    var counting = std.testing.FailingAllocator.init(a, .{});
    try decodeReferenceOutcome(counting.allocator(), &bytes);
    try std.testing.expect(counting.alloc_index > 0);
    for (0..counting.alloc_index) |fail_index| {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = fail_index });
        const outcome = decodeReferenceOutcome(failing.allocator(), &bytes);
        try std.testing.expectError(error.OutOfMemory, outcome);
        try std.testing.expect(failing.has_induced_failure);
        try expectReferenceRecovery(outcome, "OutOfMemory");
    }
}

fn expectReferenceRecovery(outcome: anyerror!void, message: []const u8) !void {
    const a = std.testing.allocator;
    var result: api.ImageResult = .{};
    var png: std.ArrayList(u8) = .empty;
    var box: SinkBox = .{};
    const req: api.ImageRequest = .{ .prompt = &.{1}, .width = 64, .height = 64, .steps = 1, .guidance = 1.0, .seed = 0, .result = &result, .png = &png, .alloc = a };
    var h = dummyIdeogramHost();
    h.info_.image = .{ .max_side = 64, .max_pixels = 4096, .max_steps = 1, .max_prompt_tokens = 32 };
    const slot = h.queue.admit(1) orelse return error.NotAdmitted;
    h.jobs[slot] = .{ .id = 1, .request = &req, .sink = box.sink() };
    h.complete(slot, outcome);
    try std.testing.expect(!h.broken);
    try std.testing.expectEqualStrings(message, box.message);
    try std.testing.expectEqual(api.Reason.failed, result.reason);
    try std.testing.expectEqual(@as(usize, 1), box.events);
    try std.testing.expectEqual(@as(usize, 0), h.queue.held());
    try id46_host.Host.vtable.submit_image.?(&h, 2, &req, box.sink());
    try std.testing.expect(h.queue.find(2) != null);
}

test "ideogram46 host: decoder library failures leave the engine usable" {
    for ([_]anyerror{ error.NoJpegLibrary, error.JpegLibraryVersion, error.NoWebpLibrary, error.WebpLibraryVersion }) |err| {
        try expectReferenceRecovery(err, @errorName(err));
    }
}
