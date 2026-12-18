//! Host tests for Qwen27 GPU next-token draw policy and lanes.Engine gpu_tokens parity.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const tf = @import("tensorfold");
const gpu_draw = tf.qwen27.gpu_draw;
const a = std.testing.allocator;
const io = std.testing.io;

fn qwenFacts(gpu_tokens: bool, drafting: bool) lanes.Model {
    return .{
        .exact_width = if (drafting) 16 else 1,
        .gpu_tokens = gpu_tokens,
        .mtp = drafting,
        .speculate = drafting,
        .speculate_early = false,
        .drafts = 15,
        .draft_probabilities = true,
        .hidden_rows = true,
        .streams_exact = true,
        .batch_rows = 128,
        .max_streams = 8,
        .allocate_shared_drafts = drafting,
        .draft_streams = false,
        .shared_costs = &.{ .{ .width = 1, .ms = 1 }, .{ .width = 32, .ms = 32 } },
    };
}

const Box = struct {
    tokens: std.ArrayList(u32) = .empty,
    reason: api.Reason = .failed,
    done: std.atomic.Value(bool) = .init(false),

    fn event(ptr: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ptr));
        switch (e.*) {
            .tokens => |toks| b.tokens.appendSlice(a, toks) catch unreachable,
            .finished => |f| {
                b.reason = f.reason;
                b.done.store(true, .release);
            },
            else => {},
        }
    }

    fn sink(b: *Box) api.Sink {
        return .{ .ctx = b, .event = event };
    }

    fn wait(b: *Box) !void {
        const start = std.Io.Clock.awake.now(io).toNanoseconds();
        while (!b.done.load(.acquire)) {
            if (std.Io.Clock.awake.now(io).toNanoseconds() - start > 5 * std.time.ns_per_s) return error.TimedOut;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

fn runBatch(gpu_tokens: bool, drafting: bool, reqs: []const api.Request, out: []Box) !void {
    var target: lanes.fake.Fake = .{ .gpa = a, .ring_len = 64 };
    defer target.deinit();
    var cfg = try lanes.Config.init(a, qwenFacts(gpu_tokens, drafting), 16, 15);
    defer cfg.deinit(a);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, io, &core, .{ .name = "qwen27", .lanes = 8, .structures = true });
    try host.start();
    defer host.stop();
    for (reqs, out, 0..) |*req, *box, i| try host.engine().submit(i + 1, req, box.sink());
    for (out) |*box| try box.wait();
}

test "qwen27 gpu_tokens: 1 and 4 streams match host-token baseline bit-for-bit, greedy and seeded, drafted and plain" {
    const prompts = [_][]const u32{
        &.{ 1, 2, 3, 4, 5 },
        &.{ 6, 7, 8, 9, 10 },
        &.{ 11, 12, 13, 14, 15 },
        &.{ 16, 17, 18, 19, 20 },
    };
    const samplings = [_]?api.Sampling{
        null,
        .{ .seed = 42, .temperature = 0.7, .top_k = 20, .top_p = 0.95 },
    };
    for ([_]bool{ false, true }) |drafting| {
        for (samplings) |sampling| {
            for ([_]usize{ 1, 4 }) |n_streams| {
                var reqs: [4]api.Request = undefined;
                for (0..n_streams) |i| {
                    reqs[i] = .{ .prompt = prompts[i], .max_tokens = 32, .sampling = sampling, .drafts = drafting };
                }
                var base_boxes: [4]Box = @splat(.{});
                defer for (base_boxes[0..n_streams]) |*b| b.tokens.deinit(a);
                var gpu_boxes: [4]Box = @splat(.{});
                defer for (gpu_boxes[0..n_streams]) |*b| b.tokens.deinit(a);
                try runBatch(false, drafting, reqs[0..n_streams], base_boxes[0..n_streams]);
                try runBatch(true, drafting, reqs[0..n_streams], gpu_boxes[0..n_streams]);
                for (0..n_streams) |i| {
                    try std.testing.expectEqual(api.Reason.length, gpu_boxes[i].reason);
                    try std.testing.expectEqualSlices(u32, base_boxes[i].tokens.items, gpu_boxes[i].tokens.items);
                }
            }
        }
    }
}

test "qwen27 gpu_tokens: grammar-masked streams stay bit-identical to host path" {
    const old = lanes.grammar_fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = lanes.grammar_fake.compiler();
    var err_buf: [512]u8 = undefined;
    const compiled = try compiler.compile(io, .json, "", &err_buf);
    defer compiled.free();

    const req = [_]api.Request{.{
        .prompt = &.{ 2, 4, 6, 8 },
        .max_tokens = 24,
        .sampling = .{ .seed = 99, .temperature = 0.8, .top_k = 20, .top_p = 0.95 },
        .drafts = false,
        .structure = .{ .kind = .json, .compiler = &compiler, .compiled = compiled },
    }};
    var base_box = [_]Box{.{}};
    defer base_box[0].tokens.deinit(a);
    var gpu_box = [_]Box{.{}};
    defer gpu_box[0].tokens.deinit(a);
    try runBatch(false, false, &req, &base_box);
    try runBatch(true, false, &req, &gpu_box);
    try std.testing.expectEqual(api.Reason.length, gpu_box[0].reason);
    try std.testing.expectEqualSlices(u32, base_box[0].tokens.items, gpu_box[0].tokens.items);
}

test "qwen27 gpu_draw: sampling support bounds and SampleRule layout" {
    // default: greedy always; seeded stays on the host unless TF_Q27_GPU_SEEDED_DRAW=1
    try std.testing.expect(!gpu_draw.seededDraw());
    try std.testing.expect(gpu_draw.supportsSampling(0.0, 0, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(0.7, 20, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(1.0, 64, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(0.7, 0, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(0.7, 65, 248320));
    // the opt-in arms the seeded GPU draw with the same bounds
    gpu_draw.armSeededForTest();
    defer gpu_draw.disarmSeededForTest();
    try std.testing.expect(gpu_draw.supportsSampling(0.7, 20, 248320));
    try std.testing.expect(gpu_draw.supportsSampling(1.0, 64, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(0.7, 0, 248320));
    try std.testing.expect(!gpu_draw.supportsSampling(0.7, 65, 248320));
    const r = gpu_draw.SampleRule.init(0x11223344_55667788, 99, 0.7, 20, 0.95, 0.05, -2.995732273553991, 248320, 248320, 3, 5);
    try std.testing.expectEqual(@as(u32, 0x55667788), r.seed_lo);
    try std.testing.expectEqual(@as(u32, 0x11223344), r.seed_hi);
    try std.testing.expectEqual(@as(u32, 99), r.pos_lo);
    try std.testing.expectEqual(@as(u32, 1), r.has_min_p);
}
