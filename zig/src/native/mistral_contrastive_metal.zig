//! Mistral-Multimodal-Embed-1B on Metal: text, image, and video embeddings via /v1/embeddings and /api/embed.
const std = @import("std");
const api = @import("engine_api");
const tf = @import("tensorfold");
const mc = tf.mistral_contrastive;
const lanes = tf.lanes;
const Prompt = mc.Prompt(api);
const fit = @import("cache_fit.zig");
const windows = @import("cuda_window.zig");
const Allocator = std.mem.Allocator;

const Host = struct {
    gpa: Allocator,
    e: *mc.Engine,
    p: Prompt,
    cfg: lanes.Config,
    clock: lanes.backend.WallClock,
    core: lanes.Engine,
    host: api.LaneHost,
    startup: []const u8,

    fn close(ptr: *anyopaque) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        h.host.stop();
        h.core.deinit();
        h.cfg.deinit(h.gpa);
        h.p.deinit();
        h.e.deinit();
        h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }

    fn halt(ptr: *anyopaque, reason: []const u8) void {
        const h: *Host = @ptrCast(@alignCast(ptr));
        h.host.halt(reason);
    }
};

fn memory(_: ?*anyopaque, reset: bool) ?api.Memory {
    return fit.hostMemory(0, reset);
}

pub fn refusal(a: Allocator, o: api.Open) !?[]const u8 {
    if (try o.slideRefusal(a, "Macs")) |why| return why;
    if (o.kv8) return "--kv-cache fp8 keeps fp8 caches on CUDA; Metal mistral_contrastive keeps bf16";
    if (o.tp != 1 or o.rank != 0) return "--tp: mistral_contrastive embeddings on Metal use one device";
    if (o.precision != null) return "--precision: mistral_contrastive checkpoints use their stored BF16 precision";
    if (o.loops != null) return "--loops: mistral_contrastive has no recurrent blocks";
    if (o.drafter != null) return "--drafter: mistral_contrastive has no drafts to train";
    if (o.record != null) return "--record: mistral_contrastive gives no rows to record on Metal";

    if (o.speed_up != null) return "--speed-up: mistral_contrastive embeddings on Metal use one device";
    if (o.learn != null or o.recall or o.spill != .off) return "--learn, --recall and --spill-gib: mistral_contrastive keeps no prompt states";
    return null;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    return start(a, gpa, io, o, problem) catch |err| switch (err) {
        error.Refused => null,
        else => return err,
    };
}

fn refuse(problem: *[]const u8, why: []const u8) error{Refused} {
    problem.* = why;
    return error.Refused;
}

fn fitWindow(asked: usize, room: usize, e: *mc.Engine) !?usize {
    var win = asked;
    while (true) {
        if (try e.scratchBytes(win) <= room) return win;
        if (win <= mc.engine.least_window) return null;
        win = @max(win / 2, mc.engine.least_window);
    }
}

fn start(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !api.Opened {
    if (try refusal(a, o)) |why| return refuse(problem, why);
    const spec = mc.config.read(a, io, o.dir) catch |err|
        return refuse(problem, try std.fmt.allocPrint(a, "mistral_contrastive: config.json is unsupported on Metal ({s})", .{@errorName(err)}));
    const asked = windows.contextWindow(o.context, 32768, mc.engine.default_window) catch |err|
        return refuse(problem, try std.fmt.allocPrint(a, "--context: invalid mistral_contrastive window ({s})", .{@errorName(err)}));
    const e = mc.Engine.load(gpa, io, o.dir) catch |err|
        return refuse(problem, try std.fmt.allocPrint(a, "mistral_contrastive: cannot load checkpoint on Metal ({s}); requires M5 or later tensor units", .{@errorName(err)}));
    errdefer e.deinit();
    const cap = try fit.ceiling(fit.ram() orelse 0, e.device.maxWorkingSet(), null);
    const held = @max(e.weights.checkpoint.residentBytes(), fit.footprint() orelse 0);
    const room = cap.bytes -| held -| fit.MARGIN;
    const window = (try fitWindow(@intCast(asked), room, e)) orelse
        return refuse(problem, "mistral_contrastive: the Metal memory budget fits no embedding pass; free memory or lower --context");
    try e.size(window);

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.gpa = gpa;
    h.e = e;
    h.p = Prompt.init(gpa, e);
    errdefer h.p.deinit();
    h.cfg = try lanes.Config.init(gpa, .{}, 1, 0);
    errdefer h.cfg.deinit(gpa);
    h.clock = .{ .io = io };
    h.core = lanes.Engine.init(gpa, &h.cfg, h.p.backend(), h.clock.clock());
    errdefer h.core.deinit();
    h.startup = try std.fmt.allocPrint(
        gpa,
        "Metal: mistral_contrastive multimodal embedding (text+image{s}), BF16; {d}-token text passes, {d:.2} GiB weights",
        .{ if (spec.temporal_layers > 0) "+video" else "", window, fit.gibs(e.weights.checkpoint.residentBytes()) },
    );
    errdefer gpa.free(h.startup);
    h.host = api.LaneHost.init(gpa, io, &h.core, .{
        .lanes = 1,
        .context_window = @intCast(window),
        .text_generation = false,
        .embeddings = .{
            .dimensions = spec.projection_dim,
            .vocabulary = spec.text_vocab_size,
            .max_batch_tokens = @intCast(window),
            .max_inputs = mc.engine.max_inputs,
            .multimodal = true,
        },
        .embedding_media = .{
            .ctx = e,
            .prepare_image = mc.Engine.prepareImage,
            .prepare_video = if (spec.temporal_layers > 0) mc.Engine.prepareVideo else null,
            .explain = mc.image.explain,
            .max_images = if (o.vision) |v| v.max_images else 4,
        },
        .reasoning = false,
        .startup = h.startup,
    });
    h.host.memory = .{ .read = memory };
    try h.host.start();
    return .{ .engine = h.host.engine(), .close = Host.close, .halt = Host.halt, .ctx = h };
}

test "mistral_contrastive Metal refuses unsupported flags before disk reads" {
    const a = std.testing.allocator;
    const base: api.Open = .{ .dir = "absent", .model_type = "mistral_contrastive" };
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, base));
    var vis_ok = base;
    vis_ok.vision = .{ .max_images = 8 };
    try std.testing.expectEqual(@as(?[]const u8, null), try refusal(a, vis_ok));
    for ([_][]const u8{ "--kv-cache", "--tp", "--drafter" }) |flag| {
        var o = base;
        if (std.mem.eql(u8, flag, "--kv-cache")) o.kv8 = true;
        if (std.mem.eql(u8, flag, "--tp")) o.tp = 2;
        if (std.mem.eql(u8, flag, "--drafter")) o.drafter = "x";
        try std.testing.expect(std.mem.startsWith(u8, (try refusal(a, o)).?, flag));
    }
}
