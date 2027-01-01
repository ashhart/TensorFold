//! LTX-2.5 native audio-video serving host on CUDA behind `/v1/videos`.
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const ltx2 = @import("ltx2_cuda");
const Queue = @import("moss_image_host.zig").Queue;
const registry = @import("core").pipeline_registry;
const Allocator = std.mem.Allocator;

const Job = struct {
    id: api.Id,
    request: *const api.VideoRequest,
    sink: api.Sink,
};

/// Advertised `/v1/videos` capability bounds for LTX-2.5.
pub fn limits() api.VideoInfo {
    return .{
        .max_width = 1280,
        .max_height = 768,
        .side_align = 32,
        .min_frames = 9,
        .max_frames = 257,
        .frame_stride = 8,
        .frame_offset = 1,
        .min_fps = 1.0,
        .max_fps = 60.0,
        .max_pixel_frames = 1280 * 768 * 257,
        .max_prompt_tokens = ltx2.sampler.max_raw_prompt_tokens,
        .max_negative_tokens = 0,
        .progress = false,
        .loras = false,
        .image_to_video = false,
    };
}

/// True when `e` means `libtfvideo` cannot mux audio-video MP4s (non-fatal to engine health).
fn isEncoderUnavailableError(e: anyerror) bool {
    return e == error.NoLibrary or e == error.EncoderUnavailable or e == error.NoEncoder or e == error.GplEncoder;
}

/// True when `e` indicates device/runtime failure that must mark the CUDA host `broken`.
fn isFatalError(e: anyerror) bool {
    if (e == error.Cancelled or isEncoderUnavailableError(e) or e == error.PromptTooLong) return false;
    return e != error.OutOfMemory and e != error.OutOfDeviceMemory;
}

fn fpsRatio(fps: f32) struct { num: u32, den: u32 } {
    const rounded = @round(fps);
    if (@abs(fps - rounded) < 1e-3) {
        return .{ .num = @max(@as(u32, 1), @as(u32, @intFromFloat(rounded))), .den = 1 };
    }
    return .{ .num = @max(@as(u32, 1), @as(u32, @intFromFloat(@round(fps * 1000.0)))), .den = 1000 };
}

/// Dedicated single-worker CUDA host for LTX-2.5 audio-video generation with automatic residency.
pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    layout: ltx2.checkpoint.Layout,
    driver: cuda.Driver,
    ctx: cuda.Context,
    stream: cuda.Stream,
    kernels: ltx2.kernels.Kernels,
    startup: []u8 = &.{},
    info_: api.Info = .{},
    queue: Queue = .{},
    jobs: [Queue.depth]?Job = @splat(null),
    cancelled: [Queue.depth]bool = @splat(false),
    mutex: std.Io.Mutex = .init,
    wake: std.Io.Condition = .init,
    worker: ?std.Thread = null,
    closing: bool = false,
    broken: bool = false,

    const vtable: api.Engine.VTable = .{
        .info = info,
        .submit = submitText,
        .submit_video = submitVideo,
        .cancel = cancel,
        .status = status,
        .memory = memory,
        .drain = drain,
    };

    fn self(p: *anyopaque) *Host {
        return @ptrCast(@alignCast(p));
    }

    fn lock(h: *Host) void {
        h.mutex.lockUncancelable(h.io);
    }

    fn unlock(h: *Host) void {
        h.mutex.unlock(h.io);
    }

    fn info(p: *anyopaque) api.Info {
        return self(p).info_;
    }

    fn submitText(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        return error.Closed;
    }

    fn valid(h: *const Host, r: *const api.VideoRequest) bool {
        const cap = h.info_.video.?;
        cap.admit(r) catch return false;
        if (r.prompt.len == 0 or ltx2.sampler.promptTokenCount(r.prompt) > ltx2.config.gemma4.max_tokens) return false;
        if (r.width % 32 != 0 or r.height % 32 != 0) return false;
        return r.clip.items.len == 0;
    }

    fn submitVideo(p: *anyopaque, id: api.Id, r: *const api.VideoRequest, sink: api.Sink) api.VideoSubmitError!void {
        const h = self(p);
        if (!h.valid(r)) return error.InvalidRequest;
        h.lock();
        defer h.unlock();
        if (h.closing or h.broken) return error.Closed;
        if (h.queue.find(id) != null) return error.InvalidRequest;
        const slot = h.queue.admit(id) orelse return error.Busy;
        r.result.* = .{};
        h.jobs[slot] = .{ .id = id, .request = r, .sink = sink };
        h.cancelled[slot] = false;
        h.wake.signal(h.io);
    }

    fn cancel(p: *anyopaque, id: api.Id) void {
        const h = self(p);
        h.lock();
        defer h.unlock();
        if (h.queue.find(id)) |slot| h.cancelled[slot] = true;
    }

    fn status(p: *anyopaque, out: *api.Status, _: []u32) void {
        const h = self(p);
        h.lock();
        defer h.unlock();
        out.* = .{};
        out.running = @intCast(h.queue.held());
    }

    fn memory(_: *anyopaque, reset_peak: bool) ?api.Memory {
        const used = cuda.usage(reset_peak);
        return .{ .active = used.device, .pinned = used.host, .peak = used.peak };
    }

    fn stopped(h: *Host, slot: usize, r: *const api.VideoRequest) bool {
        h.lock();
        const local = h.cancelled[slot] or h.closing or h.broken;
        h.unlock();
        if (local) return true;
        if (r.observer) |obs| {
            if (!obs.publish(obs.ctx, .{ .frames = 0, .total = r.frames })) return true;
        }
        return false;
    }

    fn run(h: *Host) void {
        h.ctx.makeCurrent() catch |e| {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("ltx2 cuda: the CUDA context is not current on its worker ({s})", .{@errorName(e)});
        };
        while (true) {
            h.lock();
            const slot = h.queue.next() orelse {
                if (h.closing) {
                    h.unlock();
                    return;
                }
                h.wake.waitUncancelable(h.io, &h.mutex);
                h.unlock();
                continue;
            };
            const stop = h.cancelled[slot] or h.closing or h.broken;
            const broken = h.broken;
            const r = h.jobs[slot].?.request;
            h.unlock();
            if (stop) {
                h.finish(slot, if (broken) .failed else .cancelled, if (broken) "the video engine failed earlier" else "");
                continue;
            }
            h.executeJob(slot, r) catch |e| {
                h.fail(slot, e);
                continue;
            };
            h.finish(slot, .stop, "");
        }
    }

    fn runStage(
        h: *Host,
        slot: usize,
        r: *const api.VideoRequest,
        model: *ltx2.dit.DitModel,
        f_lat: usize,
        h_lat: usize,
        w_lat: usize,
        t_a: usize,
        v_ctx: []const u16,
        a_ctx: []const u16,
        sigmas: []const f32,
        v_lat: []f32,
        a_lat: []f32,
        tw: *ltx2.sampler.Twister,
    ) !void {
        var ws = try ltx2.dit.DitWorkspace.init(h.gpa, &h.driver, f_lat, h_lat, w_lat, t_a, r.fps, v_ctx, a_ctx);
        defer ws.deinit();

        const v_x0 = try h.gpa.alloc(f32, v_lat.len);
        defer h.gpa.free(v_x0);
        const a_x0 = try h.gpa.alloc(f32, a_lat.len);
        defer h.gpa.free(a_x0);
        const v_n = try h.gpa.alloc(f32, v_lat.len);
        defer h.gpa.free(v_n);
        const a_n = try h.gpa.alloc(f32, a_lat.len);
        defer h.gpa.free(a_n);

        for (0..sigmas.len - 1) |step| {
            if (h.stopped(slot, r)) return error.Cancelled;
            const s_now = sigmas[step];
            const s_next = sigmas[step + 1];
            try ltx2.dit.forwardX0(h.gpa, model, &ws, h.stream, &h.kernels, v_lat, a_lat, s_now, s_now, v_x0, a_x0);
            if (s_next > 0.0) {
                ltx2.sampler.fillNormalWith(tw, v_n);
                ltx2.sampler.fillNormalWith(tw, a_n);
            }
            ltx2.sampler.ancestralStep(v_lat, v_x0, s_now, s_next, v_n, v_lat);
            ltx2.sampler.ancestralStep(a_lat, a_x0, s_now, s_next, a_n, a_lat);
        }
    }

    fn executeJob(h: *Host, slot: usize, r: *const api.VideoRequest) !void {
        const two_stage = (r.width % 64 == 0) and (r.height % 64 == 0) and (h.layout.spatial_upscaler != null);
        const shape = try ltx2.config.Shape.init(r.width, r.height, r.frames, r.fps, two_stage);
        const tokens = try ltx2.sampler.formatPromptTokensExact(r.prompt);

        if (h.stopped(slot, r)) return error.Cancelled;
        var emb = try ltx2.encoder.encodeTokens(h.gpa, h.io, &h.driver, &h.ctx, h.stream, &h.kernels, .auto, h.layout.text_encoder, h.layout.transformer, &tokens, null);
        defer emb.deinit(h.gpa);

        if (h.stopped(slot, r)) return error.Cancelled;
        var tw = ltx2.sampler.Twister.init(r.seed);
        var v_lat = try h.gpa.alloc(f32, shape.v_tokens_stage1 * ltx2.config.dit.v_in_ch);
        defer h.gpa.free(v_lat);
        const a_lat = try h.gpa.alloc(f32, shape.a_tokens * ltx2.config.dit.a_in_ch);
        defer h.gpa.free(a_lat);
        ltx2.sampler.fillNormalWith(&tw, v_lat);
        ltx2.sampler.fillNormalWith(&tw, a_lat);

        {
            var model = try ltx2.dit.DitModel.load(h.gpa, h.io, &h.driver, &h.ctx, .auto, h.layout.transformer);
            defer model.deinit();

            try h.runStage(slot, r, &model, shape.f_lat, shape.h1_lat, shape.w1_lat, shape.a_tokens, emb.v_ctx, emb.a_ctx, &ltx2.config.distilled_stage1_sigmas, v_lat, a_lat, &tw);

            if (two_stage) {
                if (h.stopped(slot, r)) return error.Cancelled;
                const up_path = try h.layout.requireSpatialUpscaler();
                const stats_vae_path = h.layout.video_vae_diff orelse h.layout.video_vae_conv.?;
                const v_up = try ltx2.vae.upsampleSpatialLatent(h.gpa, h.io, &h.driver, h.stream, &h.kernels, up_path, stats_vae_path, v_lat, shape.f_lat, shape.h1_lat, shape.w1_lat);
                h.gpa.free(v_lat);
                v_lat = v_up;

                const sigma0 = ltx2.config.distilled_stage2_sigmas[0];
                const v_n2 = try h.gpa.alloc(f32, v_lat.len);
                defer h.gpa.free(v_n2);
                const a_n2 = try h.gpa.alloc(f32, a_lat.len);
                defer h.gpa.free(a_n2);
                ltx2.sampler.fillNormalWith(&tw, v_n2);
                ltx2.sampler.fillNormalWith(&tw, a_n2);
                for (v_lat, v_n2) |*x, n| x.* = (1.0 - sigma0) * x.* + sigma0 * n;
                for (a_lat, a_n2) |*x, n| x.* = (1.0 - sigma0) * x.* + sigma0 * n;

                try h.runStage(slot, r, &model, shape.f_lat, shape.h2_lat, shape.w2_lat, shape.a_tokens, emb.v_ctx, emb.a_ctx, &ltx2.config.distilled_stage2_sigmas, v_lat, a_lat, &tw);
            }
        }

        if (h.stopped(slot, r)) return error.Cancelled;
        var vid = if (h.layout.video_vae_diff) |dpath|
            try ltx2.vae.decodeDiffVideo(h.gpa, h.io, &h.driver, h.stream, &h.kernels, dpath, v_lat, shape.f_lat, shape.h2_lat, shape.w2_lat, r.seed, false)
        else
            try ltx2.vae.decodeConvVideo(h.gpa, h.io, &h.driver, h.stream, &h.kernels, h.layout.video_vae_conv orelse return error.MissingVideoVae, v_lat, shape.f_lat, shape.h2_lat, shape.w2_lat, false);
        defer vid.deinit(h.gpa);

        if (h.stopped(slot, r)) return error.Cancelled;
        var aud = try ltx2.audio.decodeAudio(h.gpa, h.io, &h.driver, h.stream, &h.kernels, h.layout.audio_vae, a_lat, shape.a_tokens, false);
        defer aud.deinit(h.gpa);

        if (h.stopped(slot, r)) return error.Cancelled;
        const fr = fpsRatio(r.fps);
        var venc = try api.tfvideo.Encoder.openWithAudio(.{
            .width = @intCast(vid.width),
            .height = @intCast(vid.height),
            .fps_num = fr.num,
            .fps_den = fr.den,
            .container = .mp4,
            .quality = 85,
        }, .{
            .sample_rate = aud.sample_rate,
            .channels = aud.channels,
            .bitrate = 192000,
        });
        defer venc.deinit();
        const frame_bytes = vid.width * vid.height * 3;
        for (0..vid.frames) |fi| {
            try venc.writeRgb24Frame(vid.rgb_u8[fi * frame_bytes ..][0..frame_bytes]);
        }
        try venc.writeAudioF32(aud.pcm_f32);
        const mp4 = try venc.finish();
        defer venc.freeOutput(mp4);
        try r.clip.appendSlice(r.alloc, mp4);
        r.result.* = .{ .bytes = r.clip.items.len, .frames = @intCast(vid.frames), .reason = .stop };
    }

    fn finish(h: *Host, slot: usize, reason: api.Reason, message: []const u8) void {
        h.lock();
        const job = h.jobs[slot].?;
        h.jobs[slot] = null;
        h.queue.release(slot);
        h.unlock();
        job.request.result.reason = reason;
        job.sink.event(job.sink.ctx, job.id, &.{ .finished = .{ .reason = reason, .message = message } });
    }

    fn fail(h: *Host, slot: usize, e: anyerror) void {
        if (e == error.Cancelled) return h.finish(slot, .cancelled, "");
        if (isEncoderUnavailableError(e)) {
            return h.finish(slot, .failed, "libtfvideo with audio-video muxing support (tf_video_enc_open_av) is required");
        }
        if (isFatalError(e)) {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("ltx2 cuda: video generation failed ({s}); this engine serves no more", .{@errorName(e)});
        }
        h.finish(slot, .failed, @errorName(e));
    }

    fn drain(p: *anyopaque) void {
        const h = self(p);
        h.lock();
        h.closing = true;
        h.wake.signal(h.io);
        h.unlock();
        if (h.worker) |t| t.join();
        h.worker = null;
    }

    pub fn close(p: *anyopaque) void {
        const h = self(p);
        drain(h);
        h.ctx.makeCurrent() catch {};
        h.ctx.synchronize() catch {};
        h.kernels.unload();
        h.stream.deinit();
        h.layout.deinit();
        if (h.startup.len > 0) h.gpa.free(h.startup);
        h.ctx.deinit();
        h.driver.close();
        h.gpa.destroy(h);
    }
};

/// Opens the native CUDA LTX-2.5 `/v1/videos` host for `o.dir`, or returns null with `problem` set.
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (try registry.pipelineFlagRefusal(a, registry.find(registry.ltx2_class).?, o)) |why| {
        problem.* = why;
        return null;
    }
    return openCheckpoint(gpa, io, o.dir) catch |e| {
        problem.* = switch (e) {
            error.MissingTransformer => try std.fmt.allocPrint(a, "LTX-2.5 requires diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors under {s}", .{o.dir}),
            error.UnsupportedDevVariant => try std.fmt.allocPrint(a, "LTX-2.5 serving requires the distilled checkpoint (diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors); dev checkpoints are not yet supported", .{}),
            error.NoLibrary, error.EncoderUnavailable => try std.fmt.allocPrint(a, "LTX-2.5 requires libtfvideo with audio-video muxing support (tf_video_enc_open_av); build with `zig build video`", .{}),
            error.MissingTextEncoder => try std.fmt.allocPrint(a, "LTX-2.5 requires text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors under {s}", .{o.dir}),
            error.MissingVideoVae => try std.fmt.allocPrint(a, "LTX-2.5 requires vae/ltx-2.5-video-vae-bf16.safetensors or vae/ltx-2.5-video-vae-conv-bf16.safetensors under {s}", .{o.dir}),
            error.MissingAudioVae => try std.fmt.allocPrint(a, "LTX-2.5 requires vae/ltx-2.5-audio-vae-bf16.safetensors under {s}", .{o.dir}),
            else => try std.fmt.allocPrint(a, "the native CUDA engine cannot load LTX-2.5 ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8) !api.Opened {
    var layout = try ltx2.checkpoint.Layout.discover(gpa, io, dir);
    errdefer layout.deinit();
    try layout.requireDistilled();
    try api.tfvideo.requireAudioEncoder();
    // Allocate Host before CUDA init so ctx/stream/kernels keep stable pointers to `&h.driver`.
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .layout = layout,
        .driver = undefined,
        .ctx = undefined,
        .stream = undefined,
        .kernels = undefined,
        .info_ = .{
            .name = "LTX-2.5",
            .text_generation = false,
            .lanes = 1,
            .plain_only = true,
            .video = limits(),
        },
    };
    h.driver = try cuda.Driver.open();
    errdefer h.driver.close();
    try @import("cuda_schedule.zig").apply(&h.driver, 0);
    h.ctx = try cuda.Context.init(&h.driver, 0);
    errdefer h.ctx.deinit();
    h.stream = try cuda.Stream.init(&h.driver, true);
    errdefer h.stream.deinit();
    h.kernels = try ltx2.kernels.Kernels.load(gpa, &h.driver);
    errdefer h.kernels.unload();
    var name_buf: [256]u8 = undefined;
    const device = h.ctx.name(&name_buf) catch "a CUDA GPU";
    h.startup = try std.fmt.allocPrint(gpa, "{s}: LTX-2.5 native CUDA audio-video engine ({s}, auto residency); 1 clip at a time, {d} held", .{ device, @tagName(h.layout.variant), Queue.depth });
    errdefer gpa.free(h.startup);
    h.info_.startup = h.startup;
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}

test "cuda pipeline dispatch: ltx2 cuda host limits, non-fatal encoder errors, and dev refusal" {
    const t = std.testing;
    const cap = limits();
    try t.expect(cap.usable());
    try t.expectEqual(@as(u16, 32), cap.side_align);
    try t.expectEqual(@as(u32, 1023), cap.max_prompt_tokens);

    try t.expect(isEncoderUnavailableError(error.NoLibrary));
    try t.expect(isEncoderUnavailableError(error.EncoderUnavailable));
    try t.expect(isEncoderUnavailableError(error.NoEncoder));
    try t.expect(isEncoderUnavailableError(error.GplEncoder));
    try t.expect(!isFatalError(error.NoLibrary));
    try t.expect(!isFatalError(error.EncoderUnavailable));
    try t.expect(!isFatalError(error.NoEncoder));
    try t.expect(!isFatalError(error.GplEncoder));
    try t.expect(!isFatalError(error.PromptTooLong));
    try t.expect(isFatalError(error.Invalid));

    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const io = t.io;
    try tmp.dir.createDirPath(io, "diffusion_models");
    try tmp.dir.createDirPath(io, "text_encoders");
    try tmp.dir.createDirPath(io, "vae");
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.checkpoint.dev_transformer_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.checkpoint.text_encoder_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.checkpoint.video_vae_diff_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.checkpoint.audio_vae_rel, .data = "x" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    try t.expect((try open(a, t.allocator, io, .{ .dir = dir, .model_type = "unknown" }, &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "dev checkpoints are not yet supported") != null);
}
