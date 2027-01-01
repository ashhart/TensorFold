//! LTX-2.5 native audio-video serving host on Metal behind `/v1/videos`.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ltx2 = @import("ltx2_metal");
const cache_fit = @import("cache_fit.zig");
const bf16 = tf.bf16_round;
const registry = tf.pipeline_registry;
const Allocator = std.mem.Allocator;

const Queue = struct {
    pub const depth: usize = 2;
    slots: [depth]?api.Id = @splat(null),
    order: [depth]u8 = @splat(0),
    head: usize = 0,
    len: usize = 0,

    fn admit(q: *Queue, id: api.Id) ?usize {
        for (&q.slots, 0..) |*slot, i| if (slot.* == null) {
            slot.* = id;
            q.order[(q.head + q.len) % depth] = @intCast(i);
            q.len += 1;
            return i;
        };
        return null;
    }

    fn next(q: *Queue) ?usize {
        if (q.len == 0) return null;
        const slot = q.order[q.head];
        q.head = (q.head + 1) % depth;
        q.len -= 1;
        return slot;
    }

    fn find(q: *const Queue, id: api.Id) ?usize {
        for (q.slots, 0..) |slot, i| if (slot) |waiting| if (waiting == id) return i;
        return null;
    }

    fn release(q: *Queue, slot: usize) void {
        q.slots[slot] = null;
    }

    fn held(q: *const Queue) usize {
        var n: usize = 0;
        for (q.slots) |slot| if (slot != null) {
            n += 1;
        };
        return n;
    }
};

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

/// True when `e` indicates device/runtime failure that must mark the Metal host `broken`.
fn isFatalError(e: anyerror) bool {
    if (e == error.Cancelled or isEncoderUnavailableError(e) or e == error.PromptTooLong) return false;
    return e != error.OutOfMemory;
}

fn fpsRatio(fps: f32) struct { num: u32, den: u32 } {
    const rounded = @round(fps);
    if (@abs(fps - rounded) < 1e-3) {
        return .{ .num = @max(@as(u32, 1), @as(u32, @intFromFloat(rounded))), .den = 1 };
    }
    return .{ .num = @max(@as(u32, 1), @as(u32, @intFromFloat(@round(fps * 1000.0)))), .den = 1000 };
}

/// Dedicated single-worker Metal host for LTX-2.5 audio-video generation.
pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    layout: ltx2.ckpt.Layout,
    dev: mtl.Device,
    q: mtl.Queue,
    kernels: ltx2.mk.Kernels,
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
        if (r.prompt.len == 0 or ltx2.sampler.promptTokenCount(r.prompt) > ltx2.cfg.gemma4.max_tokens) return false;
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
        return cache_fit.hostMemory(0, reset_peak);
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

    fn runDenoiseLoop(
        h: *Host,
        slot: usize,
        r: *const api.VideoRequest,
        model: *const ltx2.dit.DitModel,
        ws: *const ltx2.dit.DitWorkspace,
        v_lat: []f32,
        a_lat: []f32,
        v_ctx: mtl.Buffer,
        a_ctx: mtl.Buffer,
        sigmas: []const f32,
        tw: *ltx2.sampler.Twister,
    ) !void {
        const v_x0 = try h.gpa.alloc(f32, v_lat.len);
        defer h.gpa.free(v_x0);
        const a_x0 = try h.gpa.alloc(f32, a_lat.len);
        defer h.gpa.free(a_x0);
        const v_noise = try h.gpa.alloc(f32, v_lat.len);
        defer h.gpa.free(v_noise);
        const a_noise = try h.gpa.alloc(f32, a_lat.len);
        defer h.gpa.free(a_noise);

        for (0..sigmas.len - 1) |step| {
            if (h.stopped(slot, r)) return error.Cancelled;
            const sig = sigmas[step];
            const sig_next = sigmas[step + 1];
            try ltx2.dit.forwardX0(model, ws, h.q, &h.kernels, v_lat, a_lat, v_ctx, a_ctx, sig, sig, v_x0, a_x0);
            if (sig_next > 0.0) {
                ltx2.sampler.fillNormalWith(tw, v_noise);
                ltx2.sampler.fillNormalWith(tw, a_noise);
                ltx2.sampler.ancestralStep(v_lat, v_x0, sig, sig_next, v_noise, v_lat);
                ltx2.sampler.ancestralStep(a_lat, a_x0, sig, sig_next, a_noise, a_lat);
            } else {
                @memcpy(v_lat, v_x0);
                @memcpy(a_lat, a_x0);
            }
        }
    }

    fn executeJob(h: *Host, slot: usize, r: *const api.VideoRequest) !void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();

        const two_stage = (r.width % 64 == 0) and (r.height % 64 == 0) and (h.layout.spatial_upscaler != null);
        const shape = try ltx2.cfg.Shape.init(r.width, r.height, r.frames, r.fps, two_stage);
        const prompt_toks = try ltx2.sampler.formatPromptTokensExact(r.prompt);

        if (h.stopped(slot, r)) return error.Cancelled;
        var feats = try ltx2.enc.runGemma4AndExtract(h.gpa, h.dev, h.q, &h.kernels, h.layout.text_encoder, &prompt_toks.ids, &prompt_toks.mask, null);
        defer feats.deinit();

        if (h.stopped(slot, r)) return error.Cancelled;
        const v_final = try h.gpa.alloc(f32, shape.v_tokens * ltx2.cfg.dit.v_in_ch);
        defer h.gpa.free(v_final);
        const a_final = try h.gpa.alloc(f32, shape.a_tokens * ltx2.cfg.dit.a_in_ch);
        defer h.gpa.free(a_final);

        {
            var model = try ltx2.dit.DitModel.load(h.gpa, h.dev, h.layout.transformer);
            defer model.deinit();
            var ctx = try model.runConnectors(h.dev, h.q, &h.kernels, feats.v_feats, feats.a_feats, &prompt_toks.mask);
            defer ctx.deinit();

            const v_s1 = try h.gpa.alloc(f32, shape.v_tokens_stage1 * ltx2.cfg.dit.v_in_ch);
            defer h.gpa.free(v_s1);
            var tw = ltx2.sampler.Twister.init(r.seed);
            ltx2.sampler.fillNormalWith(&tw, v_s1);
            ltx2.sampler.fillNormalWith(&tw, a_final);

            var ws1 = try ltx2.dit.DitWorkspace.init(h.gpa, h.dev, shape.f_lat, shape.h1_lat, shape.w1_lat, shape.t_audio, r.fps);
            defer ws1.deinit();
            try h.runDenoiseLoop(slot, r, &model, &ws1, v_s1, a_final, ctx.v_ctx, ctx.a_ctx, &ltx2.cfg.distilled_stage1_sigmas, &tw);

            if (two_stage) {
                if (h.stopped(slot, r)) return error.Cancelled;
                const up_path = try h.layout.requireSpatialUpscaler();
                const v_vae_path = h.layout.video_vae_conv orelse h.layout.video_vae_diff.?;
                var up = try ltx2.vae.SpatialUpsampler.load(h.gpa, h.io, h.dev, up_path, v_vae_path);
                defer up.deinit();
                const s1_buf = try ltx2.mk.uploadSlice(h.dev, f32, v_s1);
                defer s1_buf.deinit();
                const up_buf = try up.run(h.dev, h.q, &h.kernels, .{ .buf = s1_buf }, shape.f_lat, shape.h1_lat, shape.w1_lat, true);
                defer up_buf.deinit();
                const up_bf = (ltx2.mk.Ref{ .buf = up_buf }).constSlice(u16, v_final.len);
                for (up_bf, v_final) |bits, *dst| dst.* = bf16.value(bits);

                const nv2 = try h.gpa.alloc(f32, v_final.len);
                defer h.gpa.free(nv2);
                const na2 = try h.gpa.alloc(f32, a_final.len);
                defer h.gpa.free(na2);
                ltx2.sampler.fillNormalWith(&tw, nv2);
                ltx2.sampler.fillNormalWith(&tw, na2);
                const s0 = ltx2.cfg.distilled_stage2_sigmas[0];
                for (v_final, nv2) |*x, n| x.* = (1.0 - s0) * x.* + s0 * n;
                for (a_final, na2) |*x, n| x.* = (1.0 - s0) * x.* + s0 * n;

                var ws2 = try ltx2.dit.DitWorkspace.init(h.gpa, h.dev, shape.f_lat, shape.h2_lat, shape.w2_lat, shape.t_audio, r.fps);
                defer ws2.deinit();
                try h.runDenoiseLoop(slot, r, &model, &ws2, v_final, a_final, ctx.v_ctx, ctx.a_ctx, &ltx2.cfg.distilled_stage2_sigmas, &tw);
            } else {
                @memcpy(v_final, v_s1);
            }
        }

        if (h.stopped(slot, r)) return error.Cancelled;
        var video = blk: {
            if (h.layout.video_vae_diff) |dpath| {
                var ddec = try ltx2.vae_diff.DiffVideoDecoder.load(h.gpa, h.dev, dpath);
                defer ddec.deinit();
                break :blk try ddec.decode(h.gpa, h.dev, h.q, &h.kernels, v_final, shape.f_lat, shape.h2_lat, shape.w2_lat, r.seed, false);
            }
            const cpath = h.layout.video_vae_conv orelse return error.MissingVideoVae;
            var cdec = try ltx2.vae.ConvVideoDecoder.load(h.gpa, h.io, h.dev, cpath);
            defer cdec.deinit();
            const vf_buf = try ltx2.mk.uploadSlice(h.dev, f32, v_final);
            defer vf_buf.deinit();
            break :blk try cdec.decode(h.gpa, h.dev, h.q, &h.kernels, .{ .buf = vf_buf }, shape.f_lat, shape.h2_lat, shape.w2_lat, true, false);
        };
        defer video.deinit(h.gpa);

        if (h.stopped(slot, r)) return error.Cancelled;
        var aeng = try ltx2.audio.AudioEngine.load(h.gpa, h.io, h.dev, h.layout.audio_vae);
        defer aeng.deinit();
        const af_buf = try ltx2.mk.uploadSlice(h.dev, f32, a_final);
        defer af_buf.deinit();
        var aud = try aeng.decode(h.gpa, h.dev, h.q, &h.kernels, .{ .buf = af_buf }, shape.t_audio, true, false);
        defer aud.deinit(h.gpa);

        if (h.stopped(slot, r)) return error.Cancelled;
        const fr = fpsRatio(r.fps);
        var venc = try api.tfvideo.Encoder.openWithAudio(.{
            .width = @intCast(video.width),
            .height = @intCast(video.height),
            .fps_num = fr.num,
            .fps_den = fr.den,
            .container = .mp4,
            .quality = 85,
        }, .{
            .sample_rate = ltx2.cfg.audio_vae.sample_rate_out,
            .channels = 2,
            .bitrate = 192000,
        });
        defer venc.deinit();
        const frame_bytes = video.width * video.height * 3;
        for (0..video.frames) |fi| {
            try venc.writeRgb24Frame(video.rgb8[fi * frame_bytes ..][0..frame_bytes]);
        }
        try venc.writeAudioF32(aud.pcm_48k_interleaved);
        const mp4 = try venc.finish();
        defer venc.freeOutput(mp4);
        try r.clip.appendSlice(r.alloc, mp4);
        r.result.* = .{ .bytes = r.clip.items.len, .frames = @intCast(video.frames), .reason = .stop };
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
            std.log.err("ltx2 metal: video generation failed ({s}); this engine serves no more", .{@errorName(e)});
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
        h.kernels.deinit();
        h.q.deinit();
        h.dev.deinit();
        h.layout.deinit();
        if (h.startup.len > 0) h.gpa.free(h.startup);
        h.gpa.destroy(h);
    }
};

/// Opens the native Metal LTX-2.5 `/v1/videos` host for `o.dir`, or returns null with `problem` set.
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
            error.MissingVideoVae => try std.fmt.allocPrint(a, "LTX-2.5 requires vae/ltx-2.5-video-vae-conv-bf16.safetensors or vae/ltx-2.5-video-vae-bf16.safetensors under {s}", .{o.dir}),
            error.MissingAudioVae => try std.fmt.allocPrint(a, "LTX-2.5 requires vae/ltx-2.5-audio-vae-bf16.safetensors under {s}", .{o.dir}),
            else => try std.fmt.allocPrint(a, "the native Metal engine cannot load LTX-2.5 ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8) !api.Opened {
    var layout = try ltx2.ckpt.Layout.discover(gpa, io, dir);
    errdefer layout.deinit();
    try layout.requireDistilled();
    try api.tfvideo.requireAudioEncoder();
    const dev = try mtl.Device.init();
    errdefer dev.deinit();
    const q = try dev.queue();
    errdefer q.deinit();
    var kernels = try ltx2.mk.Kernels.load(gpa, dev);
    errdefer kernels.deinit();
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    const startup = try std.fmt.allocPrint(gpa, "{s}: LTX-2.5 native Metal audio-video engine ({s}); 1 clip at a time, {d} held", .{ std.mem.span(dev.name()), @tagName(layout.variant), Queue.depth });
    errdefer gpa.free(startup);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .layout = layout,
        .dev = dev,
        .q = q,
        .kernels = kernels,
        .startup = startup,
        .info_ = .{
            .name = "LTX-2.5",
            .text_generation = false,
            .lanes = 1,
            .plain_only = true,
            .video = limits(),
            .startup = startup,
        },
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}

test "ltx2 metal host: limits advertise 32-pixel alignment and BOS-safe prompt cap, and encoder errors do not poison" {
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
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.ckpt.dev_transformer_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.ckpt.text_encoder_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.ckpt.video_vae_diff_rel, .data = "x" });
    try tmp.dir.writeFile(io, .{ .sub_path = ltx2.ckpt.audio_vae_rel, .data = "x" });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var problem: []const u8 = "";
    try t.expect((try open(a, t.allocator, io, .{ .dir = dir, .model_type = "unknown" }, &problem)) == null);
    try t.expect(std.mem.indexOf(u8, problem, "dev checkpoints are not yet supported") != null);
}
