//! MOSS-Image's serving host on Metal: encoder, transformer and Winograd decoder resident, with SSE previews and LoRAs.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const tf = @import("tensorfold");
const tok_mod = @import("tokenizer");
const cache_fit = @import("cache_fit.zig");
const support = @import("moss_image_host_metal_support.zig");
const Allocator = std.mem.Allocator;
const mi = tf.moss_image;
const lora = mi.metal_lora;
const png = mi.png;
const registry = tf.pipeline_registry;

pub const Queue = support.Queue;
pub const bracket = support.bracket;
const Job = support.Job;
const PromptCache = support.PromptCache;
const previewSize = support.previewSize;
const downsampleRgb = support.downsampleRgb;
const loraWhy = support.loraWhy;

const negative_skip: usize = 22;
const max_side: u16 = 1536;
const max_pixels: u32 = 1_572_864;
const max_steps: u32 = 200;
const max_prompt_tokens: u32 = 4096 - 32;
const template_before = "<|im_start|>user\n";
const template_after = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    dir: []u8 = &.{},
    device: mtl.Device,
    encoder: ?*mi.Encoder = null,
    model: ?*mi.Model = null,
    decoder: ?*mi.Decoder = null,
    tokenizer: tok_mod.Tokenizer,
    before: []u32,
    after: []u32,
    empty: []u16,
    scheduler: mi.schedule.Config,
    prompt_cache: PromptCache = .{},
    offload_encoder: bool = false,
    idle_unload_s: u64 = 0,
    default_sampler: mi.model.Sampler = .euler,
    default_teacache: f32 = 0.0,
    default_cfg_stop: f32 = 1.0,
    lora_dir: []u8 = &.{},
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
        .submit_image = submitImage,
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

    fn valid(h: *const Host, r: *const api.ImageRequest) bool {
        const cap = h.info_.image.?;
        if (r.width == 0 or r.height == 0) return false;
        if (r.width % mi.config.pixels_per_row != 0 or r.height % mi.config.pixels_per_row != 0) return false;
        if (r.width > cap.max_side or r.height > cap.max_side) return false;
        if (@as(u32, r.width) * @as(u32, r.height) > cap.max_pixels) return false;
        if (r.steps < 1 or r.steps > cap.max_steps) return false;
        if (!std.math.isFinite(r.guidance) or r.guidance < 1) return false;
        if (r.prompt.len == 0 or r.prompt.len > cap.max_prompt_tokens) return false;
        if (r.negative.len > cap.max_prompt_tokens) return false;
        return r.png.items.len == 0;
    }

    fn submitImage(p: *anyopaque, id: api.Id, r: *const api.ImageRequest, sink: api.Sink) api.ImageSubmitError!void {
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

    fn unloadGpu(h: *Host) void {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var unloaded = false;
        if (h.model) |m| {
            m.deinit();
            h.model = null;
            unloaded = true;
        }
        if (h.decoder) |d| {
            d.deinit();
            h.decoder = null;
            unloaded = true;
        }
        if (h.encoder) |enc| {
            enc.deinit();
            h.encoder = null;
            unloaded = true;
        }
        if (unloaded) std.log.info("moss image: idle for {d}s; unloaded GPU weights", .{h.idle_unload_s});
    }

    fn ensureResident(h: *Host) !void {
        if (h.model == null) {
            const tr_dir = try std.fs.path.join(h.gpa, &.{ h.dir, "transformer" });
            defer h.gpa.free(tr_dir);
            h.model = try mi.Model.load(h.gpa, h.io, h.device, tr_dir, mi.encoder_config.max_rows, 1024, 1024);
        }
        if (h.decoder == null) {
            const vae_dir = try std.fs.path.join(h.gpa, &.{ h.dir, "vae" });
            defer h.gpa.free(vae_dir);
            h.decoder = try mi.Decoder.load(h.gpa, h.io, h.device, vae_dir, 1024, 1024);
        }
        if (!h.offload_encoder and h.encoder == null) {
            h.encoder = try mi.Encoder.load(h.gpa, h.io, h.device, h.dir);
        }
    }

    fn run(h: *Host) void {
        while (true) {
            h.lock();
            const slot = h.queue.next() orelse {
                if (h.closing) {
                    h.unlock();
                    return;
                }
                const has_gpu = h.model != null or h.decoder != null or h.encoder != null;
                if (h.idle_unload_s > 0 and has_gpu) {
                    const timed_out = if (h.wake.waitTimeout(h.io, &h.mutex, .{ .duration = .{ .raw = .fromSeconds(@intCast(h.idle_unload_s)), .clock = .awake } })) |_| false else |e| e == error.Timeout;
                    const still_idle = timed_out and h.queue.len == 0 and !h.closing;
                    h.unlock();
                    if (still_idle) h.unloadGpu();
                    continue;
                }
                h.wake.waitUncancelable(h.io, &h.mutex);
                h.unlock();
                continue;
            };
            const stop = h.cancelled[slot] or h.closing or h.broken;
            const broken = h.broken;
            h.unlock();
            if (stop) {
                h.finish(slot, if (broken) .failed else .cancelled, if (broken) "the picture engine failed earlier" else "");
                continue;
            }
            while (true) {
                const pool = mtl.objc.Pool.push();
                defer pool.pop();
                const outcome = h.advance(slot) catch |e| {
                    h.fail(slot, e);
                    break;
                };
                switch (outcome) {
                    .done => {
                        h.finish(slot, .stop, "");
                        break;
                    },
                    .cancelled => {
                        h.finish(slot, .cancelled, "");
                        break;
                    },
                    .more => {},
                }
                h.lock();
                const now = h.cancelled[slot] or h.closing or h.broken;
                h.unlock();
                if (now) {
                    h.finish(slot, .cancelled, "");
                    break;
                }
            }
        }
    }

    const StepOutcome = enum { more, done, cancelled };

    fn advance(h: *Host, slot: usize) !StepOutcome {
        const j = &h.jobs[slot].?;
        switch (j.phase) {
            .prompt => {
                try h.refine(j);
                j.phase = .denoise;
                return .more;
            },
            .denoise => {
                const schedule = &j.schedule.?;
                const m = h.model.?;
                const at = j.step;
                const total_steps = schedule.timesteps.len;
                const sigma_next = schedule.sigmas[at + 1];
                const by = sigma_next - schedule.sigmas[at];
                const want_preview = j.request.wantsPreview(at + 1);
                if (j.use_gpu_latents) {
                    const frac = @as(f32, @floatFromInt(at)) / @as(f32, @floatFromInt(@max(total_steps, 1)));
                    const use_cfg = j.request.guidance != 1 and frac < j.cfg_stop;
                    const step_opts: mi.model.StepOpts = .{
                        .sampler = j.sampler,
                        .prev_dt = j.prev_dt,
                        .teacache = j.teacache,
                        .step_index = at,
                        .total_steps = total_steps,
                        .write_preview = want_preview,
                    };
                    if (!use_cfg) {
                        _ = try m.stepSingle(&j.prompt.?, schedule.timesteps[at], null, by, sigma_next, step_opts);
                    } else {
                        _ = try m.stepPair(&j.prompt.?, &j.negative.?, schedule.timesteps[at], negative_skip, j.request.guidance, by, sigma_next, step_opts);
                    }
                    j.prev_dt = by;
                    if (want_preview) m.readPreview(j.preview_x);
                } else {
                    _ = try m.forward(&j.prompt.?, j.x, schedule.timesteps[at], null, j.cond);
                    if (j.request.guidance == 1) {
                        for (j.x, j.cond, 0..) |*x, cond, i| {
                            x.* += cond * by;
                            if (want_preview) j.preview_x[i] = x.* - sigma_next * cond;
                        }
                    } else {
                        _ = try m.forward(&j.negative.?, j.x, schedule.timesteps[at], negative_skip, j.uncond);
                        for (j.x, j.cond, j.uncond, 0..) |*x, cond, uncond, i| {
                            const v = uncond + j.request.guidance * (cond - uncond);
                            x.* += v * by;
                            if (want_preview) j.preview_x[i] = x.* - sigma_next * v;
                        }
                    }
                }
                j.step += 1;
                if (want_preview) {
                    const prev = try h.makePreview(j);
                    defer h.gpa.free(prev.png);
                    if (!j.request.reportStep(j.step, prev)) return .cancelled;
                } else {
                    if (!j.request.reportStep(j.step, null)) return .cancelled;
                }
                if (mi.schedule.past(schedule.*, j.step)) {
                    if (j.use_gpu_latents) m.readLatents(j.x);
                    j.phase = .decode;
                }
                return .more;
            },
            .decode => {
                try h.paint(j);
                return .done;
            },
        }
    }

    fn refine(h: *Host, j: *Job) !void {
        const r = j.request;
        try h.ensureResident();
        const m = h.model.?;
        const d = h.decoder.?;
        const grid = try mi.config.grid(r.width, r.height);
        try m.resize(r.width, r.height);
        try d.resize(r.width, r.height);
        const picks = try h.gpa.alloc(lora.Pick, r.loras.len);
        defer h.gpa.free(picks);
        for (picks, r.loras) |*p, l| p.* = .{ .name = l.name, .scale = l.scale };
        try m.useLoras(h.io, h.lora_dir, picks);
        const ids = try bracket(h.gpa, h.before, r.prompt, h.after);
        defer h.gpa.free(ids);
        const negative = if (r.negative.len > 0) try bracket(h.gpa, h.before, r.negative, h.after) else null;
        defer if (negative) |n| h.gpa.free(n);
        const cond = try h.encodeCached(ids);
        defer h.gpa.free(cond);
        j.prompt = try m.prompt(cond);
        if (r.guidance != 1) {
            const uncond = if (negative) |n| try h.encodeCached(n) else try h.gpa.dupe(u16, h.empty);
            defer h.gpa.free(uncond);
            j.negative = try m.prompt(uncond);
        }
        j.schedule = try mi.schedule.timesteps(h.gpa, h.scheduler, r.steps);
        const count = grid.rows * grid.columns * mi.config.channels;
        j.x = try h.gpa.alloc(f32, count);
        try mi.noise.latents(h.gpa, r.seed, grid.rows, grid.columns, j.x);
        j.sampler = if (r.sampler) |s| (if (s == .dpmpp_2m) .dpmpp_2m else .euler) else h.default_sampler;
        j.teacache = r.teacache orelse h.default_teacache;
        j.cfg_stop = r.cfg_stop orelse h.default_cfg_stop;
        j.prev_dt = 0;
        j.use_gpu_latents = !m.hasActiveLora();
        if (j.use_gpu_latents) {
            try m.loadLatents(j.x);
        } else {
            j.cond = try h.gpa.alloc(f32, count);
            if (r.guidance != 1) j.uncond = try h.gpa.alloc(f32, count);
        }
        if (r.observer != null and r.observer.?.preview_interval > 0) {
            j.preview_x = try h.gpa.alloc(f32, count);
        }
        j.rgb = try h.gpa.alloc(u8, @as(usize, r.width) * @as(usize, r.height) * 3);
    }

    fn encodeCached(h: *Host, ids: []const u32) ![]u16 {
        if (try h.prompt_cache.get(h.gpa, ids)) |hit| return hit;
        const rows = try h.encode(ids);
        h.prompt_cache.put(h.gpa, ids, rows);
        return rows;
    }

    fn encode(h: *Host, ids: []const u32) ![]u16 {
        var temp_encoder: ?*mi.Encoder = null;
        defer if (temp_encoder) |enc| enc.deinit();
        const enc = h.encoder orelse blk: {
            const loaded = try mi.Encoder.load(h.gpa, h.io, h.device, h.dir);
            if (h.offload_encoder) {
                temp_encoder = loaded;
            } else {
                h.encoder = loaded;
            }
            break :blk loaded;
        };
        const rows = try h.gpa.alloc(u16, ids.len * mi.encoder_config.hidden);
        errdefer h.gpa.free(rows);
        try enc.rows(ids, rows, null);
        return rows;
    }

    /// Decode clean latent estimate `j.preview_x` and box-downsample to <= 128px / <= 80 KiB PNG.
    fn makePreview(h: *Host, j: *Job) !api.ImagePreview {
        const r = j.request;
        _ = try h.decoder.?.decode(j.preview_x, j.rgb);
        var limit: u16 = api.ImagePreview.max_side;
        while (true) {
            const dims = previewSize(r.width, r.height, limit);
            const small = try h.gpa.alloc(u8, @as(usize, dims.w) * @as(usize, dims.h) * 3);
            defer h.gpa.free(small);
            downsampleRgb(j.rgb, r.width, r.height, small, dims.w, dims.h);
            const bytes = try png.encode(h.gpa, small, dims.w, dims.h);
            if (bytes.len <= api.ImagePreview.max_bytes or limit <= 32) {
                return .{ .png = bytes, .width = dims.w, .height = dims.h };
            }
            h.gpa.free(bytes);
            limit /= 2;
        }
    }

    fn paint(h: *Host, j: *Job) !void {
        const r = j.request;
        _ = try h.decoder.?.decode(j.x, j.rgb);
        const bytes = try png.encode(r.alloc, j.rgb, r.width, r.height);
        defer r.alloc.free(bytes);
        try r.png.appendSlice(r.alloc, bytes);
        r.result.bytes = r.png.items.len;
    }

    fn finish(h: *Host, slot: usize, reason: api.Reason, message: []const u8) void {
        h.lock();
        var job = h.jobs[slot].?;
        h.jobs[slot] = null;
        h.queue.release(slot);
        h.unlock();
        job.free(h.gpa);
        job.request.result.reason = reason;
        job.sink.event(job.sink.ctx, job.id, &.{ .finished = .{ .reason = reason, .message = message } });
    }

    fn fail(h: *Host, slot: usize, e: anyerror) void {
        if (loraWhy(e)) |why| return h.finish(slot, .failed, why);
        if (e != error.OutOfMemory) {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("moss image: a picture's pass failed ({s}); this engine serves no more", .{@errorName(e)});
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
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        if (h.model) |m| m.deinit();
        if (h.decoder) |d| d.deinit();
        if (h.encoder) |enc| enc.deinit();
        h.prompt_cache.deinit(h.gpa);
        h.tokenizer.deinit();
        h.gpa.free(h.before);
        h.gpa.free(h.after);
        h.gpa.free(h.empty);
        if (h.dir.len > 0) h.gpa.free(h.dir);
        if (h.startup.len > 0) h.gpa.free(h.startup);
        if (h.lora_dir.len > 0) h.gpa.free(h.lora_dir);
        h.device.deinit();
        h.gpa.destroy(h);
    }
};

pub const PipelineOpen = union(enum) { none, opened: api.Opened, refused };

pub fn openPipeline(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !PipelineOpen {
    return switch (registry.detect(a, io, o.dir)) {
        .none => .none,
        .known => |p| {
            if (registry.isMossImage(p)) {
                return if (try open(a, gpa, io, o, problem)) |opened| .{ .opened = opened } else .refused;
            }
            problem.* = registry.notServed(a, p) catch "a registered Diffusers pipeline is not served by this build";
            return .refused;
        },
        .unknown => |name| {
            problem.* = registry.unknownClass(a, name) catch "model_index.json names an unregistered pipeline";
            return .refused;
        },
        .broken => |why| {
            problem.* = why;
            return .refused;
        },
    };
}

fn read(a: Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dir, name }), a, .limited(1 << 20));
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (registry.mossImageRefusal(o)) |why| {
        problem.* = why;
        return null;
    }
    return openCheckpoint(gpa, io, o.dir) catch |e| {
        problem.* = switch (e) {
            error.TensorUnitsRequired => "MOSS-Image on Metal requires an M5 Mac with GPU tensor units",
            error.FileNotFound => try std.fmt.allocPrint(a, "MOSS-Image needs the checkpoint's own folders under {s}: transformer/, text_encoder/, tokenizer/ (tokenizer.json), vae/ and scheduler/", .{o.dir}),
            error.UnsupportedScheduler => "the checkpoint's scheduler turns on an option this family does not implement (the log line names it)",
            error.UnsupportedGeometry, error.NotQwen35, error.NotMossImage => "the checkpoint is not the released MOSS-Image geometry this family runs (the log line names the setting)",
            else => try std.fmt.allocPrint(a, "the native Metal engine cannot load the MOSS-Image checkpoint ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8) !api.Opened {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const scheduler = try mi.schedule.parse(a, try read(a, io, dir, "scheduler/scheduler_config.json"));
    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .dir = try gpa.dupe(u8, dir),
        .device = undefined,
        .encoder = null,
        .model = null,
        .decoder = null,
        .tokenizer = undefined,
        .before = &.{},
        .after = &.{},
        .empty = &.{},
        .scheduler = scheduler,
    };
    errdefer gpa.free(h.dir);
    const env_opts = support.EnvOptions.read();
    h.offload_encoder = env_opts.offload_encoder;
    h.idle_unload_s = env_opts.idle_unload_s;
    h.default_sampler = env_opts.default_sampler;
    h.default_teacache = env_opts.default_teacache;
    h.default_cfg_stop = env_opts.default_cfg_stop;
    h.device = try mtl.Device.init();
    errdefer h.device.deinit();
    errdefer if (h.encoder) |enc| enc.deinit();
    errdefer if (h.model) |m| m.deinit();
    errdefer if (h.decoder) |d| d.deinit();
    h.model = try mi.Model.load(gpa, io, h.device, try std.fs.path.join(a, &.{ dir, "transformer" }), mi.encoder_config.max_rows, 1024, 1024);
    h.lora_dir = try lora.folder(gpa, dir);
    errdefer gpa.free(h.lora_dir);
    _ = try lora.cacheBytes();
    h.decoder = try mi.Decoder.load(gpa, io, h.device, try std.fs.path.join(a, &.{ dir, "vae" }), 1024, 1024);
    h.tokenizer = try tok_mod.loadTokenizer(io, gpa, try std.fs.path.join(a, &.{ dir, "tokenizer", "tokenizer.json" }));
    errdefer h.tokenizer.deinit();
    h.before = try h.tokenizer.encode(gpa, template_before);
    errdefer gpa.free(h.before);
    h.after = try h.tokenizer.encode(gpa, template_after);
    errdefer gpa.free(h.after);
    const none = try bracket(gpa, h.before, &.{}, h.after);
    defer gpa.free(none);
    h.empty = try h.encode(none);
    errdefer gpa.free(h.empty);
    h.startup = try std.fmt.allocPrint(gpa, "{s}: MOSS-Image Metal NAX batched CFG, FlashAttention, prompt LRU, {s}, idle_unload={d}s; one picture at a time, {d} requests held; SSE progress/previews, runtime LoRAs and fast sampling on", .{ h.device.name(), if (h.offload_encoder) "on-demand encoder" else "resident encoder", h.idle_unload_s, Queue.depth });
    errdefer gpa.free(h.startup);
    h.info_ = .{
        .name = "MOSS-Image",
        .text_generation = false,
        .lanes = 1,
        .plain_only = true,
        .image = .{
            .max_side = max_side,
            .max_pixels = max_pixels,
            .max_steps = max_steps,
            .max_prompt_tokens = max_prompt_tokens,
            .progress = true,
            .previews = true,
            .loras = true,
            .fast_sampling = true,
        },
        .startup = h.startup,
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}
