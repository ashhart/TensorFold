//! MOSS-Image's serving host on Metal: encoder, transformer and Winograd decoder resident, with SSE previews and LoRAs.
const std = @import("std");
const api = @import("engine_api");
const mtl = @import("metal");
const tf = @import("tensorfold");
const tok_mod = @import("tokenizer");
const cache_fit = @import("cache_fit.zig");
const Allocator = std.mem.Allocator;
const mi = tf.moss_image;
const lora = mi.metal_lora;
const png = mi.png;
const registry = tf.pipeline_registry;

const negative_skip: usize = 22;
const max_side: u16 = 1536;
const max_pixels: u32 = 1_572_864;
const max_steps: u32 = 200;
const max_prompt_tokens: u32 = 4096 - 32;
const template_before = "<|im_start|>user\n";
const template_after = "<|im_end|>\n<|im_start|>assistant\n<think>\n";

/// FCFS queue holding at most 2 requests (1 running, 1 waiting); a 3rd gets 503.
pub const Queue = struct {
    pub const depth: usize = 2;
    slots: [depth]?api.Id = @splat(null),
    order: [depth]u8 = @splat(0),
    head: usize = 0,
    len: usize = 0,

    pub fn admit(q: *Queue, id: api.Id) ?usize {
        for (&q.slots, 0..) |*slot, i| if (slot.* == null) {
            slot.* = id;
            q.order[(q.head + q.len) % depth] = @intCast(i);
            q.len += 1;
            return i;
        };
        return null;
    }

    pub fn next(q: *Queue) ?usize {
        if (q.len == 0) return null;
        const slot = q.order[q.head];
        q.head = (q.head + 1) % depth;
        q.len -= 1;
        return slot;
    }

    pub fn find(q: *const Queue, id: api.Id) ?usize {
        for (q.slots, 0..) |slot, i| if (slot) |waiting| if (waiting == id) return i;
        return null;
    }

    pub fn release(q: *Queue, slot: usize) void {
        q.slots[slot] = null;
    }

    pub fn held(q: *const Queue) usize {
        var n: usize = 0;
        for (q.slots) |slot| if (slot != null) {
            n += 1;
        };
        return n;
    }
};

const Phase = enum { prompt, denoise, decode };

const Job = struct {
    id: api.Id,
    request: *const api.ImageRequest,
    sink: api.Sink,
    phase: Phase = .prompt,
    step: u32 = 0,
    prompt: ?mi.Prompt = null,
    negative: ?mi.Prompt = null,
    schedule: ?mi.schedule.Schedule = null,
    x: []f32 = &.{},
    cond: []f32 = &.{},
    uncond: []f32 = &.{},
    preview_x: []f32 = &.{},
    rgb: []u8 = &.{},

    fn free(j: *Job, gpa: Allocator) void {
        if (j.prompt) |*p| p.deinit();
        if (j.negative) |*p| p.deinit();
        if (j.schedule) |s| s.deinit(gpa);
        for ([_][]f32{ j.x, j.cond, j.uncond, j.preview_x }) |buf| if (buf.len > 0) gpa.free(buf);
        if (j.rgb.len > 0) gpa.free(j.rgb);
    }
};

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    device: mtl.Device,
    encoder: *mi.Encoder,
    model: *mi.Model,
    decoder: *mi.Decoder,
    tokenizer: tok_mod.Tokenizer,
    before: []u32,
    after: []u32,
    empty: []u16,
    scheduler: mi.schedule.Config,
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
                const at = j.step;
                const sigma_next = schedule.sigmas[at + 1];
                const by = sigma_next - schedule.sigmas[at];
                _ = try h.model.forward(&j.prompt.?, j.x, schedule.timesteps[at], null, j.cond);
                const want_preview = j.request.wantsPreview(at + 1);
                if (j.request.guidance == 1) {
                    for (j.x, j.cond, 0..) |*x, cond, i| {
                        x.* += cond * by;
                        if (want_preview) j.preview_x[i] = x.* - sigma_next * cond;
                    }
                } else {
                    _ = try h.model.forward(&j.negative.?, j.x, schedule.timesteps[at], negative_skip, j.uncond);
                    for (j.x, j.cond, j.uncond, 0..) |*x, cond, uncond, i| {
                        const v = uncond + j.request.guidance * (cond - uncond);
                        x.* += v * by;
                        if (want_preview) j.preview_x[i] = x.* - sigma_next * v;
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
                if (mi.schedule.past(schedule.*, j.step)) j.phase = .decode;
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
        const grid = try mi.config.grid(r.width, r.height);
        try h.model.resize(r.width, r.height);
        try h.decoder.resize(r.width, r.height);
        const picks = try h.gpa.alloc(lora.Pick, r.loras.len);
        defer h.gpa.free(picks);
        for (picks, r.loras) |*p, l| p.* = .{ .name = l.name, .scale = l.scale };
        try h.model.useLoras(h.io, h.lora_dir, picks);
        const ids = try bracket(h.gpa, h.before, r.prompt, h.after);
        defer h.gpa.free(ids);
        const negative = if (r.negative.len > 0) try bracket(h.gpa, h.before, r.negative, h.after) else null;
        defer if (negative) |n| h.gpa.free(n);
        const cond = try h.encode(ids);
        defer h.gpa.free(cond);
        j.prompt = try h.model.prompt(cond);
        if (r.guidance != 1) {
            const uncond = if (negative) |n| try h.encode(n) else try h.gpa.dupe(u16, h.empty);
            defer h.gpa.free(uncond);
            j.negative = try h.model.prompt(uncond);
        }
        j.schedule = try mi.schedule.timesteps(h.gpa, h.scheduler, r.steps);
        const count = grid.rows * grid.columns * mi.config.channels;
        j.x = try h.gpa.alloc(f32, count);
        try mi.noise.latents(h.gpa, r.seed, grid.rows, grid.columns, j.x);
        j.cond = try h.gpa.alloc(f32, count);
        if (r.guidance != 1) j.uncond = try h.gpa.alloc(f32, count);
        if (r.observer != null and r.observer.?.preview_interval > 0) {
            j.preview_x = try h.gpa.alloc(f32, count);
        }
        j.rgb = try h.gpa.alloc(u8, @as(usize, r.width) * @as(usize, r.height) * 3);
    }

    fn encode(h: *Host, ids: []const u32) ![]u16 {
        const rows = try h.gpa.alloc(u16, ids.len * mi.encoder_config.hidden);
        errdefer h.gpa.free(rows);
        try h.encoder.rows(ids, rows, null);
        return rows;
    }

    /// Decode clean latent estimate `j.preview_x` and box-downsample to <= 128px / <= 80 KiB PNG.
    fn makePreview(h: *Host, j: *Job) !api.ImagePreview {
        const r = j.request;
        _ = try h.decoder.decode(j.preview_x, j.rgb);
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
        _ = try h.decoder.decode(j.x, j.rgb);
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
        h.model.deinit();
        h.decoder.deinit();
        h.encoder.deinit();
        h.tokenizer.deinit();
        h.gpa.free(h.before);
        h.gpa.free(h.after);
        h.gpa.free(h.empty);
        if (h.startup.len > 0) h.gpa.free(h.startup);
        if (h.lora_dir.len > 0) h.gpa.free(h.lora_dir);
        h.device.deinit();
        h.gpa.destroy(h);
    }
};

fn previewSize(w: u16, h: u16, limit: u16) struct { w: u16, h: u16 } {
    const big = @max(w, h);
    if (big <= limit) return .{ .w = w, .h = h };
    const pw: u16 = @max(1, @as(u16, @intCast((@as(u32, w) * limit + big / 2) / big)));
    const ph: u16 = @max(1, @as(u16, @intCast((@as(u32, h) * limit + big / 2) / big)));
    return .{ .w = @min(pw, limit), .h = @min(ph, limit) };
}

fn downsampleRgb(src: []const u8, sw: u16, sh: u16, dst: []u8, dw: u16, dh: u16) void {
    for (0..dh) |dy| {
        const y0 = (dy * sh) / dh;
        const y1 = @max(y0 + 1, ((dy + 1) * sh) / dh);
        for (0..dw) |dx| {
            const x0 = (dx * sw) / dw;
            const x1 = @max(x0 + 1, ((dx + 1) * sw) / dw);
            var sum: [3]u32 = .{ 0, 0, 0 };
            var n: u32 = 0;
            for (y0..y1) |sy| {
                for (x0..x1) |sx| {
                    const idx = (sy * sw + sx) * 3;
                    sum[0] += src[idx + 0];
                    sum[1] += src[idx + 1];
                    sum[2] += src[idx + 2];
                    n += 1;
                }
            }
            const out = (dy * dw + dx) * 3;
            dst[out + 0] = @intCast((sum[0] + n / 2) / n);
            dst[out + 1] = @intCast((sum[1] + n / 2) / n);
            dst[out + 2] = @intCast((sum[2] + n / 2) / n);
        }
    }
}

fn loraWhy(e: anyerror) ?[]const u8 {
    if (!lora.isRefusal(e)) return null;
    return switch (e) {
        error.LoraNotFound => "a requested LoRA is not in the server's LoRA folder (the server log names the path)",
        error.LoraModules, error.MismatchedTensorShape, error.UntargetedModule, error.TargetModuleNotAllowed, error.MissingTargetFactors => "a requested LoRA does not fit this model's transformer (the server log names the module)",
        error.UnsupportedLoRAVariant, error.UnsupportedAdapterType, error.UnsupportedTargetModules, error.UnsupportedAdapterDType => "a requested LoRA is a kind this engine does not read (the server log says which)",
        error.BadLoraName, error.BadLoraScale => "a requested LoRA's name or scale is not valid",
        error.LoraCacheFull => "the requested LoRAs together need more device memory than TF_LORA_CACHE_MIB allows (the server log says how much)",
        error.LoraScaleOverflow => "a requested LoRA's scale (alpha / rank, times the requested strength) is too large for fp32",
        error.InexactAdapterFactor => "a requested LoRA has a value the GPU can't hold exactly (the server log names the module)",
        else => "a requested LoRA file cannot be read as a LoRA (the server log says why)",
    };
}

pub fn bracket(a: Allocator, before: []const u32, ids: []const u32, after: []const u32) ![]u32 {
    const total = @min(before.len + ids.len + after.len, mi.encoder_config.max_rows);
    const out = try a.alloc(u32, total);
    var at: usize = 0;
    for ([_][]const u32{ before, ids, after }) |part| {
        const take = @min(part.len, total - at);
        @memcpy(out[at..][0..take], part[0..take]);
        at += take;
        if (at == total) break;
    }
    return out;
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
        .device = undefined,
        .encoder = undefined,
        .model = undefined,
        .decoder = undefined,
        .tokenizer = undefined,
        .before = &.{},
        .after = &.{},
        .empty = &.{},
        .scheduler = scheduler,
    };
    h.device = try mtl.Device.init();
    errdefer h.device.deinit();
    h.encoder = try mi.Encoder.load(gpa, io, h.device, dir);
    errdefer h.encoder.deinit();
    h.model = try mi.Model.load(gpa, io, h.device, try std.fs.path.join(a, &.{ dir, "transformer" }), mi.encoder_config.max_rows, 1024, 1024);
    errdefer h.model.deinit();
    h.lora_dir = try lora.folder(gpa, dir);
    errdefer gpa.free(h.lora_dir);
    _ = try lora.cacheBytes();
    h.decoder = try mi.Decoder.load(gpa, io, h.device, try std.fs.path.join(a, &.{ dir, "vae" }), 1024, 1024);
    errdefer h.decoder.deinit();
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
    h.startup = try std.fmt.allocPrint(gpa, "{s}: MOSS-Image's prompt encoder, transformer and Winograd decoder resident; one picture at a time, {d} requests held; SSE progress/previews and runtime LoRAs on", .{ h.device.name(), Queue.depth });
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
        },
        .startup = h.startup,
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}
