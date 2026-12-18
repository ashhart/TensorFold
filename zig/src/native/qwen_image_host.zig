//! Qwen-Image-2.1's serving host on CUDA (Qwen3-VL TE, DiT transformer and Wan2.2 VAE resident).
const std = @import("std");
const api = @import("engine_api");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const qi = @import("qwen_image");
const tok_mod = @import("tokenizer");
const Queue = @import("moss_image_host.zig").Queue;
const Allocator = std.mem.Allocator;

const template_before = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n";
const template_after = "<|im_end|>\n<|im_start|>assistant\n";

const max_side: u16 = 1536;
const max_pixels: u32 = 1_572_864;
const max_steps: u32 = 100;
const max_prompt_tokens: u32 = 2048;

const Job = struct {
    id: api.Id,
    request: *const api.ImageRequest,
    sink: api.Sink,
};

const CacheEntry = struct {
    ids: []u32,
    emb: []u16,
    last_used: u64,
};

fn parsePrecision(problem: *[]const u8) ?qi.Precision {
    const idx = @import("sys").environment.read(usize, "TF_QWEN_IMAGE_PRECISION", 0) catch {
        problem.* = "TF_QWEN_IMAGE_PRECISION must be one of: bf16, nvfp4-sel, nvfp4-hybrid, nvfp4";
        return null;
    };
    return switch (idx) {
        0 => .bf16,
        1 => .nvfp4_sel,
        2 => .nvfp4_hybrid,
        3 => .nvfp4,
        else => unreachable,
    };
}

fn parseLoraScale(problem: *[]const u8) ?f32 {
    return @import("sys").environment.read(f32, "TF_QWEN_IMAGE_LORA_SCALE", 1.0) catch {
        problem.* = "TF_QWEN_IMAGE_LORA_SCALE must be a finite real number";
        return null;
    };
}

fn parseLoraPath(problem: *[]const u8) ??[]const u8 {
    const env = @import("sys").environment;
    return env.path("TF_QWEN_IMAGE_LORA", env.rawText("TF_QWEN_IMAGE_LORA")) catch {
        problem.* = "TF_QWEN_IMAGE_LORA must be a path without control characters";
        return null;
    };
}

fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn fillNormalBf16(seed: u64, out: []u16) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < out.len) {
        const u1_v = @max(@as(f64, 1e-12), rng.float(f64));
        const u2_v = rng.float(f64);
        const r = @sqrt(-2.0 * @log(u1_v));
        const theta = 2.0 * std.math.pi * u2_v;
        out[i] = f32ToBf16(@floatCast(r * @cos(theta)));
        i += 1;
        if (i < out.len) {
            out[i] = f32ToBf16(@floatCast(r * @sin(theta)));
            i += 1;
        }
    }
}

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    driver: cuda.Driver,
    ctx: cuda.Context,
    encoder: *qi.Encoder,
    model: *qi.Model,
    vae: *qi.Vae,
    tokenizer: tok_mod.Tokenizer,
    before: []u32,
    after: []u32,
    empty: []u16,
    cache: std.ArrayList(CacheEntry) = .empty,
    clock: u64 = 0,
    max_cache: usize = 32,
    precision: qi.Precision,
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

    pub const vtable: api.Engine.VTable = .{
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
        if (r.width % qi.config.pixels_per_row != 0 or r.height % qi.config.pixels_per_row != 0) return false;
        if (r.width > cap.max_side or r.height > cap.max_side) return false;
        if (@as(u32, r.width) * @as(u32, r.height) > cap.max_pixels) return false;
        if (r.steps < 1 or r.steps > cap.max_steps) return false;
        if (!std.math.isFinite(r.guidance) or r.guidance < 1) return false;
        if (r.prompt.len == 0 or r.prompt.len > cap.max_prompt_tokens) return false;
        if (r.negative.len > cap.max_prompt_tokens) return false;
        if (r.reference_images.len != 0) return false;
        if (r.png.items.len != 0) return false;
        return true;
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
        const used = cuda.usage(reset_peak);
        return .{ .active = used.device, .pinned = used.host, .peak = used.peak };
    }

    /// Whether `slot` was cancelled, the host is draining, or a previous device failure stopped serving.
    pub fn stopped(h: *Host, slot: usize) bool {
        h.lock();
        defer h.unlock();
        return h.cancelled[slot] or h.closing or h.broken;
    }

    pub fn checkStop(h: *Host, slot: usize) error{Cancelled}!void {
        if (h.stopped(slot)) return error.Cancelled;
    }

    pub fn complete(h: *Host, slot: usize, outcome: anyerror!void) void {
        outcome catch |e| {
            if (e == error.Cancelled) {
                h.finish(slot, .cancelled, "");
                return;
            }
            h.fail(slot, e);
            return;
        };
        h.finish(slot, .stop, "");
    }

    pub fn runDenoiseSteps(h: *Host, slot: usize, steps: u32, step_fn: anytype) !void {
        for (0..steps) |s_idx| {
            try h.checkStop(slot);
            try step_fn.run(s_idx);
        }
    }

    fn run(h: *Host) void {
        h.ctx.makeCurrent() catch |e| {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("qwen_image: failed to bind CUDA context on worker ({s})", .{@errorName(e)});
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
            h.unlock();
            if (stop) {
                h.finish(slot, if (broken) .failed else .cancelled, if (broken) "the picture engine failed earlier" else "");
                continue;
            }
            h.complete(slot, h.processJob(slot));
        }
    }

    fn encodeBracketedRaw(h: *Host, a: Allocator, prompt_ids: []const u32) ![]u16 {
        const ids = try a.alloc(i32, h.before.len + prompt_ids.len + h.after.len);
        defer a.free(ids);
        var at: usize = 0;
        for (h.before) |v| {
            ids[at] = @intCast(v);
            at += 1;
        }
        for (prompt_ids) |v| {
            ids[at] = @intCast(v);
            at += 1;
        }
        for (h.after) |v| {
            ids[at] = @intCast(v);
            at += 1;
        }
        return try h.encoder.encodeIds(a, ids);
    }

    fn encodeCached(h: *Host, prompt_ids: []const u32) ![]const u16 {
        if (prompt_ids.len == 0) return h.empty;
        h.clock += 1;
        for (h.cache.items) |*item| {
            if (std.mem.eql(u32, item.ids, prompt_ids)) {
                item.last_used = h.clock;
                return item.emb;
            }
        }
        const emb = try h.encodeBracketedRaw(h.gpa, prompt_ids);
        errdefer h.gpa.free(emb);
        const ids_copy = try h.gpa.dupe(u32, prompt_ids);
        errdefer h.gpa.free(ids_copy);
        try h.cache.ensureUnusedCapacity(h.gpa, 1);
        if (h.cache.items.len >= h.max_cache) {
            var evict: usize = 0;
            for (h.cache.items, 0..) |it, idx| {
                if (it.last_used < h.cache.items[evict].last_used) evict = idx;
            }
            const old = h.cache.orderedRemove(evict);
            h.gpa.free(old.ids);
            h.gpa.free(old.emb);
        }
        h.cache.appendAssumeCapacity(.{
            .ids = ids_copy,
            .emb = emb,
            .last_used = h.clock,
        });
        return emb;
    }

    fn processJob(h: *Host, slot: usize) !void {
        const j = h.jobs[slot].?;
        const r = j.request;
        var arena_state = std.heap.ArenaAllocator.init(h.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        try h.checkStop(slot);
        const do_cfg = r.guidance > 1.001;
        const emb_c = try h.encodeCached(r.prompt);
        try h.checkStop(slot);
        const emb_u: ?[]const u16 = if (do_cfg) (if (r.negative.len == 0) h.empty else try h.encodeCached(r.negative)) else null;
        try h.checkStop(slot);

        const lh: usize = r.height / qi.config.pixels_per_row;
        const lw: usize = r.width / qi.config.pixels_per_row;
        const n_tok: usize = lh * lw;
        const n_elem: usize = qi.config.channels * n_tok;

        const pref = try h.model.preparePrefixes(emb_c, emb_u, lh, lw);
        const len_c = pref.cond;
        const len_u = pref.uncond;
        if (h.stopped(slot)) {
            h.model.stream.synchronize() catch {};
            return error.Cancelled;
        }

        const host_x = try a.alloc(u16, n_elem);
        fillNormalBf16(r.seed, host_x);
        var x_dev = try cuda.DeviceBuffer.fromHost(&h.driver, std.mem.sliceAsBytes(host_x));
        defer x_dev.free();
        defer h.model.stream.synchronize() catch {};

        const sigmas = try qi.simpleFluxSigmas(a, r.steps, 0.69);
        const Stepper = struct {
            host: *Host,
            x_ptr: u64,
            sigmas: []const f32,
            lh: usize,
            lw: usize,
            len_c: usize,
            len_u: usize,
            n_tok: usize,
            guidance: f32,
            do_cfg: bool,
            fn run(st: @This(), s_idx: usize) !void {
                const t_bf16 = bf16ToF32(f32ToBf16(bf16ToF32(f32ToBf16(st.sigmas[s_idx] * 1000.0)) / 1000.0));
                try st.host.model.forwardStep(st.x_ptr, t_bf16, st.lh, st.lw, st.len_c, st.len_u);
                try st.host.model.eulerStep(st.x_ptr, st.n_tok, st.guidance, st.sigmas[s_idx + 1] - st.sigmas[s_idx], st.do_cfg);
            }
        };
        try h.runDenoiseSteps(slot, r.steps, Stepper{ .host = h, .x_ptr = x_dev.ptr, .sigmas = sigmas, .lh = lh, .lw = lw, .len_c = len_c, .len_u = len_u, .n_tok = n_tok, .guidance = r.guidance, .do_cfg = do_cfg });
        try h.model.stream.synchronize();
        try h.checkStop(slot);

        const rgb = try h.vae.decodeRgb(a, x_dev.ptr, lh, lw);
        try h.checkStop(slot);
        const png_bytes = try qi.png.encode(r.alloc, rgb, r.width, r.height);
        defer r.alloc.free(png_bytes);
        try r.png.appendSlice(r.alloc, png_bytes);
        r.result.bytes = r.png.items.len;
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
        if (e != error.OutOfMemory and e != error.OutOfDeviceMemory) {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("qwen_image: pass failed ({s}); serving stopped", .{@errorName(e)});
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
        drain(p);
        for (h.cache.items) |it| {
            h.gpa.free(it.ids);
            h.gpa.free(it.emb);
        }
        h.cache.deinit(h.gpa);
        h.model.deinit();
        h.vae.deinit();
        h.encoder.deinit();
        h.tokenizer.deinit();
        h.gpa.free(h.before);
        h.gpa.free(h.after);
        h.gpa.free(h.empty);
        if (h.startup.len > 0) h.gpa.free(h.startup);
        h.ctx.deinit();
        h.driver.close();
        h.gpa.destroy(h);
    }
};

fn dirHasFile(io: std.Io, a: Allocator, dir: []const u8, sub: []const u8, file: []const u8) bool {
    const p = std.fs.path.join(a, &.{ dir, sub, file }) catch return false;
    std.Io.Dir.cwd().access(io, p, .{}) catch return false;
    return true;
}

pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (@import("moss_image_spec.zig").refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    const precision = parsePrecision(problem) orelse return null;
    const lora_path = parseLoraPath(problem) orelse return null;
    const lora_scale = parseLoraScale(problem) orelse return null;
    return openCheckpoint(gpa, io, o.dir, precision, lora_path, lora_scale) catch |e| {
        problem.* = switch (e) {
            error.FileNotFound => try std.fmt.allocPrint(a, "Qwen-Image-2.1 needs transformer/ (or dit/), text_encoder/, vae/ and scheduler/ under {s}", .{o.dir}),
            error.BlackwellRequired => "Qwen-Image-2.1 quantized precision requires a Blackwell (sm_120+) GPU and fatbin",
            else => try std.fmt.allocPrint(a, "cannot load Qwen-Image-2.1 checkpoint ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8, precision: qi.Precision, lora_path: ?[]const u8, lora_scale: f32) !api.Opened {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const dit_sub: []const u8 = if (dirHasFile(io, a, dir, "transformer", "diffusion_pytorch_model.safetensors")) "transformer" else "dit";
    const dit_dir = try std.fs.path.join(a, &.{ dir, dit_sub });
    const te_dir = try std.fs.path.join(a, &.{ dir, "text_encoder" });
    const vae_path = try std.fs.path.join(a, &.{ dir, "vae", "diffusion_pytorch_model.safetensors" });
    const tok_json = if (dirHasFile(io, a, dir, "tokenizer", "tokenizer.json"))
        try std.fs.path.join(a, &.{ dir, "tokenizer", "tokenizer.json" })
    else
        try std.fs.path.join(a, &.{ te_dir, "tokenizer.json" });

    const h = try gpa.create(Host);
    errdefer gpa.destroy(h);
    h.* = .{
        .gpa = gpa,
        .io = io,
        .driver = undefined,
        .ctx = undefined,
        .encoder = undefined,
        .model = undefined,
        .vae = undefined,
        .tokenizer = undefined,
        .before = &.{},
        .after = &.{},
        .empty = &.{},
        .precision = precision,
    };

    h.driver = try cuda.Driver.open();
    errdefer h.driver.close();
    try @import("cuda_schedule.zig").apply(&h.driver, 0);
    h.ctx = try cuda.Context.init(&h.driver, 0);
    errdefer h.ctx.deinit();
    if (precision != .bf16) try diff.images.requireBlackwell(&h.driver, h.ctx.device);

    h.encoder = try qi.Encoder.load(gpa, io, &h.ctx, te_dir);
    errdefer h.encoder.deinit();
    h.model = try qi.Model.load(gpa, io, &h.ctx, dit_dir, precision, lora_path, lora_scale);
    errdefer h.model.deinit();
    h.vae = try qi.Vae.load(gpa, io, &h.ctx, vae_path);
    errdefer h.vae.deinit();
    h.tokenizer = try tok_mod.loadTokenizer(io, gpa, tok_json);
    errdefer h.tokenizer.deinit();

    h.before = try h.tokenizer.encode(gpa, template_before);
    errdefer gpa.free(h.before);
    h.after = try h.tokenizer.encode(gpa, template_after);
    errdefer gpa.free(h.after);
    h.empty = try h.encodeBracketedRaw(gpa, &.{});
    errdefer gpa.free(h.empty);

    var name_buf: [256]u8 = undefined;
    const device = h.ctx.name(&name_buf) catch "CUDA GPU";
    const has_lora = lora_path != null;
    h.startup = try std.fmt.allocPrint(gpa, "{s}: Qwen-Image-2.1 resident ({s}{s}); 1 picture at a time, {d} held", .{ device, @tagName(precision), if (has_lora) "+lora" else "", Queue.depth });
    errdefer gpa.free(h.startup);

    h.info_ = .{
        .name = "Qwen-Image-2.1",
        .text_generation = false,
        .lanes = 1,
        .plain_only = true,
        .image = .{
            .max_side = max_side,
            .max_pixels = max_pixels,
            .max_steps = max_steps,
            .max_prompt_tokens = max_prompt_tokens,
            .default_steps = if (has_lora) 8 else 25,
            .default_guidance = if (has_lora) 1.0 else 5.0,
            .edits = false,
        },
        .startup = h.startup,
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}
