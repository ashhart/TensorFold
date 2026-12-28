//! Ideogram 4.6 dev's serving host on CUDA (Qwen3-VL TE, DiT transformer and Flux.2 2D VAE resident).
const std = @import("std");
const api = @import("engine_api");
const core = @import("core");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");
const id46 = @import("ideogram46");
const tok_mod = @import("tokenizer");
const Queue = @import("moss_image_host.zig").Queue;
const Allocator = std.mem.Allocator;

const template_before = "<|im_start|>user\n";
const template_after_t2i = "<|im_end|>\n<|im_start|>assistant\n";
const template_after_edit = "<|im_end|>\n";

const max_side: u16 = 1536;
const max_pixels: u32 = 1_572_864;
const max_steps: u32 = 50;
const max_prompt_tokens: u32 = 2048;

const max_ref_pixels: usize = 4096 * 4096;
const max_ref_tokens: usize = 20480;
const ref_patch_px: usize = 32;
const out_patch_px: usize = 16;

const llm_token_indicator: i32 = 3;
const output_image_indicator: i32 = 2;
const input_image_latent_indicator: i32 = 5;

const Job = struct {
    id: api.Id,
    request: *const api.ImageRequest,
    sink: api.Sink,
};

fn parsePrecision(problem: *[]const u8) ?id46.Precision {
    const idx = @import("sys").environment.read(usize, "TF_IDEOGRAM46_PRECISION", 0) catch {
        problem.* = "TF_IDEOGRAM46_PRECISION must be one of: bf16, nvfp4-sel, nvfp4-hybrid, nvfp4";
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

/// Acklam's inverse normal CDF accurate to ~1.15e-9 in f64.
fn ndtri(p: f64) f64 {
    if (p <= 0.0) return -std.math.inf(f64);
    if (p >= 1.0) return std.math.inf(f64);
    const a = [_]f64{
        -3.969683028665376e+01, 2.209460984245205e+02,  -2.759285104469687e+02,
        1.383577518672690e+02,  -3.066479806614716e+01, 2.506628277459239e+00,
    };
    const b = [_]f64{
        -5.447609879822406e+01, 1.615858368580409e+02,  -1.556989798598866e+02,
        6.680131188771972e+01,  -1.328068155288572e+01,
    };
    const c = [_]f64{
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00,  2.938163982698783e+00,
    };
    const d = [_]f64{
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00,
    };
    const p_low: f64 = 0.02425;
    const p_high: f64 = 1.0 - p_low;
    if (p < p_low) {
        const q = @sqrt(-2.0 * @log(p));
        const num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        const den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        return num / den;
    } else if (p <= p_high) {
        const q = p - 0.5;
        const r = q * q;
        const num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q;
        const den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0;
        return num / den;
    } else {
        const q = @sqrt(-2.0 * @log(1.0 - p));
        const num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        const den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0;
        return -(num / den);
    }
}

fn scheduleTPairs(a: Allocator, height: usize, width: usize, steps: usize) ![]const [2]f32 {
    const known_pixels: f64 = 512.0 * 512.0;
    const num_pixels: f64 = @floatFromInt(height * width);
    const mean: f64 = 1.25 + 0.25 * @log(num_pixels / known_pixels);
    const std_val: f64 = 2.25;
    const t_min: f64 = 1.0 / (1.0 + @exp(9.0));
    const t_max: f64 = 1.0 / (1.0 + @exp(-7.5));

    const vals = try a.alloc(f32, steps + 1);
    defer a.free(vals);
    for (0..steps + 1) |i| {
        const u = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(steps));
        const z = ndtri(u);
        const y = mean + std_val * z;
        const expit = if (y >= 0.0) 1.0 / (1.0 + @exp(-y)) else @exp(y) / (1.0 + @exp(y));
        const raw = 1.0 - expit;
        const clamped = @min(@max(raw, t_min), t_max);
        vals[i] = @floatCast(clamped);
    }
    const pairs = try a.alloc([2]f32, steps);
    for (0..steps) |k| {
        const idx = steps - 1 - k;
        pairs[k] = .{ vals[idx + 1], vals[idx] };
    }
    return pairs;
}

fn fillNormalF32(seed: u64, out: []f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var i: usize = 0;
    while (i < out.len) {
        const u1_v = @max(@as(f64, 1e-12), rng.float(f64));
        const u2_v = rng.float(f64);
        const r = @sqrt(-2.0 * @log(u1_v));
        const theta = 2.0 * std.math.pi * u2_v;
        out[i] = @floatCast(r * @cos(theta));
        i += 1;
        if (i < out.len) {
            out[i] = @floatCast(r * @sin(theta));
            i += 1;
        }
    }
}

pub const Host = struct {
    gpa: Allocator,
    io: std.Io,
    driver: cuda.Driver,
    ctx: cuda.Context,
    encoder: *id46.Encoder,
    model: *id46.Model,
    vae: *id46.Vae,
    tokenizer: tok_mod.Tokenizer,
    before: []u32,
    after_t2i: []u32,
    after_edit: []u32,
    precision: id46.Precision,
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
        if (r.width % out_patch_px != 0 or r.height % out_patch_px != 0) return false;
        if (r.width > cap.max_side or r.height > cap.max_side) return false;
        if (@as(u32, r.width) * @as(u32, r.height) > cap.max_pixels) return false;
        if (r.steps < 1 or r.steps > cap.max_steps) return false;
        if (!std.math.isFinite(r.guidance) or r.guidance != 1.0) return false;
        if (r.negative.len != 0) return false;
        if (r.prompt.len == 0 or r.prompt.len > cap.max_prompt_tokens) return false;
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

    pub const CancelCtx = struct {
        host: *Host,
        slot: usize,
        fn check(ptr: *anyopaque) bool {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            return c.host.stopped(c.slot);
        }
        pub fn handle(c: *CancelCtx) id46.Model.CancelCheck {
            return .{ .ctx = c, .cancelled = check };
        }
    };

    fn run(h: *Host) void {
        h.ctx.makeCurrent() catch |e| {
            h.lock();
            h.broken = true;
            h.unlock();
            std.log.err("ideogram46: failed to bind CUDA context on worker ({s})", .{@errorName(e)});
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

    fn processJob(h: *Host, slot: usize) !void {
        const j = h.jobs[slot].?;
        const r = j.request;
        var arena_state = std.heap.ArenaAllocator.init(h.gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();

        const is_edit = r.reference_images.len > 0;
        const after = if (is_edit) h.after_edit else h.after_t2i;
        const text_len = h.before.len + r.prompt.len + after.len;
        if (text_len > max_prompt_tokens) return error.PromptTooLong;

        const text_ids = try a.alloc(i32, text_len);
        var ti: usize = 0;
        for (h.before) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }
        for (r.prompt) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }
        for (after) |id| {
            text_ids[ti] = @intCast(id);
            ti += 1;
        }

        const grid_h: usize = r.height / out_patch_px;
        const grid_w: usize = r.width / out_patch_px;
        const num_img_tokens: usize = grid_h * grid_w;

        var ref_lat_all: std.ArrayList(f32) = .empty;
        var ref_grids: std.ArrayList([2]usize) = .empty;
        for (r.reference_images) |ref_bytes| {
            try h.checkStop(slot);
            var rgb = try decodeReference(h.io, a, ref_bytes);
            defer rgb.deinit(a);
            const rw_f: f64 = @floatFromInt(rgb.width);
            const rh_f: f64 = @floatFromInt(rgb.height);
            var scale: f64 = @min(1.0, @sqrt(@as(f64, @floatFromInt(max_ref_pixels)) / (rw_f * rh_f)));
            scale = @min(scale, @as(f64, @floatFromInt(max_side)) / @max(rw_f, rh_f));
            const snap_w: usize = @max(ref_patch_px, @as(usize, @intFromFloat(rw_f * scale)) / ref_patch_px * ref_patch_px);
            const snap_h: usize = @max(ref_patch_px, @as(usize, @intFromFloat(rh_f * scale)) / ref_patch_px * ref_patch_px);
            const pix = if (snap_w != rgb.width or snap_h != rgb.height)
                try core.picture.resample.resize(a, .pillow, core.picture.resample.View.of(rgb.pixels, rgb.width, rgb.height), snap_w, snap_h)
            else
                rgb.pixels;
            const lat = try h.vae.encodeReference(a, pix, snap_w, snap_h, 3);
            try ref_lat_all.appendSlice(a, lat);
            try ref_grids.append(a, .{ snap_h / ref_patch_px, snap_w / ref_patch_px });
        }

        const num_ref: usize = ref_lat_all.items.len / id46.config.ref_in_channels;
        if (num_ref > max_ref_tokens) return error.TooManyReferenceTokens;
        const cond_len: usize = text_len + num_ref;
        const l_total: usize = cond_len + num_img_tokens;

        const ind = try a.alloc(i32, l_total);
        const pos = try a.alloc(i32, l_total * 3);

        for (0..text_len) |idx| {
            ind[idx] = llm_token_indicator;
            const p_i: i32 = @intCast(idx);
            pos[idx * 3 + 0] = p_i;
            pos[idx * 3 + 1] = p_i;
            pos[idx * 3 + 2] = p_i;
        }

        if (num_ref > 0) {
            var r_at: usize = 0;
            var next_start: isize = 0;
            var min_pos: isize = std.math.maxInt(isize);
            for (ref_grids.items) |g| {
                const gh: isize = @intCast(g[0]);
                const gw: isize = @intCast(g[1]);
                const offset: isize = next_start + 1;
                min_pos = @min(min_pos, offset); // t=0 + offset == offset is minimal per block
                var rr: isize = 0;
                while (rr < gh) : (rr += 1) {
                    var cc: isize = 0;
                    while (cc < gw) : (cc += 1) {
                        const tok_idx = text_len + r_at;
                        ind[tok_idx] = input_image_latent_indicator;
                        pos[tok_idx * 3 + 0] = @intCast(offset);
                        pos[tok_idx * 3 + 1] = @intCast(rr + offset);
                        pos[tok_idx * 3 + 2] = @intCast(cc + offset);
                        r_at += 1;
                    }
                }
                next_start = offset + @max(gh, gw);
            }
            const shift: i32 = @intCast(@as(isize, @intCast(text_len)) - min_pos);
            for (0..num_ref) |k| {
                const tok_idx = text_len + k;
                pos[tok_idx * 3 + 0] += shift;
                pos[tok_idx * 3 + 1] += shift;
                pos[tok_idx * 3 + 2] += shift;
            }
        }

        for (0..grid_h) |gh| {
            for (0..grid_w) |gw| {
                const tok_idx = cond_len + gh * grid_w + gw;
                ind[tok_idx] = output_image_indicator;
                pos[tok_idx * 3 + 0] = id46.config.image_pos_offset;
                pos[tok_idx * 3 + 1] = id46.config.image_pos_offset + @as(i32, @intCast(gh));
                pos[tok_idx * 3 + 2] = id46.config.image_pos_offset + @as(i32, @intCast(gw));
            }
        }

        const t_pairs = try scheduleTPairs(a, r.height, r.width, r.steps);
        const z0 = try a.alloc(f32, num_img_tokens * id46.config.in_channels);
        fillNormalF32(r.seed, z0);

        try h.checkStop(slot);
        const te_ptr = try h.encoder.encodeIdsDevice(a, text_ids);
        try h.checkStop(slot);
        try h.model.prepareStatic(
            te_ptr,
            null,
            text_len,
            if (num_ref > 0) ref_lat_all.items else null,
            text_len,
            ind,
            pos,
            cond_len,
            l_total,
        );
        try h.checkStop(slot);

        const zf_got = try a.alloc(f32, num_img_tokens * id46.config.in_channels);
        var cancel_ctx: CancelCtx = .{ .host = h, .slot = slot };
        try h.model.runDiffusionCancelable(z0, t_pairs, cond_len, l_total, null, zf_got, null, cancel_ctx.handle());
        try h.checkStop(slot);

        const rgb = try h.vae.decodeRgb(a, zf_got, grid_h, grid_w);
        try h.checkStop(slot);
        const png_bytes = try id46.png.encode(r.alloc, rgb, r.width, r.height);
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
        switch (e) {
            error.InvalidReferenceImage, error.PromptTooLong, error.TooManyReferenceTokens, error.InvalidReferenceSize, error.Invalid, error.Oversized, error.Animated, error.OutOfMemory, error.OutOfDeviceMemory, error.NoJpegLibrary, error.JpegLibraryVersion, error.NoWebpLibrary, error.WebpLibraryVersion => {},
            else => {
                h.lock();
                h.broken = true;
                h.unlock();
                std.log.err("ideogram46: pass failed ({s}); serving stopped", .{@errorName(e)});
            },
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
        h.model.deinit();
        h.vae.deinit();
        h.encoder.deinit();
        h.tokenizer.deinit();
        h.gpa.free(h.before);
        h.gpa.free(h.after_t2i);
        h.gpa.free(h.after_edit);
        if (h.startup.len > 0) h.gpa.free(h.startup);
        h.ctx.deinit();
        h.driver.close();
        h.gpa.destroy(h);
    }
};
pub fn open(a: Allocator, gpa: Allocator, io: std.Io, o: api.Open, problem: *[]const u8) !?api.Opened {
    if (@import("moss_image_spec.zig").refusal(o)) |why| {
        problem.* = why;
        return null;
    }
    const precision = parsePrecision(problem) orelse return null;
    return openCheckpoint(gpa, io, o.dir, precision) catch |e| {
        problem.* = switch (e) {
            error.FileNotFound => try std.fmt.allocPrint(a, "Ideogram 4.6 needs transformer/, text_encoder/, tokenizer/, vae/ and scheduler/ under {s}", .{o.dir}),
            else => try std.fmt.allocPrint(a, "cannot load Ideogram 4.6 checkpoint ({s})", .{@errorName(e)}),
        };
        return null;
    };
}

fn openCheckpoint(gpa: Allocator, io: std.Io, dir: []const u8, precision: id46.Precision) !api.Opened {
    var arena_state = std.heap.ArenaAllocator.init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const te_dir = try std.fs.path.join(a, &.{ dir, "text_encoder" });
    const tok_dir = try std.fs.path.join(a, &.{ dir, "tokenizer" });
    const dit_dir = try std.fs.path.join(a, &.{ dir, "transformer" });
    const vae_path = try std.fs.path.join(a, &.{ dir, "vae", "diffusion_pytorch_model.safetensors" });
    const tok_json = try std.fs.path.join(a, &.{ tok_dir, "tokenizer.json" });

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
        .after_t2i = &.{},
        .after_edit = &.{},
        .precision = precision,
    };

    h.driver = try cuda.Driver.open();
    errdefer h.driver.close();
    try @import("cuda_schedule.zig").apply(&h.driver, 0);
    h.ctx = try cuda.Context.init(&h.driver, 0);
    errdefer h.ctx.deinit();
    if (precision != .bf16) try diff.images.requireBlackwell(&h.driver, h.ctx.device);

    h.encoder = try id46.Encoder.load(gpa, io, &h.ctx, te_dir, tok_dir);
    errdefer h.encoder.deinit();
    h.model = try id46.Model.load(gpa, io, &h.ctx, dit_dir, precision);
    errdefer h.model.deinit();
    h.vae = try id46.Vae.load(gpa, io, &h.ctx, vae_path);
    errdefer h.vae.deinit();
    h.tokenizer = try tok_mod.loadTokenizer(io, gpa, tok_json);
    errdefer h.tokenizer.deinit();

    h.before = try h.tokenizer.encode(gpa, template_before);
    errdefer gpa.free(h.before);
    h.after_t2i = try h.tokenizer.encode(gpa, template_after_t2i);
    errdefer gpa.free(h.after_t2i);
    h.after_edit = try h.tokenizer.encode(gpa, template_after_edit);
    errdefer gpa.free(h.after_edit);

    var name_buf: [256]u8 = undefined;
    const device = h.ctx.name(&name_buf) catch "CUDA GPU";
    h.startup = try std.fmt.allocPrint(gpa, "{s}: Ideogram 4.6 dev resident ({s}); 1 picture at a time, {d} held; generations + edits", .{ device, @tagName(precision), Queue.depth });
    errdefer gpa.free(h.startup);

    h.info_ = .{
        .name = "Ideogram-4.6-dev",
        .text_generation = false,
        .lanes = 1,
        .plain_only = true,
        .image = .{
            .max_side = max_side,
            .max_pixels = max_pixels,
            .max_steps = max_steps,
            .max_prompt_tokens = max_prompt_tokens,
            .default_steps = 12,
            .default_guidance = 1.0,
            .supports_cfg = false,
            .edits = true,
        },
        .startup = h.startup,
    };
    h.worker = try std.Thread.spawn(.{}, Host.run, .{h});
    return .{ .engine = .{ .ctx = h, .vtable = &Host.vtable }, .ctx = h, .close = Host.close };
}

test "ideogram46 logit-normal schedule matches 1024x1024 12-step fixture" {
    const a = std.testing.allocator;
    const pairs = try scheduleTPairs(a, 1024, 1024, 12);
    defer a.free(pairs);
    try std.testing.expectApproxEqAbs(@as(f32, 0.00012339458), pairs[0][0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.008939370), pairs[0][1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.34809187), pairs[8][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.48026735), pairs[9][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8198251), pairs[11][0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9994472), pairs[11][1], 1e-6);
}

/// Malformed references are request errors; resource and library failures keep their original errors.
pub fn decodeReference(io: std.Io, a: Allocator, bytes: []const u8) !core.picture.Rgb {
    return core.picture.decode(io, a, bytes) catch |e| switch (e) {
        error.Invalid, error.Oversized, error.Animated, error.CmykJpeg => error.InvalidReferenceImage,
        else => e,
    };
}
