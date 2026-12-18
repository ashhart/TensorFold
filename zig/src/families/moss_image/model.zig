//! MOSS-Image's transformer on Metal: a prompt refined once, then image and prompt rows through every joint block.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const host = @import("host.zig");
const wts = @import("weights.zig");
const ks = @import("kernels.zig");
const tf = @import("transformer.zig");
const lora_mod = @import("metal_lora.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

const H = cfg.hidden;
const F = cfg.ffn;
const D = cfg.head_dim;
const half = D / 2;

/// One buffer's parts for a `text`-row prompt at most and `image` rows, each 256-aligned.
pub const Scratch = struct {
    parts: [17]usize,

    pub fn mul(a: usize, b: usize) error{ScratchOverflow}!usize {
        return std.math.mul(usize, a, b) catch error.ScratchOverflow;
    }

    pub fn add(a: usize, b: usize) error{ScratchOverflow}!usize {
        return std.math.add(usize, a, b) catch error.ScratchOverflow;
    }

    pub fn of(text: usize, image: usize) !Scratch {
        if (text == 0) return error.EmptyPrompt;
        if (text > cfg.max_text) return error.PromptTooLong;
        if (image == 0) return error.BadImageSize;
        const rows = try add(text, image);
        const wide = try mul(rows, H * 2);
        const sums = try mul(@max(try mul(image, H), try mul(text, 3 * H)), 4);
        const lat = try mul(image, cfg.channels * 2);
        if (rows > std.math.maxInt(u32) / (2 * F)) return error.ImageTooLarge;
        return .{ .parts = .{
            wide,                 wide, wide, wide, wide, wide, wide, try mul(rows, 2 * F * 2),
            try mul(rows, F * 2), wide, wide, wide, sums, lat,  lat,  try mul(text, cfg.context * 2),
            host.vectors * H * 2,
        } };
    }

    pub fn bytes(s: Scratch) !usize {
        var total: usize = 0;
        for (s.parts) |n| total = try add(total, (try add(n, 255)) & ~@as(usize, 255));
        return total;
    }
};

pub const Timing = tf.Timing;

pub const Sampler = enum { euler, dpmpp_2m };

pub const StepOpts = struct {
    sampler: Sampler = .euler,
    prev_dt: f32 = 0,
    teacache: f32 = 0,
    step_index: usize = 0,
    total_steps: usize = 1,
    write_preview: bool = false,
};

/// A refined prompt: its rows after the refiner [rows, 3072] bf16, and the rotary tables of the image and its rows.
pub const Prompt = struct {
    rows: usize,
    text: mtl.Buffer,
    /// cos then sin, each (image rows + rows, 64) fp32 holding bf16 values.
    rope: mtl.Buffer,

    pub fn deinit(p: *Prompt) void {
        p.rope.deinit();
        p.text.deinit();
    }

    pub fn cos(p: *const Prompt) Ref {
        return .{ .buf = p.rope, .off = 0 };
    }

    pub fn sin(p: *const Prompt, image: usize) Ref {
        return .{ .buf = p.rope, .off = (image + p.rows) * half * 4 };
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    k: ks.Kernels,
    w: wts.Weights,
    max_text: usize,
    image: usize,
    rows: usize,
    columns: usize,
    scratch: mtl.Buffer,
    /// Bytes `scratch` holds; a smaller picture's views fit inside it.
    capacity: usize,
    // bf16 rows: the stream, a norm's output, q k v, the heads side by side, a projection's output
    x: Ref,
    xn: Ref,
    qr: Ref,
    kr: Ref,
    vr: Ref,
    att: Ref,
    y: Ref,
    /// the MLP's (hidden | gate) rows, and the refiner's packed q k v or its up and gate rows
    ug: Ref,
    /// situ's output rows
    s: Ref,
    // bf16 heads [heads, rows, 128]
    q: Ref,
    k_: Ref,
    v: Ref,
    /// a biased projection's fp32 sums
    sums: Ref,
    lat: Ref,
    vel: Ref,
    ctx: Ref,
    mods: Ref,
    /// Persistent modulation buffer (55 KiB), untouched when pair scratch re-slices `scratch`.
    mods_buf: mtl.Buffer,
    /// GPU-resident fp32 latents, optional preview latents, and DPM++ 2M prev velocity [image * channels] f32.
    lat_f32_buf: mtl.Buffer,
    preview_f32_buf: mtl.Buffer,
    prev_v_buf: mtl.Buffer,
    lat_f32_cap: usize = 0,
    /// Lazy TeaCache buffer (only allocated when teacache > 0): prev_mod, xin, res_c, res_u, l1_part.
    tc_buf: ?mtl.Buffer = null,
    tc_cap: usize = 0,
    tc_valid: bool = false,
    tc_was_pair: bool = false,
    tc_accum: f32 = 0,
    tc_skipped: u32 = 0,
    /// The timestep `mods` holds, if any.
    timestep: ?f32 = null,
    /// Runtime LoRA overlays (metal_lora.zig), created on first non-empty request; null runs weights alone.
    lora: ?*lora_mod.Bank = null,
    targets: std.StringHashMapUnmanaged(lora_mod.Target) = .empty,
    names: std.heap.ArenaAllocator = undefined,

    /// The transformer of folder `dir`, with scratch for prompts of up to `max_text` rows and a width x height image.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, max_text: usize, width: usize, height: usize) !*Model {
        const g = try cfg.grid(width, height);
        const image = try Scratch.mul(g.rows, g.columns);
        const plan = try Scratch.of(max_text, image);
        const scratch_bytes = try plan.bytes();
        // qualified on the M5's tensor units alone: the projections and attention take another path before them
        if (!ks.available(device)) {
            std.log.err("moss image: {s} has no tensor units; this family runs on the M5's alone, the only chip it was checked on", .{device.name()});
            return error.TensorUnitsRequired;
        }
        const t = try gpa.create(Model);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .device = device, .queue = undefined, .k = undefined, .w = undefined, .max_text = max_text, .image = image, .rows = g.rows, .columns = g.columns, .scratch = undefined, .capacity = scratch_bytes, .x = undefined, .xn = undefined, .qr = undefined, .kr = undefined, .vr = undefined, .att = undefined, .y = undefined, .ug = undefined, .s = undefined, .q = undefined, .k_ = undefined, .v = undefined, .sums = undefined, .lat = undefined, .vel = undefined, .ctx = undefined, .mods = undefined, .mods_buf = undefined, .lat_f32_buf = undefined, .preview_f32_buf = undefined, .prev_v_buf = undefined, .lat_f32_cap = 0 };
        t.queue = try device.queue();
        errdefer t.queue.deinit();
        t.k = try ks.Kernels.load(gpa, device);
        errdefer t.k.deinit();
        t.w = try wts.load(gpa, io, device, dir);
        errdefer t.w.deinit();
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        t.scratch = try device.buffer(scratch_bytes, opts);
        errdefer t.scratch.deinit();
        t.mods_buf = try device.buffer(host.vectors * H * 2, opts);
        errdefer t.mods_buf.deinit();
        const f32_bytes = try Scratch.mul(image, cfg.channels * 4);
        t.lat_f32_buf = try device.buffer(f32_bytes, opts);
        errdefer t.lat_f32_buf.deinit();
        t.preview_f32_buf = try device.buffer(f32_bytes, opts);
        errdefer t.preview_f32_buf.deinit();
        t.prev_v_buf = try device.buffer(f32_bytes, opts);
        errdefer t.prev_v_buf.deinit();
        t.lat_f32_cap = f32_bytes;
        t.place(plan);
        t.mods = .{ .buf = t.mods_buf, .off = 0 };
        @memset(halves(t.vec(.ones), H), host.bf16(1.0));
        t.names = .init(gpa);
        errdefer t.names.deinit();
        try t.mapTargets();
        return t;
    }

    fn target(t: *Model, name: []const u8, w: Ref, bias_ref: ?Ref, n: usize, k: usize) !void {
        const a = t.names.allocator();
        var buf: [112]u8 = undefined;
        const stored = try t.w.ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
        if (stored.dtype != .bf16 or stored.rank != 2 or stored.shape[0] != n or stored.shape[1] != k) return error.UnexpectedTensor;
        const dots = try a.dupe(u8, name);
        const v: lora_mod.Target = .{ .module = dots, .w = w, .bias = bias_ref, .n = n, .k = k, .bytes = stored.host(u8) };
        try t.targets.put(a, dots, v);
        const under = try a.dupe(u8, name);
        std.mem.replaceScalar(u8, under, '.', '_');
        try t.targets.put(a, under, v);
    }

    fn mapTargets(t: *Model) !void {
        var buf: [96]u8 = undefined;
        for (t.w.blocks, 0..) |b, i| {
            const ps = .{ .{ "q", b.q, H, H }, .{ "k", b.k, H, H }, .{ "v", b.v, H, H }, .{ "o", b.o, H, H }, .{ "ffn_up_gate", b.up_gate, 2 * F, H }, .{ "ffn_down", b.down, H, F } };
            inline for (ps) |p| try t.target(try std.fmt.bufPrint(&buf, "layers.{d}.proj.{s}", .{ i, p[0] }), p[1], null, p[2], p[3]);
        }
        for (t.w.text, 0..) |b, i| {
            const ps = .{ .{ "qkv", b.qkv, b.qkv_b, 3 * H, H }, .{ "proj", b.proj, b.proj_b, H, H }, .{ "ffn_up", b.up, b.up_b, F, H }, .{ "ffn_gate", b.gate, b.gate_b, F, H }, .{ "ffn_down", b.down, b.down_b, H, F } };
            inline for (ps) |p| try t.target(try std.fmt.bufPrint(&buf, "text_embedder.blocks.{d}.{s}", .{ i, p[0] }), p[1], p[2], p[3], p[4]);
        }
        try t.target("text_embedder.proj", t.w.text_in, t.w.text_in_b, H, cfg.context);
        try t.target("video_embedder", t.w.video_in, t.w.video_in_b, H, cfg.channels);
        try t.target("final_linear_video", t.w.final_out, null, cfg.channels, H);
    }

    /// The LoRAs (adapter names and scales) every later forward runs; empty runs the base weights alone.
    pub fn useLoras(t: *Model, io: std.Io, dir: []const u8, picks: []const lora_mod.Pick) !void {
        if (t.lora == null) {
            if (picks.len == 0) return;
            t.lora = try lora_mod.Bank.init(t.gpa, io, t.device, dir, &t.targets);
        }
        try t.lora.?.select(picks, &t.targets);
    }

    fn hasLora(t: *const Model, w: Ref) bool {
        const b = t.lora orelse return false;
        return b.uses(w) != null;
    }

    pub fn hasActiveLora(t: *const Model) bool {
        const b = t.lora orelse return false;
        return b.active.count() > 0;
    }

    /// Copy initial fp32 latents [image * 128] into GPU-resident scratch and reset sampler/TeaCache state.
    pub fn loadLatents(t: *Model, latents: []const f32) !void {
        const count = t.image * cfg.channels;
        if (latents.len != count) return error.LatentRows;
        @memcpy(floats(.{ .buf = t.lat_f32_buf }, count), latents);
        t.tc_valid = false;
        t.tc_was_pair = false;
        t.tc_accum = 0;
        t.tc_skipped = 0;
    }

    /// Read GPU-resident fp32 latents [image * 128] back to host after denoising.
    pub fn readLatents(t: *const Model, out: []f32) void {
        const count = t.image * cfg.channels;
        @memcpy(out[0..count], floats(.{ .buf = t.lat_f32_buf }, count));
    }

    /// Read GPU-resident clean preview latents [image * 128] after a step with `write_preview = true`.
    pub fn readPreview(t: *const Model, out: []f32) void {
        const count = t.image * cfg.channels;
        @memcpy(out[0..count], floats(.{ .buf = t.preview_f32_buf }, count));
    }

    pub fn linear(t: *const Model, e: mtl.ComputeEncoder, x: Ref, w: Ref, y: Ref, M: usize, N: usize, K: usize) void {
        if (t.lora) |b| if (b.uses(w)) |list| {
            const s = b.sumsRef();
            t.k.linearSums(e, x, w, s, M, N, K);
            b.add(&t.k, e, list, x, s, M, N, K);
            t.k.roundBf16(e, s, y, M, N);
            return;
        };
        t.k.linear(e, x, w, y, M, N, K);
    }

    pub fn linearBias(t: *const Model, e: mtl.ComputeEncoder, x: Ref, w: Ref, bias_ref: Ref, y: Ref, M: usize, N: usize, K: usize) void {
        if (t.lora) |b| if (b.uses(w)) |list| {
            const s = b.sumsRef();
            t.k.linearSums(e, x, w, s, M, N, K);
            b.add(&t.k, e, list, x, s, M, N, K);
            ks.bias(e, t.k.get("mi_bias"), s, bias_ref, y, M, N);
            return;
        };
        t.k.linearBias(e, x, w, bias_ref, t.sums, y, M, N, K);
    }

    /// Scratch for a width x height image from now on: the buffer kept, zeroed as a new one is, when the image fits.
    pub fn resize(t: *Model, width: usize, height: usize) !void {
        const g = try cfg.grid(width, height);
        const image = try Scratch.mul(g.rows, g.columns);
        const plan = try Scratch.of(t.max_text, image);
        const need = try plan.bytes();
        if (need > t.capacity) {
            const grown = try t.device.buffer(need, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
            t.scratch.deinit();
            t.scratch = grown;
            t.capacity = need;
        } else @memset(t.scratch.contents()[0..need], 0);
        const f32_bytes = try Scratch.mul(image, cfg.channels * 4);
        if (f32_bytes > t.lat_f32_cap) {
            const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
            const g1 = try t.device.buffer(f32_bytes, opts);
            errdefer g1.deinit();
            const g2 = try t.device.buffer(f32_bytes, opts);
            errdefer g2.deinit();
            const g3 = try t.device.buffer(f32_bytes, opts);
            t.lat_f32_buf.deinit();
            t.preview_f32_buf.deinit();
            t.prev_v_buf.deinit();
            t.lat_f32_buf = g1;
            t.preview_f32_buf = g2;
            t.prev_v_buf = g3;
            t.lat_f32_cap = f32_bytes;
        }
        t.tc_valid = false;
        t.image = image;
        t.rows = g.rows;
        t.columns = g.columns;
        t.timestep = null;
        t.place(plan);
        t.mods = .{ .buf = t.mods_buf, .off = 0 };
        @memset(halves(t.vec(.ones), H), host.bf16(1.0));
    }

    pub fn place(t: *Model, plan: Scratch) void {
        var at: usize = 0;
        const views = [_]*Ref{ &t.x, &t.xn, &t.qr, &t.kr, &t.vr, &t.att, &t.y, &t.ug, &t.s, &t.q, &t.k_, &t.v, &t.sums, &t.lat, &t.vel, &t.ctx, &t.mods };
        for (views, plan.parts) |view, n| {
            view.* = .{ .buf = t.scratch, .off = at };
            at += std.mem.alignForward(usize, n, 256);
        }
        t.mods = .{ .buf = t.mods_buf, .off = 0 };
    }

    pub fn deinit(t: *Model) void {
        if (t.lora) |b| b.deinit();
        if (t.tc_buf) |b| b.deinit();
        t.names.deinit();
        t.prev_v_buf.deinit();
        t.preview_f32_buf.deinit();
        t.lat_f32_buf.deinit();
        t.mods_buf.deinit();
        t.scratch.deinit();
        t.w.deinit();
        t.k.deinit();
        t.queue.deinit();
        t.gpa.destroy(t);
    }

    pub fn floats(r: Ref, n: usize) []f32 {
        return @as([*]f32, @ptrCast(@alignCast(r.addr())))[0..n];
    }

    pub fn halves(r: Ref, n: usize) []u16 {
        return @as([*]u16, @ptrCast(@alignCast(r.addr())))[0..n];
    }

    pub fn vec(t: *const Model, which: host.Vector) Ref {
        return t.mods.at(@backingInt(which) * H * 2);
    }

    /// A prompt's rows (rows, 4096) bf16, the text encoder's last hidden states, through the refiner; with its tables.
    pub fn prompt(t: *Model, embeds: []const u16) !Prompt {
        const T = try tf.validatePrompt(embeds.len, t.max_text);
        const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
        var p: Prompt = .{ .rows = T, .text = try t.device.buffer(T * H * 2, opts), .rope = undefined };
        errdefer p.text.deinit();
        const table = (t.image + T) * half;
        p.rope = try t.device.buffer(2 * table * 4, opts);
        errdefer p.rope.deinit();
        host.rotary(floats(p.cos(), table), floats(p.sin(t.image), table), &t.w.bands, T, t.rows, t.columns);
        @memcpy(halves(t.ctx, embeds.len), embeds);
        @memset(halves(t.vec(.ones), H), host.bf16(1.0));
        const started = mtl.clock.seconds();
        if (t.lora) |b| try b.ensureScratch(T, @max(3 * H, F));
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = t.queue.commandBuffer();
        const e = cb.compute(.serial);
        var pass: Pass = .{ .t = t, .p = &p, .enc = e };
        try tf.promptPass(&pass, T);
        _ = try finish(cb, e, started, 0);
        @memcpy(halves(.{ .buf = p.text }, T * H), halves(t.x, T * H));
        return p;
    }

    /// The velocity of `latents` (image rows, 128) at `timestep` under prompt `p`, skipping block `skip` if given.
    pub fn forward(t: *Model, p: *const Prompt, latents: []const f32, timestep: f32, skip: ?usize, velocity: []f32) !Timing {
        const R = t.image;
        try tf.validateForward(R, latents.len, velocity.len, skip);
        const started = mtl.clock.seconds();
        const spent = try t.modulate(timestep);
        t.embed(p, latents);
        const N = R + p.rows;
        if (t.lora) |b| try b.ensureScratch(N, 2 * F);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = t.queue.commandBuffer();
        const e = cb.compute(.serial);
        t.linearBias(e, t.lat, t.w.video_in, t.w.video_in_b, t.x, R, H, cfg.channels);
        var started_blocks = false;
        for (t.w.blocks, 0..) |b, i| {
            if (skip == i) continue;
            if (!started_blocks) {
                t.norm(e, N, b.norm1, .{ .scale = .scale_a, .shift = .shift_a });
                started_blocks = true;
            } else {
                t.gateAddNorm(e, N, .gate_f, b.norm1, .{ .scale = .scale_a, .shift = .shift_a });
            }
            t.blockBody(e, b, N, p.cos(), p.sin(R));
        }
        if (started_blocks) {
            t.gateAddNorm(e, R, .gate_f, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
        } else {
            t.norm(e, R, t.w.final_norm, .{ .scale = .scale_out, .shift = .shift_out });
        }
        t.linear(e, t.xn, t.w.final_out, t.vel, R, cfg.channels, H);
        const timing = try finish(cb, e, started, spent);
        for (velocity, halves(t.vel, velocity.len)) |*o, v| o.* = host.widen(v);
        return timing;
    }

    /// One batched CFG step on GPU-resident latents (41 shared layers batched, Euler or DPM++ 2M, optional TeaCache).
    pub fn stepPair(t: *Model, p_c: *const Prompt, p_u: *const Prompt, timestep: f32, skip: ?usize, guidance: f32, dt: f32, sigma_next: f32, opts: StepOpts) !Timing {
        return @import("model_step.zig").stepPair(t, p_c, p_u, timestep, skip, guidance, dt, sigma_next, opts);
    }

    /// One single-branch step on GPU-resident latents (guidance == 1.0 or dynamic CFG-stop late step).
    pub fn stepSingle(t: *Model, p: *const Prompt, timestep: f32, skip: ?usize, dt: f32, sigma_next: f32, opts: StepOpts) !Timing {
        return @import("model_step.zig").stepSingle(t, p, timestep, skip, dt, sigma_next, opts);
    }

    /// For checks: the embedding, each kept block alone on its block of `inputs`, then the final layer on the last.
    pub fn steps(t: *Model, p: *const Prompt, latents: []const f32, timestep: f32, skip: ?usize, inputs: []const u16, rows: []u16, velocity: []f32) !void {
        const R = t.image;
        const N = R + p.rows;
        _ = try tf.validateSteps(R, p.rows, latents.len, velocity.len, skip, inputs.len, rows.len);
        _ = try t.modulate(timestep);
        t.embed(p, latents);
        if (t.lora) |b| try b.ensureScratch(N, 2 * F);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var pass: Pass = .{ .t = t, .p = p };
        try tf.stepsPass(&pass, R, N, skip, inputs, rows);
        for (velocity, halves(t.vel, velocity.len)) |*o, v| o.* = host.widen(v);
    }

    /// The shared modulation for `timestep`, made on the host unless it already holds it; the seconds it took.
    pub fn modulate(t: *Model, timestep: f32) !f64 {
        if (t.timestep == timestep) return 0;
        const started = mtl.clock.seconds();
        const vectors: *[host.vectors][H]u16 = @ptrCast(@alignCast(t.mods.addr()));
        t.timestep = null;
        try host.modulation(vectors, t.gpa, t.w.modulation, timestep);
        t.timestep = timestep;
        return mtl.clock.seconds() - started;
    }

    /// The latents in bf16 and the prompt's rows after the image rows, ready for the input projection.
    fn embed(t: *Model, p: *const Prompt, latents: []const f32) void {
        for (halves(t.lat, latents.len), latents) |*o, v| o.* = host.bf16(v);
        @memcpy(halves(t.x.at(t.image * H * 2), p.rows * H), halves(.{ .buf = p.text }, p.rows * H));
    }

    pub fn finish(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder, started: f64, spent: f64) !Timing {
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("moss image: a pass failed on the GPU: {s}", .{msg});
            return error.GpuFailure;
        }
        return .{ .wall = mtl.clock.seconds() - started, .gpu = cb.gpuSeconds(), .host = spent };
    }

    const Pass = @import("model_pass.zig").Pass;

    const Modulated = tf.Modulated;

    /// xn = the RMSNorm of the stream's `rows` rows with weight `w`, then modulated when given.
    pub fn norm(t: *const Model, e: mtl.ComputeEncoder, rows: usize, w: Ref, m: ?Modulated) void {
        const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
        const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
        ks.norm(e, t.k.get("mi_norm"), t.x, w, s, b, t.xn, rows, H, cfg.eps, m != null);
    }

    /// x += y gated by shared vector `gate` (ones: plain).
    pub fn gateAdd(t: *const Model, e: mtl.ComputeEncoder, rows: usize, gate: host.Vector) void {
        ks.gateAdd(e, t.k.get("mi_gate_add"), t.x, t.y, t.vec(gate), rows, H);
    }

    /// q k v rows of `stride` to normed, rotated heads in q, k_, v.
    pub fn heads(t: *const Model, e: mtl.ComputeEncoder, qr: Ref, kr: Ref, vr: Ref, stride: usize, nq: Ref, nk: Ref, cos: Ref, sin: Ref, rows: usize) void {
        ks.heads(e, t.k.get("mi_qk"), qr, kr, vr, nq, nk, cos, sin, t.q, t.k_, t.v, rows, cfg.heads, stride, cfg.eps);
    }

    /// x += y gated by shared vector `gate`, then RMSNorm + modulation into xn; bit-exact to gateAdd + norm.
    pub fn gateAddNorm(t: *const Model, e: mtl.ComputeEncoder, rows: usize, gate: host.Vector, w: Ref, m: ?Modulated) void {
        const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
        const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
        ks.gateAddNorm(e, t.k.get("mi_gate_add_norm"), t.x, t.y, t.vec(gate), w, s, b, t.xn, rows, H, cfg.eps, m != null);
    }

    /// s = situ(hidden, gate) of rows `stride` apart.
    pub fn situ(t: *const Model, e: mtl.ComputeEncoder, hidden: Ref, gate: Ref, rows: usize, stride: usize) void {
        ks.situV4(e, t.k.get("mi_situ_v4"), hidden, gate, t.s, rows, F, stride);
    }

    /// Joint block body assuming `xn` already holds norm1(x); leaves FFN output in `y` for fused gate_f + next norm1.
    pub fn blockBody(t: *const Model, e: mtl.ComputeEncoder, b: wts.Block, rows: usize, cos: Ref, sin: Ref) void {
        if (t.hasLora(b.q) or t.hasLora(b.k) or t.hasLora(b.v)) {
            t.linear(e, t.xn, b.q, t.qr, rows, H, H);
            t.linear(e, t.xn, b.k, t.kr, rows, H, H);
            t.linear(e, t.xn, b.v, t.vr, rows, H, H);
            t.heads(e, t.qr, t.kr, t.vr, H, b.q_norm, b.k_norm, cos, sin, rows);
        } else {
            t.k.linear(e, t.xn, b.qkv, t.ug, rows, 3 * H, H);
            t.heads(e, t.ug, t.ug.at(H * 2), t.ug.at(2 * H * 2), 3 * H, b.q_norm, b.k_norm, cos, sin, rows);
        }
        t.k.attention(e, t.q, t.k_, t.v, t.att, rows, cfg.heads);
        t.linear(e, t.att, b.o, t.y, rows, H, H);
        t.gateAddNorm(e, rows, .gate_a, b.norm2, .{ .scale = .scale_f, .shift = .shift_f });
        t.linear(e, t.xn, b.up_gate, t.ug, rows, 2 * F, H);
        t.situ(e, t.ug, t.ug.at(F * 2), rows, 2 * F);
        t.linear(e, t.s, b.down, t.y, rows, H, F);
    }
};

test "scratch for a 1024 x 1024 image after prompts of up to 4,096 rows" {
    const s = try Scratch.of(4096, 4096);
    try std.testing.expectEqual(@as(usize, 1_092_671_488), try s.bytes());
}

test "scratch rejects row products, alignment and total overflow without allocating" {
    const huge = std.math.maxInt(usize);
    try std.testing.expectError(error.ScratchOverflow, Scratch.of(1, huge));
    try std.testing.expectError(error.ScratchOverflow, Scratch.of(1, huge / 2));
    const alignment: Scratch = .{ .parts = @splat(huge) };
    try std.testing.expectError(error.ScratchOverflow, alignment.bytes());
    const total: Scratch = .{ .parts = @splat(huge / 4 + 1) };
    try std.testing.expectError(error.ScratchOverflow, total.bytes());
    try std.testing.expectError(error.EmptyPrompt, Scratch.of(0, 1));
    try std.testing.expectError(error.PromptTooLong, Scratch.of(cfg.max_text + 1, 1));
    try std.testing.expectError(error.BadImageSize, Scratch.of(1, 0));
}

test "model load validates huge dimensions before touching a Metal device or checkpoint" {
    const huge = std.math.maxInt(usize) - (cfg.pixels_per_row - 1);
    try std.testing.expectError(error.ImageTooLarge, Model.load(std.testing.allocator, std.testing.io, undefined, "unused", 1, huge, huge));
    try std.testing.expectError(error.PromptTooLong, Model.load(std.testing.allocator, std.testing.io, undefined, "unused", cfg.max_text + 1, 16, 16));
}
