//! MOSS-Image's transformer on Metal: a prompt refined once, then image and prompt rows through every joint block.
const std = @import("std");
const mtl = @import("metal");
const cfg = @import("config.zig");
const host = @import("host.zig");
const wts = @import("weights.zig");
const ks = @import("kernels.zig");
const tf = @import("transformer.zig");
const Ref = @import("../../core/qwen_vl/weights.zig").Ref;

const H = cfg.hidden;
const F = cfg.ffn;
const D = cfg.head_dim;
const half = D / 2;

/// One buffer's parts for a `text`-row prompt at most and `image` rows, each 256-aligned.
pub const Scratch = struct {
    parts: [17]usize,

    fn mul(a: usize, b: usize) error{ScratchOverflow}!usize {
        return std.math.mul(usize, a, b) catch error.ScratchOverflow;
    }

    fn add(a: usize, b: usize) error{ScratchOverflow}!usize {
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

    fn cos(p: *const Prompt) Ref {
        return .{ .buf = p.rope, .off = 0 };
    }

    fn sin(p: *const Prompt, image: usize) Ref {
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
    /// The timestep `mods` holds, if any.
    timestep: ?f32 = null,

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
        t.* = .{ .gpa = gpa, .device = device, .queue = undefined, .k = undefined, .w = undefined, .max_text = max_text, .image = image, .rows = g.rows, .columns = g.columns, .scratch = undefined, .x = undefined, .xn = undefined, .qr = undefined, .kr = undefined, .vr = undefined, .att = undefined, .y = undefined, .ug = undefined, .s = undefined, .q = undefined, .k_ = undefined, .v = undefined, .sums = undefined, .lat = undefined, .vel = undefined, .ctx = undefined, .mods = undefined };
        t.queue = try device.queue();
        errdefer t.queue.deinit();
        t.k = try ks.Kernels.load(gpa, device);
        errdefer t.k.deinit();
        t.w = try wts.load(gpa, io, device, dir);
        errdefer t.w.deinit();
        t.scratch = try device.buffer(scratch_bytes, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        var at: usize = 0;
        const views = [_]*Ref{ &t.x, &t.xn, &t.qr, &t.kr, &t.vr, &t.att, &t.y, &t.ug, &t.s, &t.q, &t.k_, &t.v, &t.sums, &t.lat, &t.vel, &t.ctx, &t.mods };
        for (views, plan.parts) |view, n| {
            view.* = .{ .buf = t.scratch, .off = at };
            at += std.mem.alignForward(usize, n, 256);
        }
        return t;
    }

    pub fn deinit(t: *Model) void {
        t.scratch.deinit();
        t.w.deinit();
        t.k.deinit();
        t.queue.deinit();
        t.gpa.destroy(t);
    }

    fn floats(r: Ref, n: usize) []f32 {
        return @as([*]f32, @ptrCast(@alignCast(r.addr())))[0..n];
    }

    fn halves(r: Ref, n: usize) []u16 {
        return @as([*]u16, @ptrCast(@alignCast(r.addr())))[0..n];
    }

    fn vec(t: *const Model, which: host.Vector) Ref {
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
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = t.queue.commandBuffer();
        const e = cb.compute(.serial);
        var pass: Pass = .{ .t = t, .p = p, .enc = e };
        try tf.forwardPass(&pass, R, N, skip);
        const timing = try finish(cb, e, started, spent);
        for (velocity, halves(t.vel, velocity.len)) |*o, v| o.* = host.widen(v);
        return timing;
    }

    /// For checks: the embedding, each kept block alone on its block of `inputs`, then the final layer on the last.
    pub fn steps(t: *Model, p: *const Prompt, latents: []const f32, timestep: f32, skip: ?usize, inputs: []const u16, rows: []u16, velocity: []f32) !void {
        const R = t.image;
        const N = R + p.rows;
        _ = try tf.validateSteps(R, p.rows, latents.len, velocity.len, skip, inputs.len, rows.len);
        _ = try t.modulate(timestep);
        t.embed(p, latents);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var pass: Pass = .{ .t = t, .p = p };
        try tf.stepsPass(&pass, R, N, skip, inputs, rows);
        for (velocity, halves(t.vel, velocity.len)) |*o, v| o.* = host.widen(v);
    }

    /// The shared modulation for `timestep`, made on the host unless it already holds it; the seconds it took.
    fn modulate(t: *Model, timestep: f32) !f64 {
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

    fn finish(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder, started: f64, spent: f64) !Timing {
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |msg| {
            std.log.err("moss image: a pass failed on the GPU: {s}", .{msg});
            return error.GpuFailure;
        }
        return .{ .wall = mtl.clock.seconds() - started, .gpu = cb.gpuSeconds(), .host = spent };
    }

    const Pass = struct {
        t: *Model,
        p: *const Prompt,
        cb: ?mtl.CommandBuffer = null,
        enc: ?mtl.ComputeEncoder = null,

        fn slot(ps: *const Pass, which: tf.Slot, rows: usize) Ref {
            const t = ps.t;
            return switch (which) {
                .x => t.x,
                .xn => t.xn,
                .qr => t.qr,
                .kr => t.kr,
                .vr => t.vr,
                .att => t.att,
                .y => t.y,
                .ug => t.ug,
                .ug_gate => t.ug.at(rows * F * 2),
                .ug_pair => t.ug.at(F * 2),
                .s => t.s,
                .lat => t.lat,
                .vel => t.vel,
                .ctx => t.ctx,
            };
        }

        fn normW(ps: *const Pass, which: tf.NormWeight) Ref {
            const w = &ps.t.w;
            return switch (which) {
                .block_norm1 => |i| w.blocks[i].norm1,
                .block_norm2 => |i| w.blocks[i].norm2,
                .text_norm1 => |i| w.text[i].norm1,
                .text_norm2 => |i| w.text[i].norm2,
                .final_norm => w.final_norm,
            };
        }

        fn weight(ps: *const Pass, which: tf.Weight) Ref {
            const w = &ps.t.w;
            return switch (which) {
                .block_q => |i| w.blocks[i].q,
                .block_k => |i| w.blocks[i].k,
                .block_v => |i| w.blocks[i].v,
                .block_o => |i| w.blocks[i].o,
                .block_up_gate => |i| w.blocks[i].up_gate,
                .block_down => |i| w.blocks[i].down,
                .final_out => w.final_out,
            };
        }

        fn biasedW(ps: *const Pass, which: tf.BiasedWeight) struct { Ref, Ref } {
            const w = &ps.t.w;
            return switch (which) {
                .text_in => .{ w.text_in, w.text_in_b },
                .video_in => .{ w.video_in, w.video_in_b },
                .text_qkv => |i| .{ w.text[i].qkv, w.text[i].qkv_b },
                .text_proj => |i| .{ w.text[i].proj, w.text[i].proj_b },
                .text_up => |i| .{ w.text[i].up, w.text[i].up_b },
                .text_gate => |i| .{ w.text[i].gate, w.text[i].gate_b },
                .text_down => |i| .{ w.text[i].down, w.text[i].down_b },
            };
        }

        pub fn beginStep(ps: *Pass) !void {
            const cb = ps.t.queue.commandBuffer();
            ps.cb = cb;
            ps.enc = cb.compute(.serial);
        }

        pub fn endStep(ps: *Pass) !void {
            const cb = ps.cb.?;
            const e = ps.enc.?;
            ps.enc = null;
            ps.cb = null;
            _ = try finish(cb, e, 0, 0);
        }

        pub fn loadStream(ps: *Pass, input: []const u16) !void {
            @memcpy(halves(ps.t.x, input.len), input);
        }

        pub fn saveStream(ps: *Pass, out: []u16) !void {
            @memcpy(out, halves(ps.t.x, out.len));
        }

        pub fn norm(ps: *Pass, w: tf.NormWeight, rows: usize, m: ?tf.Modulated) !void {
            const t = ps.t;
            const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
            const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
            ks.norm(ps.enc.?, t.k.get("mi_norm"), t.x, ps.normW(w), s, b, t.xn, rows, H, cfg.eps, m != null);
        }

        pub fn linear(ps: *Pass, src: tf.Slot, w: tf.Weight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
            ps.t.k.linear(ps.enc.?, ps.slot(src, rows), ps.weight(w), ps.slot(dst, rows), rows, n, k);
        }

        pub fn linearBias(ps: *Pass, src: tf.Slot, w: tf.BiasedWeight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
            const wb = ps.biasedW(w);
            ps.t.k.linearBias(ps.enc.?, ps.slot(src, rows), wb[0], wb[1], ps.t.sums, ps.slot(dst, rows), rows, n, k);
        }

        pub fn jointAttend(ps: *Pass, layer: usize, rows: usize) !void {
            const t = ps.t;
            const b = t.w.blocks[layer];
            const e = ps.enc.?;
            ks.heads(e, t.k.get("mi_qk"), t.qr, t.kr, t.vr, b.q_norm, b.k_norm, ps.p.cos(), ps.p.sin(t.image), t.q, t.k_, t.v, rows, cfg.heads, H, cfg.eps);
            t.k.attention(e, t.q, t.k_, t.v, t.att, rows, cfg.heads);
        }

        pub fn textAttend(ps: *Pass, layer: usize, rows: usize) !void {
            const t = ps.t;
            const b = t.w.text[layer];
            const e = ps.enc.?;
            const rope = t.image * half * 4;
            ks.heads(e, t.k.get("mi_qk"), t.ug, t.ug.at(H * 2), t.ug.at(2 * H * 2), b.q_norm, b.k_norm, ps.p.cos().at(rope), ps.p.sin(t.image).at(rope), t.q, t.k_, t.v, rows, cfg.heads, 3 * H, cfg.eps);
            t.k.attention(e, t.q, t.k_, t.v, t.att, rows, cfg.heads);
        }

        pub fn gateAdd(ps: *Pass, rows: usize, gate: host.Vector) !void {
            const t = ps.t;
            ks.gateAdd(ps.enc.?, t.k.get("mi_gate_add"), t.x, t.y, t.vec(gate), rows, H);
        }

        pub fn situ(ps: *Pass, hidden: tf.Slot, gate: tf.Slot, rows: usize, stride: usize) !void {
            const t = ps.t;
            ks.situ(ps.enc.?, t.k.get("mi_situ"), ps.slot(hidden, rows), ps.slot(gate, rows), t.s, rows, F, stride);
        }
    };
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
