//! MOSS-Image's transformer on CUDA: a prompt refined once, then image and prompt rows through every joint block.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const host = @import("host.zig");
const wts = @import("cuda_weights.zig");
const ks = @import("cuda_kernels.zig");
const tf = @import("transformer.zig");
const lora = @import("lora.zig");

const H = cfg.hidden;
const F = cfg.ffn;
const D = cfg.head_dim;
const half = D / 2;

/// The device scratch for prompts of up to `text` rows and `image` image rows, in `Model`'s field order (Metal's sums).
pub const Scratch = struct {
    parts: [15]usize,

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
        // the kernels' row counts and offsets are c_int
        if (rows > std.math.maxInt(c_int) / (2 * F)) return error.ImageTooLarge;
        const wide = try mul(rows, H * 2);
        const sums = try mul(@max(try mul(image, H), try mul(text, 3 * H)), 4);
        const lat = try mul(image, cfg.channels * 2);
        return .{ .parts = .{
            wide,                 wide, wide, wide, wide,                           try mul(wide, 3),     wide, wide, try mul(rows, 2 * F * 2),
            try mul(rows, F * 2), sums, lat,  lat,  try mul(text, cfg.context * 2), host.vectors * H * 2,
        } };
    }

    pub fn bytes(s: Scratch) !usize {
        var total: usize = 0;
        for (s.parts) |n| total = try add(total, (try add(n, 255)) & ~@as(usize, 255));
        return total;
    }
};

pub const Timing = tf.Timing;

pub fn seconds() f64 {
    const c = @import("sys").c;
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) + @as(f64, @floatFromInt(ts.nsec)) * 1e-9;
}

/// A refined prompt: its rows after the refiner [rows, 3072] bf16, and the rotary tables of the image and its rows.
pub const Prompt = struct {
    rows: usize,
    text: cuda.DeviceBuffer,
    /// cos then sin, each (image rows + rows, 64) fp32 holding bf16 values.
    rope: cuda.DeviceBuffer,

    pub fn deinit(p: *Prompt) void {
        p.rope.free();
        p.text.free();
    }

    fn cos(p: *const Prompt) u64 {
        return p.rope.ptr;
    }

    fn sin(p: *const Prompt, image: usize) u64 {
        return p.rope.ptr + (image + p.rows) * half * 4;
    }
};

pub const Model = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    k: ks.Kernels,
    vk: cuda.vit.Kernels,
    gemms: cuda.vit.Gemms,
    att: cuda.vit.Attention,
    w: *wts.Weights,
    max_text: usize,
    /// The most image rows the scratch was planned for: `fit` re-points the geometry inside it.
    max_image: usize,
    image: usize,
    rows: usize,
    columns: usize,
    scratch: cuda.DeviceBuffer,
    /// A pass's start and end on the stream, for its GPU time.
    marks: [2]cuda.Event,
    // bf16 rows: the stream, a norm's output, q k v, packed q | k | v heads, attention's output, a projection's output
    x: u64 = 0,
    xn: u64 = 0,
    qr: u64 = 0,
    kr: u64 = 0,
    vr: u64 = 0,
    qkv: u64 = 0,
    o: u64 = 0,
    y: u64 = 0,
    /// the MLP's (hidden | gate) rows, and the refiner's packed q k v or its up and gate rows
    ug: u64 = 0,
    /// situ's output rows
    s: u64 = 0,
    /// a biased projection's fp32 sums
    acc: u64 = 0,
    lat: u64 = 0,
    vel: u64 = 0,
    ctx: u64 = 0,
    mods: u64 = 0,
    /// The timestep `mods` holds, if any.
    timestep: ?f32 = null,
    /// Runtime LoRA overlays (lora.zig), made on the first request that names one; null runs the weights alone.
    lora: ?*lora.Bank = null,
    /// Every projection a LoRA may target, by checkpoint module name (dots, and kohya's underscores).
    targets: std.StringHashMapUnmanaged(lora.Target) = .empty,
    names: std.heap.ArenaAllocator = undefined,

    /// The transformer of `dir` for prompts of up to `max_text` rows and one image size, on sm_120 or sm_121 only.
    pub fn load(gpa: std.mem.Allocator, io: std.Io, ctx: *const cuda.Context, dir: []const u8, max_text: usize, width: usize, height: usize) !*Model {
        const d = ctx.d;
        const sm = try ctx.capability();
        if (sm != 120 and sm != 121) {
            std.log.err("moss image: sm_{d} is not a GPU this family was checked on (sm_120, sm_121)", .{sm});
            return error.UncheckedGpu;
        }
        const g = try cfg.grid(width, height);
        const image = try Scratch.mul(g.rows, g.columns);
        const plan = try Scratch.of(max_text, image);
        const t = try gpa.create(Model);
        errdefer gpa.destroy(t);
        t.* = .{ .gpa = gpa, .d = d, .stream = undefined, .k = undefined, .vk = undefined, .gemms = undefined, .att = undefined, .w = undefined, .max_text = max_text, .max_image = image, .image = image, .rows = g.rows, .columns = g.columns, .scratch = undefined, .marks = undefined };
        t.stream = try cuda.Stream.init(d, false);
        errdefer t.stream.deinit();
        t.k = try ks.Kernels.load(d);
        errdefer t.k.unload();
        t.vk = try cuda.vit.Kernels.load(d);
        errdefer t.vk.unload();
        t.gemms = try cuda.vit.Gemms.init(gpa, d);
        errdefer t.gemms.deinit();
        t.att = try cuda.vit.Attention.load(d);
        errdefer t.att.unload();
        t.w = try wts.load(gpa, io, d, dir);
        errdefer {
            t.w.deinit();
            gpa.destroy(t.w);
        }
        t.scratch = try cuda.DeviceBuffer.alloc(d, try plan.bytes());
        errdefer t.scratch.free();
        t.marks[0] = try cuda.Event.init(d, true);
        errdefer t.marks[0].deinit();
        t.marks[1] = try cuda.Event.init(d, true);
        errdefer t.marks[1].deinit();
        var at: usize = t.scratch.ptr;
        const views = [_]*u64{ &t.x, &t.xn, &t.qr, &t.kr, &t.vr, &t.qkv, &t.o, &t.y, &t.ug, &t.s, &t.acc, &t.lat, &t.vel, &t.ctx, &t.mods };
        for (views, plan.parts) |view, n| {
            view.* = at;
            at += std.mem.alignForward(usize, n, 256);
        }
        t.names = .init(gpa);
        errdefer t.names.deinit();
        try t.mapTargets();
        return t;
    }

    fn target(t: *Model, name: []const u8, w: u64, bias: u64, n: usize, k: usize) !void {
        const a = t.names.allocator();
        var buf: [112]u8 = undefined;
        const stored = try t.w.ck.get(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}));
        if (stored.dtype != .bf16 or stored.rank != 2 or stored.shape[0] != n or stored.shape[1] != k) return error.UnexpectedTensor;
        const dots = try a.dupe(u8, name);
        const v: lora.Target = .{ .module = dots, .w = w, .bias = bias, .n = n, .k = k, .bytes = stored.bytes };
        try t.targets.put(a, dots, v);
        const under = try a.dupe(u8, name);
        std.mem.replaceScalar(u8, under, '.', '_');
        try t.targets.put(a, under, v);
    }

    /// The module name of every projection `linear` and `linearBias` run, as the checkpoint spells it.
    fn mapTargets(t: *Model) !void {
        var buf: [96]u8 = undefined;
        for (t.w.blocks, 0..) |b, i| {
            const ps = .{ .{ "q", b.q, H, H }, .{ "k", b.k, H, H }, .{ "v", b.v, H, H }, .{ "o", b.o, H, H }, .{ "ffn_up_gate", b.up_gate, 2 * F, H }, .{ "ffn_down", b.down, H, F } };
            inline for (ps) |p| try t.target(try std.fmt.bufPrint(&buf, "layers.{d}.proj.{s}", .{ i, p[0] }), p[1], 0, p[2], p[3]);
        }
        for (t.w.text, 0..) |b, i| {
            const ps = .{ .{ "qkv", b.qkv, b.qkv_b, 3 * H, H }, .{ "proj", b.proj, b.proj_b, H, H }, .{ "ffn_up", b.up, b.up_b, F, H }, .{ "ffn_gate", b.gate, b.gate_b, F, H }, .{ "ffn_down", b.down, b.down_b, H, F } };
            inline for (ps) |p| try t.target(try std.fmt.bufPrint(&buf, "text_embedder.blocks.{d}.{s}", .{ i, p[0] }), p[1], p[2], p[3], p[4]);
        }
        try t.target("text_embedder.proj", t.w.text_in, t.w.text_in_b, H, cfg.context);
        try t.target("video_embedder", t.w.video_in, t.w.video_in_b, H, cfg.channels);
        try t.target("final_linear_video", t.w.final_out, 0, cfg.channels, H);
    }

    /// The projection `module` on x [rows, k] into y [rows, n] bf16 as a forward runs it, the picked LoRAs included.
    pub fn project(t: *Model, module: []const u8, x: u64, y: u64, rows: usize) !void {
        const p = t.targets.get(module) orelse return error.UnknownProjection;
        if (p.bias != 0) try t.linearBias(x, p.w, p.bias, y, rows, p.n, p.k) else try t.linear(x, p.w, y, rows, p.n, p.k);
        try t.stream.synchronize();
    }

    /// The LoRAs (a folder's adapter names, each with its strength) every later forward runs; empty for none.
    pub fn useLoras(t: *Model, io: std.Io, dir: []const u8, picks: []const lora.Pick) !void {
        if (t.lora == null) {
            if (picks.len == 0) return;
            t.lora = try lora.Bank.init(t.gpa, io, t.d, dir, &t.targets);
        }
        try t.lora.?.select(picks, &t.targets);
    }

    /// A request's geometry inside the scratch `load` planned: rows and columns only, every size within `max_image`.
    pub fn fit(t: *Model, width: usize, height: usize) !void {
        const g = try cfg.grid(width, height);
        const image = try Scratch.mul(g.rows, g.columns);
        if (image > t.max_image) return error.ImageTooLarge;
        t.rows = g.rows;
        t.columns = g.columns;
        t.image = image;
    }

    pub fn deinit(t: *Model) void {
        if (t.lora) |b| b.deinit();
        t.names.deinit();
        for (&t.marks) |*m| m.deinit();
        t.scratch.free();
        t.w.deinit();
        t.gpa.destroy(t.w);
        t.att.unload();
        t.gemms.deinit();
        t.vk.unload();
        t.k.unload();
        t.stream.deinit();
        t.gpa.destroy(t);
    }

    fn vec(t: *const Model, which: host.Vector) u64 {
        return t.mods + @backingInt(which) * H * 2;
    }

    fn upload(t: *const Model, at: u64, bytes: []const u8) !void {
        try t.d.check(t.d.api.cuMemcpyHtoDAsync_v2(at, bytes.ptr, bytes.len, t.stream.handle), "cuMemcpyHtoDAsync");
        try t.stream.synchronize();
    }

    /// y [rows][n] bf16 = x [rows][k] . w^T, fp32 sums rounded once; any LoRAs on w join the sums first (`overlaid`).
    fn linear(t: *Model, x: u64, w: u64, y: u64, rows: usize, n: usize, k: usize) !void {
        if (try t.overlaid(x, w, rows, n, k)) |sums| return t.vk.cast(t.stream, sums, y, rows * n);
        try t.gemms.run(t.stream, x, w, y, rows, n, k, .bf16);
    }

    /// The same with bias b added to the fp32 sums before the one rounding.
    fn linearBias(t: *Model, x: u64, w: u64, b: u64, y: u64, rows: usize, n: usize, k: usize) !void {
        if (try t.overlaid(x, w, rows, n, k)) |sums| return t.vk.bias(t.stream, sums, b, y, rows, n);
        try cuda.vit.linear(&t.gemms, &t.vk, t.stream, t.acc, x, w, b, y, rows, n, k);
    }

    /// x wᵀ plus the LoRAs on w as fp32 sums [rows, n], not yet rounded; null when none targets w (main's path).
    fn overlaid(t: *Model, x: u64, w: u64, rows: usize, n: usize, k: usize) !?u64 {
        const bank = t.lora orelse return null;
        const list = bank.uses(w) orelse return null;
        const sums = try bank.sumsFor(rows, n);
        try t.gemms.run(t.stream, x, w, sums, rows, n, k, .f32);
        try bank.add(t.stream, list, x, sums, rows, n, k);
        return sums;
    }

    /// A prompt's rows (rows, 4096) bf16, the text encoder's last hidden states, through the refiner; with its tables.
    pub fn prompt(t: *Model, embeds: []const u16) !Prompt {
        const T = try tf.validatePrompt(embeds.len, t.max_text);
        var p: Prompt = .{ .rows = T, .text = try cuda.DeviceBuffer.alloc(t.d, T * H * 2), .rope = undefined };
        errdefer p.text.free();
        const table = (t.image + T) * half;
        const tables = try t.gpa.alloc(f32, 2 * table);
        defer t.gpa.free(tables);
        host.rotary(tables[0..table], tables[table..], &t.w.bands, T, t.rows, t.columns);
        p.rope = try cuda.DeviceBuffer.fromHost(t.d, std.mem.sliceAsBytes(tables));
        errdefer p.rope.free();
        try t.upload(t.ctx, std.mem.sliceAsBytes(embeds));
        var ones: [H]u16 = undefined;
        @memset(&ones, host.bf16(1.0));
        try t.upload(t.vec(.ones), std.mem.sliceAsBytes(&ones));
        var pass: Pass = .{ .t = t, .p = &p };
        try tf.promptPass(&pass, T);
        try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(p.text.ptr, t.x, T * H * 2, t.stream.handle), "cuMemcpyDtoDAsync");
        try t.stream.synchronize();
        return p;
    }

    /// The velocity of `latents` (image rows, 128) at `timestep` under prompt `p`, skipping block `skip` if given.
    pub fn forward(t: *Model, p: *const Prompt, latents: []const f32, timestep: f32, skip: ?usize, velocity: []f32) !Timing {
        const R = t.image;
        try tf.validateForward(R, latents.len, velocity.len, skip);
        const started = seconds();
        const spent = try t.modulate(timestep);
        const halves = try t.gpa.alloc(u16, latents.len);
        defer t.gpa.free(halves);
        try t.embed(latents, halves);
        const N = R + p.rows;
        try t.marks[0].record(t.stream);
        try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(t.x + R * H * 2, p.text.ptr, p.rows * H * 2, t.stream.handle), "cuMemcpyDtoDAsync");
        var pass: Pass = .{ .t = t, .p = p };
        try tf.forwardPass(&pass, R, N, skip);
        try t.marks[1].record(t.stream);
        try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(halves.ptr, t.vel, halves.len * 2, t.stream.handle), "cuMemcpyDtoHAsync");
        try t.stream.synchronize();
        for (velocity, halves) |*o, v| o.* = host.widen(v);
        return .{ .wall = seconds() - started, .gpu = @as(f64, try cuda.Event.elapsedMs(t.marks[0], t.marks[1])) / 1000, .host = spent };
    }

    /// For checks: the embedding, each kept block alone on its block of `inputs`, then the final layer on the last.
    pub fn steps(t: *Model, p: *const Prompt, latents: []const f32, timestep: f32, skip: ?usize, inputs: []const u16, rows: []u16, velocity: []f32) !void {
        const R = t.image;
        const N = R + p.rows;
        _ = try tf.validateSteps(R, p.rows, latents.len, velocity.len, skip, inputs.len, rows.len);
        _ = try t.modulate(timestep);
        const halves = try t.gpa.alloc(u16, latents.len);
        defer t.gpa.free(halves);
        try t.embed(latents, halves);
        try t.d.check(t.d.api.cuMemcpyDtoDAsync_v2(t.x + R * H * 2, p.text.ptr, p.rows * H * 2, t.stream.handle), "cuMemcpyDtoDAsync");
        var pass: Pass = .{ .t = t, .p = p };
        try tf.stepsPass(&pass, R, N, skip, inputs, rows);
        try t.download(halves, t.vel);
        for (velocity, halves) |*o, v| o.* = host.widen(v);
    }

    /// The shared modulation for `timestep` on the device, made on the host unless it holds it; the seconds it took.
    fn modulate(t: *Model, timestep: f32) !f64 {
        if (t.timestep == timestep) return 0;
        const started = seconds();
        var vectors: [host.vectors][H]u16 = undefined;
        t.timestep = null;
        try host.modulation(&vectors, t.gpa, t.w.modulation, timestep);
        try t.upload(t.mods, std.mem.sliceAsBytes(&vectors));
        t.timestep = timestep;
        return seconds() - started;
    }

    /// The latents in bf16 (through `halves`) on the device, ready for the input projection.
    fn embed(t: *const Model, latents: []const f32, halves: []u16) !void {
        for (halves, latents) |*o, v| o.* = host.bf16(v);
        try t.upload(t.lat, std.mem.sliceAsBytes(halves));
    }

    fn download(t: *const Model, into: []u16, at: u64) !void {
        try t.d.check(t.d.api.cuMemcpyDtoHAsync_v2(into.ptr, at, into.len * 2, t.stream.handle), "cuMemcpyDtoHAsync");
        try t.stream.synchronize();
    }

    /// The heads of q, k, v rows `stride` apart normed, rotated and packed, then full attention into o.
    fn attend(t: *const Model, qr: u64, kr: u64, vr: u64, stride: usize, nq: u64, nk: u64, cos: u64, sin: u64, rows: usize) !void {
        try ks.qk(&t.k, t.stream, qr, kr, vr, nq, nk, cos, sin, t.qkv, rows, cfg.heads, stride, cfg.eps);
        try t.att.full(t.stream, t.qkv, t.o, rows, cfg.heads, D, 1.0 / @sqrt(@as(f32, D)));
    }

    const Pass = struct {
        t: *Model,
        p: *const Prompt,

        fn slot(ps: *const Pass, which: tf.Slot, rows: usize) u64 {
            const t = ps.t;
            return switch (which) {
                .x => t.x,
                .xn => t.xn,
                .qr => t.qr,
                .kr => t.kr,
                .vr => t.vr,
                .att => t.o,
                .y => t.y,
                .ug => t.ug,
                .ug_gate => t.ug + rows * F * 2,
                .ug_pair => t.ug + F * 2,
                .s => t.s,
                .lat => t.lat,
                .vel => t.vel,
                .ctx => t.ctx,
            };
        }

        fn normW(ps: *const Pass, which: tf.NormWeight) u64 {
            const w = ps.t.w;
            return switch (which) {
                .block_norm1 => |i| w.blocks[i].norm1,
                .block_norm2 => |i| w.blocks[i].norm2,
                .text_norm1 => |i| w.text[i].norm1,
                .text_norm2 => |i| w.text[i].norm2,
                .final_norm => w.final_norm,
            };
        }

        fn weight(ps: *const Pass, which: tf.Weight) u64 {
            const w = ps.t.w;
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

        fn biasedW(ps: *const Pass, which: tf.BiasedWeight) struct { u64, u64 } {
            const w = ps.t.w;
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

        pub fn beginStep(_: *Pass) !void {}
        pub fn endStep(_: *Pass) !void {}

        pub fn loadStream(ps: *Pass, input: []const u16) !void {
            try ps.t.upload(ps.t.x, std.mem.sliceAsBytes(input));
        }

        pub fn saveStream(ps: *Pass, out: []u16) !void {
            try ps.t.download(out, ps.t.x);
        }

        pub fn norm(ps: *Pass, w: tf.NormWeight, rows: usize, m: ?tf.Modulated) !void {
            const t = ps.t;
            const s = if (m) |v| t.vec(v.scale) else t.vec(.ones);
            const b = if (m) |v| t.vec(v.shift) else t.vec(.ones);
            try ks.norm(&t.k, t.stream, t.x, ps.normW(w), s, b, t.xn, rows, H, cfg.eps, m != null);
        }

        pub fn linear(ps: *Pass, src: tf.Slot, w: tf.Weight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
            try ps.t.linear(ps.slot(src, rows), ps.weight(w), ps.slot(dst, rows), rows, n, k);
        }

        pub fn linearBias(ps: *Pass, src: tf.Slot, w: tf.BiasedWeight, dst: tf.Slot, rows: usize, n: usize, k: usize) !void {
            const wb = ps.biasedW(w);
            try ps.t.linearBias(ps.slot(src, rows), wb[0], wb[1], ps.slot(dst, rows), rows, n, k);
        }

        pub fn jointAttend(ps: *Pass, layer: usize, rows: usize) !void {
            const t = ps.t;
            const b = t.w.blocks[layer];
            try t.attend(t.qr, t.kr, t.vr, H, b.q_norm, b.k_norm, ps.p.cos(), ps.p.sin(t.image), rows);
        }

        pub fn textAttend(ps: *Pass, layer: usize, rows: usize) !void {
            const t = ps.t;
            const b = t.w.text[layer];
            const rope = t.image * half * 4;
            try t.attend(t.ug, t.ug + H * 2, t.ug + 2 * H * 2, 3 * H, b.q_norm, b.k_norm, ps.p.cos() + rope, ps.p.sin(t.image) + rope, rows);
        }

        pub fn gateAdd(ps: *Pass, rows: usize, gate: host.Vector) !void {
            const t = ps.t;
            try ks.gateAdd(&t.k, t.stream, t.x, t.y, t.vec(gate), rows, H);
        }

        pub fn situ(ps: *Pass, hidden: tf.Slot, gate: tf.Slot, rows: usize, stride: usize) !void {
            const t = ps.t;
            try ks.situ(&t.k, t.stream, ps.slot(hidden, rows), ps.slot(gate, rows), t.s, rows, F, stride);
        }
    };
};

test "scratch: Metal's sums, refusals, and every part inside the c_int range the kernels index" {
    const s = try Scratch.of(34, 4096);
    try std.testing.expectEqual(@as(usize, 4096 * H * 4), s.parts[10]);
    try std.testing.expectEqual(@as(usize, 34 * 3 * H * 4), (try Scratch.of(34, 64)).parts[10]);
    try std.testing.expectError(error.EmptyPrompt, Scratch.of(0, 4096));
    try std.testing.expectError(error.PromptTooLong, Scratch.of(cfg.max_text + 1, 4096));
    try std.testing.expectError(error.ImageTooLarge, Scratch.of(cfg.max_text, 1 << 20));
    const most = std.math.maxInt(c_int) / (2 * F) - cfg.max_text;
    _ = try (try Scratch.of(cfg.max_text, most)).bytes();
}
