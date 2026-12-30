//! Hy4-flash's image tower on Metal: the shared Qwen-VL blocks, then a 2x2 merge and a marker ending each row.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const vcfg = @import("vision_config.zig");
const grid = @import("../../core/qwen_vl/grid.zig");
const vl = @import("../../core/qwen_vl/config.zig");
const tower_ = @import("../../core/qwen_vl/tower.zig");
const wts = @import("../../core/qwen_vl/weights.zig");
const bf16 = @import("bf16_round");
const Ref = wts.Ref;

pub const Vision = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    c: vcfg.Config,
    limits: vcfg.Limits,
    tower: *tower_.Tower,
    norm: []u16, // the merge's RMS norm
    newline: []u16, // the marker ending each merged row
    markers: [3]u32,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, device: mtl.Device, dir: []const u8, limits: vcfg.Limits) !*Vision {
        const c = (try vcfg.Config.read(gpa, io, dir)) orelse return error.NoHy4Vision;
        if (limits.image_tokens < 2 or limits.max_images == 0 or limits.max_images > 64) return error.BadImageLimits;
        const is_fitq2 = try core.fitq.v2.isDir(io, dir);
        var ck = if (is_fitq2)
            try core.fitq.v2.openCheckpoint(core.checkpoint_host.Checkpoint, gpa, io, dir, .{ .verify_payload = false })
        else
            try core.checkpoint_host.Checkpoint.openModelPrefix(gpa, io, dir, "vit.");
        defer core.checkpoint_host.cache.close(&ck);
        const v = try gpa.create(Vision);
        errdefer gpa.destroy(v);
        const norm = try words(gpa, try ck.expect("vit.perceive.norm.weight", .bf16, &.{c.hidden}));
        errdefer gpa.free(norm);
        const newline = try words(gpa, try ck.expect("vit.perceive.image_newline", .bf16, &.{c.out_hidden}));
        errdefer gpa.free(newline);
        var w: wts.Weights = .{ .buf = undefined, .blocks = try gpa.alloc(wts.Block, c.depth) };
        {
            errdefer gpa.free(w.blocks);
            var sized: Loader = .{ .ck = &ck };
            try sized.all(gpa, c, &w);
            w.buf = try device.buffer(sized.at, mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked);
        }
        errdefer w.deinit(gpa);
        var into: Loader = .{ .ck = &ck, .buf = w.buf };
        try into.all(gpa, c, &w);
        if (!is_fitq2 and ck.unused() != 0) return error.UnusedVisionTensors;
        const largest: u32 = @min(limits.image_tokens, vcfg.max_patches / (vcfg.merge * vcfg.merge));
        v.* = .{
            .gpa = gpa,
            .io = io,
            .c = c,
            .limits = limits,
            .tower = try tower_.Tower.assemble(gpa, device, sharedConfig(c), largest, device, w),
            .norm = norm,
            .newline = newline,
            .markers = .{ c.image_start, c.image_token, c.image_end },
        };
        return v;
    }

    pub fn deinit(v: *Vision) void {
        v.tower.deinit();
        v.gpa.free(v.norm);
        v.gpa.free(v.newline);
        v.gpa.destroy(v);
    }

    pub fn prepare(v: *const Vision, a: std.mem.Allocator, bytes: []const u8, max_tokens: u32) !core.picture.patches.Prepared {
        return vcfg.prepare(v.io, a, bytes, v.c, @min(max_tokens, v.limits.image_tokens));
    }

    /// One picture's patches (raster order) to its rows of the prompt, BF16 at the text model's width.
    pub fn encode(v: *Vision, queue: mtl.Queue, pixels: []const f32, gh: u32, gw: u32, out: []u16) !void {
        const t = v.tower;
        const P: u32 = gh * gw;
        const merged = P / (vcfg.merge * vcfg.merge);
        const wide = v.c.out_hidden;
        if (P == 0 or gh % vcfg.merge != 0 or gw % vcfg.merge != 0 or P > t.max_patches) return error.BadImageGrid;
        if (pixels.len != P * vcfg.patch_width or out.len != vcfg.tokensForGrid(gh, gw) * wide) return error.BadImagePatches;
        try v.tables(pixels, gh, gw);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            t.embed(e, P);
            for (t.w.blocks) |b| t.block(e, b, P);
            try finish(cb, e);
        }
        v.rmsNorm(P);
        {
            const cb = queue.commandBuffer();
            const e = cb.compute(.serial);
            const mid = t.c.merged();
            t.linear(e, t.xn, t.w.fc1_w, t.att, merged, mid, mid);
            t.gelu(e, t.att, t.w.fc1_b, merged, mid, true);
            t.linear(e, t.att, t.w.fc2_w, t.xn, merged, t.c.out_hidden, mid);
            mtl.vision_ops.biasAdd(e, t.k.bias, t.xn, t.w.fc2_b, merged, t.c.out_hidden);
            try finish(cb, e);
        }
        const rows: [*]const u16 = @ptrCast(@alignCast(t.xn.addr()));
        const across: usize = gw / vcfg.merge;
        for (0..gh / vcfg.merge) |r| {
            const line = out[r * (across + 1) * wide ..][0 .. (across + 1) * wide];
            @memcpy(line[0 .. across * wide], rows[r * across * wide ..][0 .. across * wide]);
            @memcpy(line[across * wide ..], v.newline);
        }
    }

    /// The tower's inputs in merge order, each 2x2 block's patches together. Its rotary is off: cos 1, sin 0.
    fn tables(v: *Vision, pixels: []const f32, gh: u32, gw: u32) !void {
        const t = v.tower;
        const P: usize = @as(usize, gh) * gw;
        const idx = try v.gpa.alloc(i32, P * 4);
        defer v.gpa.free(idx);
        const weight = try v.gpa.alloc(f32, P * 4);
        defer v.gpa.free(weight);
        vcfg.positions(gh, gw, idx, weight);
        const patches: [*]u16 = @ptrCast(@alignCast(t.patches.addr()));
        const taps: [*]u32 = @ptrCast(@alignCast(t.taps.addr()));
        const tap_w: [*]f32 = @ptrCast(@alignCast(t.tap_w.addr()));
        for (0..P) |i| {
            const at = grid.place(i, gw, vcfg.merge);
            const from = @as(usize, at[0]) * gw + at[1];
            for (patches[i * vcfg.patch_width ..][0..vcfg.patch_width], pixels[from * vcfg.patch_width ..][0..vcfg.patch_width]) |*o, x| o.* = bf16.bits(x);
            for (taps[i * 4 ..][0..4], idx[from * 4 ..][0..4]) |*o, x| o.* = @intCast(x);
            @memcpy(tap_w[i * 4 ..][0..4], weight[from * 4 ..][0..4]);
        }
        const cos: [*]f32 = @ptrCast(@alignCast(t.cos.addr()));
        const sin: [*]f32 = @ptrCast(@alignCast(t.sin.addr()));
        @memset(cos[0 .. P * v.c.headDim()], 1);
        @memset(sin[0 .. P * v.c.headDim()], 0);
    }

    /// The residual's rows over their root mean square into the merge's input, rounded as the reference rounds.
    fn rmsNorm(v: *Vision, P: usize) void {
        const h = v.c.hidden;
        const x: [*]const f32 = @ptrCast(@alignCast(v.tower.x.addr()));
        const y: [*]u16 = @ptrCast(@alignCast(v.tower.xn.addr()));
        for (0..P) |r| {
            const row = x[r * h ..][0..h];
            var sum: @Vector(16, f32) = @splat(0);
            for (0..h / 16) |i| {
                const q: @Vector(16, f32) = row[i * 16 ..][0..16].*;
                sum += q * q;
            }
            const scale = 1 / @sqrt(@reduce(.Add, sum) / @as(f32, @floatFromInt(h)) + v.c.eps);
            for (y[r * h ..][0..h], row, v.norm) |*o, a, g| o.* = bf16.bits(bf16.value(g) * bf16.value(bf16.bits(a * scale)));
        }
    }
};

fn finish(cb: mtl.CommandBuffer, e: mtl.ComputeEncoder) !void {
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |why| {
        std.log.err("hy4: image tower pass failed: {s}", .{why});
        return error.Hy4GpuFailed;
    }
}

fn sharedConfig(c: vcfg.Config) vl.Config {
    return .{
        .depth = @intCast(c.depth),
        .hidden = @intCast(c.hidden),
        .heads = @intCast(c.heads),
        .intermediate = @intCast(c.intermediate),
        .out_hidden = @intCast(c.out_hidden),
        .patch = vcfg.patch,
        .temporal = 1,
        .merge = vcfg.merge,
        .positions = vcfg.position_edge * vcfg.position_edge,
        .image_token = c.image_token,
        .vision_start = c.image_start,
        .vision_end = c.image_end,
        .min_pixels = c.min_pixels,
        .max_pixels = c.max_pixels,
        .rescale = c.rescale,
        .mean = c.mean,
        .std = c.std_,
        .norm_eps = c.eps,
        .exact_gelu = true,
    };
}

fn words(gpa: std.mem.Allocator, t: anytype) ![]u16 {
    const out = try gpa.alloc(u16, t.bytes.len / 2);
    @memcpy(std.mem.sliceAsBytes(out), t.bytes);
    return out;
}

/// The tower's tensors in one buffer, each 256-aligned; without a buffer it only counts the bytes.
const Loader = struct {
    ck: *core.checkpoint_host.Checkpoint,
    buf: ?mtl.Buffer = null,
    at: usize = 0,

    /// The named tensors end to end.
    fn put(l: *Loader, names: []const []const u8, shape: []const usize) !Ref {
        l.at = std.mem.alignForward(usize, l.at, 256);
        const start = l.at;
        for (names) |name| {
            const bytes = (try l.ck.expect(name, .bf16, shape)).bytes;
            if (l.buf) |b| @memcpy(b.contents()[l.at..][0..bytes.len], bytes);
            l.at += bytes.len;
        }
        return .{ .buf = l.buf orelse undefined, .off = start };
    }

    fn all(l: *Loader, gpa: std.mem.Allocator, c: vcfg.Config, w: *wts.Weights) !void {
        var arena_state = std.heap.ArenaAllocator.init(gpa);
        defer arena_state.deinit();
        const a = arena_state.allocator();
        const h = c.hidden;
        const m = c.mergedWidth();
        w.patch_w = try l.put(&.{"vit.embeddings.patch_embedding.weight"}, &.{ h, vcfg.channels, vcfg.patch, vcfg.patch });
        w.patch_b = try l.put(&.{"vit.embeddings.patch_embedding.bias"}, &.{h});
        // row 0 is a class token the model never reads
        w.pos = (try l.put(&.{"vit.embeddings.position_embedding.weight"}, &.{ vcfg.num_positions, h })).at(h * 2);
        for (w.blocks, 0..) |*b, i| {
            const parts = .{
                .{ &b.norm1_w, "input_layernorm.weight", &[_]usize{h} },                   .{ &b.norm1_b, "input_layernorm.bias", &[_]usize{h} },
                .{ &b.proj_w, "self_attn.o_proj.weight", &[_]usize{ h, h } },              .{ &b.proj_b, "self_attn.o_proj.bias", &[_]usize{h} },
                .{ &b.norm2_w, "post_attention_layernorm.weight", &[_]usize{h} },          .{ &b.norm2_b, "post_attention_layernorm.bias", &[_]usize{h} },
                .{ &b.fc1_w, "mlp.dense_h_to_4h.weight", &[_]usize{ c.intermediate, h } }, .{ &b.fc1_b, "mlp.dense_h_to_4h.bias", &[_]usize{c.intermediate} },
                .{ &b.fc2_w, "mlp.dense_4h_to_h.weight", &[_]usize{ h, c.intermediate } }, .{ &b.fc2_b, "mlp.dense_4h_to_h.bias", &[_]usize{h} },
            };
            inline for (parts) |p| p[0].* = try l.put(&.{try std.fmt.allocPrint(a, "vit.layers.{d}.{s}", .{ i, p[1] })}, p[2]);
            inline for (.{ .{ &b.qkv_w, "weight", &[_]usize{ h, h } }, .{ &b.qkv_b, "bias", &[_]usize{h} } }) |p| {
                var names: [3][]const u8 = undefined;
                for (&names, [_][]const u8{ "q", "k", "v" }) |*n, x| n.* = try std.fmt.allocPrint(a, "vit.layers.{d}.self_attn.{s}_proj.{s}", .{ i, x, p[1] });
                p[0].* = try l.put(&names, p[2]);
            }
        }
        w.fc1_w = try l.put(&.{"vit.perceive.proj.0.weight"}, &.{ m, h, vcfg.merge, vcfg.merge });
        if (l.buf != null) try turnMerge(gpa, w.fc1_w, h, m);
        w.fc1_b = try l.put(&.{"vit.perceive.proj.0.bias"}, &.{m});
        w.fc2_w = try l.put(&.{"vit.perceive.proj.2.weight"}, &.{ c.out_hidden, m, 1, 1 });
        w.fc2_b = try l.put(&.{"vit.perceive.proj.2.bias"}, &.{c.out_hidden});
    }
};

/// The merge's 2x2 convolution [out, hidden, 2, 2] as a matrix over four patches' rows laid end to end.
fn turnMerge(gpa: std.mem.Allocator, w: Ref, h: usize, m: usize) !void {
    const row = try gpa.alloc(u16, m);
    defer gpa.free(row);
    const all: [*]u16 = @ptrCast(@alignCast(w.addr()));
    for (0..m) |o| {
        const dst = all[o * m ..][0..m];
        @memcpy(row, dst);
        for (0..h) |i| for (0..4) |sub| {
            dst[sub * h + i] = row[i * 4 + sub];
        };
    }
}
