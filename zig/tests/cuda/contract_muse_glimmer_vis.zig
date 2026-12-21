//! Muse-Glimmer CUDA kernel contracts: vision norms, pointwise, layout, RoPE, override, DFlash-2 embed, and controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("contract_muse_glimmer_ref.zig");

const contract = core.contract;
const c = contract.spec;
const g = contract.gates;
const rows_ = contract.rows;

pub const Kind = enum {
    layer_norm,
    rms_norm_weightless,
    add_bias,
    bias_gelu,
    gelu,
    bias_res_add,
    permute,
    rope2d,
    video_pool,
    pixel_shuffle,
    embed_override_f32,
    df_block_embed_bf16,
    ctl_rope2d_bf16,
    ctl_ln_fp16,
    ctl_df_embed_oob,
};

fn depthNorm(s: c.Shape) usize {
    return (s.k + 255) / 256 + 16;
}

fn depthSmall(_: c.Shape) usize {
    return 4;
}

const two_term_why = "a bf16 output rounds at the sum's precision; gate 4 proves fp16 overflow miss alone";
const norm_why = "a bf16 output follows ss^-1/2; gate 4 proves fp16 variance overflow miss alone";
const pool_why = "pairwise bf16 on 4 equal terms matches; gate 4 proves fp16 overflow miss alone";

const norm_served = [_]c.Shape{ .{ .rows = 8, .n = 1536, .k = 1536 }, .{ .rows = 64, .n = 1536, .k = 1536 } };
const rms_served = [_]c.Shape{ .{ .rows = 8, .n = 4096, .k = 4096 }, .{ .rows = 32, .n = 4096, .k = 4096 } };
const pw_served = [_]c.Shape{ .{ .rows = 8, .n = 1536, .k = 2 }, .{ .rows = 32, .n = 6144, .k = 2 } };
const perm_served = [_]c.Shape{ .{ .rows = 8, .n = 1536, .k = 1 }, .{ .rows = 32, .n = 1536, .k = 1 } };
const rope_served = [_]c.Shape{ .{ .rows = 8, .n = 16, .k = 2 }, .{ .rows = 32, .n = 16, .k = 2 } };
const grid_served = [_]c.Shape{ .{ .rows = 8, .n = 256, .k = 4 }, .{ .rows = 16, .n = 1536, .k = 4 } };
const ovr_served = [_]c.Shape{ .{ .rows = 8, .n = 4096, .k = 1 }, .{ .rows = 16, .n = 4096, .k = 1 } };
const df_served = [_]c.Shape{ .{ .rows = 8, .n = 4096, .k = 1 }, .{ .rows = 16, .n = 4096, .k = 1 } };

pub fn spec(kind: Kind) c.Spec {
    return switch (kind) {
        .layer_norm => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_layer_norm", .accum = .f32, .depth = depthNorm, .ops = 8, .out = .bf16, .served = &norm_served, .sums = .{ .bf16 = 0, .exact = false, .why = norm_why } },
        .rms_norm_weightless => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_rms_norm_weightless", .accum = .f32, .depth = depthNorm, .ops = 8, .out = .bf16, .served = &rms_served, .sums = .{ .bf16 = 0, .exact = false, .why = norm_why } },
        .add_bias => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_add_bias", .accum = .f32, .depth = depthSmall, .ops = 2, .out = .bf16, .in_place = true, .served = &pw_served, .sums = .{ .bf16 = 0, .why = two_term_why } },
        .bias_gelu => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_bias_gelu", .accum = .f32, .depth = depthSmall, .ops = 12, .out = .bf16, .in_place = true, .served = &pw_served, .sums = .{ .bf16 = 0, .exact = false, .why = two_term_why } },
        .gelu => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_gelu", .accum = .none, .depth = depthSmall, .ops = 12, .out = .bf16, .in_place = true, .served = &pw_served },
        .bias_res_add => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_bias_res_add", .accum = .f32, .depth = depthSmall, .ops = 4, .out = .bf16, .in_place = true, .served = &pw_served, .sums = .{ .bf16 = 0, .why = two_term_why } },
        .permute => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_permute", .accum = .none, .depth = depthSmall, .out = .bf16, .served = &perm_served },
        .rope2d => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_rope2d", .accum = .f32, .depth = depthSmall, .ops = 4, .out = .bf16, .in_place = true, .served = &rope_served, .sums = .{ .bf16 = 0, .exact = false, .why = two_term_why } },
        .video_pool => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_video_pool", .accum = .f32, .depth = depthSmall, .ops = 4, .out = .bf16, .served = &grid_served, .sums = .{ .bf16 = 0, .why = pool_why } },
        .pixel_shuffle => .{ .name = "cuda muse_glimmer_vision tf_mg_vis_pixel_shuffle", .accum = .none, .depth = depthSmall, .out = .bf16, .served = &grid_served },
        .embed_override_f32 => .{ .name = "cuda muse_glimmer_vision tf_mg_embed_override_f32", .accum = .none, .depth = depthSmall, .out = .f32, .served = &ovr_served },
        .df_block_embed_bf16 => .{ .name = "cuda muse_glimmer_dflash2 tf_mg_df_block_embed_bf16", .accum = .none, .depth = depthSmall, .out = .bf16, .served = &df_served },
        .ctl_rope2d_bf16 => .{ .name = "control: muse_glimmer vision 2D RoPE rounding cos/sin to bf16", .accum = .f32, .depth = depthSmall, .ops = 4, .out = .bf16, .in_place = true, .served = &rope_served, .sums = .{ .bf16 = 0, .exact = false, .why = two_term_why } },
        .ctl_ln_fp16 => .{ .name = "control: muse_glimmer vision LayerNorm summing variance in fp16", .accum = .f32, .depth = depthNorm, .ops = 8, .out = .bf16, .served = &norm_served, .sums = .{ .bf16 = 0, .exact = false, .why = norm_why } },
        .ctl_df_embed_oob => .{ .name = "control: muse_glimmer DFlash-2 bf16 block embed ignoring mask token", .accum = .none, .depth = depthSmall, .out = .bf16, .served = &df_served },
    };
}

pub fn controlGate(kind: Kind) ?g.Gate {
    return switch (kind) {
        .ctl_rope2d_bf16, .ctl_df_embed_oob => .shapes,
        .ctl_ln_fp16 => .sums,
        else => null,
    };
}

pub fn symbol(kind: Kind) [:0]const u8 {
    return switch (kind) {
        .layer_norm => "tf_mg_vis_layer_norm",
        .rms_norm_weightless => "tf_mg_vis_rms_norm_weightless",
        .add_bias => "tf_mg_vis_add_bias",
        .bias_gelu => "tf_mg_vis_bias_gelu",
        .gelu => "tf_mg_vis_gelu",
        .bias_res_add => "tf_mg_vis_bias_res_add",
        .permute => "tf_mg_vis_permute",
        .rope2d => "tf_mg_vis_rope2d",
        .video_pool => "tf_mg_vis_video_pool",
        .pixel_shuffle => "tf_mg_vis_pixel_shuffle",
        .embed_override_f32 => "tf_mg_embed_override_f32",
        .df_block_embed_bf16 => "tf_mg_df_block_embed_bf16",
        .ctl_rope2d_bf16 => "tf_ctl_mg_vis_rope2d_bf16",
        .ctl_ln_fp16 => "tf_ctl_mg_vis_ln_fp16",
        .ctl_df_embed_oob => "tf_ctl_mg_df_embed_oob",
    };
}

fn randBf(rng: std.Random, scale: f32) u16 {
    return c.toBf16(rng.floatNorm(f32) * scale);
}

fn plantBf(buf: []u16, stride: usize) void {
    const vals = [_]u16{ 0x7fc0, 0x7f80, 0xff80 };
    for (vals, 0..) |v, i| if (i * stride + i + 1 < buf.len) {
        buf[i * stride + i + 1] = v;
    };
}

pub const OpCase = struct {
    rig: rig_.Rig,
    kind: Kind,
    fn_: cuda.Function,
    arena: std.heap.ArenaAllocator,
    shape: c.Shape = undefined,
    gh: usize = 0,
    gw: usize = 0,
    eps: f32 = 1e-6,
    vocab: u32 = 64,
    anchor: u32 = 3,
    mask_tok: u32 = 17,
    src_row: u32 = 2,
    dst_row: u32 = 1,
    dst_rows: usize = 0,
    x: []u16 = &.{},
    w: []u16 = &.{},
    b: []u16 = &.{},
    dst_init: []f32 = &.{},
    perm: []u32 = &.{},
    cos_t: []f32 = &.{},
    sin_t: []f32 = &.{},
    dev: struct { a: u64 = 0, b: u64 = 0, c: u64 = 0, d: u64 = 0, out: u64 = 0 } = .{},
    msg: [200]u8 = undefined,

    pub fn deinit(self: *OpCase) void {
        self.arena.deinit();
        self.rig.deinit();
    }

    pub fn kernel(self: *OpCase) g.Kernel {
        return .{ .spec = spec(self.kind), .ctx = self, .vt = &vt, .control = controlGate(self.kind) };
    }

    const vt = g.hooks(OpCase);

    pub fn prepare(self: *OpCase, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        if (shape.rows == 0 or shape.n == 0) return false;
        self.shape = shape;
        const a = self.arena.allocator();
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        switch (self.kind) {
            .layer_norm, .ctl_ln_fp16 => {
                if (shape.n != shape.k) return false;
                self.x = try a.alloc(u16, shape.rows * shape.n);
                self.w = try a.alloc(u16, shape.n);
                self.b = try a.alloc(u16, shape.n);
                for (self.w) |*v| v.* = if (fill == .stress) c.toBf16(1.0) else randBf(rng, 0.5);
                for (self.b) |*v| v.* = if (fill == .stress) c.toBf16(0.0) else randBf(rng, 0.5);
                if (fill == .stress) {
                    for (self.x, 0..) |*v, i| v.* = c.toBf16(if (i % 2 == 0) 1024.0 else -1024.0);
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 1.5);
                    if (fill == .nonfinite) plantBf(self.x, shape.n);
                }
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.dev.c = try self.rig.input(std.mem.sliceAsBytes(self.b));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .rms_norm_weightless => {
                if (shape.n != shape.k) return false;
                self.x = try a.alloc(u16, shape.rows * shape.n);
                if (fill == .stress) {
                    for (self.x, 0..) |*v, i| v.* = c.toBf16(if (i % 2 == 0) 1024.0 else -1024.0);
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 1.5);
                    if (fill == .nonfinite) plantBf(self.x, shape.n);
                }
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .add_bias, .bias_gelu => {
                self.x = try a.alloc(u16, shape.rows * shape.n);
                self.b = try a.alloc(u16, shape.n);
                if (fill == .stress) {
                    const big: f32 = if (self.kind == .bias_gelu) 0x1p17 else 0x1p20;
                    for (self.b, 0..) |*v, j| v.* = c.toBf16(if (j % 2 == 0) -big else big);
                    for (self.x, 0..) |*v, i| {
                        const s: f32 = if ((i % shape.n) % 2 == 0) 1.0 else -1.0;
                        const d: f32 = @floatFromInt(1 + (i % 63));
                        v.* = c.toBf16(s * (big + d * (big / 128.0)));
                    }
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 2.0);
                    for (self.b) |*v| v.* = randBf(rng, 0.5);
                    if (fill == .nonfinite) plantBf(self.x, shape.n);
                }
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.b));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .gelu => {
                self.x = try a.alloc(u16, shape.rows * shape.n);
                for (self.x) |*v| v.* = randBf(rng, 2.5);
                if (fill == .nonfinite) plantBf(self.x, shape.n);
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .bias_res_add => {
                self.x = try a.alloc(u16, shape.rows * shape.n);
                self.w = try a.alloc(u16, shape.rows * shape.n);
                self.b = try a.alloc(u16, shape.n);
                if (fill == .stress) {
                    for (self.b, 0..) |*v, j| v.* = c.toBf16(if (j % 2 == 0) 0x1p13 else -0x1p13);
                    for (self.x, self.w, 0..) |*xv, *wv, i| {
                        const s: f32 = if ((i % shape.n) % 2 == 0) 1.0 else -1.0;
                        xv.* = c.toBf16(s * 0x1p20);
                        wv.* = c.toBf16(s * 0x1p14);
                    }
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 1.5);
                    for (self.w) |*v| v.* = randBf(rng, 1.5);
                    for (self.b) |*v| v.* = randBf(rng, 0.5);
                    if (fill == .nonfinite) plantBf(self.x, shape.n);
                }
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.w));
                self.dev.c = try self.rig.input(std.mem.sliceAsBytes(self.b));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .permute => {
                if (shape.n % 4 != 0) return false;
                self.x = try a.alloc(u16, shape.rows * shape.n);
                self.perm = try a.alloc(u32, shape.rows);
                for (self.x) |*v| v.* = randBf(rng, 2.0);
                if (fill == .nonfinite) plantBf(self.x, shape.n);
                for (self.perm, 0..) |*p, i| p.* = @intCast((shape.rows - 1) - i);
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.perm));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .rope2d, .ctl_rope2d_bf16 => {
                const hd: usize = 96;
                const half: usize = 48;
                const stride = shape.n * hd;
                self.x = try a.alloc(u16, 2 * shape.rows * stride);
                self.cos_t = try a.alloc(f32, shape.rows * half);
                self.sin_t = try a.alloc(f32, shape.rows * half);
                if (fill == .stress) {
                    @memset(self.cos_t, 1.0);
                    @memset(self.sin_t, 0.0);
                    for (self.x, 0..) |*v, i| {
                        const d: f32 = @floatFromInt(1 + (i % 127));
                        v.* = c.toBf16((if (i % 2 == 0) @as(f32, 1.0) else -1.0) * (0x1p20 + d * 0x1p13));
                    }
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 1.5);
                    if (fill == .nonfinite) plantBf(self.x, stride);
                    for (0..shape.rows) |r| for (0..half) |d| {
                        const ang: f64 = @as(f64, @floatFromInt(r + 1)) * (0.13 + @as(f64, @floatFromInt(d)) * 0.037);
                        self.cos_t[r * half + d] = @floatCast(@cos(ang));
                        self.sin_t[r * half + d] = @floatCast(@sin(ang));
                    };
                }
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.cos_t));
                self.dev.c = try self.rig.input(std.mem.sliceAsBytes(self.sin_t));
                self.dev.out = try self.rig.output(self.x.len * 2);
            },
            .video_pool, .pixel_shuffle => {
                if (shape.rows < 4 or shape.rows % 4 != 0) return false;
                self.gh = if (shape.rows % 16 == 0) 4 else 2;
                self.gw = shape.rows / self.gh;
                if (self.gw < 2 or self.gw % 2 != 0) return false;
                self.x = try a.alloc(u16, shape.rows * shape.n);
                if (fill == .stress and self.kind == .video_pool) {
                    for (self.x, 0..) |*v, i| v.* = c.toBf16(if (i % 2 == 0) 0x1p19 else 0x1p18);
                } else {
                    for (self.x) |*v| v.* = randBf(rng, 2.0);
                    if (fill == .nonfinite) plantBf(self.x, shape.n);
                }
                const out_elems = if (self.kind == .video_pool) (shape.rows / 4) * shape.n else shape.rows * shape.n;
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.out = try self.rig.output(out_elems * 2);
            },
            .embed_override_f32 => {
                const src_total = shape.rows + self.src_row + 1;
                self.dst_rows = shape.rows + self.dst_row + 2;
                self.x = try a.alloc(u16, src_total * shape.n);
                self.dst_init = try a.alloc(f32, self.dst_rows * shape.n);
                for (self.x) |*v| v.* = randBf(rng, 2.0);
                for (self.dst_init) |*v| v.* = rng.floatNorm(f32);
                if (fill == .nonfinite) plantBf(self.x[self.src_row * shape.n ..], shape.n);
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(self.dst_init));
                self.dev.out = try self.rig.output(self.dst_init.len * 4);
            },
            .df_block_embed_bf16, .ctl_df_embed_oob => {
                self.x = try a.alloc(u16, @as(usize, self.vocab) * shape.n);
                for (self.x) |*v| v.* = randBf(rng, 2.0);
                if (fill == .nonfinite) {
                    self.x[@as(usize, self.anchor) * shape.n + 1] = 0x7fc0;
                    self.x[@as(usize, self.anchor) * shape.n + 2] = 0x7f80;
                    self.x[@as(usize, self.anchor) * shape.n + 3] = 0xff80;
                }
                const anchor_buf = [_]u32{self.anchor};
                self.dev.a = try self.rig.input(std.mem.sliceAsBytes(self.x));
                self.dev.b = try self.rig.input(std.mem.sliceAsBytes(&anchor_buf));
                self.dev.out = try self.rig.output(shape.rows * shape.n * 2);
            },
        }
        return true;
    }

    pub fn run(self: *OpCase) !void {
        const s = self.rig.s;
        const r: u32 = @intCast(self.shape.rows);
        const n: u32 = @intCast(self.shape.n);
        var a: cuda.Args = .{};
        switch (self.kind) {
            .layer_norm, .ctl_ln_fp16 => {
                a.add(self.dev.a);
                a.add(self.dev.b);
                a.add(self.dev.c);
                a.add(self.dev.out);
                a.add(r);
                a.add(n);
                a.add(self.eps);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = r }, .block = .{ .x = 256 } }, s, &a);
            },
            .rms_norm_weightless => {
                a.add(self.dev.a);
                a.add(self.dev.out);
                a.add(r);
                a.add(n);
                a.add(self.eps);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = r }, .block = .{ .x = 256 } }, s, &a);
            },
            .add_bias, .bias_gelu => {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev.out, .len = self.x.len * 2 }).copyFrom(0, self.dev.a, self.x.len * 2, s.handle);
                a.add(self.dev.out);
                a.add(self.dev.b);
                a.add(r);
                a.add(n);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .gelu => {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev.out, .len = self.x.len * 2 }).copyFrom(0, self.dev.a, self.x.len * 2, s.handle);
                a.add(self.dev.out);
                a.add(r);
                a.add(n);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .bias_res_add => {
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev.out, .len = self.x.len * 2 }).copyFrom(0, self.dev.a, self.x.len * 2, s.handle);
                a.add(self.dev.out);
                a.add(self.dev.b);
                a.add(self.dev.c);
                a.add(r);
                a.add(n);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .permute => {
                a.add(self.dev.a);
                a.add(self.dev.out);
                a.add(self.dev.b);
                a.add(r);
                a.add(n);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = ((n / 4) + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .rope2d, .ctl_rope2d_bf16 => {
                const bytes = self.x.len * 2;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev.out, .len = bytes }).copyFrom(0, self.dev.a, bytes, s.handle);
                const q_ptr = self.dev.out;
                const k_ptr = self.dev.out + bytes / 2;
                a.add(q_ptr);
                a.add(k_ptr);
                a.add(self.dev.b);
                a.add(self.dev.c);
                a.add(r);
                a.add(n);
                a.add(@as(u32, 96));
                a.add(@as(u32, 48));
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n * 48 + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .video_pool, .pixel_shuffle => {
                const n_out: u32 = @intCast((self.gh / 2) * (self.gw / 2));
                a.add(self.dev.a);
                a.add(self.dev.out);
                a.add(@as(u32, @intCast(self.gh)));
                a.add(@as(u32, @intCast(self.gw)));
                a.add(n);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 31) / 32, .y = (n_out + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .embed_override_f32 => {
                const bytes = self.dst_init.len * 4;
                try (cuda.DeviceBuffer{ .d = self.rig.gpu.d, .ptr = self.dev.out, .len = bytes }).copyFrom(0, self.dev.b, bytes, s.handle);
                a.add(self.dev.a);
                a.add(self.dev.out);
                a.add(r);
                a.add(n);
                a.add(self.src_row);
                a.add(self.dst_row);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 31) / 32, .y = (r + 7) / 8 }, .block = .{ .x = 32, .y = 8 } }, s, &a);
            },
            .df_block_embed_bf16, .ctl_df_embed_oob => {
                a.add(self.dev.a);
                a.add(self.dev.b);
                a.add(self.dev.out);
                a.add(@as(i32, @intCast(n)));
                a.add(@as(i32, @intCast(self.vocab)));
                a.add(@as(i32, @intCast(r)));
                a.add(self.mask_tok);
                try cuda.launch.launch(self.fn_, .{ .grid = .{ .x = (n + 255) / 256, .y = r }, .block = .{ .x = 256 } }, s, &a);
            },
        }
        try s.synchronize();
    }

    pub fn count(self: *OpCase) usize {
        return switch (self.kind) {
            .rope2d, .ctl_rope2d_bf16 => self.x.len,
            .video_pool => (self.shape.rows / 4) * self.shape.n,
            .embed_override_f32 => self.dst_init.len,
            else => self.shape.rows * self.shape.n,
        };
    }

    fn eval(self: *OpCase, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: rows_.Order) !void {
        const a = self.rig.gpu.gpa;
        const r = self.shape.rows;
        const n = self.shape.n;
        switch (self.kind) {
            .layer_norm, .ctl_ln_fp16 => try ref.layerNorm(a, self.x, self.w, self.b, r, n, self.eps, acc, order, want, mag),
            .rms_norm_weightless => try ref.rmsNormWeightless(a, self.x, r, n, self.eps, acc, order, want, mag),
            .add_bias => for (want, 0..) |*w, i| {
                const terms = [2]f64{ ref.bf(self.x[i]), ref.bf(self.b[i % n]) };
                w.* = if (acc) |ac| rows_.sumIn(ac, order, &terms) else terms[0] + terms[1];
                if (mag) |mg| mg[i] = @abs(terms[0]) + @abs(terms[1]);
            },
            .bias_gelu => for (want, 0..) |*w, i| {
                const terms = [2]f64{ ref.bf(self.x[i]), ref.bf(self.b[i % n]) };
                const s = if (acc) |ac| rows_.sumIn(ac, order, &terms) else terms[0] + terms[1];
                w.* = ref.gelu64(s);
                if (mag) |mg| mg[i] = @abs(terms[0]) + @abs(terms[1]) + @abs(w.*);
            },
            .gelu => for (want, 0..) |*w, i| {
                w.* = ref.gelu64(ref.bf(self.x[i]));
                if (mag) |mg| mg[i] = @abs(ref.bf(self.x[i])) + @abs(w.*);
            },
            .bias_res_add => for (want, 0..) |*w, i| {
                const terms = [3]f64{ ref.bf(self.x[i]), ref.bf(self.w[i]), ref.bf(self.b[i % n]) };
                w.* = if (acc) |ac| rows_.sumIn(ac, order, &terms) else (terms[0] + terms[1]) + terms[2];
                if (mag) |mg| mg[i] = @abs(terms[0]) + @abs(terms[1]) + @abs(terms[2]);
            },
            .permute => for (0..r) |row| for (0..n) |col| {
                const v = ref.bf(self.x[@as(usize, self.perm[row]) * n + col]);
                want[row * n + col] = v;
                if (mag) |mg| mg[row * n + col] = @abs(v);
            },
            .rope2d, .ctl_rope2d_bf16 => ref.rope2d(self.x, self.cos_t, self.sin_t, r, n, 96, acc, order, want, mag),
            .video_pool => ref.videoPool(self.x, self.gh, self.gw, n, acc, order, want, mag),
            .pixel_shuffle => {
                const oh = self.gh / 2;
                const ow = self.gw / 2;
                for (0..oh) |ty| for (0..ow) |tx| {
                    const y = ty * ow + tx;
                    for (0..n) |col| {
                        const vs = [4]f64{
                            ref.bf(self.x[((ty * 2) * self.gw + tx * 2) * n + col]),
                            ref.bf(self.x[((ty * 2) * self.gw + tx * 2 + 1) * n + col]),
                            ref.bf(self.x[((ty * 2 + 1) * self.gw + tx * 2) * n + col]),
                            ref.bf(self.x[((ty * 2 + 1) * self.gw + tx * 2 + 1) * n + col]),
                        };
                        for (vs, 0..) |v, q| {
                            const idx = y * (n * 4) + col * 4 + q;
                            want[idx] = v;
                            if (mag) |mg| mg[idx] = @abs(v);
                        }
                    }
                };
            },
            .embed_override_f32 => {
                for (self.dst_init, 0..) |v, i| {
                    want[i] = v;
                    if (mag) |mg| mg[i] = @abs(v);
                }
                for (0..r) |row| for (0..n) |col| {
                    const v = ref.bf(self.x[(self.src_row + row) * n + col]);
                    const idx = (self.dst_row + row) * n + col;
                    want[idx] = v;
                    if (mag) |mg| mg[idx] = @abs(v);
                };
            },
            .df_block_embed_bf16, .ctl_df_embed_oob => {
                for (0..r) |row| {
                    const tok: u32 = if (row == 0) self.anchor else self.mask_tok;
                    for (0..n) |col| {
                        const v = if (tok < self.vocab) ref.bf(self.x[@as(usize, tok) * n + col]) else 0.0;
                        want[row * n + col] = v;
                        if (mag) |mg| mg[row * n + col] = @abs(v);
                    }
                }
            },
        }
    }

    pub fn reference(self: *OpCase, want: []f64, mag: []f64) !void {
        return self.eval(want, mag, null, .sequential);
    }

    pub fn simulate(self: *OpCase, acc: c.Accum, order: g.Order, out: []f64) !void {
        return self.eval(out, null, acc, order);
    }
};
