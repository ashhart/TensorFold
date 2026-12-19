//! Muse Glimmer 1.5 weights on CUDA: BF16 and ModelOpt NVFP4 (W4A16) text decoder + lm_head, skipping vision tower.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const c = @import("config.zig");
const kern = @import("kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const bfr = core.bf16_round;
pub const Proj = cuda.qlinear.Weight;

pub const Nvfp4Embed = struct {
    codes: u64, // u8 [vocab, hidden / 2]
    scales: u64, // fp8_e4m3 [vocab, hidden / 16]
    scale2: f32,
};

pub const Layer = struct {
    sliding: bool,
    input_norm: u64, // f32 [hidden] = 1.0 + w
    post_attn_norm: u64, // f32 [hidden] = 1.0 + w
    pre_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    post_ffn_norm: u64, // f32 [hidden] = 1.0 + w
    q: Proj,
    k: Proj,
    v: Proj,
    gate: Proj,
    o: Proj,
    mlp_gate: Proj,
    mlp_up: Proj,
    mlp_down: Proj,
};

pub const ShardKind = enum { full, row, col, kv_rep };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    rank: usize = 0,
    world: usize = 1,
    q_heads: usize = c.query_heads,
    kv_heads: usize = c.kv_heads,
    q_width: usize = c.q_width,
    kv_width: usize = c.kv_width,
    inter: usize = c.intermediate,
    vocab_local: usize = c.vocab,
    embed_bf16: u64 = 0,
    embed_nvfp4: ?Nvfp4Embed = null,
    head: Proj = undefined,
    final_norm_scaled: u64 = 0, // f32 [hidden] = norm.weight * output_multiplier
    qk_norms: u64 = 0, // f32 [2 * head_dim]: [0..128] = qk_scale_factor, [128..256] = 1.0
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,
    bytes: usize = 0,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += @max(bytes, 256);
        return b.ptr;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        w.bytes += bytes.len;
        return b.ptr;
    }
};

/// Largest non-lm_head projection staged during load: BF16 mlp_gate [19968, 6656] (~266 MB).
const stage_bytes: usize = c.intermediate * c.hidden * 2 + 4096;

fn scalar(ck: *core.checkpoint.Checkpoint, name: []const u8) !f32 {
    const t = try ck.get(name);
    if (t.dtype != .f32 or t.bytes.len != 4) return error.UnexpectedTensor;
    return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
}

const Ctx = struct {
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: DeviceBuffer,
    nvfp4: bool,

    fn bf16NormF32(x: *Ctx, name: []const u8, add_one: bool, mult: f32) !u64 {
        const t = try x.ck.expect(name, .bf16, &.{c.hidden});
        const out = try x.w.gpa.alloc(f32, c.hidden);
        defer x.w.gpa.free(out);
        for (out, 0..) |*o, i| {
            const v = bfr.value(std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little));
            o.* = (if (add_one) 1.0 + v else v) * mult;
        }
        return x.w.upload(x.d, std.mem.sliceAsBytes(out));
    }

    fn projSharded(x: *Ctx, name: []const u8, full_n: usize, full_k: usize, kind: ShardKind, rank: usize, world: usize, stg: *DeviceBuffer) !Proj {
        var row0: usize = 0;
        var n_loc: usize = full_n;
        var col0: usize = 0;
        var k_loc: usize = full_k;
        switch (kind) {
            .full => {},
            .row => {
                if (full_n % world != 0) return error.BadTpShard;
                n_loc = full_n / world;
                row0 = rank * n_loc;
            },
            .col => {
                if (full_k % world != 0) return error.BadTpShard;
                k_loc = full_k / world;
                col0 = rank * k_loc;
            },
            .kv_rep => {
                if (world == 1) {
                    row0 = 0;
                    n_loc = full_n;
                } else {
                    const kv_idx = (rank * c.kv_heads) / world;
                    n_loc = c.head_dim;
                    row0 = kv_idx * c.head_dim;
                }
            },
        }
        if (x.nvfp4) return x.projNvfp4Slice(name, full_n, full_k, row0, n_loc, col0, k_loc, stg);
        return x.projBf16Slice(name, full_n, full_k, row0, n_loc, col0, k_loc, stg);
    }

    fn projBf16Slice(x: *Ctx, name: []const u8, full_n: usize, full_k: usize, row0: usize, n_loc: usize, col0: usize, k_loc: usize, stg: *DeviceBuffer) !Proj {
        var buf: [256]u8 = undefined;
        const t = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .bf16, &.{ full_n, full_k });
        const bytes_len = n_loc * k_loc * 2;
        if (bytes_len > stg.len) return error.StageTooSmall;
        if (col0 == 0 and k_loc == full_k) {
            try stg.upload(0, t.bytes[row0 * full_k * 2 ..][0..bytes_len]);
        } else {
            const tmp = try x.w.gpa.alloc(u8, bytes_len);
            defer x.w.gpa.free(tmp);
            for (0..n_loc) |r| {
                const src = t.bytes[((row0 + r) * full_k + col0) * 2 ..][0 .. k_loc * 2];
                @memcpy(tmp[r * k_loc * 2 ..][0 .. k_loc * 2], src);
            }
            try stg.upload(0, tmp);
        }
        const out = try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * k_loc * 2);
        try x.k.pack.bf16Lane(x.s, stg.ptr, out, n_loc, k_loc);
        try x.s.synchronize();
        return .{ .bf16 = cuda.modelopt.bf16Weight(out, n_loc, k_loc) };
    }

    fn projNvfp4Slice(x: *Ctx, name: []const u8, full_n: usize, full_k: usize, row0: usize, n_loc: usize, col0: usize, k_loc: usize, stg: *DeviceBuffer) !Proj {
        var buf: [256]u8 = undefined;
        const codes = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight", .{name}), .u8, &.{ full_n, full_k / 2 });
        const scales = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.weight_scale", .{name}), .f8_e4m3, &.{ full_n, full_k / 16 });
        const g = try scalar(x.ck, try std.fmt.bufPrint(&buf, "{s}.weight_scale_2", .{name}));
        const codes_bytes = n_loc * (k_loc / 2);
        const scales_bytes = n_loc * (k_loc / 16);
        if (codes_bytes + scales_bytes > stg.len) return error.StageTooSmall;
        if (col0 == 0 and k_loc == full_k) {
            try stg.upload(0, codes.bytes[row0 * (full_k / 2) ..][0..codes_bytes]);
            try stg.upload(codes_bytes, scales.bytes[row0 * (full_k / 16) ..][0..scales_bytes]);
        } else {
            const c_tmp = try x.w.gpa.alloc(u8, codes_bytes);
            defer x.w.gpa.free(c_tmp);
            const s_tmp = try x.w.gpa.alloc(u8, scales_bytes);
            defer x.w.gpa.free(s_tmp);
            const full_cb = full_k / 2;
            const loc_cb = k_loc / 2;
            const c_off = col0 / 2;
            const full_sb = full_k / 16;
            const loc_sb = k_loc / 16;
            const s_off = col0 / 16;
            for (0..n_loc) |r| {
                @memcpy(c_tmp[r * loc_cb ..][0..loc_cb], codes.bytes[(row0 + r) * full_cb + c_off ..][0..loc_cb]);
                @memcpy(s_tmp[r * loc_sb ..][0..loc_sb], scales.bytes[(row0 + r) * full_sb + s_off ..][0..loc_sb]);
            }
            try stg.upload(0, c_tmp);
            try stg.upload(codes_bytes, s_tmp);
        }
        const words = try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * (k_loc / 2));
        const tiles = try x.w.alloc(x.d, cuda.modelopt.padded(n_loc) * (k_loc / 16));
        try x.k.pack.fp4Lane(x.s, stg.ptr, stg.ptr + codes_bytes, words, tiles, n_loc, k_loc);
        try x.s.synchronize();
        return .{ .nvfp4 = cuda.nvfp4.weight(words, tiles, g, n_loc, k_loc) };
    }
};

/// Load one unsharded linear weight (ModelOpt NVFP4 if `<name>.weight_scale` exists, else BF16).
pub fn loadProj(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
) !Proj {
    return loadProjSharded(gpa, d, s, k, ck, stage, name, n, k_in, .full, 0, 1, buffers, total_bytes);
}

/// Load one sharded linear weight (ModelOpt NVFP4 if weight_scale exists, else BF16).
pub fn loadProjSharded(
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: *DeviceBuffer,
    name: []const u8,
    n: usize,
    k_in: usize,
    kind: ShardKind,
    rank: usize,
    world: usize,
    buffers: *std.ArrayList(DeviceBuffer),
    total_bytes: *usize,
) !Proj {
    var w: Weights = .{ .gpa = gpa, .config = undefined, .buffers = buffers.*, .bytes = total_bytes.* };
    errdefer {
        buffers.* = w.buffers;
        total_bytes.* = w.bytes;
    }
    var sb: [160]u8 = undefined;
    const is_nvfp4 = ck.has(try std.fmt.bufPrint(&sb, "{s}.weight_scale", .{name}));
    var ctx: Ctx = .{ .w = &w, .d = d, .s = s, .k = k, .ck = ck, .stage = stage.*, .nvfp4 = is_nvfp4 };
    const out = try ctx.projSharded(name, n, k_in, kind, rank, world, stage);
    buffers.* = w.buffers;
    total_bytes.* = w.bytes;
    return out;
}

pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, max_layers: ?usize) !Weights {
    return loadSharded(gpa, io, d, s, k, dir, max_layers, 0, 1);
}

pub fn loadSharded(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, max_layers: ?usize, rank: usize, world: usize) !Weights {
    const cfg = try c.Config.read(gpa, io, dir);
    const kv_heads_loc: usize = if (world == 1) c.kv_heads else 1;
    var w: Weights = .{
        .gpa = gpa,
        .config = cfg,
        .rank = rank,
        .world = world,
        .q_heads = c.query_heads / world,
        .kv_heads = kv_heads_loc,
        .q_width = (c.query_heads / world) * c.head_dim,
        .kv_width = kv_heads_loc * c.head_dim,
        .inter = c.intermediate / world,
        .vocab_local = c.vocab / world,
    };
    errdefer w.deinit();
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();

    const pre = if (cfg.text_prefix) "model.language_model." else "model.";
    const nvfp4 = cfg.scheme == .nvfp4;
    if (!@import("builtin").is_test) {
        if (nvfp4) {
            std.log.info("Muse Glimmer 1.5 NVFP4 on CUDA: W4A16 weight-only on BF16 activations (vision tower skipped)", .{});
        } else {
            std.log.info("Muse Glimmer 1.5 BF16 on CUDA (vision tower skipped)", .{});
        }
    }

    var stage = try DeviceBuffer.alloc(d, stage_bytes);
    defer stage.free();
    var x: Ctx = .{ .w = &w, .d = d, .s = s, .k = k, .ck = &ck, .stage = stage, .nvfp4 = nvfp4 };
    var b1: [256]u8 = undefined;

    // 1. Embeddings
    if (nvfp4) {
        const ec = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .u8, &.{ c.vocab, c.hidden / 2 });
        const es = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale", .{pre}), .f8_e4m3, &.{ c.vocab, c.hidden / 16 });
        const s2 = try scalar(&ck, try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight_scale_2", .{pre}));
        w.embed_nvfp4 = .{
            .codes = try w.upload(d, ec.bytes),
            .scales = try w.upload(d, es.bytes),
            .scale2 = s2,
        };
    } else {
        const eb = try ck.expect(try std.fmt.bufPrint(&b1, "{s}embed_tokens.weight", .{pre}), .bf16, &.{ c.vocab, c.hidden });
        w.embed_bf16 = try w.upload(d, eb.bytes);
    }

    // 2. lm_head (row-sharded across TP ranks; temporary staging buffer freed immediately after packing)
    {
        const head_stage_bytes: usize = if (nvfp4) w.vocab_local * (c.hidden / 2 + c.hidden / 16) + 4096 else w.vocab_local * c.hidden * 2 + 4096;
        var head_stage = try DeviceBuffer.alloc(d, head_stage_bytes);
        defer head_stage.free();
        w.head = try x.projSharded("lm_head", c.vocab, c.hidden, if (world > 1) .row else .full, rank, world, &head_stage);
    }

    // 3. Final norm (standard RMSNorm * output_multiplier) and QK norm scales [qk_scale_factor x 128, 1.0 x 128]
    w.final_norm_scaled = try x.bf16NormF32(try std.fmt.bufPrint(&b1, "{s}norm.weight", .{pre}), false, cfg.output_multiplier);
    var qkn: [2 * c.head_dim]f32 = undefined;
    @memset(qkn[0..c.head_dim], cfg.qk_scale_factor);
    @memset(qkn[c.head_dim..], 1.0);
    w.qk_norms = try w.upload(d, std.mem.sliceAsBytes(&qkn));

    // 4. Decoder layers
    const n = @min(max_layers orelse c.layers, c.layers);
    w.layers = try gpa.alloc(Layer, n);
    for (0..n) |i| {
        const lp = try std.fmt.bufPrint(&b1, "{s}layers.{d}.", .{ pre, i });
        var b2: [256]u8 = undefined;
        w.layers[i] = .{
            .sliding = !c.isFull(i),
            .input_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}input_layernorm.weight", .{lp}), true, 1.0),
            .post_attn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}post_attention_layernorm.weight", .{lp}), true, 1.0),
            .pre_ffn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}pre_feedforward_layernorm.weight", .{lp}), true, 1.0),
            .post_ffn_norm = try x.bf16NormF32(try std.fmt.bufPrint(&b2, "{s}post_feedforward_layernorm.weight", .{lp}), true, 1.0),
            .q = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}self_attn.q_proj", .{lp}), c.q_width, c.hidden, if (world > 1) .row else .full, rank, world, &x.stage),
            .k = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}self_attn.k_proj", .{lp}), c.kv_width, c.hidden, .kv_rep, rank, world, &x.stage),
            .v = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}self_attn.v_proj", .{lp}), c.kv_width, c.hidden, .kv_rep, rank, world, &x.stage),
            .gate = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}self_attn.gate_proj", .{lp}), c.q_width, c.hidden, if (world > 1) .row else .full, rank, world, &x.stage),
            .o = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}self_attn.o_proj", .{lp}), c.hidden, c.q_width, if (world > 1) .col else .full, rank, world, &x.stage),
            .mlp_gate = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}mlp.gate_proj", .{lp}), c.intermediate, c.hidden, if (world > 1) .row else .full, rank, world, &x.stage),
            .mlp_up = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}mlp.up_proj", .{lp}), c.intermediate, c.hidden, if (world > 1) .row else .full, rank, world, &x.stage),
            .mlp_down = try x.projSharded(try std.fmt.bufPrint(&b2, "{s}mlp.down_proj", .{lp}), c.hidden, c.intermediate, if (world > 1) .col else .full, rank, world, &x.stage),
        };
    }
    return w;
}
