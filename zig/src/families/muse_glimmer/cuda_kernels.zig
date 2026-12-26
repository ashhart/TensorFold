//! Muse-Glimmer-1.5-30B CUDA kernel module loader, launch shapes, and contract metadata.
const std = @import("std");
const cuda = @import("cuda");
const options = @import("mg_kernel_options");
const cfg_mod = @import("cuda_config.zig");
const Dtype = cfg_mod.Dtype;

fn Blob(comptime import_name: []const u8) type {
    return struct {
        pub const bytes align(16) = @embedFile(import_name).*;
    };
}

/// False in host-only builds (no nvcc or prebuilt Muse-Glimmer fatbins); embedded images are then empty.
pub const available = options.with_kernels;

/// Embedded fatbins for the Muse-Glimmer CUDA kernel units (`zig/build/muse_glimmer_cuda.zig`).
pub const images = struct {
    pub const ops: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_ops").bytes else &.{};
    pub const attn: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_attn").bytes else &.{};
    pub const q4: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_q4").bytes else &.{};
    pub const dflash2: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_dflash2").bytes else &.{};
    pub const vision: []const u8 = if (available) &Blob("mg_fatbin_muse_glimmer_vision").bytes else &.{};
};

pub const ops_threads: u32 = 256;
pub const post_norm_threads: u32 = 512;
pub const attn_threads: u32 = 128;
pub const attn_warps_per_block: u32 = attn_threads / 32;

pub const KernelSpec = struct {
    image: []const u8,
    symbol: [:0]const u8,
    threads: u32,
    min_sm: u32 = 80,
    max_sm: u32 = 121,
};

pub const contracts = [_]KernelSpec{
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_embed_lookup", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_rmsnorm", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_post_norm_residual", .threads = post_norm_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_rope_neox_kv_write", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_attn_gate_sigmoid", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_swiglu", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_logit_softcap", .threads = ops_threads },
    .{ .image = "muse_glimmer_ops", .symbol = "tf_mg_argmax_f32", .threads = ops_threads },
    .{ .image = "muse_glimmer_attn", .symbol = "tf_mg_gqa_decode_gated", .threads = attn_threads },
};

pub const Ops = struct {
    ops_mod: cuda.Module,
    attn_mod: cuda.Module,
    embed_lookup: cuda.Function,
    rmsnorm: cuda.Function,
    post_norm_residual: cuda.Function,
    rope_neox_kv_write: cuda.Function,
    attn_gate_sigmoid: cuda.Function,
    swiglu: cuda.Function,
    logit_softcap: cuda.Function,
    argmax_f32: cuda.Function,
    gqa_decode_gated: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Ops {
        if (!available) return error.BuiltWithoutKernels;
        return loadImages(d, images.ops, images.attn);
    }

    /// Load Muse-Glimmer CUDA modules from explicit images (used by production `load` and host fake-driver tests).
    pub fn loadImages(d: *const cuda.Driver, ops_image: []const u8, attn_image: []const u8) !Ops {
        var ops_mod = try cuda.Module.load(d, ops_image);
        errdefer ops_mod.unload();
        var attn_mod = try cuda.Module.load(d, attn_image);
        errdefer attn_mod.unload();
        return .{
            .ops_mod = ops_mod,
            .attn_mod = attn_mod,
            .embed_lookup = try ops_mod.function("tf_mg_embed_lookup"),
            .rmsnorm = try ops_mod.function("tf_mg_rmsnorm"),
            .post_norm_residual = try ops_mod.function("tf_mg_post_norm_residual"),
            .rope_neox_kv_write = try ops_mod.function("tf_mg_rope_neox_kv_write"),
            .attn_gate_sigmoid = try ops_mod.function("tf_mg_attn_gate_sigmoid"),
            .swiglu = try ops_mod.function("tf_mg_swiglu"),
            .logit_softcap = try ops_mod.function("tf_mg_logit_softcap"),
            .argmax_f32 = try ops_mod.function("tf_mg_argmax_f32"),
            .gqa_decode_gated = try attn_mod.function("tf_mg_gqa_decode_gated"),
        };
    }

    pub fn unload(o: *Ops) void {
        o.attn_mod.unload();
        o.ops_mod.unload();
    }

    pub fn launchEmbed(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        table: u64,
        ids: u64,
        out: u64,
        hidden: u32,
        vocab: u32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(table);
        a.add(ids);
        a.add(out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(@as(i32, @intCast(vocab)));
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.embed_lookup, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchRmsNorm(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        x: u64,
        x_is_f32: bool,
        w: u64,
        out: u64,
        hidden: u32,
        eps: f32,
        centered: bool,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(x);
        a.add(@as(i32, if (x_is_f32) 1 else 0));
        a.add(w);
        a.add(out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(eps);
        a.add(@as(i32, if (centered) 1 else 0));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.rmsnorm, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchCenteredRmsNorm(o: *const Ops, s: cuda.Stream, rows: u32, x: u64, x_is_f32: bool, w: u64, out: u64, hidden: u32, eps: f32, dtype: Dtype) !void {
        return o.launchRmsNorm(s, rows, x, x_is_f32, w, out, hidden, eps, true, dtype);
    }

    pub fn launchPlainRmsNorm(o: *const Ops, s: cuda.Stream, rows: u32, x: u64, x_is_f32: bool, w: u64, out: u64, hidden: u32, eps: f32, dtype: Dtype) !void {
        return o.launchRmsNorm(s, rows, x, x_is_f32, w, out, hidden, eps, false, dtype);
    }

    pub fn launchPostNormResidual(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        residual: u64,
        sublayer: u64,
        post_w: u64,
        next_w: u64,
        next_out: u64,
        hidden: u32,
        post_eps: f32,
        next_eps: f32,
        next_centered: bool,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(residual);
        a.add(sublayer);
        a.add(post_w);
        a.add(next_w);
        a.add(next_out);
        a.add(@as(i32, @intCast(hidden)));
        a.add(post_eps);
        a.add(next_eps);
        a.add(@as(i32, if (next_centered) 1 else 0));
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.post_norm_residual, .{ .grid = .{ .x = rows }, .block = .{ .x = post_norm_threads } }, s, &a);
    }

    pub fn launchRopeKvWrite(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        q_io: u64,
        k_in: u64,
        v_in: u64,
        k_cache: u64,
        v_cache: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        kv_slots: u64,
        ring_window: u32,
        rope_theta: f64,
        qk_scale: f32,
        eps: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q_io);
        a.add(k_in);
        a.add(v_in);
        a.add(k_cache);
        a.add(v_cache);
        a.add(positions);
        a.add(@as(i32, @intCast(q_heads)));
        a.add(@as(i32, @intCast(kv_heads)));
        a.add(@as(i32, @intCast(head_dim)));
        a.add(@as(i64, @intCast(kv_slots)));
        a.add(@as(i32, @intCast(ring_window)));
        a.add(rope_theta);
        a.add(qk_scale);
        a.add(eps);
        a.add(dtype.isFp16());
        try cuda.launch.launch(o.rope_neox_kv_write, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchAttnGateSigmoid(o: *const Ops, s: cuda.Stream, attn: u64, gate: u64, out: u64, count: u64, dtype: Dtype) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(attn);
        a.add(gate);
        a.add(out);
        a.add(@as(i64, @intCast(count)));
        a.add(dtype.isFp16());
        const blocks: u32 = @intCast((count + ops_threads - 1) / ops_threads);
        try cuda.launch.launch(o.attn_gate_sigmoid, .{ .grid = .{ .x = blocks }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchSwiglu(o: *const Ops, s: cuda.Stream, gate: u64, up: u64, out: u64, count: u64, dtype: Dtype) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(gate);
        a.add(up);
        a.add(out);
        a.add(@as(i64, @intCast(count)));
        a.add(dtype.isFp16());
        const blocks: u32 = @intCast((count + ops_threads - 1) / ops_threads);
        try cuda.launch.launch(o.swiglu, .{ .grid = .{ .x = blocks }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchLogitSoftcap(o: *const Ops, s: cuda.Stream, logits: u64, count: u64, output_multiplier: f32, softcap: f32) !void {
        if (count == 0) return;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(@as(i64, @intCast(count)));
        a.add(output_multiplier);
        a.add(softcap);
        const blocks: u32 = @intCast((count + ops_threads - 1) / ops_threads);
        try cuda.launch.launch(o.logit_softcap, .{ .grid = .{ .x = blocks }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchArgmaxF32(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        logits: u64,
        out_tokens: u64,
        out_nonfinite: u64,
        vocab: u32,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(logits);
        a.add(out_tokens);
        a.add(out_nonfinite);
        a.add(@as(i32, @intCast(vocab)));
        try cuda.launch.launch(o.argmax_f32, .{ .grid = .{ .x = rows }, .block = .{ .x = ops_threads } }, s, &a);
    }

    pub fn launchGqaDecodeGated(
        o: *const Ops,
        s: cuda.Stream,
        rows: u32,
        q: u64,
        k_cache: u64,
        v_cache: u64,
        gate: u64,
        out: u64,
        positions: u64,
        q_heads: u32,
        kv_heads: u32,
        kv_slots: u64,
        ring_window: u32,
        sm_scale: f32,
        dtype: Dtype,
    ) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        a.add(q);
        a.add(k_cache);
        a.add(v_cache);
        a.add(gate);
        a.add(out);
        a.add(positions);
        a.add(@as(i32, @intCast(q_heads)));
        a.add(@as(i32, @intCast(kv_heads)));
        a.add(@as(i64, @intCast(kv_slots)));
        a.add(@as(i32, @intCast(ring_window)));
        a.add(sm_scale);
        a.add(dtype.isFp16());
        const head_blocks = (q_heads + attn_warps_per_block - 1) / attn_warps_per_block;
        try cuda.launch.launch(o.gqa_decode_gated, .{ .grid = .{ .x = head_blocks, .y = rows }, .block = .{ .x = attn_threads } }, s, &a);
    }
};
