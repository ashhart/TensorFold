//! CUDA kernel wrappers for Qwen-Image-2.1 DiT (qwen_image.cu).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");

fn int(x: usize) c_int {
    return @intCast(x);
}

fn ceil(n: usize, d: usize) u32 {
    return @intCast((n + d - 1) / d);
}

pub const Kernels = struct {
    mod: cuda.Module,
    text_norm: cuda.Function,
    gelu_tanh: cuda.Function,
    silu: cuda.Function,
    mod_tanh: cuda.Function,
    mod_norm: cuda.Function,
    gate_add_mod_norm: cuda.Function,
    qk_rope: cuda.Function,
    gate_add: cuda.Function,
    swiglu: cuda.Function,
    img_transpose: cuda.Function,
    euler_step: cuda.Function,
    lora_add: cuda.Function,
    cast_f32_bf16: cuda.Function,
    embed_gather: cuda.Function,
    rmsnorm: cuda.Function,
    qwen3_qk_rope: cuda.Function,
    residual_add: cuda.Function,
    fa2_rect_w4: cuda.Function,
    fa2_rect_w8: cuda.Function,
    pattn_causal_128: cuda.Function,

    pub const fa2_shared_bytes: u32 = 48 * 1024;
    pub const pattn_shared_bytes: u32 = 8 * 32 * 16 * 16;

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!diff.images.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, diff.images.qwen_image);
        errdefer mod.unload();
        const w4 = try mod.function("tf_qi_fa2_rect_w4");
        const w8 = try mod.function("tf_qi_fa2_rect_w8");
        const pc = try mod.function("tf_qi_pattn_causal_128");
        try w4.allowDynamicShared(fa2_shared_bytes);
        try w8.allowDynamicShared(fa2_shared_bytes);
        try pc.allowDynamicShared(pattn_shared_bytes);
        return .{
            .mod = mod,
            .text_norm = try mod.function("tf_qi_text_norm"),
            .gelu_tanh = try mod.function("tf_qi_gelu_tanh"),
            .silu = try mod.function("tf_qi_silu"),
            .mod_tanh = try mod.function("tf_qi_mod_tanh"),
            .mod_norm = try mod.function("tf_qi_mod_norm"),
            .gate_add_mod_norm = try mod.function("tf_qi_gate_add_mod_norm"),
            .qk_rope = try mod.function("tf_qi_qk_rope"),
            .gate_add = try mod.function("tf_qi_gate_add"),
            .swiglu = try mod.function("tf_qi_swiglu"),
            .img_transpose = try mod.function("tf_qi_img_transpose"),
            .euler_step = try mod.function("tf_qi_euler_step"),
            .lora_add = try mod.function("tf_qi_lora_add"),
            .cast_f32_bf16 = try mod.function("tf_qi_cast_f32_bf16"),
            .embed_gather = try mod.function("tf_qi_embed_gather"),
            .rmsnorm = try mod.function("tf_qi_rmsnorm"),
            .qwen3_qk_rope = try mod.function("tf_qi_qwen3_qk_rope"),
            .residual_add = try mod.function("tf_qi_residual_add"),
            .fa2_rect_w4 = w4,
            .fa2_rect_w8 = w8,
            .pattn_causal_128 = pc,
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.launch.Dim3, threads: u32, a: *cuda.Args) !void {
    if (grid.x == 0 or grid.y == 0) return;
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = threads } }, s, a);
}

pub fn textNorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, y }) |p| a.add(p);
    a.add(int(width));
    a.add(eps);
    try go(k.text_norm, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn geluTanh(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    try go(k.gelu_tanh, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn silu(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    try go(k.silu, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn modTanh(k: *const Kernels, s: cuda.Stream, m: u64, width: usize, batches: usize) !void {
    var a: cuda.Args = .{};
    a.add(m);
    a.add(int(width));
    a.add(int(batches));
    try go(k.mod_tanh, s, .{ .x = ceil(width, 256) }, 256, &a);
}

pub fn modNorm(k: *const Kernels, s: cuda.Stream, x: u64, scale: u64, y: u64, rows: usize, width: usize, batch_rows: usize, mod_stride: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, scale, y }) |p| a.add(p);
    for ([_]usize{ width, batch_rows, mod_stride }) |n| a.add(int(n));
    a.add(eps);
    try go(k.mod_norm, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn qkRope(
    k: *const Kernels,
    s: cuda.Stream,
    qkv: u64,
    nq: u64,
    nk: u64,
    cs: u64,
    sn: u64,
    q_out: u64,
    kc0: u64,
    vc0: u64,
    kc1: u64,
    vc1: u64,
    rows: usize,
    batch_rows: usize,
    heads: usize,
    p0_0: usize,
    p0_1: usize,
    eps: f32,
) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ qkv, nq, nk, cs, sn, q_out, kc0, vc0, kc1, vc1 }) |p| a.add(p);
    for ([_]usize{ rows, batch_rows, heads, p0_0, p0_1 }) |n| a.add(int(n));
    a.add(eps);
    try go(k.qk_rope, s, .{ .x = @intCast(rows), .y = ceil(heads, 8) }, 256, &a);
}

pub fn gateAddModNorm(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, g: u64, scale: u64, out: u64, rows: usize, width: usize, batch_rows: usize, mod_stride: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, y, g, scale, out }) |p| a.add(p);
    for ([_]usize{ width, batch_rows, mod_stride }) |n| a.add(int(n));
    a.add(eps);
    try go(k.gate_add_mod_norm, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn gateAdd(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, g: u64, rows: usize, width: usize, batch_rows: usize, mod_stride: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, y, g }) |p| a.add(p);
    for ([_]usize{ width, rows, batch_rows, mod_stride }) |n| a.add(int(n));
    try go(k.gate_add, s, .{ .x = @intCast(rows), .y = ceil(width / 8, 256) }, 256, &a);
}

pub fn swiglu(k: *const Kernels, s: cuda.Stream, gu: u64, o: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ gu, o }) |p| a.add(p);
    a.add(int(width));
    a.add(int(rows));
    try go(k.swiglu, s, .{ .x = @intCast(rows), .y = ceil(width / 8, 256) }, 256, &a);
}

pub fn imgTranspose(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, n_tok: usize, batches: usize, dir: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    for ([_]usize{ n_tok, batches, dir }) |n| a.add(int(n));
    try go(k.img_transpose, s, .{ .x = ceil(batches * n_tok * 64, 256) }, 256, &a);
}

pub fn eulerStep(k: *const Kernels, s: cuda.Stream, x: u64, vc: u64, vu: u64, count: usize, cfg_scale: f32, dt: f32, has_uncond: bool) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, vc, vu }) |p| a.add(p);
    a.add(int(count));
    a.add(cfg_scale);
    a.add(dt);
    a.add(@as(c_int, @intFromBool(has_uncond)));
    try go(k.euler_step, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn loraAdd(k: *const Kernels, s: cuda.Stream, w: u64, delta_f32: u64, count: usize, scale: f32) !void {
    var a: cuda.Args = .{};
    a.add(w);
    a.add(delta_f32);
    a.add(@as(i64, @intCast(count)));
    a.add(scale);
    try go(k.lora_add, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn castF32Bf16(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(@as(i64, @intCast(count)));
    try go(k.cast_f32_bf16, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn embedGather(k: *const Kernels, s: cuda.Stream, ids: u64, emb: u64, y: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, emb, y }) |p| a.add(p);
    a.add(int(width));
    a.add(int(rows));
    try go(k.embed_gather, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, &a);
}

pub fn rmsnorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, y }) |p| a.add(p);
    a.add(int(width));
    a.add(eps);
    try go(k.rmsnorm, s, .{ .x = @intCast(rows) }, 256, &a);
}

pub fn qwen3QkRope(k: *const Kernels, s: cuda.Stream, qkv: u64, nq: u64, nk: u64, cs: u64, sn: u64, qout: u64, kout: u64, vout: u64, rows: usize, h_q: usize, h_kv: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ qkv, nq, nk, cs, sn, qout, kout, vout }) |p| a.add(p);
    for ([_]usize{ rows, h_q, h_kv }) |n| a.add(int(n));
    a.add(eps);
    try go(k.qwen3_qk_rope, s, .{ .x = @intCast(rows), .y = ceil(h_q + 2 * h_kv, 8) }, 256, &a);
}

pub fn residualAdd(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    try go(k.residual_add, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn runFa2Rect(k: *const Kernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, amax_u32: u64, p0: usize, w_tok: usize, h_heads: usize, scale: f32, use_w8: bool) !void {
    if (w_tok == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ q, kc, vc, out, amax_u32 }) |ptr| a.add(ptr);
    a.add(int(p0));
    a.add(int(w_tok));
    a.add(int(h_heads));
    a.add(scale);
    const br: usize = if (use_w8) 128 else 64;
    const threads: u32 = if (use_w8) 256 else 128;
    try cuda.launch.launch(
        if (use_w8) k.fa2_rect_w8 else k.fa2_rect_w4,
        .{ .grid = .{ .x = ceil(w_tok, br), .y = @intCast(h_heads) }, .block = .{ .x = threads }, .shared = Kernels.fa2_shared_bytes },
        s,
        &a,
    );
}

pub fn runPattnCausal(k: *const Kernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, w_tok: usize, h_heads: usize, scale: f32) !void {
    if (w_tok == 0) return;
    var a: cuda.Args = .{};
    for ([_]u64{ q, kc, vc, out }) |ptr| a.add(ptr);
    for ([_]usize{ p0, w_tok, h_heads, h_heads, 1 }) |n| a.add(int(n));
    a.add(scale);
    a.add(@as(u64, 0));
    a.add(@as(i64, 0));
    try cuda.launch.launch(
        k.pattn_causal_128,
        .{ .grid = .{ .x = ceil(w_tok, 128), .y = @intCast(h_heads) }, .block = .{ .x = 256 }, .shared = Kernels.pattn_shared_bytes },
        s,
        &a,
    );
}
