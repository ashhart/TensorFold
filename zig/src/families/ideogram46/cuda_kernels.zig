//! CUDA kernel launchers for Ideogram 4.6 dev (ideogram46.fatbin).
const std = @import("std");
const cuda = @import("cuda");
const diff = @import("diffusion_cuda");

pub const fa2_bf16_smem: u32 = 80 * 1024;
pub const fa2_bf16_w8_smem: u32 = 96 * 1024;

pub const Kernels = struct {
    mod: cuda.Module,
    rmsnorm_4608: cuda.Function,
    rmsnorm: cuda.Function,
    silu: cuda.Function,
    swiglu: cuda.Function,
    residual_add: cuda.Function,
    add_bias: cuda.Function,
    scatter_tap: cuda.Function,
    embed_gather: cuda.Function,
    qwen3_qk_rope: cuda.Function,
    prepare_cond_bias: cuda.Function,
    combine_step_input: cuda.Function,
    build_mrope: cuda.Function,
    t_sinusoidal: cuda.Function,
    mod_tanh: cuda.Function,
    mod_rmsnorm: cuda.Function,
    sandwich_add_mod_rmsnorm: cuda.Function,
    final_norm_mod: cuda.Function,
    qk_mrope_d256: cuda.Function,
    fa2_bf16_d256_w4: cuda.Function,
    fa2_bf16_d256_w8: cuda.Function,
    pack_z_bf16: cuda.Function,
    slice_v_euler_f32: cuda.Function,
    f32_to_bf16: cuda.Function,

    pub fn load(d: *const cuda.Driver) !Kernels {
        if (!diff.images.available) return error.BuiltWithoutKernels;
        var mod = try cuda.Module.load(d, diff.images.ideogram46);
        errdefer mod.unload();
        const fa2 = try mod.function("tf_id46_fa2_bf16_d256_w4");
        try fa2.allowDynamicShared(fa2_bf16_smem);
        const fa2_w8 = try mod.function("tf_id46_fa2_bf16_d256_w8");
        try fa2_w8.allowDynamicShared(fa2_bf16_w8_smem);
        return .{
            .mod = mod,
            .rmsnorm_4608 = try mod.function("tf_id46_rmsnorm_4608"),
            .rmsnorm = try mod.function("tf_id46_rmsnorm"),
            .silu = try mod.function("tf_id46_silu"),
            .swiglu = try mod.function("tf_id46_swiglu"),
            .residual_add = try mod.function("tf_id46_residual_add"),
            .add_bias = try mod.function("tf_id46_add_bias"),
            .scatter_tap = try mod.function("tf_id46_scatter_tap"),
            .embed_gather = try mod.function("tf_id46_embed_gather"),
            .qwen3_qk_rope = try mod.function("tf_id46_qwen3_qk_rope"),
            .prepare_cond_bias = try mod.function("tf_id46_prepare_cond_bias"),
            .combine_step_input = try mod.function("tf_id46_combine_step_input"),
            .build_mrope = try mod.function("tf_id46_build_mrope"),
            .t_sinusoidal = try mod.function("tf_id46_t_sinusoidal"),
            .mod_tanh = try mod.function("tf_id46_mod_tanh"),
            .mod_rmsnorm = try mod.function("tf_id46_mod_rmsnorm"),
            .sandwich_add_mod_rmsnorm = try mod.function("tf_id46_sandwich_add_mod_rmsnorm"),
            .final_norm_mod = try mod.function("tf_id46_final_norm_mod"),
            .qk_mrope_d256 = try mod.function("tf_id46_qk_mrope_d256"),
            .fa2_bf16_d256_w4 = fa2,
            .fa2_bf16_d256_w8 = fa2_w8,
            .pack_z_bf16 = try mod.function("tf_id46_pack_z_bf16"),
            .slice_v_euler_f32 = try mod.function("tf_id46_slice_v_euler_f32"),
            .f32_to_bf16 = try mod.function("tf_id46_f32_to_bf16"),
        };
    }

    pub fn unload(k: *Kernels) void {
        k.mod.unload();
    }
};

fn int(v: usize) c_int {
    return @intCast(v);
}

fn ceil(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

fn go(f: cuda.Function, s: cuda.Stream, grid: cuda.launch.Dim3, block_x: u32, args: *cuda.Args) !void {
    try cuda.launch.launch(f, .{ .grid = grid, .block = .{ .x = block_x } }, s, args);
}

pub fn rmsnorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, y: u64, rows: usize, width: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, y }) |p| a.add(p);
    if (width == 4608) {
        a.add(eps);
        try go(k.rmsnorm_4608, s, .{ .x = @intCast(rows) }, 288, &a);
    } else {
        a.add(int(width));
        a.add(eps);
        try go(k.rmsnorm, s, .{ .x = @intCast(rows) }, 256, &a);
    }
}

pub fn silu(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    try go(k.silu, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn swiglu(k: *const Kernels, s: cuda.Stream, w13: u64, out: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(w13);
    a.add(out);
    a.add(int(width));
    a.add(int(rows));
    try go(k.swiglu, s, .{ .x = @intCast(rows), .y = ceil(width / 8, 256) }, 256, &a);
}

pub fn residualAdd(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(x);
    a.add(y);
    a.add(@as(i64, @intCast(count)));
    try go(k.residual_add, s, .{ .x = ceil(count, 256) }, 256, &a);
}

pub fn addBias(k: *const Kernels, s: cuda.Stream, b: u64, y: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    a.add(b);
    a.add(y);
    a.add(int(rows));
    a.add(int(width));
    try go(k.add_bias, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, &a);
}

pub fn embedGather(k: *const Kernels, s: cuda.Stream, ids: u64, emb: u64, y: u64, rows: usize, width: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ ids, emb, y }) |p| a.add(p);
    a.add(int(width));
    a.add(int(rows));
    try go(k.embed_gather, s, .{ .x = @intCast(rows), .y = ceil(width, 256) }, 256, &a);
}

pub fn scatterTap(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, rows: usize, hidden: usize, num_taps: usize, tap_idx: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    for ([_]usize{ rows, hidden, num_taps, tap_idx }) |n| a.add(int(n));
    try go(k.scatter_tap, s, .{ .x = @intCast(rows), .y = ceil(hidden, 256) }, 256, &a);
}

pub fn qwen3QkRope(k: *const Kernels, s: cuda.Stream, qkv: u64, nq: u64, nk: u64, cs: u64, sn: u64, qout: u64, kout: u64, vout: u64, rows: usize, h_q: usize, h_kv: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ qkv, nq, nk, cs, sn, qout, kout, vout }) |p| a.add(p);
    for ([_]usize{ rows, h_q, h_kv }) |n| a.add(int(n));
    a.add(eps);
    try go(k.qwen3_qk_rope, s, .{ .x = @intCast(rows), .y = ceil(h_q + 2 * h_kv, 8) }, 256, &a);
}

pub fn prepareCondBias(k: *const Kernels, s: cuda.Stream, llm_proj: u64, ref_proj: u64, img_ind: u64, ref_ind: u64, indicator: u64, cond_bias: u64, cond_len: usize, L: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ llm_proj, ref_proj, img_ind, ref_ind, indicator, cond_bias }) |p| a.add(p);
    a.add(int(cond_len));
    a.add(int(L));
    try go(k.prepare_cond_bias, s, .{ .x = @intCast(L) }, 288, &a);
}

pub fn combineStepInput(k: *const Kernels, s: cuda.Stream, xproj: u64, cond_bias: u64, h_out: u64, cond_len: usize, rows: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ xproj, cond_bias, h_out }) |p| a.add(p);
    a.add(int(cond_len));
    a.add(int(rows));
    try go(k.combine_step_input, s, .{ .x = @intCast(rows) }, 288, &a);
}

pub fn buildMrope(k: *const Kernels, s: cuda.Stream, pos_ids: u64, inv_freq: u64, cos_out: u64, sin_out: u64, L: usize) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ pos_ids, inv_freq, cos_out, sin_out }) |p| a.add(p);
    a.add(int(L));
    try go(k.build_mrope, s, .{ .x = @intCast(L) }, 128, &a);
}

pub fn tSinusoidal(k: *const Kernels, s: cuda.Stream, t_scalar: f32, out: u64) !void {
    var a: cuda.Args = .{};
    a.add(t_scalar);
    a.add(out);
    try go(k.t_sinusoidal, s, .{ .x = 9 }, 256, &a);
}

pub fn modTanh(k: *const Kernels, s: cuda.Stream, mod: u64) !void {
    var a: cuda.Args = .{};
    a.add(mod);
    try go(k.mod_tanh, s, .{ .x = ceil(4608, 256) }, 256, &a);
}

pub fn modRmsnorm(k: *const Kernels, s: cuda.Stream, x: u64, w: u64, sc: u64, y: u64, rows: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, w, sc, y }) |p| a.add(p);
    a.add(eps);
    try go(k.mod_rmsnorm, s, .{ .x = @intCast(rows) }, 288, &a);
}

pub fn sandwichAddModRmsnorm(k: *const Kernels, s: cuda.Stream, x: u64, y: u64, w2: u64, g: u64, wnext: u64, snext: u64, out: u64, rows: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, y, w2, g, wnext, snext, out }) |p| a.add(p);
    a.add(eps);
    try go(k.sandwich_add_mod_rmsnorm, s, .{ .x = @intCast(rows) }, 288, &a);
}

pub fn finalNormMod(k: *const Kernels, s: cuda.Stream, x: u64, sc: u64, out: u64, rows: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ x, sc, out }) |p| a.add(p);
    a.add(eps);
    try go(k.final_norm_mod, s, .{ .x = @intCast(rows) }, 288, &a);
}

pub fn qkMropeD256(k: *const Kernels, s: cuda.Stream, qkv: u64, nq: u64, nk: u64, cs: u64, sn: u64, qout: u64, kout: u64, vout: u64, rows: usize, heads: usize, eps: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ qkv, nq, nk, cs, sn, qout, kout, vout }) |p| a.add(p);
    a.add(int(rows));
    a.add(int(heads));
    a.add(eps);
    try go(k.qk_mrope_d256, s, .{ .x = @intCast(rows), .y = ceil(heads, 8) }, 256, &a);
}

pub fn fa2Bf16D256W4(k: *const Kernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, L: usize, heads: usize, scale: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ q, kc, vc, out }) |p| a.add(p);
    a.add(int(L));
    a.add(int(heads));
    a.add(scale);
    try cuda.launch.launch(
        k.fa2_bf16_d256_w4,
        .{ .grid = .{ .x = ceil(L, 64), .y = @intCast(heads) }, .block = .{ .x = 128 }, .shared = fa2_bf16_smem },
        s,
        &a,
    );
}

pub fn fa2Bf16D256(k: *const Kernels, s: cuda.Stream, q: u64, kc: u64, vc: u64, out: u64, L: usize, heads: usize, scale: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ q, kc, vc, out }) |p| a.add(p);
    a.add(int(L));
    a.add(int(heads));
    a.add(scale);
    try cuda.launch.launch(
        k.fa2_bf16_d256_w8,
        .{ .grid = .{ .x = ceil(L, 128), .y = @intCast(heads) }, .block = .{ .x = 256 }, .shared = fa2_bf16_w8_smem },
        s,
        &a,
    );
}

pub fn packZBf16(k: *const Kernels, s: cuda.Stream, z_f32: u64, x_bf16: u64, cond_len: usize, L: usize) !void {
    var a: cuda.Args = .{};
    a.add(z_f32);
    a.add(x_bf16);
    a.add(int(cond_len));
    a.add(int(L));
    try go(k.pack_z_bf16, s, .{ .x = @intCast(L) }, 128, &a);
}

pub fn sliceVEulerF32(k: *const Kernels, s: cuda.Stream, final_out: u64, v_out: u64, z_f32: u64, cond_len: usize, n_tok: usize, delta: f32) !void {
    var a: cuda.Args = .{};
    for ([_]u64{ final_out, v_out, z_f32 }) |p| a.add(p);
    a.add(int(cond_len));
    a.add(int(n_tok));
    a.add(delta);
    try go(k.slice_v_euler_f32, s, .{ .x = @intCast(n_tok) }, 128, &a);
}

pub fn f32ToBf16(k: *const Kernels, s: cuda.Stream, src: u64, dst: u64, count: usize) !void {
    var a: cuda.Args = .{};
    a.add(src);
    a.add(dst);
    a.add(@as(i64, @intCast(count)));
    try go(k.f32_to_bf16, s, .{ .x = ceil(count, 256) }, 256, &a);
}
