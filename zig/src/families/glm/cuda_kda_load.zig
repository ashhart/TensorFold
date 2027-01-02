//! KDA projection uploads, with fused EXL3 qkv or separate FITQ 2.0 cuts and the BF16 and MXFP8 paths.
const cuda = @import("cuda");
const formats = @import("cuda_formats.zig");
const projection = @import("cuda_proj.zig");
const kda_block = @import("cuda_kda_block.zig");
const mul1 = @import("cuda_mul1_load.zig");

/// weights.load's kda(i): [q | k | v | f_a | g_a | b], f_b/g_b by heads, o by columns, conv taps, A_log, dt_bias.
pub fn kda(L: anytype, i: u32) !kda_block.Layer {
    const c = &L.w.config;
    const h = L.w.share.kda;
    const dk = c.kda_dim;
    const all = c.kda_heads * dk;
    const has_mul1 = c.exl3_mul1;
    const fitq = @hasField(@TypeOf(L.*), "fitq") and L.fitq != null;
    const mx = !has_mul1 and (try L.get("layers.{d}.self_attn.q_proj.weight", .{i})).dtype == .f8_e4m3; // FP4-Local's q, k, v and o
    if (!has_mul1) inline for (.{ "q", "k", "v" }) |x| try L.format("layers.{d}.self_attn." ++ x ++ "_proj", .{i}, if (mx) .mxfp8 else .bf16);
    const hr: [2]usize = .{ h.lo * dk, h.hi * dk }; // the rank's heads' rows
    var qkv: ?cuda.qmmf.Weight = null; // [q | k | v] as one lane weight, then the stack's bf16 rest
    const qkv_mul1 = if (has_mul1 and !fitq) try mul1.single(L, "layers.{d}.self_attn.qkv_proj", .{i}, c.hidden, 3 * all) else null;
    const split_mul1: ?[3]cuda.exl3.Weight = if (has_mul1 and fitq) blk: {
        var ws: [3]cuda.exl3.Weight = undefined;
        inline for (.{ "q", "k", "v" }, 0..) |x, j| ws[j] = try mul1.cut(L, "layers.{d}.self_attn." ++ x ++ "_proj", .{i}, c.hidden, all, .{ .lo = 0, .hi = c.hidden }, .{ .lo = hr[0], .hi = hr[1] });
        break :blk ws;
    } else null;
    if (mx) {
        const parts = [_]formats.Part{ .{ .rel = "self_attn.q_proj", .rows = hr }, .{ .rel = "self_attn.k_proj", .rows = hr }, .{ .rel = "self_attn.v_proj", .rows = hr } };
        qkv = (try formats.cutProj(L, L.prefix, i, &parts, &.{.mxfp8}, "layers.{d}.kda.qkv")).mxfp8;
    } else if (!has_mul1) inline for (.{ "q", "k", "v" }) |x| try L.rows(try L.get("layers.{d}.self_attn." ++ x ++ "_proj.weight", .{i}), hr[0], hr[1], all, .bf16);
    inline for (.{ "f_a", "g_a" }) |x| try L.whole(try L.get("layers.{d}.self_attn." ++ x ++ "_proj.weight", .{i}), .bf16);
    try L.rows(try L.get("layers.{d}.self_attn.b_proj.weight", .{i}), h.lo, h.hi, c.kda_heads, .bf16);
    const proj: kda_block.In = if (split_mul1) |ws| .{ .exl3_split3 = .{ .q = ws[0], .k = ws[1], .v = ws[2], .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else if (qkv_mul1) |q| .{ .exl3_split = .{ .qkv = q, .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else if (qkv) |q| .{ .split = .{ .qkv = q, .rest = try L.put("layers.{d}.kda.rest", .{i}) } } else .{ .bf16 = try L.put("layers.{d}.kda.proj", .{i}) };
    try L.rows(try L.get("layers.{d}.self_attn.f_b_proj.weight", .{i}), h.lo * dk, h.hi * dk, all, .bf16);
    const fb = try L.put("layers.{d}.kda.fb", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.g_b_proj.weight", .{i}), h.lo * dk, h.hi * dk, all, .bf16);
    const gb = try L.put("layers.{d}.kda.gb", .{i});
    if (has_mul1 and !fitq) try L.whole(try L.get("layers.{d}.self_attn.conv1d.weight", .{i}), .f32) else inline for (.{ "q", "k", "v" }) |x| try L.rows(try L.get("layers.{d}.self_attn." ++ x ++ "_conv1d.weight", .{i}), h.lo * dk, h.hi * dk, all, .f32);
    const conv = try L.put("layers.{d}.kda.conv", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.A_log", .{i}), h.lo, h.hi, c.kda_heads, .f32);
    const a_log = try L.put("layers.{d}.kda.a_log", .{i});
    try L.rows(try L.get("layers.{d}.self_attn.dt_bias", .{i}), h.lo * dk, h.hi * dk, all, .f32);
    const dt = try L.put("layers.{d}.kda.dt_bias", .{i});
    try L.whole(try L.get("layers.{d}.self_attn.o_norm.weight", .{i}), .bf16);
    const o_norm = try L.put("layers.{d}.kda.norm", .{i});
    const o: projection.Proj = if (has_mul1 and !fitq) .{ .exl3 = try mul1.single(L, "layers.{d}.self_attn.o_proj", .{i}, all, c.hidden) } else if (has_mul1 and fitq) .{ .exl3 = try mul1.cut(L, "layers.{d}.self_attn.o_proj", .{i}, all, c.hidden, .{ .lo = hr[0], .hi = hr[1] }, .{ .lo = 0, .hi = c.hidden }) } else try formats.cutProj(L, L.prefix, i, &.{.{ .rel = "self_attn.o_proj", .cols = hr }}, &.{ .bf16, .mxfp8 }, "layers.{d}.kda.o");
    return .{ .proj = proj, .fb = fb, .gb = gb, .o = o, .conv_w = conv, .a_log = a_log, .dt_bias = dt, .norm_w = o_norm, .eps = c.eps, .lower = c.lower_bound, .heads = h.len(), .dims = c.hidden };
}
