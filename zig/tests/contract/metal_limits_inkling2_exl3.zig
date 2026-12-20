//! Launch-to-shader resolver for Inkling 2 Mini EXL3 and native Block-FP8 Metal contract records.
const std = @import("std");
const limits = @import("contract").limits;
const src = @import("inkling2_exl3_metal");

pub const Resolved = struct { decl: limits.MetalLaunch, function: []const u8, here: []const u8, pre_m5: []const u8 };

const units_all_defs =
    "#define TF_INK_UNITS_V3 1\n" ++
    "#define TF_INK_EXL3_DECODE_SMALL_M 1\n" ++
    "#define TF_INK_EXL3_PREFILL_W6 1\n" ++
    "#define TF_INK_EXL3_PREFILL_2D 1\n" ++
    "#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n" ++
    "#define TF_INK_EXL3_PREFILL_EPI_FAST 1\n" ++
    "#define TF_INK_EXL3_PREFILL_EPI_VEC4 1\n" ++
    "#define TF_INK_EXL3_EPI_ZERO 1\n";

const pre_m5_defs =
    "#define TF_INK_EXL3_FUSE_SWIGLU_ROT 1\n" ++
    "#define TF_INK_EXL3_EPI_ZERO 1\n";

pub fn resolve(d: limits.MetalLaunch, fun: []const u8) Resolved {
    const body = sourceFor(d.name, fun);
    const pre_m5 = if (std.mem.startsWith(u8, d.name, "metal inkling2_exl3 prompt_base "))
        src.prompt_attention_pre_m5
    else
        body;
    return .{ .decl = d, .function = fun, .here = body, .pre_m5 = pre_m5 };
}

/// Built from the tensor-unit sources, which the experts loader and the DSpark drafter compile only with tensor units.
pub fn tensorOnly(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dspark_units ")) return true;
    if (!std.mem.startsWith(u8, name, "metal inkling2 exl3_units ")) return false;
    return !preM5Unit(name[std.mem.lastIndexOfScalar(u8, name, ' ').? + 1 ..]);
}

/// The exl3_units kernels taken from experts_exl3_pre_m5, which the loader builds on every GPU.
fn preM5Unit(fun: []const u8) bool {
    return std.mem.eql(u8, fun, "tf_exl3_matmul_route32") or
        std.mem.indexOf(u8, fun, "_pre_m5_") != null or
        std.mem.eql(u8, fun, "tf_exl3_units_compact") or
        std.mem.eql(u8, fun, "tf_exl3_units_swiglu") or
        std.mem.eql(u8, fun, "tf_exl3_units_combine") or
        std.mem.eql(u8, fun, "tf_exl3_units_swiglu_rot") or
        std.mem.endsWith(u8, fun, "_zero");
}

fn sourceFor(name: []const u8, fun: []const u8) []const u8 {
    if (std.mem.startsWith(u8, name, "metal inkling2 exl3_units ")) {
        if (std.mem.eql(u8, fun, "tf_exl3_matmul_route32")) return src.experts_exl3_pre_m5;
        if (preM5Unit(fun)) return pre_m5_defs ++ src.experts_exl3_pre_m5;
        return units_all_defs ++ src.experts_exl3_units;
    }
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention_base ")) return src.attention;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention_gqa3 ")) return src.attention_gqa3;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention_gqa3_v2 ")) return src.attention_gqa3_v2;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention_gqa3_v2_direct ")) return src.attention_gqa3_v2_direct;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 attention_prep_fuse ")) return src.attention_prep_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 tree_attention ")) return src.tree_attention;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt_base ")) return src.prompt_attention;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt_m5u ")) return src.prompt_attention_m5u;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt_w4 ")) return src.prompt_attention_w4;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prompt_nax ")) return src.prompt_attention_nax;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prefill_conv_fast ")) return src.prefill_conv_fast;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prefill_conv_res_fuse ")) return src.prefill_conv_res_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 prefill_one_tg ")) return src.prefill_one_tg;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 router_prefill ")) return src.router_prefill;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue_base ")) return src.glue;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue_norm ")) return src.glue_norm;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 glue_kv_conv ")) return src.glue_kv_conv;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 small_fuse_post ")) return src.small_fuse_post;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 decode_loop_w8 ")) return src.decode_loop_w8;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 decode_aux_w9 ")) return src.decode_aux_w9;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 decode_tree_post_w10 ")) return src.decode_tree_post_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 decode_gnr_w10 ")) return src.decode_gnr_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 decode_prep_w10 ")) return src.decode_prep_w10;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 fp8_nax ")) return src.fp8_matmul_nax;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 fp8 ")) return src.fp8_matmul;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_base ")) return src.experts;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_units ")) return src.experts_units;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_exl3 ")) return src.experts_exl3;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_load_sort ")) return src.experts_exl3_load_sort;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_group_w7 ")) return src.experts_exl3_group_w7;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 experts_sorted_io ")) return src.experts_exl3_sorted_io;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dense_units ")) return src.dense_units;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dense_fuse ")) return src.dense_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 loop_base ")) return src.loop;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 loop_vec4 ")) return src.loop_vec4;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 runtime ")) return src.runtime;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 tree_ops ")) return src.tree_ops;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2_base ")) return src.inkling2_dflash2;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2_fuse ")) return src.dflash2_fuse;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2_attn_fast ")) return src.dflash2_attn_fast;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2_q4_wide ")) return src.dflash2_q4_wide;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dflash2_q4_fast ")) return src.dflash2_q4_fast;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dspark_base ")) return src.inkling2_dspark;
    if (std.mem.startsWith(u8, name, "metal inkling2_exl3 dspark_units ")) return src.inkling2_dspark_units;
    unreachable;
}

pub fn tryResolve(comptime Target: type, d: limits.MetalLaunch, fun: []const u8, assemble: bool) ?Target {
    if (!std.mem.startsWith(u8, d.name, "metal inkling2_exl3 ") and !std.mem.startsWith(u8, d.name, "metal inkling2 exl3_units "))
        return null;
    if (!assemble) return @as(Target, undefined);
    const r = resolve(d, fun);
    return .{ .decl = r.decl, .function = r.function, .here = r.here, .pre_m5 = r.pre_m5 };
}
