//! Count-checked, discriminating source edits for every Inkling 2 attention shader entry point.
const std = @import("std");
const contract = @import("contract");

pub const Which = enum {
    prep_sliding,
    prep_global,
    decode_sliding,
    decode_global,
    decode_global_long,
    decode_fast_sliding,
    decode_fast_global,
    decode_fast_cached_global,
    sliding_prompt,
    prompt_m5,
    prompt_m5_long,
    prompt_pre_m5,
    prompt_pre_m5_long,
    prompt_sliding_m5,
    prompt_sliding_pre_m5,
};
pub fn function(w: Which) []const u8 {
    return switch (w) {
        .prep_sliding, .prep_global => "tf_ink2_prep",
        .decode_sliding, .decode_global, .decode_global_long => "tf_ink2_attn_scalar",
        .decode_fast_sliding, .decode_fast_global => "tf_ink2_attn_decode_fast",
        .decode_fast_cached_global => "tf_ink2_attn_decode_fast_cached",
        .sliding_prompt => "tf_ink2_attn_sliding_prompt",
        .prompt_m5, .prompt_m5_long, .prompt_pre_m5, .prompt_pre_m5_long, .prompt_sliding_m5, .prompt_sliding_pre_m5 => "tf_ink2_attn_prompt",
    };
}
pub fn isPrompt(w: Which) bool {
    return w == .prompt_m5 or w == .prompt_m5_long or w == .prompt_pre_m5 or w == .prompt_pre_m5_long or isPromptSliding(w);
}
pub fn isPreM5(w: Which) bool {
    return w == .prompt_pre_m5 or w == .prompt_pre_m5_long or w == .prompt_sliding_pre_m5;
}
pub fn isPromptSliding(w: Which) bool {
    return w == .prompt_sliding_m5 or w == .prompt_sliding_pre_m5;
}
pub fn isSliding(w: Which) bool {
    return w == .prep_sliding or w == .decode_sliding or w == .decode_fast_sliding or w == .sliding_prompt;
}
pub fn isLong(w: Which) bool {
    return w == .decode_global_long or w == .prompt_m5_long or w == .prompt_pre_m5_long;
}
pub fn isAttention(w: Which) bool {
    return w == .decode_sliding or w == .decode_global or w == .decode_global_long or w == .decode_fast_sliding or w == .decode_fast_global or w == .decode_fast_cached_global or w == .sliding_prompt or isPrompt(w);
}

pub const Mutation = enum {
    none,
    prep_swap_kv,
    prep_tau_off,
    decode_rel_late,
    decode_late_bias,
    decode_fast_rel_late,
    decode_fast_late_bias,
    decode_fast_no_p_bf16,
    sliding_prompt_rel_late,
    sliding_prompt_late_bias,
    sliding_prompt_no_p_bf16,
    sliding_prompt_no_bias_bf16,
    sliding_prompt_no_window,
    merge_no_sink,
    prompt_rel_late,
    prompt_late_bias,
    prompt_pre_rel_late,
    prompt_pre_late_bias,
    prompt_wide_window,
    prompt_pre_wide_window,
    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => "",
            .prompt_wide_window => "control: metal inkling2 prompt m5 sliding window half as long tf_ink2_attn_prompt",
            .prompt_pre_wide_window => "control: metal inkling2 prompt pre-m5 sliding window half as long tf_ink2_attn_prompt",
            .prep_swap_kv => "control: metal inkling2 attention prep sliding with gated K/V inputs exchanged tf_ink2_prep",
            .prep_tau_off => "control: metal inkling2 attention global prep without tau tf_ink2_prep",
            .decode_rel_late => "control: metal inkling2 attention sliding relative projection one column late tf_ink2_attn_scalar",
            .decode_late_bias => "control: metal inkling2 attention sliding first key score boosted tf_ink2_attn_scalar",
            .decode_fast_rel_late => "control: metal inkling2 attention decode fast relative projection one column late tf_ink2_attn_decode_fast",
            .decode_fast_late_bias => "control: metal inkling2 attention decode fast first key score boosted tf_ink2_attn_decode_fast",
            .decode_fast_no_p_bf16 => "control: metal inkling2 attention decode fast without bf16 probability rounding tf_ink2_attn_decode_fast",
            .sliding_prompt_rel_late => "control: metal inkling2 attention sliding prompt relative projection one column late tf_ink2_attn_sliding_prompt",
            .sliding_prompt_late_bias => "control: metal inkling2 attention sliding prompt first key score boosted tf_ink2_attn_sliding_prompt",
            .sliding_prompt_no_p_bf16 => "control: metal inkling2 attention sliding prompt without bf16 probability rounding tf_ink2_attn_sliding_prompt",
            .sliding_prompt_no_bias_bf16 => "control: metal inkling2 attention sliding prompt without bf16 bias rounding tf_ink2_attn_sliding_prompt",
            .sliding_prompt_no_window => "control: metal inkling2 attention sliding prompt without sliding window tf_ink2_attn_sliding_prompt",
            .merge_no_sink => "control: metal inkling2 attention global merge without sink tf_ink2_merge",
            .prompt_rel_late => "control: metal inkling2 prompt m5 relative projection one column late tf_ink2_attn_prompt",
            .prompt_late_bias => "control: metal inkling2 prompt m5 first key bias boosted tf_ink2_attn_prompt",
            .prompt_pre_rel_late => "control: metal inkling2 prompt pre-m5 relative projection one column late tf_ink2_attn_prompt",
            .prompt_pre_late_bias => "control: metal inkling2 prompt pre-m5 first key bias boosted tf_ink2_attn_prompt",
        };
    }
    pub fn gate(m: Mutation) ?contract.gates.Gate {
        return if (m == .none) null else .shapes;
    }
    pub fn which(m: Mutation) Which {
        return switch (m) {
            .prompt_wide_window => .prompt_sliding_m5,
            .prompt_pre_wide_window => .prompt_sliding_pre_m5,
            .none => unreachable,
            .prep_swap_kv => .prep_sliding,
            .prep_tau_off => .prep_global,
            .decode_rel_late, .decode_late_bias => .decode_sliding,
            .decode_fast_rel_late, .decode_fast_late_bias, .decode_fast_no_p_bf16 => .decode_fast_sliding,
            .sliding_prompt_rel_late, .sliding_prompt_late_bias, .sliding_prompt_no_p_bf16, .sliding_prompt_no_bias_bf16, .sliding_prompt_no_window => .sliding_prompt,
            .merge_no_sink => .decode_global,
            .prompt_rel_late, .prompt_late_bias => .prompt_m5,
            .prompt_pre_rel_late, .prompt_pre_late_bias => .prompt_pre_m5,
        };
    }
    const Edit = struct { from: []const u8, to: []const u8 };
    fn edit(m: Mutation) Edit {
        return switch (m) {
            .prompt_wide_window, .prompt_pre_wide_window => .{
                .from = "(a.window == 0u || kp + a.window > pos);",
                .to = "(a.window == 0u || kp + a.window / 2u > pos);",
            },
            .none => unreachable,
            .prep_swap_kv => .{
                .from = "const device bfloat* src = (key ? k_raw : v_raw) + (size_t(row) * a.kv_heads + h) * D;",
                .to = "const device bfloat* src = (key ? v_raw : k_raw) + (size_t(row) * a.kv_heads + h) * D;",
            },
            .prep_tau_off => .{
                .from = "const float tau = a.global ? 1.0f + a.alpha * precise::log(max(float(pos + 1) / a.floor_pos, 1.0f)) : 1.0f;",
                .to = "const float tau = 1.0f;",
            },
            .decode_rel_late => .{
                .from = "acc_b += r_j * (need_bias ? float(proj[j * EXTENT + dist_safe]) : 0.0f);",
                .to = "acc_b += r_j * (need_bias ? float(proj[j * EXTENT + (dist_safe + 1) % EXTENT]) : 0.0f);",
            },
            .decode_late_bias => .{
                .from = "const float score = (dot_score * a.scale + bias) * LOG2E;",
                .to = "const float score = (dot_score * a.scale + bias + (kp == from ? 128.0f : 0.0f)) * LOG2E;",
            },
            .decode_fast_rel_late => .{
                .from = "df_b += simd_shuffle(r_lane, ushort(j)) * (need_b ? float(proj[j * EXTENT + d_safe]) : 0.0f);",
                .to = "df_b += simd_shuffle(r_lane, ushort(j)) * (need_b ? float(proj[j * EXTENT + (d_safe + 1) % EXTENT]) : 0.0f);",
            },
            .decode_fast_late_bias => .{
                .from = "const float df_sc = (tg_dot[t] * a.scale + tg_bias[t]) * LOG2E;",
                .to = "const float df_sc = (tg_dot[t] * a.scale + tg_bias[t] + ((k0 + t) == from ? 128.0f : 0.0f)) * LOG2E;",
            },
            .decode_fast_no_p_bf16 => .{
                .from = "const bfloat dp = bfloat(b0);",
                .to = "const float dp = b0;",
            },
            .sliding_prompt_rel_late => .{
                .from = "const float pv = need_bias ? float(proj[j * EXTENT + dist_safe]) : 0.0f;",
                .to = "const float pv = need_bias ? float(proj[j * EXTENT + (dist_safe + 1) % EXTENT]) : 0.0f;",
            },
            .sliding_prompt_late_bias => .{
                .from = "const float logit = (dot_score * scale + bias) * LOG2E;",
                .to = "const float logit = (dot_score * scale + bias + (kp == from ? 128.0f : 0.0f)) * LOG2E;",
            },
            .sliding_prompt_no_p_bf16 => .{
                .from = "const bfloat sp = bfloat(b0);",
                .to = "const float sp = b0;",
            },
            .sliding_prompt_no_bias_bf16 => .{
                .from = "bias_lane = need_bias ? float(bfloat(acc_bias)) : 0.0f;",
                .to = "bias_lane = need_bias ? acc_bias : 0.0f;",
            },
            .sliding_prompt_no_window => .{
                .from = "return window && pos + 1 > window ? pos + 1 - window : 0;",
                .to = "return 0;",
            },
            .merge_no_sink => .{
                .from = "const float sk = float(sink[rh]) * LOG2E, mf = max(mm, sk), a0 = precise::exp2(mm - mf);",
                .to = "const float sk = -INFINITY, mf = max(mm, sk), a0 = precise::exp2(mm - mf);",
            },
            .prompt_rel_late, .prompt_pre_rel_late => .{
                .from = "for (uint j = 0; j < REL; ++j) acc_b += r[j] * float(proj[j * EXTENT + distance]);",
                .to = "for (uint j = 0; j < REL; ++j) acc_b += r[j] * float(proj[j * EXTENT + (distance + 1) % EXTENT]);",
            },
            .prompt_late_bias, .prompt_pre_late_bias => .{
                .from = "score[f][e] = live ? (score[f][e] * a.scale + bias) * LOG2E : -INFINITY;",
                .to = "score[f][e] = live ? (score[f][e] * a.scale + bias + (kp == b_lo ? 128.0f : 0.0f)) * LOG2E : -INFINITY;",
            },
        };
    }
};

pub fn apply(a: std.mem.Allocator, text: []const u8, m: Mutation) ![]u8 {
    if (m == .none) return a.dupe(u8, text);
    const e = m.edit();
    // The original prompt controls mutate only their own entry, preserving the independent depth producer.
    const prompt = isPrompt(m.which());
    const first = if (prompt) std.mem.indexOf(u8, text, "kernel void tf_ink2_attn_prompt(") orelse return error.ControlEditMissing else 0;
    const end = if (prompt) std.mem.indexOfPos(u8, text, first, "struct InkPromptTreeArgs") orelse return error.ControlEditMissing else text.len;
    if (std.mem.count(u8, text[first..end], e.from) != 1) return error.ControlEditMissing;
    const body = try std.mem.replaceOwned(u8, a, text[first..end], e.from, e.to);
    defer a.free(body);
    return std.mem.concat(a, u8, &.{ text[0..first], body, text[end..] });
}

test "Inkling 2 attention controls each hit one live statement and cannot apply twice" {
    const a = std.testing.allocator;
    const sources = @import("inkling2_metal");
    for (std.enums.values(Mutation)) |m| {
        if (m == .none) continue;
        const w = m.which();
        const plain = if (isPrompt(w)) (if (isPreM5(w)) sources.prompt_attention_pre_m5 else sources.prompt_attention) else sources.attention;
        const edited = try apply(a, plain, m);
        defer a.free(edited);
        try std.testing.expect(std.mem.indexOf(u8, edited, m.edit().to) != null);
        if (isPrompt(w)) {
            const marker = "//! Parallel raw prompt states";
            const old_tail = std.mem.indexOf(u8, plain, marker).?;
            const new_tail = std.mem.indexOf(u8, edited, marker).?;
            try std.testing.expectEqualStrings(plain[old_tail..], edited[new_tail..]);
        }
        try std.testing.expectError(error.ControlEditMissing, apply(a, edited, m));
        try std.testing.expectEqual(contract.gates.Gate.shapes, m.gate().?);
    }
    const unchanged = try apply(a, sources.attention, .none);
    defer a.free(unchanged);
    try std.testing.expectEqualStrings(sources.attention, unchanged);
}

fn fp64Clip(src: []const f64, dst: []f64, threshold: f64) void {
    var ss: f64 = 0;
    for (src) |x| ss += x * x;
    const f = @min(threshold / (@sqrt(ss) + 1e-6), 1);
    for (dst, src) |*y, x| y.* = x * f;
}

fn fp64Rms(src: []const f64, dst: []f64) void {
    var ss: f64 = 0;
    for (src) |x| ss += x * x;
    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(src.len)) + 1e-6);
    for (dst, src) |*y, x| y.* = x * inv;
}

test "Inkling 2 gated FP64 prep exchanges only K/V" {
    const q = [4]f64{ 4, 0, 0, 0 };
    const rel = [4]f64{ 4, 0, 0, 0 };
    const k = [4]f64{ 4, 0, 0, 0 };
    const v = [4]f64{ 0, 3, 0, 0 };
    var q_base: [4]f64 = undefined;
    var q_swap: [4]f64 = undefined;
    var rel_base: [4]f64 = undefined;
    var rel_swap: [4]f64 = undefined;
    var k_base: [4]f64 = undefined;
    var k_swap: [4]f64 = undefined;
    var v_base: [4]f64 = undefined;
    var v_swap: [4]f64 = undefined;
    fp64Clip(&q, &q_base, 5);
    fp64Clip(&q, &q_swap, 5);
    fp64Clip(&rel, &rel_base, 5);
    fp64Clip(&rel, &rel_swap, 5);
    fp64Clip(&k, &k_base, 5);
    fp64Clip(&v, &k_swap, 5);
    fp64Rms(&v, &v_base);
    fp64Rms(&k, &v_swap);
    try std.testing.expectEqualSlices(f64, &q_base, &q_swap);
    try std.testing.expectEqualSlices(f64, &rel_base, &rel_swap);
    try std.testing.expectEqualSlices(f64, &.{ 4, 0, 0, 0 }, &k_base);
    try std.testing.expectEqualSlices(f64, &.{ 0, 3, 0, 0 }, &k_swap);
    const v_from_v = 3 * (1 / @sqrt(@as(f64, 9) / 4 + 1e-6));
    const v_from_k = 4 * (1 / @sqrt(@as(f64, 16) / 4 + 1e-6));
    try std.testing.expectEqualSlices(f64, &.{ 0, v_from_v, 0, 0 }, &v_base);
    try std.testing.expectEqualSlices(f64, &.{ v_from_k, 0, 0, 0 }, &v_swap);
}
