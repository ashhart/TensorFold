//! Resource probes compile the real specializations at admitted upper shapes, without substitute shader bodies.
const std = @import("std");
pub fn source(a: std.mem.Allocator, label: []const u8) ![]u8 {
    return sourceWith(@import("flashnext_sources"), a, label);
}
pub fn sourceWith(comptime sources: type, a: std.mem.Allocator, label: []const u8) ![]u8 {
    var control: @import("qsa_control_source.zig").Control = .production;
    for ([_][]const u8{ "bad_nan", "bad_repeat", "bad_tail", "bad_sums" }, 1..) |word, i| {
        if (std.mem.indexOf(u8, label, word) != null) control = @fromBackingInt(@intCast(i));
    }
    if (std.mem.startsWith(u8, label, "qwen4-native exlr8 ")) return a.dupe(u8, @import("metal_exlr8.zig").jobs_source);
    if (std.mem.startsWith(u8, label, "qwen4-native bf16 ")) return a.dupe(u8, @import("metal_bf16.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native nax bf16 ")) return a.dupe(u8, @import("metal_bf16.zig").nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native q8 ")) return a.dupe(u8, @import("metal_q8.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native dflash2 q8 ")) return a.dupe(u8, @import("metal_dflash2_nax.zig").q8_source);
    if (std.mem.startsWith(u8, label, "qwen4-native dflash2 q6 ") or std.mem.startsWith(u8, label, "qwen4-native dflash2 nax ")) return a.dupe(u8, @import("metal_dflash2_nax.zig").q6_nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native gdn-fast ")) return a.dupe(u8, @import("metal_gdn.zig").fast_source);
    if (std.mem.startsWith(u8, label, "qwen4-native ple-batch ")) {
        var p: @import("config.zig").Problem = .{};
        var c = try @import("config.zig").parse(a, @embedFile("fixtures/native-dense.json"), &p);
        defer c.deinit();
        c.hidden = 5120;
        c.streams = 8;
        return @import("metal_ple.zig").batchSource(a, &c);
    }
    if (std.mem.startsWith(u8, label, "qwen4-native qsa-batch ")) {
        return @import("metal_attention_batch.zig").sourceWith(sources, a, .{ .heads = 24, .kv = 2, .rotary = 64, .index_heads = 4, .index_dim = 128, .ratio = 4, .top = 512 });
    }
    if (std.mem.startsWith(u8, label, "qwen4-native nax gdn ")) return a.dupe(u8, @import("metal_gdn.zig").chunk_nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native nax qsa ")) return a.dupe(u8, @import("metal_attention.zig").flash_nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native exl3 ")) return a.dupe(u8, @import("metal_exl3_nax.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native exl3-bucket ")) return a.dupe(u8, @import("metal_exl3_nax.zig").nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native nax exl3 ")) return a.dupe(u8, @import("metal_exl3_nax.zig").nax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native exl3-router-fused ")) return a.dupe(u8, @import("metal_fused_router.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native lm-head-argmax-p2 ")) return a.dupe(u8, @import("metal_lm_head_argmax.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native nax hc-i8 ")) return a.dupe(u8, @import("metal_hc32_prefill.zig").nax_i8_source);
    if (std.mem.startsWith(u8, label, "qwen4-native nax exl3-i8 ")) return a.dupe(u8, @import("metal_int8_prefill.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native draw ")) return a.dupe(u8, @import("metal_draw.zig").fast_argmax_source);
    if (std.mem.startsWith(u8, label, "qwen4-native mtp-chain ")) return a.dupe(u8, @import("metal_mtp_chain.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native qsa-splitk ")) return a.dupe(u8, @import("metal_qsa_splitk.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native sf-moe ")) return a.dupe(u8, @import("metal_safetensors_moe_kernels.zig").source);
    if (std.mem.startsWith(u8, label, "qwen4-native moe ")) return moe(a, @backingInt(control));
    if (std.mem.startsWith(u8, label, "qwen4-native nvfp4 ")) return @import("metal_nvfp4_experts.zig").source(a);
    const tfq6 = @import("metal_tfq6_sources.zig");
    if (std.mem.startsWith(u8, label, "qwen4-native group ")) return if (control == .production) a.dupe(u8, tfq6.group_source) else moeGroup(a, @backingInt(control));
    if (std.mem.startsWith(u8, label, "qwen4-native blocks ")) return if (control == .production) a.dupe(u8, tfq6.block_source) else error.UnknownQwen4Launch;
    if (std.mem.startsWith(u8, label, "qwen4-native qsa ") and std.mem.endsWith(u8, label, " qwen4_attn_prep_stage")) {
        const staged = try @import("metal_attention_stage.zig").sourceWith(sources, a, qsa_geometry);
        defer a.free(staged);
        return @import("qsa_control_source.zig").stageWith(sources, a, staged, control);
    }
    const text = try productionWith(sources, a, label);
    defer a.free(text);
    if (std.mem.startsWith(u8, label, "qwen4-native hc ")) return @import("hc_control_source.zig").sourceWith(sources, a, text, @fromBackingInt(@intCast(@backingInt(control))));
    if (std.mem.startsWith(u8, label, "qwen4-native gdn-")) return @import("gdn_control_source.zig").metalWith(sources, a, text, @fromBackingInt(@intCast(@backingInt(control))));
    if (std.mem.startsWith(u8, label, "qwen4-native ple ")) return @import("ple_control_source.zig").metalWith(sources, a, text, @fromBackingInt(@intCast(@backingInt(control))));
    const qsa = @import("qsa_control_source.zig");
    if (std.mem.indexOf(u8, label, "qwen4_idx_scores") != null) return qsa.scoresWith(sources, a, text, control);
    if (std.mem.indexOf(u8, label, "qwen4_idx_select") != null) return qsa.selectionWith(sources, a, text, control);
    if (std.mem.indexOf(u8, label, "qwen4_attn_parts") != null or std.mem.indexOf(u8, label, "qwen4_attn_merge") != null) return qsa.attentionWith(sources, a, text, control);
    return qsa.frontendWith(sources, a, text, control);
}
/// The language a label's runtime library compiles under when it is not MLX's: Experts.load's Metal 3.1 block library.
pub fn language(label: []const u8) ?[2]u32 {
    return if (std.mem.startsWith(u8, label, "qwen4-native blocks ")) .{ 3, 1 } else null;
}
const qsa_geometry: @import("cuda_attention.zig").Geometry = .{ .heads = 24, .kv = 4, .rotary = 64, .index_heads = 4, .index_dim = 128, .ratio = 4, .top = 512 };
fn production(a: std.mem.Allocator, label: []const u8) ![]u8 {
    return productionWith(@import("flashnext_sources"), a, label);
}
fn productionWith(comptime sources: type, a: std.mem.Allocator, label: []const u8) ![]u8 {
    if (std.mem.startsWith(u8, label, "qwen4-native hc ")) return @import("metal_hc.zig").sourceWith(sources, a, .{ .hidden = 5120, .streams = 8 });
    if (std.mem.startsWith(u8, label, "qwen4-native gdn-")) return sources.hybrid.Gdn.metal(a, @embedFile("../../../kernels/metal/decode/fn_gdn.metal"), @embedFile("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal"), 16, 48, std.mem.indexOf(u8, label, "gdn-sigmoid ") != null);
    if (std.mem.startsWith(u8, label, "qwen4-native qsa ")) return @import("metal_attention_source.zig").sourceWith(sources, a, .{ .heads = 24, .kv = 4, .rotary = 64, .index_heads = 4, .index_dim = 128, .ratio = 4, .top = 512 });
    if (std.mem.startsWith(u8, label, "qwen4-native ple ")) {
        var p: @import("config.zig").Problem = .{};
        var c = try @import("config.zig").parse(a, @embedFile("fixtures/native-dense.json"), &p);
        defer c.deinit();
        c.hidden = 5120;
        c.streams = 8;
        return @import("metal_ple.zig").sourceWith(sources, a, &c);
    }
    return error.UnknownQwen4Launch;
}

pub const moe_source = std.fmt.comptimePrint("#define Q4_MOE_TOP {d}\n", .{@import("moe_geometry.zig").top}) ++ @embedFile("moe_route.metal");
pub const exl3_moe_source = moe_source ++ @embedFile("exl3_mix.metal");
pub fn moe(a: std.mem.Allocator, fault: usize) ![]u8 {
    return std.fmt.allocPrint(a, "#define Q4_MOE_FAULT {d}\n{s}", .{ fault, exl3_moe_source });
}
/// The runtime one-threadgroup router library (metal_tfq6_sources.group_source) with a contract fault planted.
pub fn moeGroup(a: std.mem.Allocator, fault: usize) ![]u8 {
    return std.fmt.allocPrint(a, "#define Q4_MOE_FAULT {d}\n{s}", .{ fault, @import("metal_tfq6_sources.zig").group_source });
}

test "Qwen4 router group: the runtime library, its launch guard and q4_route's four planted faults" {
    const a = std.testing.allocator;
    const runtime = @import("metal_tfq6_sources.zig").group_source;
    for (0..5) |fault| {
        const text = try moeGroup(a, fault);
        defer a.free(text);
        try std.testing.expect(std.mem.endsWith(u8, text, runtime));
        try @import("metal_control.zig").audit(text);
    }
    const body = runtime[std.mem.indexOf(u8, runtime, "void q4_route_group(").?..std.mem.indexOf(u8, runtime, "void q4_check_keep(").?];
    for ([_][]const u8{ "groups.x != g.rows", "groups.y != 1u", "groups.z != 1u", "size.x != 1024u", "size.y != 1u", "size.z != 1u", "Q4_REPEAT_ARG" }) |guard|
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, guard));
    for ([_][]const u8{ "Q4_MOE_FAULT == 1", "Q4_MOE_FAULT == 2", "Q4_MOE_FAULT == 4" }) |fault|
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, body, fault));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, body, "Q4_MOE_FAULT != 3") + std.mem.count(u8, body, "Q4_MOE_FAULT == 3"));
}
