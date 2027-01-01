//! The source compiler check covers every runtime library and all generated operator controls.
const std = @import("std");
const cfg = @import("config.zig");
/// `std` is the language a runtime library compiles under when it is not MLX's (the build's default).
pub const Entry = struct { name: []const u8, text: []const u8, std: ?[]const u8 = null, precise: bool = false };
fn add(a: std.mem.Allocator, list: *std.ArrayList(Entry), name: []const u8, text: []const u8) !void {
    return addStd(a, list, name, text, null);
}
fn addStd(a: std.mem.Allocator, list: *std.ArrayList(Entry), name: []const u8, text: []const u8, language: ?[]const u8) !void {
    return addOptions(a, list, .{ .name = name, .text = text, .std = language });
}
fn addOptions(a: std.mem.Allocator, list: *std.ArrayList(Entry), entry: Entry) !void {
    try @import("metal_control.zig").audit(entry.text);
    for (list.items) |item| if (std.mem.eql(u8, item.text, entry.text) and std.mem.eql(u8, item.std orelse "", entry.std orelse "")) return;
    try list.append(a, entry);
}
/// The source compiler check's language and fp32 function flags for one entry, as its loader compiles it.
pub fn compilerFlags(entry: Entry, default_std: []const u8) struct { std: []const u8, functions: []const u8 } {
    const precise = entry.precise or std.mem.eql(u8, entry.name, "dflash2-scalar");
    return .{ .std = entry.std orelse default_std, .functions = if (precise) "-fmetal-math-fp32-functions=precise" else "-fmetal-math-fp32-functions=fast" };
}
pub fn generate(a: std.mem.Allocator) ![]const Entry {
    return generateWith(@import("flashnext_sources"), @import("core"), @import("core").replay_glue, a);
}
pub fn generateWith(comptime sources: type, comptime core: type, replay_glue: []const u8, a: std.mem.Allocator) ![]const Entry {
    var list: std.ArrayList(Entry) = .empty;
    try add(a, &list, "exlr8-core", @import("metal_exlr8.zig").source);
    try add(a, &list, "exlr8-jobs", @import("metal_exlr8.zig").jobs_source);
    try add(a, &list, "dflash2-scalar", @import("metal_dflash2_source.zig").text);
    try add(a, &list, "dflash2-q8", @import("metal_dflash2_nax.zig").q8_source);
    try add(a, &list, "dflash2-q6-nax", @import("metal_dflash2_nax.zig").q6_nax_source);
    try add(a, &list, "dflash2-shared-ops", @embedFile("../../../kernels/metal/core/draft_ops.metal"));
    try add(a, &list, "dflash2-shared-topk", @embedFile("../../../kernels/metal/core/bf16_topk.metal"));
    const empty = struct {};
    const projection = core.weight_only_metal_adapter(empty, empty);
    const wide = core.weight_only_wide.Adapter(empty, empty);
    const activation = core.hc_activation_metal_adapter(empty, empty);
    const pointwise = core.hc_pointwise_metal_adapter(empty, empty);
    const weight = @embedFile("../../../kernels/metal/core/weight_only.h");
    const act = @embedFile("../../../kernels/metal/core/hc_activation.h");
    for ([_]bool{ false, true }) |controls| {
        try add(a, &list, try std.fmt.allocPrint(a, "projection-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default, controls));
        // The TF_WO_* opt-in library, compiled only when a FAST parent is set.
        try add(a, &list, try std.fmt.allocPrint(a, "projection-wo-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.fast, controls));
        // TF_WO_SPLIT appends its own source to either library.
        try add(a, &list, try std.fmt.allocPrint(a, "projection-split-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.split, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-wo-split-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.fast ++ projection_text.split, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-mlx4-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.mlx4, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-mlx4-wo-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.mlx4 ++ projection_text.fast, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-mlx4-split-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.mlx4 ++ projection_text.split, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-mlx4-wo-split-{d}", .{@intFromBool(controls)}), try projection.source(a, weight, projection_text.default ++ projection_text.mlx4 ++ projection_text.fast ++ projection_text.split, controls));
        try add(a, &list, try std.fmt.allocPrint(a, "projection-wide-{d}", .{@intFromBool(controls)}), try wide.source(a, weight, @embedFile("../../../kernels/metal/core/weight_only_wide.h"), @embedFile("../../../kernels/metal/core/weight_only_wide.metal"), controls));
        try add(a, &list, try std.fmt.allocPrint(a, "activation-{d}", .{@intFromBool(controls)}), try activation.source(a, weight, act, @embedFile("../../../kernels/metal/core/hc_activation.metal"), controls));
        try add(a, &list, try std.fmt.allocPrint(a, "pointwise-{d}", .{@intFromBool(controls)}), try pointwise.source(a, weight, act, @embedFile("../../../kernels/metal/core/hc_pointwise.metal"), controls));
    }
    for (0..3) |i| try add(a, &list, try std.fmt.allocPrint(a, "draw-{d}", .{i}), try @import("metal_draw.zig").sourceWith(sources, a, i, replay_glue));
    try add(a, &list, "draw-penalty", @import("metal_draw.zig").penalty_source);
    try add(a, &list, "draw-coupled-verify", @import("metal_coupled_verify.zig").source);
    // TFP6 experts: NAX (MLX's language), the batched and block libraries under Metal 3.1, and both routers.
    const tfq6 = @import("metal_tfq6_sources.zig");
    try add(a, &list, "tfq6-nax", tfq6.source);
    try addStd(a, &list, "tfq6-metal31", tfq6.source, "metal3.1");
    try addStd(a, &list, "tfq6-blocks-metal31", tfq6.block_source, "metal3.1");
    try add(a, &list, "moe-route", @import("limits_sources.zig").moe_source);
    try add(a, &list, "moe-route-group", tfq6.group_source);
    const blocks = @import("metal_tfq6_block_controls.zig");
    for (std.enums.values(blocks.Control)) |control| try addStd(a, &list, try std.fmt.allocPrint(a, "tfq6-blocks-{t}-metal31", .{control}), try blocks.text(a, control), "metal3.1");
    const limits = @import("limits_sources.zig");
    for (std.enums.values(@import("moe_contract.zig").Control)) |control| try add(a, &list, try std.fmt.allocPrint(a, "moe-route-group-{t}", .{control}), try limits.moeGroup(a, @backingInt(control)));
    try add(a, &list, "loop4hc", @import("metal_loop4hc.zig").source());
    try add(a, &list, "hc-cascade", @import("metal_hc_cascade.zig").source());
    for (0..2) |geometry| {
        var problem: cfg.Problem = .{};
        var c = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &problem);
        defer c.deinit();
        if (geometry == 1) {
            c.hidden = 5120;
            c.streams = 8;
            c.heads = 24;
            c.kv_heads = 4;
            c.index_heads = 4;
            c.index_budget = 512;
            c.index_ratio = 4;
            c.key_heads = 16;
            c.value_heads = 48;
        }
        const hc = try @import("metal_hc.zig").sourceWith(sources, a, .{ .hidden = c.hidden, .streams = c.streams });
        const ple = try @import("metal_ple.zig").sourceWith(sources, a, &c);
        try add(a, &list, try std.fmt.allocPrint(a, "ple-batch-{d}", .{geometry}), try @import("metal_ple.zig").batchSource(a, &c));
        for (std.enums.values(@import("hc_control_source.zig").Control)) |control| try add(a, &list, try std.fmt.allocPrint(a, "hc-{d}-{t}", .{ geometry, control }), try @import("hc_control_source.zig").sourceWith(sources, a, hc, control));
        for (std.enums.values(@import("ple_control_source.zig").Control)) |control| try add(a, &list, try std.fmt.allocPrint(a, "ple-{d}-{t}", .{ geometry, control }), try @import("ple_control_source.zig").metalWith(sources, a, ple, control));
        for ([_]@import("cuda_gdn.zig").Gate{ .silu, .sigmoid }) |gate| {
            const gdn = try @import("metal_gdn.zig").sourceWith(sources, a, c.key_heads, c.value_heads, gate);
            for (std.enums.values(@import("gdn_control_source.zig").Control)) |control| try add(a, &list, try std.fmt.allocPrint(a, "gdn-{d}-{t}-{t}", .{ geometry, gate, control }), try @import("gdn_control_source.zig").metalWith(sources, a, gdn, control));
        }
        const qsa_g: @import("cuda_attention.zig").Geometry = .{ .heads = c.heads, .kv = c.kv_heads, .rotary = c.rotary, .index_heads = c.index_heads, .index_dim = c.index_dim, .ratio = c.index_ratio, .top = c.index_budget };
        const qsa = try @import("metal_attention_source.zig").sourceWith(sources, a, qsa_g);
        try add(a, &list, try std.fmt.allocPrint(a, "qsa-mrope-{d}", .{geometry}), try @import("metal_attention_source.zig").mropeSourceWith(sources, a, qsa_g));
        try add(a, &list, try std.fmt.allocPrint(a, "qsa-batch-{d}", .{geometry}), try @import("metal_attention_batch.zig").sourceWith(sources, a, qsa_g));
        try add(a, &list, try std.fmt.allocPrint(a, "qsa-stage-{d}", .{geometry}), try @import("metal_attention_stage.zig").sourceWith(sources, a, qsa_g));
        const control = @import("qsa_control_source.zig");
        for (std.enums.values(control.Control)) |fault| {
            try add(a, &list, try std.fmt.allocPrint(a, "qsa-front-{d}-{t}", .{ geometry, fault }), try control.frontendWith(sources, a, qsa, fault));
            try add(a, &list, try std.fmt.allocPrint(a, "qsa-scores-{d}-{t}", .{ geometry, fault }), try control.scoresWith(sources, a, qsa, fault));
            if (fault != .sums) try add(a, &list, try std.fmt.allocPrint(a, "qsa-selection-{d}-{t}", .{ geometry, fault }), try control.selectionWith(sources, a, qsa, fault));
            try add(a, &list, try std.fmt.allocPrint(a, "qsa-attention-{d}-{t}", .{ geometry, fault }), try control.attentionWith(sources, a, qsa, fault));
        }
    }
    try add(a, &list, "moe", @import("moe_metal.zig").source);
    try add(a, &list, "nvfp4-experts", try @import("metal_nvfp4_experts.zig").source(a));
    try add(a, &list, "bf16-proj", @import("metal_bf16.zig").source);
    try add(a, &list, "bf16-nax", @import("metal_bf16.zig").nax_source);
    try add(a, &list, "q8-proj", @import("metal_q8.zig").source);
    try addOptions(a, &list, .{ .name = "nax-q8-hc", .text = @import("metal_nax_q8.zig").source, .std = @import("metal_nax_q8.zig").metal_std, .precise = true });
    try addOptions(a, &list, .{ .name = "nax-q8-dense", .text = @import("metal_nax_q8_dense.zig").source, .std = @import("metal_nax_q8_dense.zig").metal_std, .precise = true });
    try addOptions(a, &list, .{ .name = "tfq6-nax-mr", .text = @import("metal_tfq6_sources.zig").nax_mr_source, .std = @import("metal_tfq6_sources.zig").nax_metal_std });
    try addOptions(a, &list, .{ .name = "moe-route-nax16", .text = @import("metal_tfq6_sources.zig").nax16_route_source, .std = @import("metal_tfq6_sources.zig").nax_metal_std });
    try add(a, &list, "gdn-fast", @import("metal_gdn.zig").fast_source);
    try add(a, &list, "gdn-chunk-nax", @import("metal_gdn.zig").chunk_nax_source);
    try add(a, &list, "qsa-flash-nax", @import("metal_attention.zig").flash_nax_source);
    try add(a, &list, "moe-exl3", @import("metal_exl3_nax.zig").source);
    try add(a, &list, "moe-exl3-nax", @import("metal_exl3_nax.zig").nax_source);
    try add(a, &list, "mtp-gpu-chain", @import("metal_mtp_chain.zig").source);
    try add(a, &list, "qsa-splitk-adapt", @import("metal_qsa_splitk.zig").source);
    try addOptions(a, &list, .{ .name = "safetensors-moe", .text = @import("metal_safetensors_moe_kernels.zig").source, .precise = true });
    try add(a, &list, "moe-exl3-router-fused", @import("metal_fused_router.zig").source);
    try add(a, &list, "lm-head-argmax-p2", @import("metal_lm_head_argmax.zig").source);
    try add(a, &list, "hc32-nax-i8", @import("metal_hc32_prefill.zig").nax_i8_source);
    try add(a, &list, "int8-exl3-prefill", @import("metal_int8_prefill.zig").source);
    return list.toOwnedSlice(a);
}

test "Qwen4 Metal inventory: every block and grouped-router control keeps its compiler standard" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const entries = try generate(a);
    const blocks = @import("metal_tfq6_block_controls.zig");
    for (std.enums.values(blocks.Control)) |control| {
        const text = try blocks.text(a, control);
        var found = false;
        for (entries) |entry| {
            if (std.mem.eql(u8, entry.text, text) and std.mem.eql(u8, entry.std orelse "", "metal3.1")) found = true;
        }
        try std.testing.expect(found);
    }
    for (std.enums.values(@import("moe_contract.zig").Control)) |control| {
        const text = try @import("limits_sources.zig").moeGroup(a, @backingInt(control));
        var found = false;
        for (entries) |entry| {
            if (std.mem.eql(u8, entry.text, text) and entry.std == null) found = true;
        }
        try std.testing.expect(found);
    }
}

test "Qwen4 Metal inventory: the NAX q8 HC library is checked with its loader's Metal 4.0 and precise functions" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var found: usize = 0;
    for (try generate(arena.allocator())) |entry| {
        const flags = compilerFlags(entry, "metal3.1");
        if (std.mem.eql(u8, entry.name, "nax-q8-hc")) {
            found += 1;
            try std.testing.expectEqualStrings(@import("metal_nax_q8.zig").source, entry.text);
            try std.testing.expectEqualStrings("metal4.0", flags.std);
            try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", flags.functions);
        } else if (std.mem.eql(u8, entry.name, "bf16-nax")) {
            try std.testing.expectEqualStrings("metal3.1", flags.std);
            try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", flags.functions);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), found);
}

test "Qwen4 Metal inventory: default scalar and wide source bytes retain the required main" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const entries = try generate(arena.allocator());
    const frozen = [_][2][]const u8{
        .{ "projection-0", "15a8da415136d021b4b98bb705d48d03b4885a8e6d4029c896c95b3fb0af0101" },
        .{ "projection-wide-0", "ba184f01834d1e177aed1cd19277f11d34df886b54189292177889fa97fc715d" },
        .{ "projection-1", "2fd257675b2e54104c82d6e39b03e92e380e3f9c08cd2ed6a31aa84f4304f9e9" },
        .{ "projection-wide-1", "96e3e8523551812356cde4e54f036164a5919f5971840c9b2011680c2df7efa3" },
    };
    for (frozen) |pair| {
        var found: usize = 0;
        for (entries) |entry| {
            if (!std.mem.eql(u8, entry.name, pair[0])) continue;
            var hash: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(entry.text, &hash, .{});
            try std.testing.expectEqualStrings(pair[1], &std.fmt.bytesToHex(hash, .lower));
            found += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

const projection_text = @import("metal_projection_text.zig");
const core_api = @import("core");
const EmptyMetalBinding = struct {};
const Policy = core_api.weight_only_metal_adapter(EmptyMetalBinding, EmptyMetalBinding).Policy;
const split_symbols = [_][]const u8{ "tf_weight_only_split", "tf_weight_only_tile", "tf_weight_only_tile_parts", "tf_weight_only_parts_sum" };

test "Qwen4 Metal inventory: projection text: the default and child-only policies compile main's sources with no opt-in kernel" {
    const t = std.testing;
    for ([_]Policy{ .{}, .{ .bf16_tiled = false, .bf16_sg = true, .affine_sg = true, .affine_sg64 = true } }) |policy|
        try t.expectEqualStrings(projection_text.default, projection_text.wrapper(policy));
    for (split_symbols ++ [_][]const u8{ "tf_wo_split", "tf_wo_tile" }) |name| {
        try t.expect(std.mem.indexOf(u8, projection_text.default, name) == null);
        try t.expect(std.mem.indexOf(u8, projection_text.fast, name) == null);
        try t.expect(std.mem.indexOf(u8, projection_text.split, name) != null);
    }
}

test "Qwen4 Metal inventory: projection text: each opt-in only appends its own source after main's bytes" {
    const t = std.testing;
    try t.expectEqualStrings(projection_text.default ++ projection_text.split, projection_text.wrapper(Policy{ .split = true }));
    for ([_]Policy{ .{ .bf16_fast = true }, .{ .affine_fast = true } }) |policy| {
        try t.expectEqualStrings(projection_text.default ++ projection_text.fast, projection_text.wrapper(policy));
        var both = policy;
        both.split = true;
        try t.expectEqualStrings(projection_text.default ++ projection_text.fast ++ projection_text.split, projection_text.wrapper(both));
    }
}
