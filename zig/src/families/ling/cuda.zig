//! Ling-3.1-flash on CUDA: config mapped onto reused GLM-5.3-Flash kernels (routing groups, SwiGLU limits).
const std = @import("std");
const glm = @import("glm_cuda");
pub const config = @import("config.zig");
pub const names = @import("names.zig");
pub const weights = @import("weights.zig");
pub const synth = @import("synth.zig");
pub const graph = @import("graph.zig");
pub const ops = @import("ops.zig");
pub const state = @import("state.zig");
pub const block_mla = @import("block_mla.zig");
pub const forward = @import("forward.zig");
pub const engine = @import("engine.zig");
pub const lanes = @import("lanes.zig");
pub const native = @import("native.zig");
pub const tp = @import("tp.zig");
pub const dspark = @import("cuda_dspark.zig");
pub const llada3_spec = @import("cuda_llada3_spec.zig");
pub const dspark_config = @import("native_dspark_config.zig");
pub const dspark_weights = @import("cuda_dspark_weights.zig");
pub const vision = @import("cuda_vision.zig");
pub const fitq2 = @import("cuda_fitq2.zig");
pub const fake_driver = @import("fake_driver.zig");

const Config = config.Config;

/// Layer i's SwiGLU clamps, 0 for none: experts.Layer.limit, the shared expert's, mlp's.
pub const Limits = config.Limits;

/// The lists cover the backbone; the dense layers run unclamped (parse refuses a dense limit).
pub fn limits(c: *const Config, i: u32) Limits {
    return c.layerLimits(i);
}

test {
    _ = @import("config_test.zig");
    _ = @import("llada3_test.zig");
    _ = @import("tp.zig");
    _ = @import("state.zig");
    _ = @import("engine.zig");
    _ = @import("engine_test.zig");
    _ = @import("weights_cut.zig");
    _ = @import("weights_size.zig");
    _ = @import("weights_bias_test.zig");
    _ = @import("weights_marker_test.zig");
    _ = @import("weights_wkc_test.zig");
    _ = @import("names_test.zig");
    _ = @import("synth.zig");
    _ = ops;
    std.testing.refAllDecls(weights); // the loader compiles on hosts without a GPU
    std.testing.refAllDecls(@import("weights_proj.zig"));
    std.testing.refAllDecls(forward); // the layer graph compiles on hosts without a GPU
    std.testing.refAllDecls(forward.Forward);
    std.testing.refAllDecls(engine.Engine); // the engine, its lane backend and its server hooks too
    std.testing.refAllDecls(lanes.Lanes);
    std.testing.refAllDecls(dspark.Drafter);
    std.testing.refAllDecls(llada3_spec.SelfSpec);
    std.testing.refAllDecls(dspark_weights);
    std.testing.refAllDecls(vision.Images);
    std.testing.refAllDecls(fitq2);
    _ = dspark_config;
    _ = vision;
    _ = fitq2;
    _ = native;
    _ = @import("fake_driver.zig");
    _ = lanes;
}

test "config's fixed widths are the kernels' own: the latent cache, the rope" {
    const f = config.fixed;
    const cu = @import("cuda");
    try cu.mla.geometry(f.kv_lora, f.nope, f.v_dim, f.rope);
    try std.testing.expect(f.rope == ops.rope_width and f.kv_lora + f.rope == state.cache_width);
    try std.testing.expect(f.block == cu.fp8.block);
}

test "KDA widths: one check, cuda.kda.geometry in weights.open; head_dim and taps it does not take refused with the reason" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const head = "{\"x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, head.len, .little);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try std.mem.concat(a, u8, &.{ &len, head, "\x00\x00\x00\x00" }) });
    const json = try synth.configJson(a, .bf16, 2);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
    var why: config.Why = .{};
    var opened = try weights.open(a, io, dir, &why);
    opened.ck.close();
    const cases = [_][3][]const u8{ .{ "\"head_dim\": 128", "\"head_dim\": 64", "head_dim 64" }, .{ "\"head_dim\": 128", "\"head_dim\": 256", "128-wide heads" }, .{ "\"short_conv_kernel_size\": 4", "\"short_conv_kernel_size\": 3", "short_conv_kernel_size 3" }, .{ "\"short_conv_kernel_size\": 4", "\"short_conv_kernel_size\": 5", "4 taps" } };
    for (cases) |x| {
        const edited = try std.mem.replaceOwned(u8, a, json, x[0], x[1]);
        try std.testing.expect(!std.mem.eql(u8, edited, json));
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = edited });
        why = .{};
        try std.testing.expectError(error.KdaGeometry, weights.open(a, io, dir, &why));
        try std.testing.expect(std.mem.indexOf(u8, why.text(), x[2]) != null);
    }
}

test "Ling's routing as ops.select takes it: 8 groups keeping 4, and select's own bounds hold" {
    var why: config.Why = .{};
    const c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    const g = c.groups();
    try std.testing.expectEqual(config.Groups{ .n = 8, .keep = 4 }, g);
    try std.testing.expect(c.experts % g.n == 0 and g.keep <= g.n and c.topk <= g.keep * (c.experts / g.n) and g.n <= 32);
}

test "per-layer limits on the MoE layers: routed 10 from 65, shared 10 from 64, none on dense or MTP layers" {
    var why: config.Why = .{};
    const c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    for (0..c.layers + c.mtp) |i| {
        const l = limits(&c, @intCast(i));
        const moe = i >= 4 and i < 72;
        try std.testing.expectEqual(@as(f32, if (moe and i >= 65) 10 else 0), l.routed);
        try std.testing.expectEqual(@as(f32, if (moe and i >= 64) 10 else 0), l.shared);
        try std.testing.expectEqual(@as(f32, 0), l.dense);
    }
}

test "tf_ling_pattn's contract record takes the shared bytes and opt-in the prompt launch asks for" {
    const expanded = @import("block_mla_prompt.zig");
    for (@import("core").contract.registry.all_cuda) |r| if (std.mem.eql(u8, r.launch.symbol, "tf_ling_pattn")) {
        try std.testing.expectEqual(expanded.smem, r.launch.dynamic);
        try std.testing.expect(r.launch.opt_in);
        return;
    };
    return error.MissingRecord;
}

test "the prompt carry's overlap check: b.ol at its smallest, and the output rows one byte either side" {
    const x = @import("block_mla_prompt.zig");
    const rows = 128;
    const heads = 16;
    const ol_bytes = rows * heads * @import("state.zig").ol_head_bytes; // b.ol's size
    const carry = rows * heads * x.carry_bytes;
    const vn_bytes = rows * heads * 128 * 2;
    const ol: u64 = 1 << 20;
    try std.testing.expect(carry <= ol_bytes);
    // b.vn right after b.ol, as the arena lays them
    try std.testing.expect(!x.carryOverlaps(ol, ol + ol_bytes, rows, heads));
    try std.testing.expect(!x.carryOverlaps(ol, ol + carry, rows, heads));
    try std.testing.expect(x.carryOverlaps(ol, ol + carry - 1, rows, heads));
    try std.testing.expect(!x.carryOverlaps(ol, ol - vn_bytes, rows, heads));
    try std.testing.expect(x.carryOverlaps(ol, ol - vn_bytes + 1, rows, heads));
}

test "LLaDA3 CUDA TP=2 cut and Ops.maskVocab fail-closed host refusal bounds" {
    const t = std.testing;
    var why: config.Why = .{};
    const c = try config.parse(t.allocator, @embedFile("fixtures/config_llada3.json"), &why);
    const r2 = try weights.cuts.rankConfig(c, 2, &why);
    try t.expectEqual(@as(u32, 2560), r2.hidden);
    try t.expectEqual(@as(u32, 16), r2.kda_heads);
    try t.expectEqual(@as(u32, 16), r2.mla_heads);
    try t.expectEqual(@as(u32, 3072), r2.dense_inter);
    try t.expectEqual(@as(u32, 384), r2.moe_inter);
    try t.expectEqual(@as(u32, 384), r2.shared_inter);
    try t.expect(r2.is_llada3 and r2.hasVocabMask());

    fake_driver.reset(null, @import("cuda").abi.success);
    defer _ = fake_driver.sweep();
    const d = fake_driver.driver();
    const m = graph.Modules{
        .mods = undefined,
        .glue = undefined,
        .ling = undefined,
        .kda = undefined,
        .lane = undefined,
        .prompt = undefined,
        .router = undefined,
        .copy_rows = undefined,
        .add_i32 = undefined,
        .add = undefined,
        .combine = undefined,
        .pattn = undefined,
        .csa_update_keys = undefined,
        .csa_score = undefined,
        .csa_topk_expand = undefined,
        .dspark_kv_write = undefined,
        .dspark_mla_attn = undefined,
        .dspark_mla_merge = undefined,
        .dspark_markov_top1 = undefined,
        .dspark_pick_merge = undefined,
        .dspark_conf = undefined,
        .mrope = undefined,
        .splice_rows = undefined,
        .fq2_rot_in = undefined,
        .fq2_pack = undefined,
        .fq2_gu_c7 = undefined,
        .fq2_gu_any = undefined,
        .fq2_gu_epi = undefined,
        .fq2_dn_c7 = undefined,
        .fq2_dn_any = undefined,
        .fq2_dn_epi = undefined,
        .fq2_combine = undefined,
        .rmsnorm_2560 = .{ .d = &d, .handle = @ptrFromInt(0x100) },
        .mask_vocab = .{ .d = &d, .handle = @ptrFromInt(0x200) },
        .bikda = .{ .d = &d, .handle = @ptrFromInt(0x300) },
        .llada3_shortlist = .{ .d = &d, .handle = @ptrFromInt(0x400) },
        .fp8_experts = undefined,
        .bf16_experts = undefined,
        .x3 = undefined,
    };
    const o: graph.Ops = .{ .m = &m, .s = .{ .d = &d, .handle = @ptrFromInt(0x20) }, .prompt = false, .part = 0 };
    try t.expectError(error.BadVocabMask, o.maskVocab(0x1000, 1, 157184, 157185, 156894));
    try t.expectError(error.BadVocabMask, o.maskVocab(0x1000, 1, 157184, 157179, 157184));
    try o.maskVocab(0x1000, 0, 157184, 157179, 156894);
    try o.maskVocab(0x1000, 1, 157184, 157184, null);
    try t.expectError(error.BadBikdaArgs, o.bikda(0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1e-6, -5.0, 8, 1));
    try t.expectError(error.BadBikdaArgs, o.bikda(4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1e-6, -5.0, 0, 1));
    try t.expectError(error.BadBikdaArgs, o.bikda(4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1e-6, -5.0, 17, 1));
    try t.expectError(error.BadBikdaArgs, o.bikda(4, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1e-6, -5.0, 8, 1));
    try t.expectError(error.BadVocabMask, o.llada3Shortlist(1, 2, 3, 0, 157184));
    try t.expectError(error.BadVocabMask, o.llada3Shortlist(1, 2, 3, 1, 256));
    try t.expectError(error.BadVocabMask, o.llada3Shortlist(1, 2, 3, 1, 600));
    try t.expectEqual(@as(u64, 0), fake_driver.count());
}
